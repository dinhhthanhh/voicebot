/**
 * Voicebot Demo - UI & WebSocket Controller (app.js)
 * Tách phần Web Audio / AEC / playback sang audio.js và AudioWorklet sang mic-processor.js.
 */

(() => {
    const PCM_FRAME_BYTES = 3200; // 100 ms @ 16 kHz PCM16LE

    const STATE_LABELS = {
        idle: "Rảnh",
        listening: "Đang nghe...",
        thinking: "Đang suy nghĩ...",
        speaking: "Bot đang nói...",
        error: "Lỗi hệ thống",
    };

    const RETRYABLE_ERROR_CODES = new Set([
        "OVERLOADED",
        "QUEUE_TIMEOUT",
        "MODEL_INFERENCE_FAILED",
        "STT_TIMEOUT",
        "STT_CONNECT_FAILED",
        "STT_BUFFER_OVERFLOW",
        "STT_SEND_ERROR",
        "STT_FORWARD_ERROR",
        "STT_ERROR",
        "CONNECTION_CLOSED",
        "LLM_TIMEOUT",
        "LLM_CONNECTION_ERROR",
        "LLM_STREAM_ERROR",
        "TTS_TIMEOUT",
        "TTS_CONNECTION_ERROR",
        "TTS_EMPTY_AUDIO",
        "TTS_INVALID_AUDIO",
        "TTS_STREAM_ERROR",
    ]);

    // Trạng thái WebSocket, lượt thoại & Barge-in
    let ws = null;
    let currentTurnId = null;      // Lượt thoại hiện hành đã được backend xác nhận
    let discardedTurnId = null;    // Lượt vừa bị ngắt/hủy để chặn gói cũ đến trễ
    let interruptedTurnId = null;  // Lượt vừa bị Barge-in (cho phép hiển thị lỗi nếu backend vào ERROR trước)
    let serverState = "idle";
    let recording = false;
    let callActive = false;
    let bargeInPending = false;
    let turnStartPending = false;
    let playbackBlocked = false;
    let pendingChunkMeta = null;
    let awaitingPlaybackEnd = false;
    let autoListenTimer = null;

    // DOM Elements
    const $ = (id) => document.getElementById(id);
    const connectionBadge = $("connectionBadge");
    const connectionText = $("connectionText");
    const stateEl = $("state");
    const errEl = $("err");
    const buttonsRow = document.querySelector(".buttons-row");
    const btnTalk = $("btnTalk");
    const btnFinish = $("btnFinish");
    const btnStop = $("btnStop");
    const btnReset = $("btnReset");
    const youBox = $("you");
    const botBox = $("bot");
    const DEFAULT_YOU_HINT = youBox.dataset.placeholder || "";
    const DEFAULT_BOT_HINT = botBox.dataset.placeholder || "";
    const setPlaceholder = (el, text) => {
        el.textContent = "";
        el.dataset.placeholder = text;
    };

    const log = (msg, cls = "info") => console.log(`[voicebot][${cls}]`, msg);
    const setErr = (msg) => { errEl.textContent = msg || ""; };
    const isWsOpen = () => Boolean(ws && ws.readyState === WebSocket.OPEN);

    const audio = window.createVoiceAudio({
        log,
        onPlaybackChange: () => {
            if (awaitingPlaybackEnd && !audio.isPlaying()) queueNextTurn(true);
            refreshState();
        },
        onBargeIn: (preRollPcm, metrics) => handleBargeIn(preRollPcm, metrics),
        onPcm: (pcm, expectingFlush) => {
            const canSend = expectingFlush
                || (callActive && recording && (bargeInPending || (serverState === "listening" && !audio.isPlaying())));
            if (isWsOpen() && canSend) ws.send(pcm);
        },
    });

    function sendJson(obj) {
        if (!isWsOpen()) return;
        const str = JSON.stringify(obj);
        log(str, "out");
        ws.send(str);
    }

    function resolveWsUrl() {
        const fromQuery = new URLSearchParams(location.search).get("ws");
        if (fromQuery) return fromQuery;
        if (typeof window.VOICEBOT_WS_URL === "string" && window.VOICEBOT_WS_URL.trim()) {
            return window.VOICEBOT_WS_URL.trim();
        }
        const proto = location.protocol === "https:" ? "wss://" : "ws://";
        if (!location.host) return "ws://127.0.0.1:8000/ws/voice";
        const isLocal = location.hostname === "localhost" || location.hostname === "127.0.0.1";
        if (isLocal && location.port && location.port !== "8000") {
            return `${proto}${location.hostname}:8000/ws/voice`;
        }
        return `${proto}${location.host}/ws/voice`;
    }

    function shouldIgnoreEvent(m) {
        if (m.type === "voice.state") {
            const isOldTurn = Boolean(m.turn_id && m.turn_id === discardedTurnId);
            // Cho phép `voice.state("error")` của đúng lượt vừa bị Barge-in hiển thị nếu backend vào ERROR trước
            if (m.state === "error" && interruptedTurnId && m.turn_id === interruptedTurnId && !turnStartPending) {
                return false;
            }
            if (turnStartPending || bargeInPending) {
                return m.state !== "listening" || isOldTurn;
            }
            return isOldTurn;
        }
        if (m.type === "session.error") {
            if (!m.turn_id) return false; // Lỗi giao thức (vd INVALID_JSON) luôn hiển thị
            if (turnStartPending) return true;
            if (interruptedTurnId && m.turn_id === interruptedTurnId) return false;
            return m.turn_id !== currentTurnId;
        }
        return Boolean(m.turn_id && m.turn_id !== currentTurnId);
    }

    function connect() {
        if (ws) {
            ws.onopen = ws.onmessage = ws.onerror = ws.onclose = null;
            try { ws.close(); } catch (_) { }
            ws = null;
        }

        currentTurnId = null;
        discardedTurnId = null;
        interruptedTurnId = null;
        pendingChunkMeta = null;
        playbackBlocked = false;
        clearAutoListen();
        audio.cancelFlush();
        serverState = "idle";
        bargeInPending = false;
        turnStartPending = false;

        const url = resolveWsUrl();
        log(`Đang kết nối tới ${url}...`);
        stateEl.textContent = "Đang kết nối...";
        connectionBadge.classList.remove("connected");
        connectionText.textContent = "Đang kết nối...";

        try {
            ws = new WebSocket(url);
            ws.binaryType = "arraybuffer";
        } catch (err) {
            setErr("Lỗi khởi tạo WebSocket: " + err.message);
            return;
        }

        ws.onopen = () => {
            log("WebSocket đã kết nối.");
            connectionBadge.classList.add("connected");
            connectionText.textContent = "Đã kết nối";
            setErr("");
            refreshState();
        };

        ws.onclose = (e) => {
            log(`WebSocket đã đóng (code=${e.code}).`);
            connectionBadge.classList.remove("connected");
            connectionText.textContent = "Mất kết nối";
            teardownCallState();
            setErr("Mất kết nối với máy chủ.");
        };

        ws.onerror = () => setErr("Lỗi kết nối máy chủ WebSocket.");
        ws.onmessage = onMessage;
    }

    function onMessage(ev) {
        if (typeof ev.data !== "string") {
            const meta = pendingChunkMeta;
            pendingChunkMeta = null;
            if (!meta || bargeInPending || playbackBlocked) return;
            if (meta.turn_id && meta.turn_id !== currentTurnId) return;
            log(`Nhận audio chunk #${meta.chunk_id}: ${ev.data.byteLength} bytes`, "bin-in");
            audio.playPcm(ev.data);
            return;
        }

        let m;
        try {
            m = JSON.parse(ev.data);
            log(ev.data, "in");
        } catch (_) {
            return;
        }

        if (m.type !== "assistant.audio.chunk") pendingChunkMeta = null;
        if (shouldIgnoreEvent(m)) return;

        switch (m.type) {
            case "voice.state":
                handleVoiceState(m);
                break;
            case "transcript.partial":
                youBox.textContent = m.text || "";
                break;
            case "transcript.final":
                if (m.text) youBox.textContent = m.text;
                else setPlaceholder(youBox, "(Không nhận diện được giọng nói)");
                setPlaceholder(botBox, "Đang nhận phản hồi...");
                break;
            case "assistant.text.delta": {
                let delta = m.text || "";
                if (!botBox.textContent) delta = delta.replace(/^[\r\n\s]+/, "");
                if (delta) botBox.textContent += delta;
                break;
            }
            case "assistant.text.done":
                if (m.text) botBox.textContent = m.text.trim();
                break;
            case "assistant.audio.chunk":
                if (!bargeInPending && !playbackBlocked) {
                    pendingChunkMeta = m;
                    audio.setSampleRate(m.sample_rate);
                }
                break;
            case "assistant.audio.done":
                if (playbackBlocked) break;
                if (audio.isPlaying()) awaitingPlaybackEnd = true;
                else queueNextTurn(true);
                break;
            case "playback.stop":
                stopPlayback();
                break;
            case "session.error": {
                bargeInPending = false;
                turnStartPending = false;
                const code = m.code ? `[${m.code}] ` : "";
                const baseMsg = m.message || "Lỗi xử lý phiên.";
                const hint = m.code && RETRYABLE_ERROR_CODES.has(m.code)
                    ? " Bấm Bắt đầu nói để thử lại."
                    : (m.code ? " Vui lòng bấm Hội thoại mới." : "");
                setErr(`${code}${baseMsg}${hint}`);
                if (callActive) teardownCallState();
                break;
            }
        }
    }

    function handleVoiceState(m) {
        const prevState = serverState;
        const prevTurnId = currentTurnId;
        serverState = m.state;
        if (m.turn_id) currentTurnId = m.turn_id;
        else if (m.state === "idle") currentTurnId = null;

        if (m.state !== "listening" || (m.turn_id && m.turn_id !== prevTurnId)) audio.cancelFlush();
        bargeInPending = false;
        turnStartPending = false;
        recording = false;

        if (m.state === "listening") {
            clearAutoListen();
            discardedTurnId = null;
            interruptedTurnId = null;
            playbackBlocked = false;
            if (callActive) {
                recording = true;
                audio.setMode("streaming");
            }
        } else if (m.state === "thinking" || m.state === "speaking") {
            if (callActive) audio.setMode("barge_in", { botSpeaking: m.state === "speaking", keepPreRoll: true });
        } else if (m.state === "error") {
            clearAutoListen();
            discardedTurnId = null;
            interruptedTurnId = null;
            audio.setMode("idle");
        } else if (m.state === "idle") {
            if (prevState === "thinking" && !audio.isPlaying() && !awaitingPlaybackEnd) {
                queueNextTurn();
            } else if (prevState === "listening" && callActive) {
                teardownCallState();
            }
        }
        refreshState();
    }

    function handleBargeIn(preRollPcm, metrics) {
        const canInterrupt = callActive
            && isWsOpen()
            && !bargeInPending
            && !turnStartPending
            && (serverState === "thinking" || serverState === "speaking" || audio.isPlaying() || Boolean(autoListenTimer));
        if (!canInterrupt) {
            if (callActive) {
                if (turnStartPending) audio.setMode("idle");
                else audio.setMode(recording ? "streaming" : "barge_in", {
                    botSpeaking: serverState === "speaking" || audio.isPlaying(),
                    keepPreRoll: false,
                });
            }
            return;
        }

        const targetTurnId = currentTurnId;
        audio.cancelFlush();
        discardedTurnId = targetTurnId;
        interruptedTurnId = targetTurnId;
        currentTurnId = null;
        bargeInPending = true;
        recording = true;

        stopPlayback();
        setPlaceholder(youBox, "Đang nghe...");
        refreshState();

        log(`Phát hiện Barge-in (turn=${targetTurnId || "none"}, metrics=${JSON.stringify(metrics || {})})`);
        sendJson({ type: "turn.interrupt", turn_id: targetTurnId });
        if (isWsOpen() && preRollPcm && preRollPcm.byteLength >= 2) {
            const evenLen = preRollPcm.byteLength - (preRollPcm.byteLength % 2);
            for (let offset = 0; offset < evenLen; offset += PCM_FRAME_BYTES) {
                ws.send(preRollPcm.slice(offset, Math.min(offset + PCM_FRAME_BYTES, evenLen)));
            }
        }
    }

    function clearAutoListen() {
        awaitingPlaybackEnd = false;
        if (autoListenTimer) { clearTimeout(autoListenTimer); autoListenTimer = null; }
    }

    function stopPlayback() {
        clearAutoListen();
        pendingChunkMeta = null;
        playbackBlocked = true;
        audio.stopPlayback();
    }

    function queueNextTurn(sendPlaybackDone = false) {
        awaitingPlaybackEnd = false;
        if (sendPlaybackDone && isWsOpen() && currentTurnId && !bargeInPending) {
            sendJson({ type: "playback.done", turn_id: currentTurnId });
        }
        if (autoListenTimer || !callActive || recording || bargeInPending) return;
        audio.setMode("barge_in", { botSpeaking: false, keepPreRoll: true });
        autoListenTimer = setTimeout(() => {
            autoListenTimer = null;
            if (callActive && !recording && !bargeInPending && (serverState === "idle" || serverState === "speaking")) {
                startListeningTurn();
            }
        }, 600);
    }

    function refreshState() {
        btnFinish.disabled = !recording || bargeInPending || !currentTurnId;
        if (!isWsOpen()) { stateEl.textContent = "Mất kết nối"; return; }
        if (bargeInPending) { stateEl.textContent = STATE_LABELS.listening; return; }
        if (audio.isPlaying() || serverState === "speaking") { stateEl.textContent = STATE_LABELS.speaking; return; }
        if (serverState === "idle" && callActive) { stateEl.textContent = "Chờ nghe tiếp..."; return; }
        stateEl.textContent = STATE_LABELS[serverState] || serverState;
    }

    function teardownCallState() {
        callActive = false;
        recording = false;
        bargeInPending = false;
        turnStartPending = false;
        audio.releaseMic();
        stopPlayback();
        buttonsRow?.classList.remove("in-call");
    }

    function startListeningTurn() {
        clearAutoListen();
        audio.cancelFlush();
        discardedTurnId = currentTurnId;
        currentTurnId = null;
        interruptedTurnId = null;
        bargeInPending = false;
        turnStartPending = true;
        audio.setMode("idle");
        sendJson({ type: "turn.start" });
        buttonsRow?.classList.add("in-call");
        refreshState();
    }

    btnTalk.onclick = async () => {
        if (!isWsOpen()) return setErr("Chưa kết nối được máy chủ. Bấm Hội thoại mới.");
        btnTalk.disabled = true;
        try {
            await audio.ensureReady();
        } catch (e) {
            return setErr("Không thể truy cập microphone: " + e.message);
        } finally {
            btnTalk.disabled = false;
        }
        if (!isWsOpen()) {
            audio.releaseMic();
            return setErr("Mất kết nối với máy chủ.");
        }
        setErr("");
        setPlaceholder(youBox, "Đang nghe...");
        setPlaceholder(botBox, "Đang chờ câu hỏi của bạn...");
        callActive = true;
        startListeningTurn();
    };

    btnFinish.onclick = () => {
        if (!recording || bargeInPending || !currentTurnId) return;
        const turnToFinish = currentTurnId;
        recording = false;
        refreshState();
        audio.flush(() => {
            if (!callActive || currentTurnId !== turnToFinish || serverState !== "listening") return;
            audio.setMode("barge_in", { botSpeaking: false, keepPreRoll: false });
            sendJson({ type: "turn.finish", turn_id: turnToFinish });
        });
    };
    btnStop.onclick = () => {
        const cancelTurnId = currentTurnId;
        discardedTurnId = cancelTurnId;
        currentTurnId = null;
        interruptedTurnId = null;
        teardownCallState();
        sendJson({ type: "session.cancel", turn_id: cancelTurnId });
    };
    btnReset.onclick = () => {
        teardownCallState();
        setPlaceholder(youBox, DEFAULT_YOU_HINT);
        setPlaceholder(botBox, DEFAULT_BOT_HINT);
        setErr("");
        connect();
    };

    window.addEventListener("pagehide", () => audio.close());
    connect();
})();
