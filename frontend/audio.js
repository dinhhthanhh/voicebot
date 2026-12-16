/**
 * Quản lý Web Audio API, WebRTC AEC loopback, AudioWorklet (mic-processor.js) và hàng đợi phát PCM.
 */

(() => {
    const DEFAULT_TTS_SR = 48000;
    const AEC_SETUP_TIMEOUT_MS = 1500;
    const FLUSH_FALLBACK_MS = 500;

    function createVoiceAudio({ onPcm, onBargeIn, onPlaybackChange, log = () => { } }) {
        let audioCtx = null;
        let micStream = null;
        let micSource = null;
        let processorNode = null;
        let workletRegistered = false;
        let onWorkletFlushed = null;
        let flushTimer = null;

        let ttsGain = null;
        let ttsOutputConnected = false;
        let ttsAudioEl = null;
        let aecPcs = [];
        let aecLoopbackActive = false;

        let ttsSampleRate = DEFAULT_TTS_SR;
        let playHead = 0;
        const playingSources = new Set();

        function postWorklet(cmd) {
            if (processorNode?.port) processorNode.port.postMessage(cmd);
        }

        function setMode(mode, opts = {}) {
            postWorklet({ type: "mode", mode, ...opts });
        }

        function cancelFlush() {
            if (flushTimer) {
                clearTimeout(flushTimer);
                flushTimer = null;
            }
            onWorkletFlushed = null;
        }

        function flush(onDone) {
            if (!processorNode?.port) {
                onDone();
                return;
            }
            cancelFlush();
            let done = false;
            const finish = () => {
                if (done) return;
                done = true;
                cancelFlush();
                onDone();
            };
            onWorkletFlushed = finish;
            postWorklet({ type: "flush" });
            flushTimer = setTimeout(finish, FLUSH_FALLBACK_MS);
        }

        async function setupAecLoopback() {
            if (!audioCtx) return;
            if (!ttsGain) {
                ttsGain = audioCtx.createGain();
                ttsGain.gain.value = 1;
            }
            if (ttsOutputConnected) return;

            let pc1 = null;
            let pc2 = null;
            let audioEl = null;
            try {
                const dest = audioCtx.createMediaStreamDestination();
                pc1 = new RTCPeerConnection();
                pc2 = new RTCPeerConnection();
                pc1.onicecandidate = (e) => e.candidate && pc2.addIceCandidate(e.candidate).catch(() => { });
                pc2.onicecandidate = (e) => e.candidate && pc1.addIceCandidate(e.candidate).catch(() => { });

                audioEl = document.createElement("audio");
                audioEl.autoplay = true;
                audioEl.playsInline = true;

                const ready = new Promise((resolve, reject) => {
                    let trackReceived = false;
                    let settled = false;
                    const finish = (err) => {
                        if (settled) return;
                        settled = true;
                        clearTimeout(timer);
                        if (err) reject(err);
                        else resolve();
                    };
                    const timer = setTimeout(() => finish(new Error("AEC loopback timeout")), AEC_SETUP_TIMEOUT_MS);
                    const check = () => {
                        const ice = pc1.iceConnectionState;
                        if (trackReceived && (ice === "connected" || ice === "completed")) {
                            finish();
                        } else if (ice === "failed" || ice === "closed") {
                            finish(new Error(`ICE state: ${ice}`));
                        }
                    };
                    pc2.ontrack = (e) => {
                        audioEl.srcObject = e.streams[0];
                        Promise.resolve(audioEl.play()).then(
                            () => {
                                trackReceived = true;
                                check();
                            },
                            (err) => finish(err || new Error("AEC loopback audio.play() bị từ chối")),
                        );
                    };
                    pc1.oniceconnectionstatechange = check;
                });
                // Tránh unhandledrejection nếu `ontrack` reject `ready` trước khi chạy tới `await ready`
                ready.catch(() => { });

                dest.stream.getTracks().forEach((track) => pc1.addTrack(track, dest.stream));
                const offer = await pc1.createOffer();
                await pc1.setLocalDescription(offer);
                await pc2.setRemoteDescription(offer);
                const answer = await pc2.createAnswer();
                await pc2.setLocalDescription(answer);
                await pc1.setRemoteDescription(answer);
                await ready;

                ttsAudioEl = audioEl;
                aecPcs = [pc1, pc2];
                ttsGain.connect(dest);
                ttsOutputConnected = true;
                aecLoopbackActive = true;
                log("Đã kích hoạt AEC loopback WebRTC.", "info");
            } catch (e) {
                console.warn("Không thể khởi tạo AEC loopback, dùng audioCtx.destination dự phòng:", e);
                if (audioEl) audioEl.srcObject = null;
                try { pc1?.close(); } catch (_) { }
                try { pc2?.close(); } catch (_) { }
                ttsAudioEl = null;
                aecLoopbackActive = false;
                ttsGain.connect(audioCtx.destination);
                ttsOutputConnected = true;
            }
        }

        function releaseMic() {
            cancelFlush();
            if (processorNode) {
                postWorklet({ type: "stop" });
                if (ttsGain) {
                    try { ttsGain.disconnect(processorNode, 0, 1); }
                    catch (_) { try { ttsGain.disconnect(processorNode); } catch (__) { } }
                }
                if (processorNode.port) processorNode.port.onmessage = null;
                try { processorNode.disconnect(); } catch (_) { }
                processorNode = null;
            }
            if (micSource) {
                try { micSource.disconnect(); } catch (_) { }
                micSource = null;
            }
            if (micStream) {
                micStream.getTracks().forEach((t) => t.stop());
                micStream = null;
            }
        }

        async function ensureReady() {
            if (!audioCtx) audioCtx = new AudioContext();
            if (audioCtx.state === "suspended") await audioCtx.resume();
            await setupAecLoopback();
            if (micStream && processorNode) return;
            if (micStream) releaseMic();

            try {
                micStream = await navigator.mediaDevices.getUserMedia({
                    audio: {
                        channelCount: 1,
                        echoCancellation: true,
                        noiseSuppression: true,
                        autoGainControl: false,
                    },
                });
                const trackSettings = micStream.getAudioTracks()[0]?.getSettings?.() || {};
                const effectiveAec = aecLoopbackActive && trackSettings.echoCancellation !== false;
                log(
                    `Mic settings: AEC=${trackSettings.echoCancellation}, NS=${trackSettings.noiseSuppression}, AGC=${trackSettings.autoGainControl}, loopback=${aecLoopbackActive}`,
                    "info",
                );

                micSource = audioCtx.createMediaStreamSource(micStream);
                const hp = audioCtx.createBiquadFilter();
                hp.type = "highpass"; hp.frequency.value = 85; hp.Q.value = 0.707;
                const lp1 = audioCtx.createBiquadFilter();
                lp1.type = "lowpass"; lp1.frequency.value = 7200; lp1.Q.value = 0.5411961;
                const lp2 = audioCtx.createBiquadFilter();
                lp2.type = "lowpass"; lp2.frequency.value = 7200; lp2.Q.value = 1.306563;
                micSource.connect(hp);
                hp.connect(lp1);
                lp1.connect(lp2);

                if (!workletRegistered) {
                    const workletUrl = new URL("mic-processor.js?v=3", window.location.href).href;
                    await audioCtx.audioWorklet.addModule(workletUrl);
                    workletRegistered = true;
                }

                processorNode = new AudioWorkletNode(audioCtx, "mic-processor", {
                    numberOfInputs: 2,
                    numberOfOutputs: 1,
                    channelCount: 1,
                    processorOptions: { sampleRate: audioCtx.sampleRate },
                });
                postWorklet({ type: "config", aecActive: effectiveAec });

                processorNode.port.onmessage = (e) => {
                    const msg = e.data || {};
                    if (msg.type === "barge_in") {
                        onBargeIn(msg.pcm, msg.metrics);
                        return;
                    }
                    const expectingFlush = Boolean(msg.flushed && typeof onWorkletFlushed === "function");
                    if (msg.pcm) onPcm(msg.pcm, expectingFlush);
                    if (expectingFlush) onWorkletFlushed();
                };

                // Input 0: Micro đã lọc; Input 1: Tín hiệu tham chiếu TTS chống dội âm
                lp2.connect(processorNode, 0, 0);
                ttsGain.connect(processorNode, 0, 1);

                const mute = audioCtx.createGain();
                mute.gain.value = 0;
                processorNode.connect(mute);
                mute.connect(audioCtx.destination);
            } catch (err) {
                releaseMic();
                throw err;
            }
        }

        function playPcm(arrayBuf) {
            if (!audioCtx || !ttsGain || !arrayBuf || arrayBuf.byteLength < 2) return;
            const i16 = new Int16Array(arrayBuf, 0, Math.floor(arrayBuf.byteLength / 2));
            const audioBuf = audioCtx.createBuffer(1, i16.length, ttsSampleRate);
            const ch = audioBuf.getChannelData(0);
            for (let i = 0; i < i16.length; i++) ch[i] = i16[i] / 32768;

            const now = audioCtx.currentTime;
            if (ttsAudioEl) {
                if (ttsAudioEl.muted) ttsAudioEl.muted = false;
                if (ttsAudioEl.paused) ttsAudioEl.play().catch(() => { });
            }
            ttsGain.gain.cancelScheduledValues(now);
            ttsGain.gain.setValueAtTime(1, now);

            const source = audioCtx.createBufferSource();
            source.buffer = audioBuf;
            source.connect(ttsGain);
            if (playHead < now + 0.05) playHead = now + 0.08;
            source.start(playHead);
            playHead += audioBuf.duration;
            playingSources.add(source);

            source.onended = () => {
                playingSources.delete(source);
                onPlaybackChange();
            };
            onPlaybackChange();
        }

        function stopPlayback() {
            if (ttsGain && audioCtx) {
                const now = audioCtx.currentTime;
                ttsGain.gain.cancelScheduledValues(now);
                ttsGain.gain.setValueAtTime(0, now);
            }
            if (ttsAudioEl) ttsAudioEl.muted = true;
            for (const src of playingSources) {
                src.onended = null;
                try { src.stop(); } catch (_) { }
                try { src.disconnect(); } catch (_) { }
            }
            playingSources.clear();
            playHead = 0;
            postWorklet({ type: "playback_stopped" });
            onPlaybackChange();
        }

        function close() {
            releaseMic();
            playingSources.clear();
            playHead = 0;
            ttsGain = null;
            ttsOutputConnected = false;
            aecLoopbackActive = false;
            workletRegistered = false;
            if (ttsAudioEl) {
                ttsAudioEl.srcObject = null;
                ttsAudioEl = null;
            }
            aecPcs.forEach((pc) => { try { pc.close(); } catch (_) { } });
            aecPcs = [];
            if (audioCtx) {
                try { audioCtx.close(); } catch (_) { }
                audioCtx = null;
            }
        }

        return {
            ensureReady,
            releaseMic,
            setMode,
            flush,
            cancelFlush,
            setSampleRate: (sr) => { if (sr) ttsSampleRate = sr; },
            playPcm,
            stopPlayback,
            isPlaying: () => playingSources.size > 0,
            close,
        };
    }

    window.createVoiceAudio = createVoiceAudio;
})();
