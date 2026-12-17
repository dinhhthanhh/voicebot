/**
 * Trọn gói lớp âm thanh Frontend (chỉ có 1 chế độ chạy liên tục duy nhất, không chuyển mode):
 * - Web Audio API, WebRTC AEC loopback & bộ lọc micro (HPF 85 Hz + Butterworth LPF 7.2 kHz).
 * - AudioWorklet `mic-processor` (nạp qua Blob URL): resample 16 kHz (512 mẫu / 32 ms) + đo ref TTS.
 * - Silero VAD v5 ONNX (onnxruntime-web WASM) + cổng chống vọng loa cho Barge-in.
 * - Vòng đệm pre-roll ~416 ms, gom khung 100 ms gửi STT và hàng đợi phát PCM loa.
 */

(() => {
    // =========================================================================
    // CẤU HÌNH SILERO VAD & NGƯỠNG CHỐNG VỌNG LOA (chỉnh độ nhạy Barge-in tại đây)
    // =========================================================================
    const TARGET_SR = 16000;
    const VAD_FRAME_SAMPLES = 512;      // 32 ms @ 16 kHz (kích thước chuẩn Silero VAD v5)
    const VAD_CONTEXT_SAMPLES = 64;     // 64 mẫu ngữ cảnh đầu khung (64 + 512 = 576)
    const VAD_STATE_SIZE = 2 * 1 * 128; // Shape state LSTM Silero VAD v5: [2, 1, 128]
    const WASM_PATH = "vendor/";
    const VAD_MODEL_URL = "vendor/silero_vad.onnx";

    // 1) Ngưỡng xác suất giọng người từ Silero VAD v5 (0.0 -> 1.0)
    //    - Giảm = nhạy hơn; tăng = lọc tạp âm chặt hơn
    const VAD_PROB_QUIET = 0.50;        // Khi loa bot đang im (thinking / chờ 600 ms)
    const VAD_PROB_SPEAKING = 0.60;     // Khi loa bot đang phát (speaking)

    // 2) Số khung 32 ms liên tiếp xác nhận người nói (tăng lên 4-5 nếu muốn chắc hơn)
    const CONFIRM_AEC = 3;              // 3 khung = 96 ms (có WebRTC AEC)
    const CONFIRM_NO_AEC = 4;           // 4 khung = 128 ms (không có AEC)
    const TRIGGER_COOLDOWN_FRAMES = 8;  // 256 ms nghỉ sau khi vừa kích hoạt Barge-in

    // 3) Cổng chống vọng loa (Silero VAD thấy giọng bot cũng là giọng người nên cần lọc vọng):
    //    micRms >= max(MIN_RMS_SPEAKING, ttsRefEnv * echoFactor)
    //    - Mở loa to bị tự ngắt nhầm -> TĂNG ECHO_FACTOR_AEC lên (vd 0.05 - 0.06)
    //    - Nói bình thường khó ngắt khi bot đọc to -> GIẢM ECHO_FACTOR_AEC hoặc MIN_RMS_SPEAKING
    const MIN_RMS_QUIET = 0.005;
    const MIN_RMS_SPEAKING = 0.009;
    const ECHO_FACTOR_AEC = 0.04;
    const ECHO_FACTOR_AEC_GUARD = 0.07;
    const ECHO_FACTOR_NO_AEC = 0.22;
    const ECHO_FACTOR_NO_AEC_GUARD = 0.32;
    const REF_HOLD_FRAMES = 8;          // 8 khung = 256 ms giữ đỉnh tham chiếu loa
    const AEC_GUARD_FRAMES = 5;         // 5 khung = 160 ms siết ngưỡng đầu câu TTS
    const REF_ACTIVE_RMS = 0.003;
    const REF_ONSET_RMS = 0.005;

    // 4) Thông số đệm phát/thu âm thanh
    const DEFAULT_TTS_SR = 48000;
    const AEC_SETUP_TIMEOUT_MS = 1500;
    const FLUSH_FALLBACK_MS = 500;
    const STREAM_CHUNK_SAMPLES = 1600;  // 100 ms @ 16 kHz (3200 bytes PCM16LE)
    const PRE_ROLL_SAMPLES = 6656;      // 13 * 512 = 416 ms @ 16 kHz
    const MAX_VAD_QUEUE = 4;

    // Nguồn AudioWorkletProcessor nạp nội tuyến qua Blob URL (1 chế độ thu liên tục duy nhất)
    const MIC_WORKLET_SOURCE = `
const TARGET_SR = ${TARGET_SR};
const VAD_FRAME_SAMPLES = ${VAD_FRAME_SAMPLES};
class MicProcessor extends AudioWorkletProcessor {
    constructor(options) {
        super(options);
        this.inputSampleRate = (typeof sampleRate !== "undefined" ? sampleRate : 0)
            || options?.processorOptions?.sampleRate || 48000;
        this.resamplePhase = 0;
        this.resamplePrevSample = null;
        this.buf = new Float32Array(VAD_FRAME_SAMPLES);
        this.fill = 0;
        this.refSq = 0;
        this.refSamples = 0;
        this.stopped = false;
        this.port.onmessage = (e) => {
            const cmd = e.data || {};
            if (cmd.type === "flush") {
                if (this.fill > 0) {
                    const samples = this.buf.slice(0, this.fill);
                    this.fill = 0;
                    this.port.postMessage({ type: "flush_done", samples }, [samples.buffer]);
                } else {
                    this.port.postMessage({ type: "flush_done", samples: null });
                }
            } else if (cmd.type === "stop") {
                this.stopped = true;
            }
        };
    }
    _emitFrame() {
        const samples = this.buf;
        this.buf = new Float32Array(VAD_FRAME_SAMPLES);
        this.fill = 0;
        const refRms = this.refSamples > 0 ? Math.sqrt(this.refSq / this.refSamples) : 0;
        this.refSq = 0;
        this.refSamples = 0;
        this.port.postMessage({ type: "frame", samples, refRms }, [samples.buffer]);
    }
    process(inputs) {
        if (this.stopped) return false;
        const micChunk = inputs[0]?.[0];
        const refChunk = inputs[1]?.[0];
        if (refChunk?.length) {
            let sq = 0;
            for (let i = 0; i < refChunk.length; i++) sq += refChunk[i] * refChunk[i];
            this.refSq += sq;
            this.refSamples += refChunk.length;
        }
        if (!micChunk?.length) return true;
        const ratio = this.inputSampleRate / TARGET_SR;
        let pos = this.resamplePhase;
        while (pos < micChunk.length - 1) {
            const idx = Math.floor(pos);
            const p0 = pos < 0 ? (this.resamplePrevSample ?? micChunk[0]) : micChunk[idx];
            const p1 = pos < 0 ? micChunk[0] : micChunk[idx + 1];
            const frac = pos < 0 ? pos + 1 : pos - idx;
            this.buf[this.fill++] = p0 + (p1 - p0) * frac;
            if (this.fill === VAD_FRAME_SAMPLES) this._emitFrame();
            pos += ratio;
        }
        this.resamplePhase = pos - micChunk.length;
        this.resamplePrevSample = micChunk[micChunk.length - 1];
        return true;
    }
}
registerProcessor("mic-processor", MicProcessor);
`;

    // =========================================================================
    // Silero VAD v5 ONNX (WASM) + cổng chống vọng loa
    // =========================================================================
    let sharedVadSessionPromise = null;

    async function loadSharedVadSession(log) {
        if (sharedVadSessionPromise) return sharedVadSessionPromise;
        sharedVadSessionPromise = (async () => {
            if (typeof window.ort === "undefined") {
                throw new Error("Chưa nạp onnxruntime-web (vendor/ort.wasm.min.js).");
            }
            window.ort.env.wasm.numThreads = 1;
            window.ort.env.wasm.wasmPaths = new URL(WASM_PATH, window.location.href).href;
            const modelUrl = new URL(VAD_MODEL_URL, window.location.href).href;
            log(`Đang nạp model Silero VAD v5 (${VAD_MODEL_URL})...`, "info");
            const session = await window.ort.InferenceSession.create(modelUrl, {
                executionProviders: ["wasm"],
            });
            log("Đã sẵn sàng Silero VAD v5 ONNX trên trình duyệt.", "info");
            return session;
        })().catch((err) => {
            sharedVadSessionPromise = null;
            throw err;
        });
        return sharedVadSessionPromise;
    }

    function createSileroVad({ log }) {
        let session = null;
        let srTensor = null;
        let stateTensor = null;
        const context = new Float32Array(VAD_CONTEXT_SAMPLES);
        const inputBuf = new Float32Array(VAD_CONTEXT_SAMPLES + VAD_FRAME_SAMPLES);

        const refHistory = new Float32Array(REF_HOLD_FRAMES);
        let refHistIdx = 0;
        let prevRefEnv = 0;
        let aecGuardFrames = 0;
        let onsetFrames = 0;
        let onsetMisses = 0;
        let cooldownFrames = 0;

        function resetPlaybackRef() {
            refHistory.fill(0);
            refHistIdx = 0;
            prevRefEnv = 0;
            aecGuardFrames = 0;
        }

        function resetState() {
            context.fill(0);
            if (typeof window.ort !== "undefined") {
                stateTensor = new window.ort.Tensor("float32", new Float32Array(VAD_STATE_SIZE), [2, 1, 128]);
            }
            onsetFrames = 0;
            onsetMisses = 0;
            cooldownFrames = 0;
            resetPlaybackRef();
        }

        async function ensureLoaded() {
            session = await loadSharedVadSession(log);
            if (!srTensor) {
                srTensor = new window.ort.Tensor("int64", BigInt64Array.from([BigInt(TARGET_SR)]), []);
            }
            if (!stateTensor) {
                stateTensor = new window.ort.Tensor("float32", new Float32Array(VAD_STATE_SIZE), [2, 1, 128]);
            }
        }

        function advanceRefEnvelope(refRms) {
            refHistory[refHistIdx] = refRms;
            refHistIdx = (refHistIdx + 1) % REF_HOLD_FRAMES;
            let maxRef = 0;
            for (let i = 0; i < REF_HOLD_FRAMES; i++) {
                if (refHistory[i] > maxRef) maxRef = refHistory[i];
            }
            if (prevRefEnv < REF_ACTIVE_RMS && maxRef >= REF_ONSET_RMS) {
                aecGuardFrames = AEC_GUARD_FRAMES;
            } else if (aecGuardFrames > 0) {
                aecGuardFrames--;
            }
            prevRefEnv = maxRef;
            return maxRef;
        }

        function calcRms(samples) {
            let sq = 0;
            for (let i = 0; i < samples.length; i++) sq += samples[i] * samples[i];
            return Math.sqrt(sq / samples.length);
        }

        async function processFrame(
            samples,
            refRms,
            { aecActive = true, isPlaying = false, detectBargeIn = true } = {},
        ) {
            if (!session || !samples || samples.length !== VAD_FRAME_SAMPLES) {
                return { triggered: false, prob: 0 };
            }
            const ttsRefEnv = advanceRefEnvelope(refRms);
            const micRms = calcRms(samples);

            // Ghép 64 mẫu ngữ cảnh trước + 512 mẫu hiện tại -> [1, 576] đúng chuẩn Silero VAD v5
            inputBuf.set(context, 0);
            inputBuf.set(samples, VAD_CONTEXT_SAMPLES);
            context.set(samples.subarray(VAD_FRAME_SAMPLES - VAD_CONTEXT_SAMPLES));

            const inputTensor = new window.ort.Tensor("float32", inputBuf, [1, VAD_CONTEXT_SAMPLES + VAD_FRAME_SAMPLES]);
            const results = await session.run({ input: inputTensor, state: stateTensor, sr: srTensor });
            const prob = Number(results.output.data[0]);
            stateTensor = results.stateN;

            // Vẫn giữ nóng LSTM state liên tục; chỉ đếm kích hoạt Barge-in khi được phép ngắt
            if (!detectBargeIn) {
                onsetFrames = 0;
                onsetMisses = 0;
                cooldownFrames = 0;
                return { triggered: false, prob };
            }

            if (cooldownFrames > 0) {
                cooldownFrames--;
                onsetFrames = 0;
                onsetMisses = 0;
                return { triggered: false, prob };
            }

            const ttsBusy = isPlaying || ttsRefEnv >= REF_ACTIVE_RMS;
            const probThresh = ttsBusy ? VAD_PROB_SPEAKING : VAD_PROB_QUIET;
            const echoFactor = aecActive
                ? (aecGuardFrames > 0 ? ECHO_FACTOR_AEC_GUARD : ECHO_FACTOR_AEC)
                : (aecGuardFrames > 0 ? ECHO_FACTOR_NO_AEC_GUARD : ECHO_FACTOR_NO_AEC);
            const rmsThresh = ttsBusy
                ? Math.max(MIN_RMS_SPEAKING, ttsRefEnv * echoFactor)
                : MIN_RMS_QUIET;
            const requiredFrames = aecActive ? CONFIRM_AEC : CONFIRM_NO_AEC;

            if (prob < probThresh || micRms < rmsThresh) {
                // Cho phép rớt tối đa 1 khung lẻ ở giữa khi đã khớp >= 2 khung liên tiếp
                const maxMisses = onsetFrames >= 2 ? 1 : 0;
                if (onsetMisses < maxMisses) {
                    onsetMisses++;
                    return { triggered: false, prob };
                }
                onsetFrames = 0;
                onsetMisses = 0;
                return { triggered: false, prob };
            }

            onsetMisses = 0;
            if (++onsetFrames < requiredFrames) {
                return { triggered: false, prob };
            }

            onsetFrames = 0;
            onsetMisses = 0;
            cooldownFrames = TRIGGER_COOLDOWN_FRAMES;
            return {
                triggered: true,
                prob,
                metrics: {
                    sileroProb: Number(prob.toFixed(3)),
                    micRms: Number(micRms.toFixed(4)),
                    rmsThresh: Number(rmsThresh.toFixed(4)),
                    ttsRefEnv: Number(ttsRefEnv.toFixed(4)),
                    aec: aecActive,
                },
            };
        }

        return { ensureLoaded, processFrame, resetPlaybackRef, resetState };
    }

    // =========================================================================
    // Quản lý Web Audio, AEC Loopback, Pre-roll & Phát PCM
    // =========================================================================
    function createVoiceAudio({
        onPcm,
        onBargeIn,
        canBargeIn = () => true,
        onPlaybackChange,
        log = () => { },
    }) {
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
        let effectiveAec = true;

        let ttsSampleRate = DEFAULT_TTS_SR;
        let playHead = 0;
        const playingSources = new Set();

        const preRollRing = new Int16Array(PRE_ROLL_SAMPLES);
        let ringWrite = 0;
        let ringCount = 0;
        const streamBuf = new Int16Array(STREAM_CHUNK_SAMPLES);
        let streamFill = 0;

        const sileroVad = createSileroVad({ log });
        const vadQueue = [];
        let vadRunning = false;
        let vadGeneration = 0;

        function floatToInt16(sample) {
            const s = Math.max(-1, Math.min(1, sample));
            return (s < 0 ? s * 0x8000 : s * 0x7fff) | 0;
        }

        function encodeInt16Buffer(src, count) {
            const pcm = new ArrayBuffer(count * 2);
            const view = new DataView(pcm);
            for (let i = 0; i < count; i++) view.setInt16(i * 2, src[i], true);
            return pcm;
        }

        function extractPreRollPcm() {
            const count = ringCount;
            const pcm = new ArrayBuffer(count * 2);
            const view = new DataView(pcm);
            const start = (ringWrite - count + PRE_ROLL_SAMPLES) % PRE_ROLL_SAMPLES;
            for (let i = 0; i < count; i++) {
                view.setInt16(i * 2, preRollRing[(start + i) % PRE_ROLL_SAMPLES], true);
            }
            return pcm;
        }

        function takePreRollPcm() {
            const pcm = extractPreRollPcm();
            streamFill = 0;
            sileroVad.resetPlaybackRef();
            return pcm;
        }

        function resetAudioBuffers() {
            ringWrite = 0;
            ringCount = 0;
            streamFill = 0;
            vadQueue.length = 0;
            vadGeneration++;
        }

        function postWorklet(cmd) {
            if (processorNode?.port) processorNode.port.postMessage(cmd);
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
                if (streamFill > 0) {
                    const pcm = encodeInt16Buffer(streamBuf, streamFill);
                    streamFill = 0;
                    onPcm(pcm, true);
                }
                onDone();
                return;
            }
            cancelFlush();
            let done = false;
            const finish = (tailSamples = null) => {
                if (done) return;
                done = true;
                cancelFlush();
                if (tailSamples?.length) appendToStream(tailSamples, false, true);
                if (streamFill > 0) {
                    const pcm = encodeInt16Buffer(streamBuf, streamFill);
                    streamFill = 0;
                    onPcm(pcm, true);
                }
                onDone();
            };
            onWorkletFlushed = finish;
            postWorklet({ type: "flush" });
            flushTimer = setTimeout(() => finish(null), FLUSH_FALLBACK_MS);
        }

        function appendToStream(samples, writePreRoll = true, expectingFlush = false) {
            for (let i = 0; i < samples.length; i++) {
                const i16 = floatToInt16(samples[i]);
                if (writePreRoll) {
                    preRollRing[ringWrite] = i16;
                    ringWrite = (ringWrite + 1) % PRE_ROLL_SAMPLES;
                    if (ringCount < PRE_ROLL_SAMPLES) ringCount++;
                }
                streamBuf[streamFill++] = i16;
                if (streamFill === STREAM_CHUNK_SAMPLES) {
                    const pcm = encodeInt16Buffer(streamBuf, STREAM_CHUNK_SAMPLES);
                    streamFill = 0;
                    onPcm(pcm, expectingFlush);
                }
            }
        }

        async function drainVadQueue() {
            if (vadRunning) return;
            vadRunning = true;
            const gen = vadGeneration;
            try {
                while (vadQueue.length > 0 && gen === vadGeneration) {
                    const { samples, refRms } = vadQueue.shift();
                    const res = await sileroVad.processFrame(samples, refRms, {
                        aecActive: effectiveAec,
                        isPlaying: playingSources.size > 0,
                        detectBargeIn: canBargeIn(),
                    });
                    if (gen !== vadGeneration) break;
                    if (res.triggered && canBargeIn()) {
                        const preRollPcm = extractPreRollPcm();
                        if (onBargeIn(preRollPcm, res.metrics)) {
                            streamFill = 0;
                            sileroVad.resetPlaybackRef();
                        }
                    }
                }
            } catch (err) {
                console.warn("Lỗi suy luận Silero VAD:", err);
            } finally {
                vadRunning = false;
                if (vadQueue.length > 0) drainVadQueue();
            }
        }

        function enqueueVadFrame(samples, refRms) {
            if (vadQueue.length >= MAX_VAD_QUEUE) vadQueue.shift();
            vadQueue.push({ samples, refRms });
            if (!vadRunning) drainVadQueue();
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
            resetAudioBuffers();
            sileroVad.resetState();
            if (processorNode) {
                postWorklet({ type: "stop" });
                if (ttsGain) {
                    try { ttsGain.disconnect(processorNode, 0, 1); } catch (_) { }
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

        async function registerMicWorklet() {
            if (workletRegistered) return;
            const blob = new Blob([MIC_WORKLET_SOURCE], { type: "application/javascript" });
            const blobUrl = URL.createObjectURL(blob);
            try {
                await audioCtx.audioWorklet.addModule(blobUrl);
                workletRegistered = true;
            } finally {
                URL.revokeObjectURL(blobUrl);
            }
        }

        async function ensureReady() {
            if (!audioCtx) audioCtx = new AudioContext();
            if (audioCtx.state === "suspended") await audioCtx.resume();
            await Promise.all([
                setupAecLoopback(),
                sileroVad.ensureLoaded().catch((err) => {
                    log(`Không nạp được Silero VAD v5 (${err.message}); tạm tắt Barge-in tự động.`, "warn");
                }),
            ]);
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
                effectiveAec = aecLoopbackActive && trackSettings.echoCancellation !== false;
                log(
                    `Mic settings: AEC=${trackSettings.echoCancellation}, NS=${trackSettings.noiseSuppression}, AGC=${trackSettings.autoGainControl}, loopback=${aecLoopbackActive}, VAD=Silero-v5`,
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

                await registerMicWorklet();
                resetAudioBuffers();
                sileroVad.resetState();

                processorNode = new AudioWorkletNode(audioCtx, "mic-processor", {
                    numberOfInputs: 2,
                    numberOfOutputs: 1,
                    channelCount: 1,
                    processorOptions: { sampleRate: audioCtx.sampleRate },
                });

                processorNode.port.onmessage = (e) => {
                    const msg = e.data || {};
                    if (msg.type === "frame" && msg.samples?.length) {
                        appendToStream(msg.samples, true);
                        enqueueVadFrame(msg.samples, msg.refRms || 0);
                    } else if (msg.type === "flush_done" && typeof onWorkletFlushed === "function") {
                        onWorkletFlushed(msg.samples);
                    }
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
            sileroVad.resetPlaybackRef();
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
            flush,
            cancelFlush,
            takePreRollPcm,
            setSampleRate: (sr) => { if (sr) ttsSampleRate = sr; },
            playPcm,
            stopPlayback,
            isPlaying: () => playingSources.size > 0,
            close,
        };
    }

    window.createVoiceAudio = createVoiceAudio;
})();
