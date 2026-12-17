/**
 * Bộ nhận diện Barge-in bằng model Silero VAD v5 (ONNX Runtime Web - WASM)
 * kết hợp cổng chống vọng loa theo tín hiệu TTS tham chiếu (Input 1).
 * Chạy liên tục trên từng khung 512 mẫu (32 ms @ 16 kHz), không cần chuyển mode.
 */

(() => {
    // =========================================================================
    // CẤU HÌNH SILERO VAD & NGƯỠNG CHỐNG VỌNG LOA (chỉnh độ nhạy Barge-in tại đây)
    // =========================================================================
    const SAMPLE_RATE = 16000;
    const FRAME_SAMPLES = 512;          // 32 ms @ 16 kHz (chuẩn Silero VAD v5)
    const CONTEXT_SAMPLES = 64;         // 64 mẫu ngữ cảnh đầu khung (64 + 512 = 576)
    const STATE_SIZE = 2 * 1 * 128;     // Shape state LSTM của Silero VAD v5: [2, 1, 128]
    const MODEL_PATH = "vendor/silero_vad.onnx";
    const WASM_PATH = "vendor/";

    // 1) Ngưỡng xác suất giọng người từ Silero VAD v5 (0.0 -> 1.0)
    //    - Giảm = nhạy hơn; tăng = lọc tạp âm chặt hơn
    const VAD_PROB_QUIET = 0.50;        // Khi loa bot đang im (thinking / chờ 600 ms)
    const VAD_PROB_SPEAKING = 0.60;     // Khi loa bot đang phát (speaking)

    // 2) Số khung 32 ms liên tiếp xác nhận có người nói (tăng lên 4-5 nếu muốn chắc hơn)
    const CONFIRM_AEC = 3;              // 3 khung = 96 ms (có WebRTC AEC)
    const CONFIRM_NO_AEC = 4;           // 4 khung = 128 ms (không có AEC)
    const TRIGGER_COOLDOWN_FRAMES = 8;  // 256 ms nghỉ sau khi vừa kích hoạt Barge-in

    // 3) Cổng chống vọng loa (Silero VAD thấy giọng bot cũng là giọng người nên cần lọc vọng):
    //    micRms >= max(MIN_RMS_SPEAKING, ttsRefEnv * echoFactor)
    //    - Mở loa to bị tự ngắt nhầm -> TĂNG ECHO_FACTOR_AEC lên (vd 0.05 - 0.06)
    //    - Nói bình thường khó ngắt khi bot đọc to -> GIẢM ECHO_FACTOR_AEC hoặc MIN_RMS_SPEAKING
    const MIN_RMS_QUIET = 0.005;        // Sàn năng lượng tối thiểu khi bot im
    const MIN_RMS_SPEAKING = 0.009;     // Sàn năng lượng tối thiểu khi bot đang phát
    const ECHO_FACTOR_AEC = 0.04;       // Có WebRTC AEC (ổn định)
    const ECHO_FACTOR_AEC_GUARD = 0.07; // Có WebRTC AEC (160 ms đầu câu chờ AEC3 hội tụ)
    const ECHO_FACTOR_NO_AEC = 0.22;    // Không có AEC (ổn định)
    const ECHO_FACTOR_NO_AEC_GUARD = 0.32;
    const REF_HOLD_FRAMES = 8;          // 8 khung = 256 ms giữ đỉnh tham chiếu loa
    const AEC_GUARD_FRAMES = 5;         // 5 khung = 160 ms siết ngưỡng đầu câu TTS
    const REF_ACTIVE_RMS = 0.003;       // Ngưỡng coi như loa đang có tín hiệu phát
    const REF_ONSET_RMS = 0.005;        // Ngưỡng bật cửa sổ bảo vệ AEC_GUARD_FRAMES

    let sharedSessionPromise = null;

    async function loadSharedSession(log) {
        if (sharedSessionPromise) return sharedSessionPromise;
        sharedSessionPromise = (async () => {
            if (typeof window.ort === "undefined") {
                throw new Error("Chưa nạp onnxruntime-web (vendor/ort.wasm.min.js).");
            }
            window.ort.env.wasm.numThreads = 1;
            window.ort.env.wasm.wasmPaths = new URL(WASM_PATH, window.location.href).href;
            const modelUrl = new URL(MODEL_PATH, window.location.href).href;
            log(`Đang nạp model Silero VAD v5 (${MODEL_PATH})...`, "info");
            const session = await window.ort.InferenceSession.create(modelUrl, {
                executionProviders: ["wasm"],
            });
            log("Đã sẵn sàng Silero VAD v5 ONNX trên trình duyệt.", "info");
            return session;
        })().catch((err) => {
            sharedSessionPromise = null;
            throw err;
        });
        return sharedSessionPromise;
    }

    function createSileroBargeIn({ log = () => { } } = {}) {
        let session = null;
        let srTensor = null;
        let stateTensor = null;
        const context = new Float32Array(CONTEXT_SAMPLES);
        const inputBuf = new Float32Array(CONTEXT_SAMPLES + FRAME_SAMPLES);

        const refHistory = new Float32Array(REF_HOLD_FRAMES);
        let refHistIdx = 0;
        let prevRefEnv = 0;
        let aecGuardFrames = 0;
        let onsetFrames = 0;
        let onsetMisses = 0;
        let cooldownFrames = 0;

        function resetState() {
            context.fill(0);
            if (typeof window.ort !== "undefined") {
                stateTensor = new window.ort.Tensor("float32", new Float32Array(STATE_SIZE), [2, 1, 128]);
            }
            onsetFrames = 0;
            onsetMisses = 0;
            cooldownFrames = 0;
            resetPlaybackRef();
        }

        function resetPlaybackRef() {
            refHistory.fill(0);
            refHistIdx = 0;
            prevRefEnv = 0;
            aecGuardFrames = 0;
        }

        async function ensureLoaded() {
            session = await loadSharedSession(log);
            if (!srTensor) {
                srTensor = new window.ort.Tensor("int64", BigInt64Array.from([BigInt(SAMPLE_RATE)]), []);
            }
            if (!stateTensor) {
                stateTensor = new window.ort.Tensor("float32", new Float32Array(STATE_SIZE), [2, 1, 128]);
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

        async function processFrame(samples, refRms, { aecActive = true, isPlaying = false } = {}) {
            if (!session || !samples || samples.length !== FRAME_SAMPLES) {
                return { triggered: false, prob: 0 };
            }
            const ttsRefEnv = advanceRefEnvelope(refRms);
            const micRms = calcRms(samples);

            // Ghép 64 mẫu ngữ cảnh trước + 512 mẫu hiện tại -> [1, 576] đúng chuẩn Silero VAD v5
            inputBuf.set(context, 0);
            inputBuf.set(samples, CONTEXT_SAMPLES);
            context.set(samples.subarray(FRAME_SAMPLES - CONTEXT_SAMPLES));

            const inputTensor = new window.ort.Tensor("float32", inputBuf, [1, CONTEXT_SAMPLES + FRAME_SAMPLES]);
            const results = await session.run({ input: inputTensor, state: stateTensor, sr: srTensor });
            const prob = Number(results.output.data[0]);
            stateTensor = results.stateN;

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

    window.createSileroBargeIn = createSileroBargeIn;
})();
