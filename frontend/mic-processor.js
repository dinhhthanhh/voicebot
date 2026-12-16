/**
 * AudioWorkletProcessor thu âm 16 kHz PCM16LE + phát hiện Speech Onset + Pre-roll ring buffer (400 ms).
 * Input 0: Micro (đã qua AEC + HPF 85 Hz + Butterworth LPF 7.2 kHz).
 * Input 1: Tín hiệu tham chiếu TTS đang phát ra loa để chống dội âm.
 */

const TARGET_SR = 16000;
const CHUNK_SAMPLES = 1600;       // 100 ms @ 16 kHz (3200 bytes PCM16LE)
const FRAME_SAMPLES = 320;        // 20 ms @ 16 kHz
const PRE_ROLL_SAMPLES = 6400;    // 400 ms @ 16 kHz

// Lọc dải thoại 300–3400 Hz chỉ dùng cho detector, không làm biến đổi PCM gửi STT
const HP_ALPHA = 1 / (1 + (2 * Math.PI * 300) / TARGET_SR);
const LP_ALPHA = ((2 * Math.PI * 3400) / TARGET_SR) / (1 + (2 * Math.PI * 3400) / TARGET_SR);

// =============================================================================
// CẤU HÌNH NGƯỠNG BARGE-IN (chỉnh độ nhạy ngắt lời & chống vọng loa tại đây)
// Lưu ý: Sau khi sửa, bấm Ctrl+Shift+R (hoặc tăng `?v=` ở audio.js) để nạp lại Worklet.
// =============================================================================

// 1) Nền nhiễu phòng thích ứng (tự đo khi bot im lặng)
const NOISE_FLOOR_INIT = 0.005;   // Giá trị nền nhiễu khởi tạo
const NOISE_FLOOR_MIN = 0.002;    // Sàn nền nhiễu tối thiểu
const NOISE_FLOOR_MAX = 0.025;    // Trần nền nhiễu (tránh tiếng quạt đẩy ngưỡng quá cao)
const NOISE_ALPHA_DOWN = 0.08;    // Tốc độ hạ nền nhiễu khi phòng yên tĩnh hơn
const NOISE_ALPHA_UP = 0.015;     // Tốc độ nâng nền nhiễu khi phòng ồn hơn

// 2) Ngưỡng độ to giọng nói (giảm = nhạy hơn; tăng = khó kích hoạt hơn / đỡ bắt nhầm tạp âm)
const MIN_QUIET_RMS = 0.009;      // Ngưỡng RMS tối thiểu khi bot đang im (thinking / chờ 600 ms)
const MIN_SPEAKING_RMS = 0.010;   // Ngưỡng RMS tối thiểu khi bot đang phát loa (speaking)
const QUIET_SNR_MULT = 2.5;       // Giọng nói phải lớn hơn nền nhiễu bao nhiêu lần (lúc bot im)
const SPEAKING_SNR_MULT = 2.5;    // Giọng nói phải lớn hơn nền nhiễu bao nhiêu lần (lúc bot nói)

// 3) Hệ số chống vọng loa theo tín hiệu TTS tham chiếu (Input 1):
//    threshold >= ttsRefEnv * echoFactor
//    - Mở loa to mà bot tự ngắt nhầm -> TĂNG các hệ số này lên
//    - Nói bình thường khó ngắt lúc bot đọc to -> GIẢM các hệ số này xuống
const ECHO_FACTOR_AEC = 0.04;         // Có WebRTC AEC (ổn định)
const ECHO_FACTOR_AEC_GUARD = 0.07;   // Có WebRTC AEC (160 ms đầu khi bot mới cất tiếng)
const ECHO_FACTOR_NO_AEC = 0.22;      // Không có AEC loopback (ổn định)
const ECHO_FACTOR_NO_AEC_GUARD = 0.32;// Không có AEC loopback (160 ms đầu)
const REF_HOLD_FRAMES = 12;           // 240 ms giữ đỉnh tham chiếu bù trễ âm học loa -> mic
const AEC_GUARD_FRAMES = 8;           // 160 ms siết ngưỡng đầu câu để chờ AEC3 hội tụ
const REF_ACTIVE_RMS = 0.003;         // Mức tối thiểu coi như loa đang có tín hiệu phát
const REF_ONSET_RMS = 0.005;          // Mức kích hoạt cửa sổ bảo vệ AEC_GUARD_FRAMES

// 4) Bộ lọc đặc trưng giọng người & số khung xác nhận (mỗi khung = 20 ms)
const MIN_BAND_RATIO = 0.25;      // Tỉ lệ năng lượng dải thoại 300–3400 Hz tối thiểu
const MIN_ZCR = 0.008;            // Ngưỡng Zero-Crossing Rate dưới (loại tiếng ù trầm)
const MAX_ZCR = 0.44;             // Ngưỡng Zero-Crossing Rate trên (loại tiếng xì/rít)
const CONFIRM_QUIET = 4;          // 4 khung = 80 ms liên tiếp (lúc bot im)
const CONFIRM_SPEAKING = 4;       // 4 khung = 80 ms liên tiếp (bot nói + có AEC; tăng lên 5-6 nếu hay cắt nhầm)
const CONFIRM_NO_AEC = 7;         // 7 khung = 140 ms liên tiếp (bot nói + không có AEC)

const BaseProcessor = typeof AudioWorkletProcessor !== "undefined"
    ? AudioWorkletProcessor
    : class { constructor() { this.port = { onmessage: null, postMessage() {} }; } };

class MicProcessor extends BaseProcessor {
    constructor(options) {
        super(options);
        this.inputSampleRate = (typeof sampleRate !== "undefined" ? sampleRate : 0)
            || options?.processorOptions?.sampleRate
            || 48000;

        this.resamplePhase = 0;
        this.resamplePrevSample = null;
        this.buf = new Float32Array(CHUNK_SAMPLES);
        this.fill = 0;
        this.ring = new Int16Array(PRE_ROLL_SAMPLES);
        this.ringWrite = 0;
        this.ringCount = 0;

        this.mode = "idle"; // "idle" | "streaming" | "barge_in"
        this.stopped = false;
        this.botSpeaking = false;
        this.aecActive = true;

        this.hpPrevIn = 0;
        this.hpPrevOut = 0;
        this.lpPrevOut = 0;
        this.prevBandSign = 0;
        this.frameSamples = 0;
        this.frameFullSq = 0;
        this.frameBandSq = 0;
        this.frameZeroCrossings = 0;

        this.noiseFloor = NOISE_FLOOR_INIT;
        this.refHistory = new Float32Array(REF_HOLD_FRAMES);
        this.refHistIdx = 0;
        this.refFrameSq = 0;
        this.refFrameSamples = 0;
        this.prevRefEnv = 0;
        this.aecGuardFrames = 0;
        this.onsetFrames = 0;
        this.onsetMisses = 0;

        this.port.onmessage = (e) => this._onCommand(e.data || {});
    }

    _onCommand(cmd) {
        if (cmd.type === "mode") {
            if (cmd.mode === "streaming") {
                if (this.mode !== "streaming") this.fill = 0;
                this.mode = "streaming";
                this.botSpeaking = false;
                this.onsetFrames = 0;
                this.onsetMisses = 0;
                this.ringWrite = 0;
                this.ringCount = 0;
            } else if (cmd.mode === "barge_in") {
                const wasBargeIn = this.mode === "barge_in";
                this.mode = "barge_in";
                if (typeof cmd.botSpeaking === "boolean") this.botSpeaking = cmd.botSpeaking;
                if (!wasBargeIn || !cmd.keepPreRoll) this._resetWork();
            } else {
                this.mode = "idle";
                this._resetRef();
                this._resetWork();
                this.resamplePhase = 0;
                this.resamplePrevSample = null;
            }
        } else if (cmd.type === "config" && typeof cmd.aecActive === "boolean") {
            this.aecActive = cmd.aecActive;
        } else if (cmd.type === "playback_stopped") {
            this._resetRef();
        } else if (cmd.type === "flush") {
            this._sendPcm(true);
        } else if (cmd.type === "stop") {
            this.stopped = true;
            this.mode = "idle";
        }
    }

    _resetRef() {
        this.botSpeaking = false;
        this.refHistory.fill(0);
        this.refFrameSq = 0;
        this.refFrameSamples = 0;
        this.prevRefEnv = 0;
        this.aecGuardFrames = 0;
    }

    _resetWork() {
        this.fill = 0;
        this.ringWrite = 0;
        this.ringCount = 0;
        this.onsetFrames = 0;
        this.onsetMisses = 0;
        this.frameSamples = 0;
        this.frameFullSq = 0;
        this.frameBandSq = 0;
        this.frameZeroCrossings = 0;
    }

    _floatToInt16(sample) {
        const s = Math.max(-1, Math.min(1, sample));
        return (s < 0 ? s * 0x8000 : s * 0x7fff) | 0;
    }

    _extractRingPcm() {
        const count = this.ringCount;
        const pcm = new ArrayBuffer(count * 2);
        const view = new DataView(pcm);
        const start = (this.ringWrite - count + PRE_ROLL_SAMPLES) % PRE_ROLL_SAMPLES;
        for (let i = 0; i < count; i++) {
            view.setInt16(i * 2, this.ring[(start + i) % PRE_ROLL_SAMPLES], true);
        }
        return pcm;
    }

    _sendPcm(flushed) {
        if (this.fill === 0) {
            if (flushed) this.port.postMessage({ type: "pcm", flushed: true, pcm: null });
            return;
        }
        const pcm = new ArrayBuffer(this.fill * 2);
        const view = new DataView(pcm);
        for (let i = 0; i < this.fill; i++) {
            view.setInt16(i * 2, this._floatToInt16(this.buf[i]), true);
        }
        this.port.postMessage({ type: "pcm", flushed, pcm }, [pcm]);
        this.fill = 0;
    }

    _advanceRefEnvelope() {
        const refRms = this.refFrameSamples > 0
            ? Math.sqrt(this.refFrameSq / this.refFrameSamples)
            : 0;
        this.refHistory[this.refHistIdx] = refRms;
        this.refHistIdx = (this.refHistIdx + 1) % REF_HOLD_FRAMES;
        this.refFrameSq = 0;
        this.refFrameSamples = 0;

        let maxRef = 0;
        for (let i = 0; i < REF_HOLD_FRAMES; i++) {
            if (this.refHistory[i] > maxRef) maxRef = this.refHistory[i];
        }
        if (this.prevRefEnv < REF_ACTIVE_RMS && maxRef >= REF_ONSET_RMS) {
            this.aecGuardFrames = AEC_GUARD_FRAMES;
        } else if (this.aecGuardFrames > 0) {
            this.aecGuardFrames--;
        }
        this.prevRefEnv = maxRef;
        return maxRef;
    }

    _updateNoiseFloor(bandRms, ttsRefEnv, isSpeechLikeBand) {
        if (this.botSpeaking || ttsRefEnv >= REF_ACTIVE_RMS) return;
        if (bandRms < this.noiseFloor) {
            this.noiseFloor += NOISE_ALPHA_DOWN * (bandRms - this.noiseFloor);
        } else if (bandRms <= NOISE_FLOOR_MAX && (!isSpeechLikeBand || (this.mode === "barge_in" && this.onsetFrames === 0))) {
            this.noiseFloor += NOISE_ALPHA_UP * (bandRms - this.noiseFloor);
        }
        this.noiseFloor = Math.max(NOISE_FLOOR_MIN, Math.min(NOISE_FLOOR_MAX, this.noiseFloor));
    }

    _evaluateFrame() {
        const fullRms = Math.sqrt(this.frameFullSq / FRAME_SAMPLES);
        const bandRms = Math.sqrt(this.frameBandSq / FRAME_SAMPLES);
        const zcr = this.frameZeroCrossings / FRAME_SAMPLES;
        const ttsRefEnv = this._advanceRefEnvelope();
        this.frameSamples = 0;
        this.frameFullSq = 0;
        this.frameBandSq = 0;
        this.frameZeroCrossings = 0;

        const bandRatio = bandRms / (fullRms + 1e-6);
        const isSpeechLikeBand = bandRatio >= MIN_BAND_RATIO
            && zcr >= MIN_ZCR && zcr <= MAX_ZCR;
        this._updateNoiseFloor(bandRms, ttsRefEnv, isSpeechLikeBand);
        if (this.mode !== "barge_in") return;

        const ttsBusy = this.botSpeaking || ttsRefEnv >= REF_ACTIVE_RMS;
        let threshold;
        let requiredFrames;
        if (!ttsBusy) {
            threshold = Math.max(MIN_QUIET_RMS, this.noiseFloor * QUIET_SNR_MULT);
            requiredFrames = CONFIRM_QUIET;
        } else {
            const echoFactor = this.aecActive
                ? (this.aecGuardFrames > 0 ? ECHO_FACTOR_AEC_GUARD : ECHO_FACTOR_AEC)
                : (this.aecGuardFrames > 0 ? ECHO_FACTOR_NO_AEC_GUARD : ECHO_FACTOR_NO_AEC);
            threshold = Math.max(MIN_SPEAKING_RMS, this.noiseFloor * SPEAKING_SNR_MULT, ttsRefEnv * echoFactor);
            requiredFrames = this.aecActive ? CONFIRM_SPEAKING : CONFIRM_NO_AEC;
        }

        if (bandRms < threshold || !isSpeechLikeBand) {
            const maxMisses = this.onsetFrames >= 3 ? 2 : (this.onsetFrames >= 1 ? 1 : 0);
            if (this.onsetMisses < maxMisses) {
                this.onsetMisses++;
                return;
            }
            this.onsetFrames = 0;
            this.onsetMisses = 0;
            return;
        }

        this.onsetMisses = 0;
        if (++this.onsetFrames < requiredFrames) return;

        // Xác nhận Speech Onset: xả pre-roll 400 ms và chuyển thẳng sang streaming
        const preRollPcm = this._extractRingPcm();
        this._resetWork();
        this.mode = "streaming";
        this.botSpeaking = false;
        this.port.postMessage(
            {
                type: "barge_in",
                pcm: preRollPcm,
                metrics: {
                    bandRms: Number(bandRms.toFixed(4)),
                    threshold: Number(threshold.toFixed(4)),
                    noiseFloor: Number(this.noiseFloor.toFixed(4)),
                    ttsRefEnv: Number(ttsRefEnv.toFixed(4)),
                },
            },
            [preRollPcm],
        );
    }

    _pushAnalysisSample(sample) {
        const hp = HP_ALPHA * (this.hpPrevOut + sample - this.hpPrevIn);
        this.hpPrevIn = sample;
        this.hpPrevOut = hp;
        const bp = this.lpPrevOut + LP_ALPHA * (hp - this.lpPrevOut);
        this.lpPrevOut = bp;

        this.frameFullSq += sample * sample;
        this.frameBandSq += bp * bp;
        const sign = bp >= 0 ? 1 : -1;
        if (this.prevBandSign !== 0 && sign !== this.prevBandSign) this.frameZeroCrossings++;
        this.prevBandSign = sign;

        if (++this.frameSamples === FRAME_SAMPLES) this._evaluateFrame();
    }

    process(inputs) {
        if (this.stopped) return false;
        if (this.mode === "idle") return true;
        const micChunk = inputs[0]?.[0];
        const refChunk = inputs[1]?.[0];
        if (refChunk?.length) {
            let sq = 0;
            for (let i = 0; i < refChunk.length; i++) sq += refChunk[i] * refChunk[i];
            this.refFrameSq += sq;
            this.refFrameSamples += refChunk.length;
        }
        if (!micChunk?.length) return true;

        const ratio = this.inputSampleRate / TARGET_SR;
        let pos = this.resamplePhase;
        while (pos < micChunk.length - 1) {
            const idx = Math.floor(pos);
            const p0 = pos < 0 ? (this.resamplePrevSample ?? micChunk[0]) : micChunk[idx];
            const p1 = pos < 0 ? micChunk[0] : micChunk[idx + 1];
            const frac = pos < 0 ? pos + 1 : pos - idx;
            const sample = p0 + (p1 - p0) * frac;

            if (this.mode === "streaming") {
                this.buf[this.fill++] = sample;
                if (this.fill === CHUNK_SAMPLES) this._sendPcm(false);
            } else if (this.mode === "barge_in") {
                this.ring[this.ringWrite] = this._floatToInt16(sample);
                this.ringWrite = (this.ringWrite + 1) % PRE_ROLL_SAMPLES;
                if (this.ringCount < PRE_ROLL_SAMPLES) this.ringCount++;
            }
            this._pushAnalysisSample(sample);
            pos += ratio;
        }
        this.resamplePhase = pos - micChunk.length;
        this.resamplePrevSample = micChunk[micChunk.length - 1];
        return true;
    }
}

if (typeof registerProcessor === "function") registerProcessor("mic-processor", MicProcessor);
if (typeof module !== "undefined" && module.exports) {
    module.exports = { MicProcessor, PRE_ROLL_SAMPLES, CHUNK_SAMPLES, FRAME_SAMPLES };
}
