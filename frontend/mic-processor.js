/**
 * AudioWorkletProcessor chạy 1 chế độ liên tục duy nhất (không chuyển mode):
 * - Resample tín hiệu micro (Input 0, đã qua AEC + lọc HP/LP) về 16 kHz Float32.
 * - Đo mức năng lượng tham chiếu loa TTS (Input 1) để chống dội âm.
 * - Xuất đều đặn từng khung 512 mẫu (32 ms @ 16 kHz) sang audio.js phục vụ đồng thời
 *   Silero VAD Barge-in, vòng đệm pre-roll 400 ms và stream PCM gửi STT.
 */

const TARGET_SR = 16000;
const VAD_FRAME_SAMPLES = 512; // 32 ms @ 16 kHz (khớp trực tiếp kích thước khung Silero VAD v5)

const BaseProcessor = typeof AudioWorkletProcessor !== "undefined"
    ? AudioWorkletProcessor
    : class { constructor() { this.port = { onmessage: null, postMessage() { } }; } };

class MicProcessor extends BaseProcessor {
    constructor(options) {
        super(options);
        this.inputSampleRate = (typeof sampleRate !== "undefined" ? sampleRate : 0)
            || options?.processorOptions?.sampleRate
            || 48000;

        this.resamplePhase = 0;
        this.resamplePrevSample = null;
        this.buf = new Float32Array(VAD_FRAME_SAMPLES);
        this.fill = 0;
        this.refSq = 0;
        this.refSamples = 0;
        this.stopped = false;

        this.port.onmessage = (e) => this._onCommand(e.data || {});
    }

    _onCommand(cmd) {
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

if (typeof registerProcessor === "function") registerProcessor("mic-processor", MicProcessor);
if (typeof module !== "undefined" && module.exports) {
    module.exports = { MicProcessor, VAD_FRAME_SAMPLES, TARGET_SR };
}
