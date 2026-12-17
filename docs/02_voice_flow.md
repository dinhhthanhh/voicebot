# 02 -- Luồng hội thoại thời gian thực, Smart Turn và Barge-in

**Phiên bản:** 3.0

## 1. Các khái niệm cốt lõi

- **Session (`VoiceSession`):** Phiên kết nối WebSocket giữa frontend và backend, tồn tại trong RAM qua nhiều lượt hỏi/đáp liên tiếp.
- **Turn (`TurnState`):** Một lượt tương tác gồm pha nghe (`listening`), suy nghĩ (`thinking`) và phát giọng nói (`speaking`), được định danh duy nhất bởi `turn_id`.
- **STT Session (`STTClient`):** Một kết nối WebSocket tới Qwen3-ASR mở theo nhu cầu cho từng lượt nghe (`start` → binary PCM → `finish` → `final` → đóng kết nối). Hệ thống **không** giữ kết nối STT dự phòng khi bot đang nói để tránh chiếm slot ASR.
- **Phân biệt hai cơ chế phát hiện giọng nói:**
  - **Speech Onset Detection (Frontend `audio.js` — `MicProcessor` + Silero VAD v5 ONNX):** Phát hiện người dùng *bắt đầu nói* trong lúc bot đang `thinking`/`speaking` để kích hoạt **Barge-in** tức thì.
  - **End-of-Turn Detection (Backend Silero VAD + Smart Turn v3.2 ONNX):** Phát hiện người dùng đã *nói xong* trong pha `listening` để tự động chốt lượt và gọi LLM.

---

## 2. Luồng hội thoại bình thường

```mermaid
sequenceDiagram
    participant U as User
    participant FE as Frontend (app.js + audio.js)
    participant GW as main.py
    participant VC as voice.py (VoiceSession)
    participant STT as Qwen3-ASR (Silero VAD)
    participant TURN as Smart Turn v3.2
    participant LLM as Qwen 27B (SSE)
    participant TTS as Zero-TTS (Stream)

    U->>FE: Bấm "Bắt đầu nói" (hoặc tự nghe tiếp lượt sau)
    FE->>FE: audio.ensureReady() -> WebRTC AEC loopback + Silero VAD v5 + lọc HP/LP + MicProcessor
    FE->>GW: Đặt ignoredTurnId, waitingForListening=true -> {"type": "turn.start"}
    GW->>VC: start_turn() -> _open_listening_turn()
    VC-->>FE: voice.state (state="listening", turn_id) ngay (waitingForListening=false)
    VC->>STT: _run_stt_turn(turn) -> STTClient.connect() + start JSON (PCM mới xếp vào turn.audio_queue)
    STT-->>VC: ready -> turn.stt_ready=True, bật _forward_stt(), _watch_no_speech_timeout() & xả audio_queue

    loop Mỗi 100 ms khi đang nói (recording = true)
        U->>FE: Giọng nói liên tục
        FE->>GW: Binary PCM16LE (16 kHz, 3200 bytes)
        GW->>VC: handle_audio_frame()
        VC->>VC: turn.buffer_audio() (~8s Smart Turn) + turn.audio_queue.put_nowait(pcm)
        VC->>STT: _run_stt_turn đọc audio_queue -> stt.send_audio(pcm)
        STT-->>VC: partial / vad
        VC-->>FE: transcript.partial
    end

    STT-->>VC: vad = speech_ended
    VC->>TURN: _run_smart_turn() (0.3s, +0.7s, +1.0s) -> predict(audio)
    TURN-->>VC: prob >= 0.70
    VC->>VC: finish_turn() -> state="thinking", đẩy sentinel None vào turn.audio_queue
    VC-->>FE: voice.state (state="thinking")
    FE->>FE: Đặt recording=false (micro + Silero VAD vẫn chạy liên tục 1 mode duy nhất)

    VC->>STT: _run_stt_turn() gặp None -> _finish_stt() (stt.finish()) -> đóng STT -> _respond()
    STT-->>VC: final transcript
    VC-->>FE: transcript.final

    par Dual-channel Streaming (TaskGroup fail-fast)
        VC->>LLM: _produce_llm() -> llm_stream(messages)
        loop Từng token delta
            LLM-->>VC: delta
            VC-->>FE: assistant.text.delta
            VC->>VC: TTSStreamer -> clean_md -> normalize_tts -> split_tts -> queue
        end
        VC-->>FE: assistant.text.done (commit cặp user/assistant vào history)
    and
        loop Từng câu từ queue
            VC->>TTS: tts_stream(sentence) (_strip_wav_header + leftover căn chẵn 16-bit)
            TTS-->>VC: (pcm_chunk, sample_rate)
            VC-->>FE: voice.state("speaking") + [assistant.audio.chunk JSON + Binary PCM]
            FE-->>U: playPcm() lập lịch AudioBufferSourceNode qua AEC loopback
        end
        VC-->>FE: assistant.audio.done
    end

    FE->>FE: Đợi playingSources rỗng
    FE->>GW: queueNextTurn(true) -> {"type": "playback.done", "turn_id": "..."}
    GW->>VC: set_state(IDLE)
    FE->>FE: queueNextTurn() (chờ 600 ms rồi tự turn.start + gửi pre-roll 416 ms, Silero VAD vẫn canh liên tục)
```

---

## 3. Luồng Barge-in (Ngắt lời tự nhiên khi bot đang xử lý hoặc phát tiếng)

Micro chạy **một chế độ liên tục duy nhất** trong suốt cuộc gọi (không chuyển mode). Toàn bộ đường ống thu âm (`MicProcessor` inline qua `Blob URL`), vòng đệm pre-roll **416 ms** (`6656` mẫu @ 16 kHz) và **Silero VAD v5 ONNX** đều nằm gọn trong `frontend/audio.js` (tự nạp `frontend/vendor/silero_vad.onnx` ngay trên trình duyệt, không phụ thuộc backend).

```mermaid
sequenceDiagram
    participant U as User
    participant AUD as audio.js (MicProcessor + Silero VAD v5)
    participant APP as app.js (UI + WS)
    participant GW as main.py (WS Loop)
    participant VC as voice.py (VoiceSession)
    participant STT as Qwen3-ASR (Lượt mới)

    Note over AUD,VC: Bot đang ở thinking, speaking hoặc chờ 600 ms giữa 2 lượt (turn_1)
    U->>AUD: Bắt đầu nói đè lên giọng bot
    AUD->>AUD: MicProcessor (32 ms, 512 mẫu + refRms) -> Silero VAD v5 & cổng chống vọng (ttsRefEnv)
    AUD->>APP: canBargeIn()=true & xác nhận 3-4 khung (96-128 ms) -> onBargeIn(preRollPcm 416 ms)

    APP->>APP: 1. Đặt ignoredTurnId=turn_1, currentTurnId=null, waitingForListening=true, recording=true
    APP->>AUD: 2. stopPlayback() (ttsGain=0, mute audioEl, stop mọi source) & reset streamFill=0
    APP->>GW: 3. Gửi turn.interrupt (turn_1) + nối đuôi ngay preRollPcm (chia khung 3200 B)

    GW->>VC: Đọc tuần tự gói 1 -> interrupt_turn("turn_1") -> _open_listening_turn(emit_stop_playback=True)
    VC->>VC: Tạo turn_2 (audio_queue), hủy active_tasks của turn_1 (aclose LLM/TTS, giữ WS & history)
    VC-->>APP: playback.stop (turn_1, APP lọc bỏ) + voice.state("listening", turn_2)
    APP->>APP: Nhận turn_2 -> currentTurnId=turn_2, waitingForListening=false, ignoredTurnId=null
    VC->>STT: Spawn _run_stt_turn(turn_2) -> STTClient.connect() bất đồng bộ

    loop Trong lúc STT đang bắt tay (đọc tiếp các gói PCM trên WS)
        APP->>GW: Tiếp tục stream Binary PCM mới (onPcm khi recording && waitingForListening/listening)
        GW->>VC: handle_audio_frame(pcm) (khung pre-roll 416 ms + PCM mới)
        VC->>VC: turn_2.buffer_audio(pcm) (Smart Turn) + turn_2.audio_queue.put_nowait(pcm)
    end

    STT-->>VC: ready
    VC->>VC: turn_2.stt_ready=True, bật _forward_stt() & _watch_no_speech_timeout()
    VC->>STT: Vòng lặp await turn_2.audio_queue.get() -> gửi FIFO pre-roll + PCM mới cho tới None
    Note over VC,STT: Tiếp tục nhận dạng, chạy Smart Turn & xử lý câu nói mới bình thường
```

### Cơ chế chống kích hoạt nhầm (False Barge-in & Echo)

1. **Lọc phần cứng & AEC loopback:** `getUserMedia` bật `echoCancellation: true`, `noiseSuppression: true`, tắt `autoGainControl`, qua bộ lọc highpass 85 Hz + Butterworth lowpass bậc 4 (7.2 kHz), phát TTS qua WebRTC `RTCPeerConnection` loopback để kích hoạt AEC3 trên Chromium (có fallback an toàn sang `audioCtx.destination` nếu loopback lỗi).
2. **Tham chiếu TTS trực tiếp (Input 1 của `MicProcessor`):** Đo RMS năng lượng TTS thực tế đang phát với hold **256 ms** (`REF_HOLD_FRAMES = 8` khung 32 ms) và cửa sổ bảo vệ hội tụ AEC **160 ms** (`AEC_GUARD_FRAMES = 5`) khi bot mới cất tiếng; hệ số chống dội âm tự động siết chặt hơn nếu AEC không hoạt động.
3. **Model Silero VAD v5 ONNX (WASM) chạy liên tục 1 mode:** Tích hợp trực tiếp trong `frontend/audio.js` (tự nạp `vendor/silero_vad.onnx` và `onnxruntime-web` WASM ngay trong `frontend/vendor/`) với khung `512` mẫu (`32 ms`) + `64` mẫu ngữ cảnh và trạng thái ẩn LSTM liên tục. Khi `canBargeIn()` đúng (bot đang `thinking`/`speaking`, loa đang phát hoặc trong khoảng chờ 600 ms), hệ thống chỉ kích hoạt Barge-in khi đồng thời vượt cổng chống vọng loa (`micRms >= rmsThresh`) **và** xác suất giọng người `prob >= 0.50` (im lặng) / `0.60` (bot đang phát) trong **3 khung (96 ms)** có AEC hoặc **4 khung (128 ms)** không AEC, kèm thời gian nghỉ chống bắn trùng **256 ms** (`TRIGGER_COOLDOWN_FRAMES = 8`). Khi đang `listening`, model vẫn chạy để giữ nóng LSTM state nhưng không kích hoạt hay sao chép pre-roll.

---

## 4. Cơ chế phát hiện kết thúc lượt (Silero VAD + Smart Turn v3.2)

Chỉ chạy trong pha `listening` để quyết định khi nào người dùng đã dứt câu:

1. **Tầng 1 — Silero VAD (từ Qwen3-ASR):** Phát `speech_started` (hủy `no_speech_task` và `smart_turn_task`) và `speech_ended` (kích hoạt đánh giá Smart Turn).
2. **Tầng 2 — Smart Turn v3.2 ONNX (`_run_smart_turn`):** Sau `speech_ended`, chạy dự đoán theo lịch giãn dần **0.3 s → +0.7 s (1.0 s) → +1.0 s (2.0 s)** trên tối đa 8 giây cuối trong `turn_audio_buffer` (timeout suy luận `3.0 s`). Khi xác suất `prob >= 0.70`, tự động gọi `finish_turn()`.
3. **Tầng 3 — Phân tách 2 timeout an toàn:**
   - `_watch_no_speech_timeout()` (độc lập với tốc độ gửi frame từ client): Sau khi `turn.stt_ready == True`, nếu hoàn toàn không có tiếng nói trong `turn_no_speech_timeout_seconds` (mặc định `12.0 s`), tự động `cancel_turn()` về `IDLE`.
   - `is_silence_timeout()` (chỉ xét khi `turn.has_speech == True`): Đã có tiếng nói nhưng im lặng vượt `smart_turn_fallback_seconds` (mặc định `5.0 s` khi có Smart Turn) hoặc `no_smart_turn_silence_seconds` (mặc định `1.5 s` khi không nạp được model Smart Turn) → tự động `finish_turn()`. Phòng kẹt gói `speech_ended` khi `is_vad_speaking=True`: tự chốt sau `max(8.0, fallback * 2)` giây kể từ mốc tiếng nói/partial gần nhất.

---

## 5. Dual-channel Streaming & Chuẩn hóa TTS

- **Kênh hiển thị:** Token từ `llm_stream()` được đẩy nguyên văn qua `assistant.text.delta` và chốt bằng `assistant.text.done`.
- **Kênh âm thanh:** `TTSStreamer` lọc Markdown/URL (`clean_md`), thay bảng Markdown / khối biểu đồ ```` ```...``` ```` / ảnh `![...](...)` bằng câu nhắc ngắn (màn hình vẫn hiển thị đầy đủ), tách câu theo dấu kết câu, gộp câu ngắn (`< 8` ký tự), chuẩn hóa phát âm tiếng Việt (`normalize_tts`) và chia đoạn ≤ 450 ký tự (`split_tts`) để đọc trọn vẹn phần văn xuôi qua `asyncio.Queue(maxsize=8)` tới `tts_stream()` (người dùng có thể Barge-in bất kỳ lúc nào). Nếu LLM/Mipo chậm chưa có câu đầu đủ để đọc TTS, `_maybe_enqueue_thinking_ack()` phát tối đa **2 nấc câu đệm chờ** (nấc 1 sau `2.5 s`, nấc 2 sau thêm `5.0 s`) qua cùng `queue` (lỗi TTS câu đệm chỉ ghi log bỏ qua chứ không hủy câu trả lời thật; không hiện text, không lưu `history`, vẫn bị Barge-in ngắt ngay).
- **Lọc rỗng / từ đệm:** Nếu `final_text` rỗng hoặc `is_filler(final_text)` đúng, hệ thống bỏ qua LLM và gọi `_speak_prompt()` phát câu nhắc ngắn qua Zero-TTS mà không ghi vào `history`.

---

## 6. Phân biệt Barge-in, Dừng nói và Hội thoại mới

| Thao tác                                                                   | Event gửi backend                | Hành vi                                                                                                                                              |
| :-------------------------------------------------------------------------- | :-------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Barge-in tự động** (nói đè khi bot `thinking`/`speaking` hoặc chờ 600 ms) | `turn.interrupt` + pre-roll PCM | Cắt loa ngay, hủy `active_tasks` của lượt cũ, giữ WebSocket & lịch sử cũ, mở `TurnState` mới với `audio_queue` nhận ngay pre-roll |
| **Gửi** (`btnFinish` khi đang `listening`)                      | Flush worklet → `turn.finish`  | Chốt lượt nghe thủ công, chuyển `thinking` ngay                                                                                               |
| **Dừng nói** (`btnStop`)                                          | `session.cancel`                | Cắt loa, nhả micro (`stop` worklet), hủy toàn bộ `active_tasks`, đóng STT và đưa phiên về `IDLE`                                    |
| **Hội thoại mới** (`btnReset`)                                   | Đóng WebSocket cũ & mở mới   | Dọn toàn bộ `VoiceSession` cũ (`session.close()` xóa sạch `history`), khởi tạo phiên trống mới                                       |

---

## 7. Quản lý lịch sử & Dọn dẹp tài nguyên

- **Pairwise Commit:** Chỉ ghi cặp `user` + `assistant` vào `session.history` trong `_finalize_llm()` sau khi LLM hoàn tất và lượt vẫn đang active (`is_active_turn(turn_id)`). Lượt lỗi, rỗng/từ đệm hoặc bị Barge-in/cancel **trước** khi LLM xong sẽ bị bỏ qua; nếu LLM đã hoàn tất rồi mới bị ngắt khi đang phát TTS thì cặp hội thoại vẫn được giữ lại.
- **Đóng stream tức thì:** `_closing_stream()` gọi `aclose()` trực tiếp lên async generator `llm_stream()` và `tts_stream()` ngay khi `break`/`return`/`CancelledError`, tránh rò rỉ kết nối HTTP keep-alive.
- **Dọn dẹp STT không rò rỉ slot:** `_replace_turn()` và `TurnState.clear()` đảm bảo hủy toàn bộ `active_tasks` (bao gồm `stt_task`), xả `audio_queue` và hủy các watcher trước khi mở lượt mới; `_run_stt_turn()` luôn hủy `forward_task` và gọi `stt.close()` trong khối `finally`. `VoiceSession.close()` đảm bảo idempotent khi WebSocket ngắt kết nối đột ngột.
