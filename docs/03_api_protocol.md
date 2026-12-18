# 03 -- API tích hợp và giao thức Frontend/Backend

**Phiên bản:** 2.0

## 1. Quy ước

Tài liệu này phân biệt:
- **API bên ngoài:** STT, LLM, TTS do dịch vụ AI cung cấp.
- **Protocol nội bộ:** HTTP `/health` và WebSocket `/ws/voice` do dự án Voicebot tự thiết kế giữa frontend và backend.

Không coi các event nội bộ dưới đây là API có sẵn của VNPost.

## 2. Giao thức nội bộ Frontend -- Backend

### 2.0 HTTP Health Check

```text
GET http://127.0.0.1:8000/health
```

Phản hồi JSON:

```json
{
  "status": "ok",
  "smart_turn_ready": true
}
```

### WebSocket `/ws/voice`

Endpoint mặc định (local):

```text
ws://127.0.0.1:8000/ws/voice
```

Production tự suy ra theo `location.host` và dùng `wss://` khi truy cập qua HTTPS (cần TLS/reverse proxy định tuyến `/ws/voice` tới backend `:8000`, hoặc ghi đè qua `window.VOICEBOT_WS_URL`). Khi chạy local HTTP trên `localhost`/`127.0.0.1`/`[::1]` ở cổng khác `8000` (ví dụ `:3000`), frontend tự nối thẳng tới `ws://<hostname>:8000/ws/voice`.

Một WebSocket nội bộ tồn tại trong một Voice session. Dùng JSON text cho control/event và binary cho audio. Vì WebSocket bảo toàn thứ tự message, khi gửi audio TTS, backend gửi metadata JSON ngay trước binary payload tương ứng; frontend phải đọc hai message theo cặp.

### 2.1 Client → Backend

| Event | Trường chính | Ý nghĩa |
| :--- | :--- | :--- |
| `turn.start` | — | Bắt đầu lượt nói mới (backend tự sinh `turn_id` mới) |
| `turn.interrupt` | `turn_id` (tùy chọn) | Ngắt lượt bot hiện tại khi phát hiện Barge-in (hủy task lượt cũ, mở lượt nghe mới và xếp pre-roll vào `turn.audio_queue`) |
| `turn.finish` | `turn_id` (bắt buộc) | Kết thúc lượt nói của người dùng (khớp `turn_id` hiện tại) |
| `playback.done` | `turn_id` (bắt buộc) | Client đã phát hết audio, chuyển bot từ `speaking` về `idle` |
| `session.cancel` | `turn_id` (tùy chọn) | Hủy lượt hiện tại và dừng gọi (nút Dừng nói) |

*(Lưu ý: WebSocket `/ws/voice` tự khởi tạo `VoiceSession` ngay khi `accept()` và tự động gọi `session.close()` khi đóng kết nối; không dùng `session.start`/`session.stop`.)*

Binary message từ frontend là microphone PCM sau khi chuẩn hóa:
- Mono, `PCM16LE`, `16 kHz`.
- Thường là khung `100 ms` (`3200` bytes); có thể ngắn hơn ở gói `flush` cuối lượt hoặc gói dư của `pre-roll`, độ dài luôn chẵn byte và ≤ `1 MiB`.

### 2.2 Backend → Client

| Event | Trường chính | Ý nghĩa |
| :--- | :--- | :--- |
| `voice.state` | `state`, `turn_id` | Trạng thái hiện tại (`idle`, `listening`, `thinking`, `speaking`, `error`) |
| `transcript.partial` | `turn_id`, `text` | STT tạm thời, cộng dồn (cumulative) |
| `transcript.final` | `turn_id`, `text` | STT cuối của lượt nghe |
| `assistant.text.delta` | `turn_id`, `text` | Phần text mới từ LLM |
| `assistant.text.done` | `turn_id`, `text` | LLM hoàn tất toàn văn (hoặc câu nhắc ngắn từ `_speak_prompt`) |
| `assistant.audio.chunk` | `turn_id`, `chunk_id`, audio metadata | Metadata của binary audio tiếp theo |
| `assistant.audio.done` | `turn_id` | Hoàn tất audio của lượt |
| `playback.stop` | `turn_id` | Dừng và xóa queue audio cũ (khi bị ngắt lời/hủy) |
| `session.error` | `code`, `message`, `turn_id` (tùy chọn) | Lỗi có thể hiển thị (lỗi cấp lượt đính kèm `turn_id`) |

### 2.3 Ví dụ control messages

Bắt đầu lượt:

``` json
{
  "type": "turn.start"
}
```

Ngắt lời (Barge-in):

``` json
{
  "type": "turn.interrupt",
  "turn_id": "turn_001"
}
```

Kết thúc lượt:

``` json
{
  "type": "turn.finish",
  "turn_id": "turn_001"
}
```

Event partial:

``` json
{
  "type": "transcript.partial",
  "session_id": "session_001",
  "turn_id": "turn_001",
  "text": "Xin chào các bạn"
}
```

Event audio metadata (binary payload kế tiếp là audio chunk):

``` json
{
  "type": "assistant.audio.chunk",
  "session_id": "session_001",
  "turn_id": "turn_001",
  "chunk_id": 1,
  "format": "pcm_s16le",
  "sample_rate": 48000,
  "channels": 1
}
```

**Lưu ý:** Endpoint `/tts/stream` của ZeroTTS trả dữ liệu trong container WAV (`audio/wav`). Adapter `services.tts_stream()` tự động bóc RIFF/WAVE header, đọc `sample_rate` thực tế từ chunk `fmt ` qua `_strip_wav_header()` và giữ `leftover` 1 byte để căn chẵn sample 16-bit trước khi yield `(pcm_chunk, sample_rate)` raw `pcm_s16le` mono về frontend.

### 2.4 Ghép metadata và binary

Quy tắc bắt buộc:
1. Backend gửi một JSON `assistant.audio.chunk`.
2. Backend gửi ngay sau đó đúng một binary message cho chunk đó.
3. Không xen event JSON khác giữa metadata và binary (bảo vệ bằng `send_lock`).
4. Frontend chỉ nhận binary khi đang chờ audio payload theo metadata.
5. Kiểm tra `turn_id`: frontend chỉ phát binary chunk khi `pendingChunkMeta && currentTurnId && pendingChunkMeta.turn_id === currentTurnId`, bỏ qua mọi event và chunk thuộc `ignoredTurnId` hoặc lệch `currentTurnId`.

Nếu sau này cần multiplex nhiều luồng audio, chuyển sang envelope nhị
phân có header hoặc mã hóa payload rõ ràng. Không cần làm phức tạp ở
MVP.

### 2.5 Cơ chế Barge-in, Pre-roll và lọc sự kiện lượt cũ

-   **Thu âm liên tục & nhận diện Barge-in bằng Silero VAD v5 (`frontend/audio.js`):**
    AudioWorklet `MicProcessor` (đăng ký inline qua `Blob URL` trong `audio.js`) chỉ chạy **một chế độ liên tục duy nhất** (không chuyển mode), xuất khung `32 ms` (`512` mẫu @ 16 kHz) kèm mức năng lượng loa tham chiếu (Input 1). `audio.js` luôn giữ vòng đệm pre-roll `416 ms` (`6656` mẫu) và chạy model **Silero VAD v5 ONNX** (tự nạp trực tiếp `frontend/vendor/silero_vad.onnx` trên `onnxruntime-web` WASM, không phụ thuộc backend) kết hợp cổng chống vọng loa (`ttsRefEnv * echoFactor`) và xác nhận `3–4` khung liên tiếp (`96–128 ms`).
-   **Thứ tự ngắt lời phía Frontend (`frontend/app.js` + `frontend/audio.js`):**
    1. Đánh dấu `ignoredTurnId = currentTurnId`, `currentTurnId = null`, bật `waitingForListening = true` và `recording = true`, rồi dừng phát loa tức thì (`stopPlayback()` xóa `pendingChunkMeta = null` và gọi `audio.stopPlayback()`).
    2. Gửi `{"type": "turn.interrupt", "turn_id": "..."}` trước.
    3. Gửi nối đuôi ngay dữ liệu pre-roll `416 ms` (chia khung 100 ms / 3200 bytes
       PCM16LE) và tiếp tục stream audio mới từ micro (nhờ `onPcm` cho phép gửi ngay khi `recording && waitingForListening`).
-   **Xử lý phía Backend (`backend/voice.py`):**
    -   `VoiceSession.interrupt_turn()` bỏ qua `turn.interrupt` nếu
        phiên đang ở `listening` hoặc `error` (hoặc lệch `turn_id`).
    -   Khi hợp lệ, backend gọi `_open_listening_turn(emit_stop_playback=True)`:
        tạo `TurnState` mới với một hàng đợi `audio_queue` duy nhất giới hạn theo dung lượng thực tế (`MAX_AUDIO_FRAME_BYTES = 1 MiB`, `MAX_AUDIO_QUEUE_BYTES = 960_000` bytes; vượt ngưỡng sẽ báo `MESSAGE_TOO_LARGE` / `AUDIO_QUEUE_OVERFLOW` thay vì bỏ âm thầm),
        hủy toàn bộ `active_tasks` của lượt cũ mà không đóng WebSocket hay xóa `history` trước đó,
        phát `playback.stop` cho lượt cũ, chuyển `voice.state("listening")` mang `turn_id` mới
        và khởi chạy `_run_stt_turn(new_turn)`.
    -   Qwen3-ASR được mở kết nối mới theo từng lượt nói (không giữ
        phiên dự phòng lúc bot đang nói); mọi frame pre-roll/micro đến
        trong lúc STT đang bắt tay đều nằm sẵn theo thứ tự FIFO trong `turn.audio_queue`
        và được vòng lặp `_run_stt_turn` gửi tuần tự lên STT ngay khi `STTClient.connect()` hoàn tất,
        cho tới khi `finish_turn()` đẩy sentinel `None`.
-   **Lọc gói cũ & xử lý race Barge-in với `ERROR` phía Frontend (`ignoredTurnId` & `waitingForListening`):**
    `shouldIgnoreEvent()` trong `frontend/app.js` chặn mọi sự kiện trễ có `turn_id === ignoredTurnId` — ngoại trừ
    `session.error` và `voice.state("error")` xảy ra đúng lúc đang chờ Barge-in (`waitingForListening && recording`),
    giúp hiển thị lỗi và thoát trạng thái chờ nếu backend rơi vào `ERROR` ngay trước khi nhận `turn.interrupt`.
    Khi `waitingForListening === true` (vừa gửi `turn.start` hoặc `turn.interrupt`), frontend chỉ chấp nhận `voice.state`
    có `state === "listening"` hoặc `state === "error"`; với `session.error` cho phép lỗi giao thức không gắn `turn_id`
    (như `INVALID_JSON`), lỗi khớp `currentTurnId` hoặc lỗi race khi Barge-in (đồng thời xóa `ignoredTurnId` và `waitingForListening`);
    mọi sự kiện dữ liệu khác (`transcript.*`, `assistant.*`, `playback.stop`) chỉ được xử lý khi đã có `currentTurnId` và `turn_id` khớp `currentTurnId`.

## 3. STT -- Qwen3-ASR-1.7B-ft

### 3.1 Thông tin theo tài liệu cung cấp

-   WebSocket streaming.
-   Model: `qwen3-asr-1p7b-ft`.
-   Language: `Vietnamese`.
-   Audio: PCM16LE, mono, 16 kHz.
-   Binary audio frames, không Base64.
-   Tối đa 1 MiB/frame.
-   Tối đa 600 giây/session.
-   Một kết nối WebSocket = một ASR session.
-   `start` là JSON message đầu tiên.
-   `finish` kết thúc session; server trả `final` rồi đóng connection.
-   `partial` là văn bản cộng dồn, frontend phải thay thế nội dung trước
    đó.
-   VAD chọn bằng trường `vad`, giá trị `silero`, `webrtc` hoặc `off`.

### 3.2 Start message

``` json
{
  "type": "start",
  "request_id": "request-uuid",
  "model": "qwen3-asr-1p7b-ft",
  "language": "Vietnamese",
  "sample_rate": 16000,
  "encoding": "pcm_s16le",
  "channels": 1,
  "vad": "silero"
}
```

Sau khi connect:
1. Gửi `start`.
2. Chờ `ready`.
3. Gửi binary PCM frames.
4. Đọc `vad` và `partial`.
5. Gửi `{"type":"finish"}` khi turn kết thúc.
6. Chờ `final`.
7. Đóng/giải phóng client socket.

### 3.3 STT response events

| Type | Ý nghĩa | Xử lý |
| :--- | :--- | :--- |
| `ready` | Session STT sẵn sàng | Bật `_forward_stt()`, `_watch_no_speech_timeout()` và bắt đầu gửi audio từ `audio_queue` |
| `vad` | `speech_started` / `speech_ended` | Phát hiện biên thoại và kích hoạt Smart Turn |
| `partial` | Text cộng dồn (cumulative) | Thay thế transcript tạm trên giao diện |
| `final` | Text hoàn chỉnh | Lọc rỗng / `is_filler` rồi gọi LLM (chỉ commit cặp `user` + `assistant` vào `history` khi LLM hoàn tất) |
| `error` | Lỗi API | Map sang `STTError` / `session.error` nội bộ |

### 3.4 Giới hạn và lỗi

-   `429 OVERLOADED`: dịch vụ quá tải.
-   `429 QUEUE_TIMEOUT`: chờ slot quá 5 giây.
-   `400 INVALID_AUDIO_FORMAT`: sai sample rate/encoding/channels hoặc
    frame byte lẻ.
-   `413 MESSAGE_TOO_LARGE`: frame lớn hơn 1 MiB.
-   `413 AUDIO_TOO_LONG`: quá 600 giây.
-   `500 MODEL_INFERENCE_FAILED`: lỗi inference/VAD.
-   Khi lỗi, server gửi `error` rồi đóng connection (1008 với lỗi nghiệp
    vụ, 1011 với lỗi nội bộ theo tài liệu).

### 3.5 Endpoint thực tế đã xác minh

Endpoint WebSocket mặc định trong cấu hình:

``` text
wss://ai.vnpost.vn/qwen3-asr-1p7b/v1/stream
```

## 4. LLM -- Qwen 27B Chat Completions

Endpoint thực tế (tương thích OpenAI Chat Completions SSE):

``` text
https://ai.vnpost.vn/vllm-qwen38-27b/v1/chat/completions
```

Request payload do `services._build_llm_payload()` gửi:

``` json
{
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "xin chào bạn"}
  ],
  "temperature": 0,
  "stream": true,
  "reasoning_effort": "low"
}
```

Trường `model` được đính kèm nếu `LLM_MODEL` khác rỗng. Adapter `services.llm_stream()` đọc từng dòng `data:` chuẩn SSE, gọi `_parse_sse_delta()` để tách `choices[0].delta.content` (bỏ qua `reasoning_content`) và dừng tại `[DONE]`.

## 5. TTS -- ZeroTTS

Base URL và endpoint streaming đang dùng:

``` text
POST https://ai.vnpost.vn/zero-tts/tts/stream
```

Request body do `services.tts_stream()` gửi:

``` json
{
  "text": "Xin chào, tôi có thể giúp gì cho bạn?",
  "voice": "maichi"
}
```

Response trả stream WAV (thường `48 kHz`, `pcm_s16le`, `mono`). Adapter `services.tts_stream(text)` tách header RIFF/WAVE và đọc `sample_rate` thực tế từ chunk `fmt ` qua `_strip_wav_header()` + `_iter_wav_pcm()` (hỗ trợ cả extended WAV chunks), giữ `leftover` 1 byte giữa các chunk để đảm bảo mỗi cặp `(pcm_chunk, sample_rate)` đều là raw PCM 16-bit chẵn byte, và báo `TTSError` (`TTS_INVALID_AUDIO` / `TTS_EMPTY_AUDIO`) nếu dịch vụ trả header bị cắt hoặc stream audio rỗng.

## 6. Smart Turn v3.2

Smart Turn v3.2 ONNX chạy cục bộ ở backend qua `services.SmartTurnDetector` (singleton `smart_turn_detector`):
- Đường dẫn model mặc định: `models/smart-turn-v3.2-cpu.onnx` (`SMART_TURN_MODEL_PATH`).
- Đầu vào: tối đa 8 giây PCM 16-bit 16 kHz cuối cùng, chuẩn hóa zero-mean/unit-variance, pad trái và trích xuất đặc trưng log-mel qua `WhisperFeatureExtractor(chunk_length=8)`.
- Đầu ra: xác suất `[0.0 .. 1.0]`; `voice.py` tự động gọi `finish_turn()` khi `prob >= SMART_TURN_THRESHOLD` (`0.70`), giới hạn suy luận `3.0s` trên `ThreadPoolExecutor` riêng.

## 7. Cấu hình môi trường

Đồng bộ với `backend/.env.example`:

``` env
APP_HOST=127.0.0.1
APP_PORT=8000
APP_LOG_LEVEL=INFO
APP_RELOAD=false

LLM_CHAT_COMPLETIONS_URL=https://ai.vnpost.vn/vllm-qwen38-27b/v1/chat/completions
LLM_MODEL=
LLM_TEMPERATURE=0
LLM_REASONING_EFFORT=low
LLM_TIMEOUT_SECONDS=90

STT_WS_URL=wss://ai.vnpost.vn/qwen3-asr-1p7b/v1/stream
STT_MODEL=qwen3-asr-1p7b-ft
STT_LANGUAGE=Vietnamese
STT_SAMPLE_RATE=16000
STT_VAD=silero
STT_MAX_RETRIES=2
STT_CONNECT_TIMEOUT=10.0
STT_FINISH_TIMEOUT=5.0

TTS_BASE_URL=https://ai.vnpost.vn/zero-tts
TTS_STREAM_PATH=/tts/stream
TTS_VOICE=maichi
TTS_TIMEOUT_SECONDS=90
TTS_SAMPLE_RATE=48000
TTS_SPLIT_LIMIT=450
TTS_MIN_CHARS=8

VOICE_MAX_HISTORY_PAIRS=8
TURN_MAX_AUDIO_BYTES=256000
TURN_NO_SPEECH_TIMEOUT_SECONDS=12.0
THINKING_ACK_DELAY_SECONDS=2.5
THINKING_ACK_TEXT=Dạ, bạn chờ tôi một chút để kiểm tra thông tin nhé.
THINKING_ACK_SECOND_DELAY_SECONDS=5.0
THINKING_ACK_SECOND_TEXT=Hệ thống đang tra cứu tài liệu chi tiết, bạn vui lòng chờ thêm vài giây nữa nhé.

SMART_TURN_MODEL_PATH=models/smart-turn-v3.2-cpu.onnx
SMART_TURN_THRESHOLD=0.70
SMART_TURN_INFERENCE_TIMEOUT_SECONDS=3.0
SMART_TURN_FALLBACK_SECONDS=5.0
NO_SMART_TURN_SILENCE_SECONDS=1.5
SMART_TURN_MAX_WORKERS=2
```

Không commit `.env`; chỉ commit `backend/.env.example` không chứa thông tin nhạy cảm.

## 8. Bảo mật và vận hành

-   Không gửi API secret xuống frontend.
-   Chỉ backend gọi dịch vụ AI.
-   Giới hạn kích thước audio frame và thời lượng session.
-   Cấu hình timeout cho mọi dịch vụ.
-   Không log nội dung audio hoặc transcript nhạy cảm mặc định.
-   Kiểm tra Origin/WebSocket access khi đưa ra môi trường dùng chung (chưa bật sẵn trong `main.py` bản MVP, cần bổ sung ở gateway/reverse proxy khi deploy production).
-   Production dùng TLS (`wss://`, `https://`).
