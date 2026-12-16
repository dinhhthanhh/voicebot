# 01 -- Thiết kế kiến trúc Voicebot

**Phiên bản:** 2.0

## 1. Mục tiêu

Xây dựng hệ thống Voicebot tiếng Việt thời gian thực độ trễ thấp, tách bạch hoàn toàn giữa backend API/WebSocket và frontend tĩnh. Người dùng nói qua microphone, hệ thống nhận dạng giọng nói streaming (STT), gọi LLM sinh câu trả lời và phát giọng nói streaming (TTS) song song, đồng thời hỗ trợ:

- **Tự động phát hiện kết thúc lượt nói (End-of-Turn):** Silero VAD (phía STT) kết hợp **Smart Turn v3.2 ONNX** cục bộ và timeout im lặng dự phòng.
- **Ngắt lời tự nhiên (Barge-in):** Phát hiện người dùng bắt đầu nói (Speech Onset) ngay tại frontend AudioWorklet kèm bộ đệm vòng pre-roll 400 ms, dừng loa tức thì và hủy tác vụ LLM/TTS phía backend.
- **Dễ thay thế nhà cung cấp:** Mọi tích hợp STT, LLM, TTS, Smart Turn đều gói gọn trong `backend/services.py` để thay đổi mà không phải viết lại luồng hội thoại trong `backend/voice.py`.

## 2. Sơ đồ kiến trúc tổng quan

```mermaid
flowchart TB
    FE["Frontend (tĩnh, chạy độc lập)\nindex.html / style.css / audio.js / app.js / mic-processor.js"]
    GW["backend/main.py\nFastAPI + WebSocket Gateway (/health, /ws/voice)"]
    ORCH["backend/voice.py\nVoiceSession, State Machine & Turn/Barge-in Orchestrator"]
    NLP["backend/text_processing.py\nFiller Filter, Markdown Cleaner, TTS Normalizer & TTSStreamer"]
    ADAPTER["backend/services.py\nSTTClient, llm_stream, tts_stream, SmartTurnDetector"]
    CFG["backend/config.py\nSettings (pydantic-settings) + prompt.txt"]
    STT["Qwen3-ASR WebSocket\n(Silero VAD tích hợp)"]
    LLM["Qwen 27B Chat Completions\n(HTTP SSE)"]
    TTS["Zero-TTS\n(HTTP WAV/PCM Stream)"]
    TURN["Smart Turn v3.2 ONNX\n(Local CPU Inference)"]

    FE <-->|"WebSocket: JSON events + Binary PCM"| GW
    GW <-->|"handle_event / handle_audio_frame"| ORCH
    ORCH <-->|"is_filler / TTSStreamer / normalize_tts"| NLP
    ORCH <-->|"service adapters"| ADAPTER
    CFG --> GW
    CFG --> ORCH
    CFG --> NLP
    CFG --> ADAPTER
    ADAPTER <--> STT
    ADAPTER <--> LLM
    ADAPTER <--> TTS
    ADAPTER <--> TURN
```

## 2.1 Luồng xử lý chi tiết (Control Plane & Data Plane)

Hệ thống tách rõ hai luồng trên cùng một kết nối WebSocket `/ws/voice`: **Control Plane (JSON)** và **Data Plane (Binary PCM)**.

### A. Control Plane (Sự kiện JSON từ Client)

```mermaid
flowchart TD
    Client["Frontend (app.js)"] -- "JSON control event" --> WS["_handle_ws_message (main.py)"]
    WS -- "json.loads(text)" --> HandleEvent["VoiceSession.handle_event() (voice.py)"]

    HandleEvent --> Switch{"Loại sự kiện (type)?"}

    Switch -- "turn.start" --> StartTurn["start_turn() -> _open_listening_turn()"]
    StartTurn --> ST1["Tạo TurnState mới (stt_connecting=True)\nHủy task & đóng turn cũ"]
    ST1 --> ST2["set_state(LISTENING) ngay\nspawn _connect_stt() mở STT nền + _flush_stt_queue()"]

    Switch -- "turn.interrupt" --> Interrupt["interrupt_turn(turn_id)"]
    Interrupt --> IT1["Thay TurnState mới (stt_connecting=True)\nChỉ hủy response_tasks (LLM/TTS/fallback)"]
    IT1 --> IT2["Đóng turn cũ, emit playback.stop\nset_state(LISTENING) -> _connect_stt()"]

    Switch -- "turn.finish" --> FinishTurn["finish_turn(turn_id, require_turn_id=True)"]
    FinishTurn --> FT1["Nếu đang bắt tay STT: đặt finish_requested=True giữ nguyên FIFO\nNgược lại: chuyển quyền sở hữu stt_client -> set_state(THINKING)"]
    FT1 --> FT2["_spawn_task(_process_turn, response=True)"]

    Switch -- "playback.done" --> PlaybackDone["Khớp turn_id & state == SPEAKING"]
    PlaybackDone --> SetIdle["set_state(IDLE)"]

    Switch -- "session.cancel" --> Cancel["cancel_turn(turn_id)"]
    Cancel --> Can1["Đóng turn & cancel_tasks()\nemit playback.stop -> set_state(IDLE, force=True)"]
```

### B. Data Plane (Binary PCM 16 kHz từ Micro)

`VoiceSession.handle_audio_frame(pcm_data)` chỉ nhận frame khi `state == LISTENING` và kiểm tra độ dài byte chẵn (`INVALID_AUDIO_FORMAT` nếu lẻ):

```mermaid
flowchart TD
    Micro["MicProcessor (mic-processor.js)"] -- "Binary PCM16LE 16 kHz" --> WS["_handle_ws_message (main.py)"]
    WS -- "message['bytes']" --> AudioFrame["handle_audio_frame(pcm_data) (voice.py)"]

    AudioFrame --> Check{"State == LISTENING\nvà byte chẵn?"}
    Check -- "Sai (ngoài LISTENING)" --> Drop["Bỏ qua"]
    Check -- "Byte lẻ" --> Fail[" _fail_turn('INVALID_AUDIO_FORMAT')"]
    Check -- "Đúng" --> BufST["1. buffer_audio(pcm_data)\n(đệm vòng tối đa ~8s cho Smart Turn)"]

    BufST --> Connecting{"turn.stt_connecting?"}
    Connecting -- "Có (turn.start / barge-in)" --> Pending["buffer_pending_stt(pcm_data)\n(đệm FIFO chờ STT; tràn -> _fail_turn('STT_BUFFER_OVERFLOW'))"]
    Connecting -- "Không" --> SendSTT["2. stt_client.send_audio(pcm_data)"]

    SendSTT --> Timeout{"3. is_silence_timeout()?"}
    Timeout -- "Không có speech >= 12s" --> CancelIdle["cancel_turn() -> IDLE"]
    Timeout -- "Đã ngừng nói >= fallback" --> FinishFallback["finish_turn() -> THINKING"]
```

### C. Sự kiện từ STT Server (Partial, Silero VAD & Smart Turn)

```mermaid
flowchart TD
    STTServer["Qwen3-ASR + Silero VAD"] -- "JSON" --> RecvLoop["STTClient._recv_loop() (services.py)"]
    RecvLoop --> Queue["event_queue"]
    Queue --> Forward["_forward_stt() (voice.py)"]

    Forward --> EventType{"type?"}
    EventType -- "partial" --> Partial["Cập nhật last_partial_text\nhủy no_speech_task -> emit transcript.partial"]
    EventType -- "vad: speech_started" --> VadStart["is_vad_speaking=True, has_speech=True\nhủy no_speech_task & smart_turn_task"]
    EventType -- "vad: speech_ended" --> VadEnd["is_vad_speaking=False\nspawn _run_smart_turn()"]
    VadEnd --> STLoop["Kiểm tra theo lịch 0.3s, +0.7s, +1.0s\nsmart_turn_detector.predict(turn.get_audio())"]
    STLoop -- "prob >= 0.70" --> FinishST["finish_turn()"]
    STLoop -- "prob < 0.70" --> KeepListening["Tiếp tục nghe / chờ fallback"]
    EventType -- "error" --> STTErr["_fail_turn() -> session.error + ERROR"]
```

### D. Pipeline trả lời song song (LLM → TTS)

```mermaid
flowchart TD
    FT["finish_turn()"] --> PT["_process_turn()"]
    PT --> Resolve["_finish_stt() -> emit transcript.final"]
    Resolve --> Filter{"Rỗng hoặc is_filler?"}
    Filter -- "Có" --> Prompt["_speak_prompt() (bỏ qua LLM)"]
    Filter -- "Không" --> TG["_run_pipeline() (asyncio.TaskGroup fail-fast)"]

    subgraph Pipeline["Producer - Consumer (asyncio.Queue maxsize=8)"]
        TG --> Producer["_produce_llm()\nllm_stream() -> assistant.text.delta\nTTSStreamer -> queue"]
        TG --> Consumer["_stream_tts()\nqueue -> tts_stream() -> emit_audio_chunk()"]
        Producer --> Consumer
    end

    Consumer --> Play["Frontend (audio.js): playPcm() lập lịch AudioBufferSourceNode"]
```

## 3. Ranh giới trách nhiệm

### 3.1 `backend/main.py` -- FastAPI & WebSocket Gateway
- **Chịu trách nhiệm:** Khởi tạo FastAPI và `lifespan` (nạp Smart Turn ONNX khi khởi động, tắt `ThreadPoolExecutor` và `httpx.AsyncClient` khi đóng), cung cấp `/health` và `/ws/voice`, giải mã JSON/binary cơ bản và định tuyến vào `VoiceSession`, đảm bảo gọi `session.close()` khi disconnect.
- **Không chịu trách nhiệm:** Không serve static frontend, không gọi trực tiếp STT/LLM/TTS, không giữ state hay lịch sử hội thoại.

### 3.2 `backend/voice.py` -- Voice Session & Turn Orchestrator
- **Chịu trách nhiệm:** Quản lý vòng đời `VoiceSession` và State Machine (`idle`, `listening`, `thinking`, `speaking`, `error`), duy trì `current_turn` và `history` trong RAM, điều phối STT → Smart Turn → LLM → TTS, xử lý Barge-in (`interrupt_turn`) và bộ đệm FIFO chờ STT, tách riêng `response_tasks` khỏi `active_tasks` để hủy đúng tác vụ phản hồi, và bảo vệ thứ tự gửi cặp metadata/binary bằng `send_lock`.
- **Không chịu trách nhiệm:** Không tự xử lý chi tiết HTTP/WebSocket transport của provider bên ngoài, không xử lý audio/UI trình duyệt.

### 3.3 `backend/services.py` -- Service Adapters
Đóng gói giao tiếp với các dịch vụ AI bên ngoài và suy luận ONNX cục bộ:

```python
class STTClient:
    @classmethod
    async def connect(cls, session_id: str, turn_id: str) -> STTClient: ...
    async def send_audio(self, pcm_bytes: bytes) -> None: ...
    async def events(self) -> AsyncIterator[dict[str, Any]]: ...
    async def finish(self, timeout: float | None = None) -> str: ...
    async def close(self) -> None: ...

async def llm_stream(messages: list[dict[str, str]]) -> AsyncIterator[str]: ...

async def tts_stream(text: str) -> AsyncIterator[bytes]: ...

class SmartTurnDetector:
    def load_model(self) -> None: ...
    @property
    def is_ready(self) -> bool: ...
    async def predict(self, audio_bytes: bytes) -> float: ...
    def shutdown(self) -> None: ...
```

- Chuẩn hóa lỗi sang `ServiceError` (`STTError`, `LLMError`, `TTSError`).
- Dùng chung 1 `httpx.AsyncClient` keep-alive pool cho LLM và TTS.
- Không giữ lịch sử hội thoại và không quyết định trạng thái phiên.

### 3.4 `backend/config.py` -- Configuration
- Dùng `pydantic-settings` (`BaseSettings`, `frozen=True`) đọc cấu hình từ biến môi trường / `.env` và tự động nạp `backend/prompt.txt` làm `llm_system_prompt` mặc định.

### 3.5 `backend/text_processing.py` -- Text Processing & `TTSStreamer`
- `is_filler()`: lọc từ đệm (*"ừm"*, *"ờm"*, *"à"*, *"hử"*...; không chặn câu xác nhận ngắn như *"ừ"*, *"ờ"*, *"hả"*).
- `clean_md()`: làm sạch Markdown, link, URL, bảng biểu, gạch đầu dòng.
- `normalize_tts()` & `split_tts()`: chuẩn hóa phát âm tiếng Việt (tên dịch vụ VNPost, ngày giờ, SĐT/tổng đài, tiền tệ, đơn vị đo, mã vận đơn) và cắt đoạn ≤ `tts_split_limit` (450 ký tự).
- `TTSStreamer`: tách câu thời gian thực từ luồng token LLM, giới hạn tối đa 8 câu / 600 ký tự thoại.

### 3.6 `frontend/` -- Giao diện & Audio Client (độc lập)
- `index.html` & `style.css`: Giao diện điều khiển (`Bắt đầu nói`, `Gửi`, `Dừng nói`, `Hội thoại mới`) và hiển thị trạng thái/hội thoại.
- `audio.js`: Đóng gói lớp Web Audio (`window.createVoiceAudio`): `AudioContext`, WebRTC AEC loopback, bộ lọc micro (HPF 85 Hz + Butterworth LPF bậc 4 tại 7.2 kHz), giao tiếp với `AudioWorkletNode`, `flush`/`stopPlayback`/`playPcm`.
- `app.js`: Kết nối WebSocket (`resolveWsUrl()`), điều phối DOM, nhận sự kiện từ `audio.js` để kích hoạt Barge-in tức thì và lọc các sự kiện thuộc `turn_id` cũ.
- `mic-processor.js`: `AudioWorkletProcessor` chạy trên audio thread, resample 16 kHz PCM16LE, giám sát Speech Onset (ngưỡng nền thích ứng + dải thoại 300–3400 Hz + ZCR + tham chiếu TTS ở Input 1) và duy trì ring buffer pre-roll 400 ms.

## 4. Quản lý Session và Turn

Mỗi kết nối WebSocket tương ứng một `VoiceSession` trong RAM:

```python
VoiceSession:
    session_id: str
    state: VoiceState
    history: list[dict[str, str]]
    current_turn: TurnState | None
    active_tasks: set[asyncio.Task[Any]]
    response_tasks: set[asyncio.Task[Any]]
    closed: bool
```

| Định danh | Phạm vi | Vai trò |
| :--- | :--- | :--- |
| `session_id` | Một kết nối WebSocket | Gắn với lịch sử hội thoại và state machine |
| `turn_id` | Một lượt hỏi/đáp | Nhận diện lượt đang hoạt động (`TurnState`) và lọc bỏ event/chunk cũ |
| `request_id` | Một kết nối `STTClient` | Định danh request tới Qwen3-ASR (kèm hậu tố retry nếu thử lại) |

**Quy tắc lịch sử (`history`):**
- Chỉ commit đồng thời cặp `user` + `assistant` khi LLM hoàn tất trọn vẹn (`_finalize_llm`) và lượt vẫn còn hợp lệ.
- Không lưu `partial`, không lưu lượt bị ngắt bởi Barge-in/cancel/lỗi.
- Giới hạn mặc định `VOICE_MAX_HISTORY_PAIRS = 8` cặp gần nhất (không tính `system` prompt).

## 5. State Machine

Các trạng thái công khai của `VoiceState`:
- `idle`: rảnh, chưa thu âm/xử lý.
- `listening`: đang thu âm và đẩy PCM sang STT (hoặc đang đệm FIFO chờ STT bắt tay sau Barge-in).
- `thinking`: đã chốt lượt nghe, đang chờ `stt.finish()` và sinh câu trả lời từ LLM.
- `speaking`: đang stream và phát audio TTS.
- `error`: gặp lỗi cần hiển thị (khóa trạng thái cho đến khi `start_turn` / `cancel_turn` với `force=True`).

Backend là nguồn chân lý duy nhất cho `VoiceState`; frontend cập nhật UI theo sự kiện `voice.state` (chỉ cắt loa cục bộ tức thì khi phát hiện Barge-in rồi chờ backend xác nhận `turn_id` mới ở trạng thái `listening`).

## 6. Định dạng âm thanh nội bộ

- **Đầu vào STT:** Binary PCM signed 16-bit little-endian (`pcm_s16le`), mono, `16,000 Hz`, khung 100 ms (`3200` bytes), độ dài luôn chẵn byte.
- **Đầu ra TTS:** Zero-TTS trả stream WAV (thường `48,000 Hz`, `pcm_s16le`, mono). `services.tts_stream` tự động bóc RIFF/WAVE header, đọc `sample_rate` thực tế từ chunk `fmt ` qua `_parse_wav_header()` và căn chẵn bội số 2 byte qua `_process_tts_chunk()` trước khi gửi raw PCM về frontend.
