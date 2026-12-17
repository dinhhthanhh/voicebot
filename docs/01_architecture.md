# 01 -- Thiết kế kiến trúc Voicebot

**Phiên bản:** 2.0

## 1. Mục tiêu

Xây dựng hệ thống Voicebot tiếng Việt thời gian thực độ trễ thấp, tách bạch hoàn toàn giữa backend API/WebSocket và frontend tĩnh. Người dùng nói qua microphone, hệ thống nhận dạng giọng nói streaming (STT), gọi LLM sinh câu trả lời và phát giọng nói streaming (TTS) song song, đồng thời hỗ trợ:

- **Tự động phát hiện kết thúc lượt nói (End-of-Turn):** Silero VAD (phía STT) kết hợp **Smart Turn v3.2 ONNX** cục bộ và timeout im lặng dự phòng.
- **Ngắt lời tự nhiên (Barge-in):** Phát hiện người dùng bắt đầu nói ngay tại frontend `audio.js` (AudioWorklet + Silero VAD v5 ONNX) kèm bộ đệm vòng pre-roll ~416 ms, dừng loa tức thì và hủy tác vụ LLM/TTS phía backend.
- **Dễ thay thế nhà cung cấp:** Mọi tích hợp STT, LLM, TTS, Smart Turn đều gói gọn trong `backend/services.py` để thay đổi mà không phải viết lại luồng hội thoại trong `backend/voice.py`.

## 2. Sơ đồ kiến trúc tổng quan

```mermaid
flowchart TB
    FE["Frontend (tĩnh, chạy độc lập)\nindex.html / style.css / audio.js / app.js\nWebRTC AEC + AudioWorklet + Silero VAD v5 ONNX (vendor/)"]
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
    StartTurn --> ST1["Tạo TurnState mới (1 audio_queue duy nhất)\n_replace_turn(): hủy active_tasks & dọn turn cũ"]
    ST1 --> ST2["set_state(LISTENING, force=True)\nspawn _run_stt_turn(new_turn)"]

    Switch -- "turn.interrupt" --> Interrupt["interrupt_turn(turn_id)"]
    Interrupt --> IT1["Bỏ qua nếu LISTENING / ERROR hoặc lệch turn_id\n_open_listening_turn(emit_stop_playback=True)"]
    IT1 --> IT2["Hủy active_tasks & dọn turn cũ, emit playback.stop\nset_state(LISTENING) -> _run_stt_turn(new_turn)"]

    Switch -- "turn.finish" --> FinishTurn["finish_turn(turn_id)"]
    FinishTurn --> FT1["Kiểm tra is_active_turn(turn_id),\nstate == LISTENING và not turn.finishing"]
    FT1 --> FT2["Đặt turn.finishing=True, cancel_watchers()\nset_state(THINKING) -> audio_queue.put_nowait(None)"]

    Switch -- "playback.done" --> PlaybackDone["complete_playback(turn_id)\nis_active_turn & state == SPEAKING"]
    PlaybackDone --> SetIdle["set_state(IDLE)"]

    Switch -- "session.cancel" --> Cancel["cancel_turn(turn_id)"]
    Cancel --> Can1["_replace_turn(): hủy active_tasks & dọn turn\nemit playback.stop -> set_state(IDLE, force=True)"]
```

### B. Data Plane (Binary PCM 16 kHz từ Micro)

`VoiceSession.handle_audio_frame(pcm_data)` chỉ nhận frame khi `state == LISTENING`, `not turn.finishing` và có ít nhất 2 byte (tự căn chẵn `len(pcm_data) & ~1`):

```mermaid
flowchart TD
    Micro["MicProcessor (AudioWorklet 32 ms / 512 mẫu @ 16 kHz)"] --> AudioJS["audio.js\nPre-roll 416 ms + Silero VAD v5 + gom 100 ms PCM16LE"]
    AudioJS -- "onPcm (3200 B khi recording)" --> AppJS["app.js (WebSocket)"]
    AppJS -- "Binary PCM16LE 16 kHz" --> WS["_handle_ws_message (main.py)"]
    WS -- "message['bytes']" --> AudioFrame["handle_audio_frame(pcm_data) (voice.py)"]

    AudioFrame --> Check{"State == LISTENING,\nnot finishing & 2 B..1 MiB?"}
    Check -- "Không hợp lệ / > 1 MiB" --> Drop["Bỏ qua hoặc báo MESSAGE_TOO_LARGE"]
    Check -- "Đúng (căn chẵn 2 byte)" --> BufST["1. turn.buffer_audio(pcm)\n(đệm vòng ~8s nếu Smart Turn ready)"]

    BufST --> QueuePCM["2. Kiểm tra MAX_AUDIO_QUEUE_BYTES = 960 KB\nđầy -> AUDIO_QUEUE_OVERFLOW, đủ -> put_nowait(pcm)"]

    QueuePCM --> Timeout{"3. turn.stt_ready, has_speech\nvà is_silence_timeout()?"}
    Timeout -- "Đã ngừng nói >= fallback" --> FinishFallback["finish_turn() -> THINKING"]
    NoteNoSpeech["_watch_no_speech_timeout() độc lập\n(không có speech >= 12s -> cancel_turn -> IDLE)"]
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
    EventType -- "vad: speech_ended" --> VadEnd["is_vad_speaking=False\nspawn _run_smart_turn() nếu Smart Turn ready"]
    VadEnd --> STLoop["Kiểm tra theo lịch 0.3s, +0.7s, +1.0s\nsmart_turn_detector.predict(turn.get_audio())"]
    STLoop -- "prob >= 0.70" --> FinishST["finish_turn()"]
    STLoop -- "prob < 0.70" --> KeepListening["Tiếp tục nghe / chờ fallback"]
    EventType -- "error" --> STTErr["_fail_from_exc() -> session.error + ERROR"]
```

### D. Pipeline trả lời song song (LLM → TTS)

```mermaid
flowchart TD
    FT["finish_turn() đẩy None vào audio_queue"] --> RunSTT["_run_stt_turn() thoát vòng lặp send_audio"]
    RunSTT --> Resolve["_finish_stt() -> đóng STT -> _respond()\nemit transcript.final"]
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
- **Không chịu trách nhiệm:** Không serve static frontend hay model của frontend, không gọi trực tiếp STT/LLM/TTS, không giữ state hay lịch sử hội thoại.

### 3.2 `backend/voice.py` -- Voice Session & Turn Orchestrator
- **Chịu trách nhiệm:** Quản lý vòng đời `VoiceSession` và State Machine (`idle`, `listening`, `thinking`, `speaking`, `error`), duy trì `current_turn` và `history` trong RAM, điều phối luồng tuyến tính trên một hàng đợi `TurnState.audio_queue` duy nhất (`_run_stt_turn` → Smart Turn → `_finish_stt` → `_respond` → LLM/TTS), xử lý Barge-in (`interrupt_turn`) giữ trọn FIFO pre-roll 416 ms, quản lý toàn bộ tác vụ nền qua tập `active_tasks` duy nhất, và bảo vệ thứ tự gửi cặp metadata/binary bằng `send_lock`.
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

async def tts_stream(text: str) -> AsyncIterator[tuple[bytes, int]]: ...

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
- `TTSStreamer`: tách câu thời gian thực từ luồng token LLM, thay bảng Markdown / khối biểu đồ ```` ```...``` ```` / hình ảnh `![...](...)` bằng câu nhắc nhìn màn hình và đọc trọn vẹn toàn bộ văn xuôi (chia đoạn ≤ `tts_split_limit` = 450 ký tự cho Zero-TTS, người dùng có thể Barge-in bất cứ lúc nào).

### 3.6 `frontend/` -- Giao diện & Audio Client (độc lập)
- `index.html` & `style.css`: Giao diện điều khiển (`Bắt đầu nói`, `Gửi`, `Dừng nói`, `Hội thoại mới`) và hiển thị trạng thái/hội thoại.
- `vendor/`: Chứa `onnxruntime-web` (WASM) và model `silero_vad.onnx` (v5, tải riêng vào `frontend/vendor/` theo hướng dẫn ở `README.md`) để trình duyệt tự nạp cục bộ mà không phụ thuộc backend.
- `audio.js`: Đóng gói trọn gói lớp xử lý âm thanh (`window.createVoiceAudio`): `AudioContext`, WebRTC AEC loopback, bộ lọc micro (HPF 85 Hz + Butterworth LPF bậc 4 tại 7.2 kHz), `AudioWorkletProcessor` (`MicProcessor` inline qua `Blob URL`, chạy 1 chế độ liên tục 512 mẫu / 32 ms @ 16 kHz + đo ref TTS ở Input 1), **Silero VAD v5 ONNX** (tự nạp `vendor/silero_vad.onnx`, kết hợp cổng chống vọng loa `ttsRefEnv * echoFactor`), vòng đệm pre-roll ~416 ms, gom khung 100 ms gửi STT và `flush`/`stopPlayback`/`playPcm`.
- `app.js`: Chỉ lo UI & WebSocket — kết nối `/ws/voice` (`resolveWsUrl()`), điều phối DOM, kích hoạt Barge-in tức thì và lọc gọn các sự kiện/chunk trễ qua `ignoredTurnId` và `waitingForListening`.

## 4. Quản lý Session và Turn

Mỗi kết nối WebSocket tương ứng một `VoiceSession` trong RAM:

```python
VoiceSession:
    session_id: str
    state: VoiceState
    history: list[dict[str, str]]
    current_turn: TurnState | None
    active_tasks: set[asyncio.Task[Any]]
    closed: bool
```

| Định danh | Phạm vi | Vai trò |
| :--- | :--- | :--- |
| `session_id` | Một kết nối WebSocket | Gắn với lịch sử hội thoại và state machine |
| `turn_id` | Một lượt hỏi/đáp | Nhận diện lượt đang hoạt động (`TurnState`) và lọc bỏ event/chunk cũ |
| `request_id` | Một kết nối `STTClient` | Định danh request tới Qwen3-ASR (kèm hậu tố retry nếu thử lại) |

**Quy tắc lịch sử (`history`):**
- Chỉ commit đồng thời cặp `user` + `assistant` khi LLM hoàn tất trọn vẹn (`_finalize_llm`) và lượt vẫn còn hợp lệ.
- Không lưu `partial`, transcript rỗng/từ đệm, lỗi, hay lượt bị ngắt **trước** khi LLM hoàn tất; nếu LLM đã hoàn tất rồi mới bị Barge-in trong lúc TTS đang phát thì cặp hội thoại vẫn được giữ trong `history`.
- Giới hạn mặc định `VOICE_MAX_HISTORY_PAIRS = 8` cặp gần nhất (không tính `system` prompt).

## 5. State Machine

Các trạng thái công khai của `VoiceState`:
- `idle`: rảnh, chưa thu âm/xử lý.
- `listening`: đang thu âm, xếp PCM vào `turn.audio_queue` (kể cả trong lúc chờ STT bắt tay) và gửi tuần tự sang STT qua `_run_stt_turn`.
- `thinking`: đã chốt lượt nghe, đang chờ `stt.finish()` và sinh câu trả lời từ LLM.
- `speaking`: đang stream và phát audio TTS.
- `error`: gặp lỗi cần hiển thị (khóa trạng thái; `cancel_turn()` bỏ qua khi đang `error`, chỉ thoát khi gọi `start_turn()` với `force=True` hoặc mở kết nối WebSocket mới qua nút *Hội thoại mới*).

Backend là nguồn chân lý duy nhất cho `VoiceState`; frontend cập nhật UI theo sự kiện `voice.state` (chỉ cắt loa cục bộ tức thì khi phát hiện Barge-in rồi chờ backend xác nhận `turn_id` mới ở trạng thái `listening`).

## 6. Định dạng âm thanh nội bộ

- **Đầu vào STT:** Binary PCM signed 16-bit little-endian (`pcm_s16le`), mono, `16,000 Hz`, khung 100 ms (`3200` bytes), độ dài luôn chẵn byte.
- **Đầu ra TTS:** Zero-TTS trả stream WAV (thường `48,000 Hz`, `pcm_s16le`, mono). `services.tts_stream(text)` tự động bóc RIFF/WAVE header, đọc `sample_rate` thực tế từ chunk `fmt ` qua `_strip_wav_header()` và giữ `leftover` 1 byte giữa các chunk mạng để yield trực tiếp từng cặp `(pcm_chunk, sample_rate)` raw PCM 16-bit chẵn byte về frontend.
