# Thiết kế Tinh gọn Luồng Điều phối Voicebot (Smart Turn & Barge-in)

**Ngày:** 2026-12-16
**Phạm vi:** Phạm vi A — Tinh gọn tầng điều phối (`backend/voice.py`, `backend/services.py`, `backend/config.py`, `frontend/app.js`, `tests/test_backend.py`, tài liệu), giữ nguyên tầng xử lý âm thanh (`frontend/audio.js`, `frontend/mic-processor.js`) và chuẩn hóa tiếng Việt (`backend/text_processing.py`).

---

## 1. Bối cảnh & Lý do (Intent & Why)

Dự án là bài thực tập xây dựng Voicebot tiếng Việt thời gian thực với hai năng lực trọng tâm:
1. **Phân biệt ngắt ngập ngừng và ngắt dứt câu (End-of-Turn):** Kết hợp Silero VAD phía Qwen3-ASR với mô hình cục bộ **Smart Turn v3.2 ONNX** (kèm lọc từ đệm `is_filler` và timeout im lặng dự phòng) trước khi đẩy câu hỏi sang LLM.
2. **Ngắt lời tự nhiên khi bot đang nói (Barge-in):** Phát hiện người dùng cất tiếng ngay trên trình duyệt (kể cả khi phát loa ngoài nhờ WebRTC AEC loopback + tham chiếu TTS), cắt tiếng bot tức thì, hủy luồng LLM/TTS cũ và giữ trọn 400 ms âm đầu (pre-roll) cho lượt nghe mới.

Hiện tại codebase đã phình lên ~2.800 dòng code ứng dụng và ~2.540 dòng unit test do tích lũy quá nhiều nhánh phòng thủ cho các tình huống ngoại lệ/race condition cực hiếm (bấm nút *Gửi* đúng khoảnh khắc 150 ms đang bắt tay STT, rớt gói WebSocket trên TCP, frame PCM lẻ byte từ AudioWorklet, JSON sai kiểu dữ liệu, 12–13 biến cờ trạng thái ở `app.js`...). Điều này làm luồng chính bị che khuất, khó đọc và khó giải thích khi bảo vệ thực tập.

Mục tiêu của thiết kế này là **đưa luồng điều phối về một đường thẳng rõ ràng, dễ hiểu, dễ trình bày**, giảm ~35–40% độ phức tạp ở các file luồng chính mà vẫn giữ nguyên độ mượt khi demo thực tế.

---

## 2. Mục tiêu, Phi mục tiêu & Phản mục tiêu

### Mục tiêu (Goals)
- Gom luồng thu nhận và gửi audio STT trong mỗi lượt thoại (`TurnState`) về **một hàng đợi `asyncio.Queue` duy nhất**, xóa bỏ cơ chế chuyển giao hai pha (`stt_connecting` + `pending_stt_audio` + `_flush_stt_queue` + `finish_requested`).
- Lược bỏ các nhánh bắt lỗi hiếm xảy ra hoặc trùng lặp với kiểm tra của server bên ngoài trong `backend/voice.py`, `backend/services.py`, `backend/config.py` và `frontend/app.js`.
- Giữ nguyên chất lượng trải nghiệm cốt lõi: nói ngắt ngập ngừng không bị cắt ngang sớm, nói dứt câu tự chốt gửi LLM, đang nghe bot đọc nói chèn vào là Barge-in cắt loa ngay và không mất chữ đầu.
- Rút gọn `tests/test_backend.py` và cập nhật `docs/` khớp đúng kiến trúc mới.

### Phi mục tiêu (Non-Goals)
- Không viết lại thuật toán DSP/AEC trong `frontend/audio.js` và `frontend/mic-processor.js`.
- Không sửa bộ quy tắc chuẩn hóa đọc số/tiền/mã vận đơn tiếng Việt trong `backend/text_processing.py`.
- Không thay đổi giao thức JSON/Binary trên `/ws/voice` hay thay đổi các nhà cung cấp STT (Qwen3-ASR), LLM (vLLM), TTS (ZeroTTS), Smart Turn ONNX.

### Phản mục tiêu (Anti-Goals — thất bại kể cả khi code chạy được)
- Làm mất 400 ms âm đầu (pre-roll) khi người dùng Barge-in.
- Bị vọng tiếng loa ngoài làm bot tự ngắt lời chính mình khi demo không đeo tai nghe.
- Tạo thêm lớp trừu tượng mới (class wrapper, factory, state helper phức tạp) thay vì viết luồng trực tiếp dễ đọc.

---

## 3. Ràng buộc kỹ thuật (Constraints)

- Python `>= 3.11`, FastAPI + `websockets` + `httpx` + `onnxruntime`.
- Vượt qua `uv run ruff check .` (bao gồm giới hạn độ phức tạp McCabe `C901 <= 10`, độ dài dòng `100`).
- Giữ nguyên hợp đồng sự kiện WebSocket giữa `frontend/app.js` và `backend/main.py` / `backend/voice.py` (`turn.start`, `turn.interrupt`, `turn.finish`, `playback.done`, `session.cancel` và các sự kiện `voice.state`, `transcript.*`, `assistant.*`, `playback.stop`, `session.error`).
- Giữ `backend/main.py`, `frontend/audio.js`, `frontend/mic-processor.js`, `frontend/index.html`, `frontend/style.css`, `backend/text_processing.py` không đổi về hành vi (chỉ giữ sạch và đồng bộ).

---

## 4. Các phương án đã cân nhắc (Approaches)

1. **Cách 1 (Đã chọn) — Một `asyncio.Queue` duy nhất cho luồng audio STT mỗi Turn + Cắt bỏ nhánh lỗi hiếm:**
   - Mọi frame PCM từ mic (kể cả 400 ms pre-roll ngay sau Barge-in) đều đẩy thẳng vào `turn.audio_queue` và bộ đệm vòng 8s của Smart Turn. Một coroutine nền `_run_stt_turn(turn)` mở kết nối STT rồi đọc tuần tự từ `turn.audio_queue` gửi lên STT cho tới khi nhận sentinel `None` (khi `finish_turn` được gọi), sau đó gọi `stt.finish()` và chạy pipeline LLM → TTS.
   - *Ưu điểm:* Xóa sạch toàn bộ trạng thái trung gian (`stt_connecting`, `pending_stt_audio`, `finish_requested`, `_flush_stt_queue`, `STT_BUFFER_OVERFLOW`), giữ trọn âm đầu Barge-in, luồng chạy từ trên xuống dưới theo đúng trình tự thời gian.
   - *Đánh đổi:* Viết lại cấu trúc `TurnState` và vòng đời STT trong `voice.py`.

2. **Cách 2 (Không chọn) — Giữ nguyên khung hai pha hiện tại, chỉ tỉa bớt các check lỗi lẻ:**
   - *Lý do loại:* Phần rối nhất của `voice.py` chính là đoạn khóa/mở `turn_lock` chuyển giao giữa `pending_stt_audio` và `stt_client`; giữ lại thì code vẫn khó đọc và khó giải thích.

3. **Cách 3 (Không chọn) — Kết nối STT đồng bộ xong mới chuyển `LISTENING`:**
   - *Lý do loại:* Làm rớt các khung pre-roll 400 ms gửi lên ngay lúc Barge-in trong khoảng 150–300 ms bắt tay STT, gây cụt chữ đầu câu.

---

## 5. Thiết kế chi tiết theo từng Module

### 5.1 `backend/config.py` & `backend/.env.example` (Quyết định của người thiết kế)
- Xóa cấu hình `stt_pending_max_audio_bytes` và property `stt_pending_max_bytes` (không còn dùng bộ đệm chờ riêng).
- Xóa `stt_max_duration_seconds` khỏi `Settings` và `.env.example` (server Qwen3-ASR đã tự kiểm soát giới hạn phiên 600s; `SettingsConfigDict(extra="ignore")` vẫn tương thích ngược với file `.env` cũ).
- Giữ nguyên các thông số cốt lõi của LLM, STT (`stt_connect_timeout = 10.0`, `stt_max_retries = 2`, `stt_finish_timeout = 5.0`), TTS, Smart Turn và `turn_max_audio_bytes = 256_000` (8s cho Smart Turn).

### 5.2 `backend/services.py` (~663 → ~430 dòng)
1. **Giữ nguyên hệ ngoại lệ mỏng:** `ServiceError` → `STTError`, `LLMError`, `TTSError` và bảng thông báo thân thiện `_STT_FRIENDLY_MESSAGES`.
2. **`STTClient` tinh gọn:**
   - `connect(session_id, turn_id)`: Giữ vòng lặp retry cơ bản (`stt_max_retries`) cho các mã lỗi tạm (`OVERLOADED`, `QUEUE_TIMEOUT`, `CONNECTION_CLOSED`) và lỗi mạng trong tổng thời gian `asyncio.timeout(settings.stt_connect_timeout)` (qua helper nhỏ `_connect_once` để độ phức tạp `< 10`).
   - `send_audio(pcm_bytes)`: Chỉ kiểm tra kết nối còn mở rồi `await self.websocket.send(pcm_bytes)`. Bỏ kiểm tra `created_at > 600s` và `len > 1 MiB` phía client.
   - `finish()`: Gửi `{"type": "finish"}`, chờ `self.is_done.wait()` với `stt_finish_timeout`, kiểm tra `error_payload` hoặc timeout nếu chưa có `final_text`, luôn `await self.close()` trong `finally`. Bỏ ma trận phân nhánh `disconnected_early` / `timed_out` rườm rà.
3. **`llm_stream(messages)`:** Giữ nguyên luồng gọi HTTP SSE qua connection pool `get_http_client()`.
4. **`tts_stream(text) -> AsyncIterator[tuple[bytes, int]]` (Quyết định của người thiết kế):**
   - Xóa class `_TTSAudioStream`, xóa `_validate_tts_stream_result` (`TTS_INVALID_AUDIO`, `TTS_EMPTY_AUDIO`) và xóa nhánh đệm byte `0x00` cuối stream.
   - Viết thành **một async generator trực tiếp** `async def tts_stream(text: str) -> AsyncIterator[tuple[bytes, int]]` yield `(pcm_chunk, sample_rate)`:
     - Tách WAV header ở đầu stream bằng hàm ngắn `_strip_wav_header(buf: bytearray) -> tuple[int | None, int]` (nếu bắt đầu bằng `RIFF`...`WAVE` thì duyệt tìm chunk `fmt ` lấy `sample_rate` và chunk `data` lấy vị trí bắt đầu PCM; nếu không phải `RIFF` thì coi là raw PCM với `settings.tts_sample_rate`).
     - Giữ biến `leftover: bytes` 1 byte giữa các lần nhận chunk TCP để đảm bảo mọi `pcm_chunk` yield ra đều chẵn byte (không làm lệch mẫu 16-bit gây rè tiếng).
5. **`SmartTurnDetector`:** Giữ nguyên logic chuẩn hóa 8 giây cuối và suy luận ONNX trên `ThreadPoolExecutor`.

### 5.3 `backend/voice.py` (~865 → ~480 dòng)
1. **Đơn giản hóa `TurnState`:**
   - Các trường giữ lại:
     - `turn_id: str`
     - `audio_queue: asyncio.Queue[bytes | None]` (hàng đợi FIFO không chặn; `handle_audio_frame` chỉ đẩy vào khi `qsize() < 300` ~ 30 giây audio để tránh phình RAM nếu mạng treo, quá ngưỡng thì bỏ qua frame thừa thay vì sinh mã lỗi riêng)
     - `stt_ready: bool = False` (bật `True` ngay khi `STTClient.connect()` thành công)
     - `finishing: bool = False` (đánh dấu đã gọi `finish_turn` để không đẩy sentinel `None` hai lần)
     - `has_speech: bool = False`, `is_vad_speaking: bool = False`
     - `started_at: float`, `last_speech_time: float = 0.0`, `last_partial_text: str = ""`
     - `turn_audio_buffer: deque[bytes]`, `turn_audio_bytes: int = 0` (đệm vòng 8s cho Smart Turn)
     - 3 tham chiếu task của pha nghe: `stt_task`, `smart_turn_task`, `no_speech_task`.
   - Xóa các trường/hàm cũ: `stt_client`, `stt_connecting`, `finish_requested`, `failed`, `pending_stt_audio`, `pending_stt_bytes`, `stt_forward_task`, `stt_connect_task`, `buffer_pending_stt`, `cancel_connect`.
2. **Đơn giản hóa quản lý Task và kiểm tra Turn trên `VoiceSession`:**
   - Chỉ giữ **một tập `active_tasks: set[asyncio.Task[Any]]`** duy nhất (xóa `response_tasks` và tham số `response_only`, vì mọi task chạy nền đều gắn với lượt hiện tại và đều cần hủy khi sang lượt mới, Barge-in hoặc hủy phiên).
   - `is_active_turn(turn_id: str | None) -> bool`: Một chữ ký duy nhất không cờ phụ (`allow_empty`, `not_error`, `require_turn_id` đều bỏ) — trả về `True` khi `not self.closed and self.state != VoiceState.ERROR and self.current_turn is not None and bool(turn_id) and turn_id == self.current_turn.turn_id`.
   - `_safe_send`: Chỉ bắt `(ConnectionError, WebSocketDisconnect, ConnectionClosed, OSError, RuntimeError)` để đánh dấu `self.closed = True` gọn gàng, bỏ đoạn ghép chuỗi tìm từ khóa lỗi.
3. **Luồng thẳng cho một lượt thoại (`_run_stt_turn` -> `_respond`):**
   - `start_turn()` & `interrupt_turn(turn_id)`: Cùng gọi `_open_listening_turn(emit_stop_playback=...)` dưới `turn_lock`:
     1. Tạo `new_turn = TurnState(...)`, hủy toàn bộ `active_tasks` cũ và dọn `old_turn`.
     2. Nếu là Barge-in (`emit_stop_playback=True` và có `old_turn_id`): gửi `playback.stop`.
     3. Chuyển `set_state(VoiceState.LISTENING, force=True)` và spawn `new_turn.stt_task = self._spawn_task(self._run_stt_turn(new_turn))`.
   - `handle_audio_frame(pcm_data)`:
     1. Bỏ qua nếu `closed`, `state != LISTENING`, không có `current_turn`, `turn.finishing`, hoặc `len(pcm_data) < 2` (cắt chẵn `pcm_data = pcm_data[:len(pcm_data) - (len(pcm_data) % 2)]` phòng hờ thay vì fail cả phiên với `INVALID_AUDIO_FORMAT`).
     2. Đệm vào `turn.buffer_audio(pcm_data)` cho Smart Turn (nếu model sẵn sàng) và đẩy vào `turn.audio_queue` (nếu `qsize() < 300`).
     3. Nếu `turn.stt_ready and self.is_silence_timeout()`: gọi `cancel_turn` (chưa nói gì sau 12s) hoặc `finish_turn` (đã nói và ngừng quá ngưỡng fallback).
   - `finish_turn(turn_id)`:
     1. Dưới `turn_lock`: kiểm tra `is_active_turn(turn_id)` và `state == LISTENING` và `not turn.finishing`.
     2. Đặt `turn.finishing = True`, hủy `smart_turn_task` + `no_speech_task`, chuyển `set_state(VoiceState.THINKING)`, và đặt `turn.audio_queue.put_nowait(None)`.
   - `_run_stt_turn(turn)` (luồng chính dễ đọc từ đầu đến cuối):
     1. `stt = await services.STTClient.connect(self.session_id, turn.turn_id)`.
     2. Nếu lượt vẫn đang ở `LISTENING` (`not turn.finishing`): đặt `turn.stt_ready = True`, `turn.started_at = time.monotonic()`, bật `forward_task` (`_forward_stt`) và `turn.no_speech_task`.
     3. Vòng lặp gửi audio: `while (chunk := await turn.audio_queue.get()) is not None: await stt.send_audio(chunk)`.
     4. Khi gặp `None` (người dùng/Smart Turn đã chốt lượt): hủy `forward_task`, gọi `final_text = await self._finish_stt(turn, stt)` (vẫn giữ fallback sang `turn.last_partial_text` nếu `STT_TIMEOUT` vì đây là cứu cánh thực tế giúp demo không bị đứt khi ASR trả `final` chậm).
     5. Gọi `await self._respond(turn.turn_id, final_text)`: phát `transcript.final`, nếu rỗng hoặc `is_filler` thì đọc câu nhắc ngắn qua `_speak_prompt`, ngược lại chạy `asyncio.TaskGroup` song song `_produce_llm` và `_stream_tts`.
     6. Khi `_stream_tts` gửi hết các câu: nếu chưa phát chunk nào (`state == THINKING`) thì về `IDLE`, nếu đang `SPEAKING` thì gửi `assistant.audio.done` (bỏ `play_cursor` và task `_fallback` chờ 0.8s).
     7. Trong `except`: bắt `ServiceError` / `Exception` gọi `_fail_turn`. Trong `finally`: hủy `forward_task` và đóng `stt` nếu còn mở.

### 5.4 `frontend/app.js` (~445 → ~330 dòng) (Quyết định của người thiết kế)
- Giảm bộ biến trạng thái điều khiển lượt:
  - Xóa 5 cờ chồng chéo: `discardedTurnId`, `interruptedTurnId`, `bargeInPending`, `turnStartPending`, `playbackBlocked`.
  - Thay bằng 2 biến rõ nghĩa:
    - `ignoredTurnId`: ID lượt vừa bị ngắt/hủy/thay thế để chặn dứt điểm mọi gói tin trễ của lượt cũ.
    - `waitingForListening`: `true` từ lúc gửi `turn.start` hoặc `turn.interrupt` cho tới khi nhận `voice.state` (`state === "listening"` hoặc `"error"`).
- Luồng nhận audio binary & lọc event trở nên trực tiếp:
  - Binary audio chunk: chỉ phát khi `pendingChunkMeta && pendingChunkMeta.turn_id === currentTurnId`. Khi `stopPlayback()` xóa `pendingChunkMeta = null` và `currentTurnId = null` (lúc Barge-in / Dừng), mọi chunk cũ tự động bị bỏ qua mà không cần `playbackBlocked`.
  - `onPcm` từ `audio.js`: cho phép gửi PCM lên WebSocket khi `expectingFlush` hoặc `(callActive && recording && (waitingForListening || (serverState === "listening" && !audio.isPlaying())))` — đảm bảo khi Barge-in (`recording = true`, `waitingForListening = true`) luồng mic vẫn gửi liên tục ngay lập tức sau 400 ms pre-roll, còn khi `turn.start` thông thường (`recording = false`, `waitingForListening = true`) mic chờ đúng `voice.state("listening")` mới bắt đầu stream.
- Lược bỏ mã `"STT_BUFFER_OVERFLOW"` khỏi `RETRYABLE_ERROR_CODES`.

### 5.5 `tests/test_backend.py` & Tài liệu (`README.md`, `docs/`)
- **Unit tests:** Xóa các bài test phục vụ riêng cho các nhánh ngoại lệ hiếm đã bỏ (byte lẻ `INVALID_AUDIO_FORMAT`, `STT_BUFFER_OVERFLOW`, `finish_requested` kép, `_fallback` timer sau `audio.done`, `TTS_EMPTY_AUDIO`/`TTS_INVALID_AUDIO` đệm byte lẻ WAV, `AUDIO_TOO_LONG`/`AUDIO_FRAME_TOO_LARGE` phía client, race `_fail_turn` đồng thời...). Giữ và cập nhật gọn bộ test cho toàn bộ tính năng chính:
  1. Chuẩn hóa văn bản tiếng Việt, lọc Markdown, lọc từ đệm `is_filler` & tách câu `TTSStreamer`.
  2. `STTClient` (connect/retry/timeout, stream partial/vad, finish/fallback partial), `llm_stream`, `tts_stream` (bóc WAV header + giữ chẵn byte), `SmartTurnDetector`.
  3. Vòng đời `VoiceSession`: `turn.start` → `LISTENING` → VAD + Smart Turn (ngập ngừng giữ lượt vs dứt câu tự `finish_turn`) → LLM/TTS dual-channel streaming → `playback.done` → `IDLE`, timeout im lặng `no_speech`, xử lý Barge-in (`turn.interrupt` hủy LLM/TTS cũ, giữ `history` trước đó, nhận đủ pre-roll qua `audio_queue`), và `session.cancel`.
- **Tài liệu:** Cập nhật `README.md`, `docs/01_architecture.md`, `docs/02_voice_flow.md`, `docs/03_api_protocol.md` cho khớp với kiến trúc 1 `audio_queue` mới và bảng biến môi trường đã rút gọn.

---

## 6. Phần để ngỏ cho người lập kế hoạch / triển khai (Left to the Builder)

- Tên các hàm helper nội bộ nhỏ để giữ mỗi hàm dưới ngưỡng `ruff C901 <= 10` (ví dụ tách hàm xử lý exception trong `_run_pipeline` hoặc helper nhỏ trong `_strip_wav_header`).
- Cách chia nhóm và đặt tên các test trong `tests/test_backend.py` miễn bao phủ đầy đủ các luồng ở mục 5.5 và chạy nhanh, ổn định.
