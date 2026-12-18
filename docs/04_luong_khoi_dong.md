# 04 — Từ lúc khởi động đến khi nghe bot trả lời

Tài liệu này giúp bạn lần theo toàn bộ đường đi của mã nguồn từ lúc gõ lệnh chạy server cho tới khi bạn hỏi một câu — ví dụ **“Tôi tra cứu bưu gửi ở đâu?”** — và nghe bot trả lời rồi tự động lắng nghe lượt tiếp theo.

> **Cách dùng tài liệu khi đọc mã**
>
> - Trong VS Code, nhấn `Ctrl+P`, gõ tên file kèm số dòng (ví dụ `frontend/app.js:411`) để nhảy thẳng tới vị trí cần xem, hoặc bấm trực tiếp các liên kết trong bài.
> - Khi thấy `ws.send(...)` ở một đầu, hãy nhìn sang hàm nhận ở đầu kia (`websocket.receive()` ở backend hoặc `onMessage()` ở trình duyệt).
> - Khi thấy `_spawn_task(...)` hoặc `asyncio.TaskGroup`, công việc đó chạy **song song ở nền**, không chặn hàm hiện tại.

---

## 0. Bốn khái niệm cần nắm trước khi đọc mã

Nếu nắm 4 ý sau, bạn sẽ đọc toàn bộ luồng phía dưới rất nhanh mà không bị rối:

1. **Phiên (`VoiceSession`) và Lượt (`TurnState`):**
   - **Mở trang web** = tạo 1 **phiên** (1 kết nối WebSocket `/ws/voice` với `session_id` riêng, giữ lịch sử hỏi đáp trong RAM).
   - **Mỗi lần bạn hỏi – bot đáp** = tạo 1 **lượt** (1 `TurnState` với `turn_id` mới) bên trong phiên đó. Nhiều lượt dùng chung 1 kết nối WebSocket trình duyệt ↔ backend.
2. **Hai kết nối WebSocket khác nhau:**
   - **Trình duyệt ↔ Backend (`/ws/voice`):** mở 1 lần khi tải trang và giữ xuyên suốt nhiều lượt.
   - **Backend ↔ Dịch vụ STT (Qwen3-ASR):** mở mới cho từng lượt nói, nhận xong chữ cuối (`final`) thì đóng ngay để không giữ slot khi bot đang nói.
3. **Hai hàng đợi khác nhau trong `backend/voice.py`:**
   - `turn.audio_queue`: chứa **gói âm thanh PCM từ micro** chờ gửi sang dịch vụ STT.
   - `queue` (trong `_run_pipeline`): chứa **từng câu văn bản** từ LLM chờ gửi sang dịch vụ đọc giọng nói (TTS).
4. **Năm trạng thái của phiên (`VoiceState`):**
   - `idle` (rảnh) → `listening` (đang nghe micro) → `thinking` (đã chốt câu, đang chờ STT chốt chữ & LLM trả lời) → `speaking` (đang phát giọng bot) → quay lại `idle`. Nếu có lỗi nghiêm trọng thì chuyển sang `error`. Backend là nơi quyết định trạng thái và báo về trình duyệt qua sự kiện `voice.state`.

### Bản đồ tổng quan 1 vòng hỏi – đáp

```mermaid
flowchart TD
    S1["1. Khởi động Backend\nmain.py -> lifespan() nạp Smart Turn -> chờ kết nối"]
    S2["2. Mở trang Web (tạo Session)\nindex.html -> audio.js -> app.js -> connect() -> /ws/voice\nBackend tạo VoiceSession (state: idle)"]
    S3["3. Bấm 'Bắt đầu nói' (tạo Turn mới)\naudio.ensureReady() mở Mic + AEC + Silero VAD\nClient gửi turn.start -> Backend mở TurnState (state: listening)"]
    S4["4. Bạn nói (Stream âm thanh)\nMic -> PCM 16 kHz -> turn.audio_queue -> STTClient\nSTT trả chữ tạm -> hiện dần trong ô 'Bạn'"]
    S5["5. Chốt câu hỏi\nBấm 'Gửi' / Smart Turn / Im lặng lâu\nfinish_turn() -> state: thinking -> stt.finish() -> transcript.final"]
    S6["6. Bot trả lời song song (TaskGroup)\nLLM sinh chữ -> hiện ô 'Bot' + tách câu -> TTS đọc từng câu\nCó âm thanh đầu -> state: speaking"]
    S7["7. Phát loa & Nghe lượt kế tiếp\nClient phát PCM qua audio.playPcm() -> hết loa gửi playback.done\nBackend về idle -> sau 600 ms client tự gửi turn.start mới"]

    S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7
    S7 -. "Cùng Session, turn_id mới" .-> S4
```

---

## 1. Khởi động Backend và nơi phục vụ Frontend

### Chạy cục bộ (Local)

Theo [README.md:224–256](../README.md#L224-L256), bạn mở **2 cửa sổ terminal** tại thư mục gốc dự án — một chạy server Python (cổng `8000`), một phục vụ file HTML/JS tĩnh của giao diện (cổng `3000`):

```powershell
# Terminal 1: Backend API + WebSocket Gateway
uv run uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

```powershell
# Terminal 2: Phục vụ thư mục frontend tĩnh
uv run python -m http.server 3000 --bind 127.0.0.1 --directory frontend
```

### Bên trong Backend chạy theo thứ tự nào?

Khi Uvicorn chạy `backend.main:app`, Python đi qua **3 giai đoạn** rõ rệt:

#### Giai đoạn A — Nạp module (Import time, chạy từ trên xuống)

1. **Nạp chuỗi cấu hình:** [main.py:15–17](../backend/main.py#L15-L17) nhập `services`, `settings`, `VoiceSession`. Đến lượt [services.py:31](../backend/services.py#L31) cũng dùng `settings` từ `backend/config.py`.
2. **Đọc cấu hình và system prompt:** [config.py:102–107](../backend/config.py#L102-L107) gọi `settings = get_settings()` để khởi tạo đối tượng `Settings` (chỉ đọc 1 lần nhờ `@lru_cache`).
   - Thứ tự ưu tiên cấu hình ([config.py:25](../backend/config.py#L25)): **biến môi trường hệ thống** > `backend/.env` > `.env` ở thư mục gốc > giá trị mặc định.
   - Nếu chưa đặt `LLM_SYSTEM_PROMPT`, hàm [`_load_default_prompt()`](../backend/config.py#L88-L95) tự động đọc nội dung file [backend/prompt.txt](../backend/prompt.txt).
3. **Tạo sẵn bộ phát hiện dứt câu (chưa nạp model):** [services.py:656](../backend/services.py#L656) khởi tạo biến dùng chung `smart_turn_detector = SmartTurnDetector()`. Lúc này mới tạo đối tượng và `ThreadPoolExecutor` (2 luồng), **chưa** nạp file ONNX nặng vào RAM.
4. **Tạo ứng dụng FastAPI và đăng ký đường dẫn:** [main.py:39–47](../backend/main.py#L39-L47) và [main.py:69–70](../backend/main.py#L69-L70) tạo `app = FastAPI(lifespan=lifespan)` và đăng ký 2 endpoint:
   - `GET /health`: kiểm tra server sống và model Smart Turn đã sẵn sàng chưa.
   - `WebSocket /ws/voice`: điểm nhận kết nối thoại từ trình duyệt.

#### Giai đoạn B — Khởi động ứng dụng (Startup — phần trước `yield` trong `lifespan`)

- **Bước 5 — Nạp model Smart Turn ONNX:** Trước khi mở cổng nhận kết nối, FastAPI chạy [`lifespan()` ở main.py:29–36](../backend/main.py#L29-L36).
  - Dòng 32 gọi `await asyncio.to_thread(services.smart_turn_detector.load_model)` để nạp file `models/smart-turn-v3.2-cpu.onnx` và `WhisperFeatureExtractor` ([services.py:580–602](../backend/services.py#L580-L602)) trên một luồng riêng.
  - Khi chạy tới `yield` (dòng 33), server bắt đầu nhận kết nối.

#### Giai đoạn C — Tắt server (Shutdown — phần sau `yield`)

- **Bước 6 — Giải phóng tài nguyên:** Khi bạn nhấn `Ctrl+C` hoặc dừng container, phần sau `yield` ([main.py:34–36](../backend/main.py#L34-L36)) gọi `smart_turn_detector.shutdown()` để đóng thread pool và `await services.close_http_client()` để đóng pool kết nối HTTP tới LLM/TTS.

### So sánh 3 cách khởi chạy

| Cách chạy | Điểm đi vào mã nguồn | Ghi chú quan trọng |
| --- | --- | --- |
| `uv run uvicorn backend.main:app ...` | Uvicorn nạp trực tiếp `backend.main` và lấy biến `app`. | Khối `if __name__ == "__main__"` ở [main.py:100–109](../backend/main.py#L100-L109) **không** chạy. |
| `python -m backend.main` | Python chạy [main.py:100–109](../backend/main.py#L100-L109) → gọi `uvicorn.run("backend.main:app", ...)` dùng `APP_HOST`, `APP_PORT`, `APP_RELOAD` từ cấu hình. | Sau đó Uvicorn vẫn nạp lại `backend.main:app` như bình thường. |
| `docker compose up --build` | [Dockerfile:31](../Dockerfile#L31) chạy `python -m backend.main`. [docker-compose.yml:19–36](../docker-compose.yml#L19-L36) kiểm tra `GET /health` thành công rồi mới bật container Nginx (`frontend`). | [`health_check()`](../backend/main.py#L42-L47) trả HTTP 200 kèm cờ `smart_turn_ready`. Nếu thiếu file model ONNX, server vẫn chạy bình thường và tự chuyển sang cơ chế chốt câu bằng thời gian im lặng (`1,5` giây). |

---

## 2. Mở trang web — Khởi tạo một Phiên (`VoiceSession`)

**Góc nhìn người dùng:** Bạn mở `http://127.0.0.1:3000`. Chỉ sau tích tắc, góc trên bên phải chuyển từ **Đang kết nối...** sang **Đã kết nối**, trạng thái hiện **Rảnh**. Lúc này **micro chưa mở** và **chưa có lượt thoại nào**.

### Diễn biến từng bước khi mở trang

1. **[Trình duyệt] Nạp HTML và 3 file JavaScript theo đúng thứ tự:**
   [frontend/index.html:56–58](../frontend/index.html#L56-L58) nạp lần lượt:

   - `vendor/ort.wasm.min.js`: thư viện ONNX Runtime (WASM) để chạy Silero VAD ngay trên trình duyệt.
   - `audio.js`: đóng gói toàn bộ xử lý micro, lọc âm, phát loa và phát hiện ngắt lời, gắn hàm [`createVoiceAudio`](../frontend/audio.js#L740) vào `window`.
   - `app.js`: điều khiển giao diện, nút bấm và WebSocket.
2. **[Trình duyệt] Tạo bộ điều khiển âm thanh (chưa xin quyền micro):**
   [app.js:81–95](../frontend/app.js#L81-L95) gọi `window.createVoiceAudio(...)` và truyền 4 hàm callback vào `audio.js`:

   - `canBargeIn`: hỏi xem lúc này có được phép ngắt lời bot không.
   - `onPlaybackChange`: báo khi loa bắt đầu hoặc phát xong âm thanh.
   - `onBargeIn`: báo khi phát hiện người dùng nói đè lên bot.
   - `onPcm`: nhận từng khung âm thanh 100 ms từ micro để gửi lên server.

   > **Vì sao chưa mở micro ở đây?** Trình duyệt chặn tự động mở `AudioContext` và xin quyền micro khi người dùng chưa bấm nút. Mọi việc mở âm thanh được hoãn tới bước bấm **Bắt đầu nói**.
   >
3. **[Trình duyệt] Mở kết nối WebSocket tới Backend:**
   Dòng cuối [app.js:411](../frontend/app.js#L411) gọi [`connect()`](../frontend/app.js#L132-L179) *(lưu ý phân biệt: dòng 132 là nơi định nghĩa hàm, dòng 411 mới là nơi gọi hàm)*.

   - `connect()` gọi [`resolveWsUrl()`](../frontend/app.js#L104-L116) để suy ra địa chỉ WebSocket: ưu tiên `window.VOICEBOT_WS_URL` nếu có; trên HTTPS dùng `wss://${location.host}/ws/voice` (và trên HTTP không phải loopback dùng `ws://${location.host}/ws/voice`); riêng lúc chạy local HTTP trên `localhost`/`127.0.0.1`/`[::1]` ở cổng khác `8000` (như `:3000`) thì tự trỏ về `ws://${hostName}:8000/ws/voice`.
   - Tạo `ws = new WebSocket(url)` với `ws.binaryType = "arraybuffer"` ([app.js:154–155](../frontend/app.js#L154-L155)) và gắn hàm nhận [`ws.onmessage = onMessage`](../frontend/app.js#L178).
4. **[Backend] Chấp nhận kết nối và tạo `VoiceSession`:**
   FastAPI gọi [`websocket_voice_endpoint()` ở main.py:69–97](../backend/main.py#L69-L97):

   - Gọi `await websocket.accept()` (dòng 71).
   - Tạo 2 hàm gửi `send_json` và `send_binary` rồi khởi tạo [`VoiceSession`](../backend/voice.py#L145-L160) với `session_id` ngẫu nhiên (`session_xxxxxxxx`), `state = VoiceState.IDLE`, `history = []`, `current_turn = None` (dòng 79–83).
   - Đi vào vòng lặp chờ tin nhắn ([main.py:86–90](../backend/main.py#L86-L90)): `while not session.closed: message = await websocket.receive()`.
5. **[Trình duyệt] Xác nhận kết nối thành công:**
   [`ws.onopen`](../frontend/app.js#L161-L167) chạy, hiện nhãn **Đã kết nối** và gọi `refreshState()` để hiện trạng thái **Rảnh**. Phiên đã sẵn sàng!

---

## 3. Bấm “Bắt đầu nói” — Chuẩn bị âm thanh & Mở lượt đầu tiên

**Góc nhìn người dùng:** Bạn bấm **Bắt đầu nói**. Lần đầu tiên trình duyệt sẽ hỏi quyền dùng micro. Khi bạn đồng ý, trạng thái chuyển sang **Đang nghe...** và nút **Gửi** sáng lên.

Bước này gồm **2 pha nối tiếp nhau**: chuẩn bị hệ thống âm thanh tại trình duyệt, rồi gửi lệnh mở lượt lên backend.

### Pha 3A — Trình duyệt chuẩn bị đường ống âm thanh (`audio.ensureReady()`)

[`btnTalk.onclick`](../frontend/app.js#L365-L384) kiểm tra WebSocket đang mở, khóa tạm nút bấm, rồi chờ [`audio.ensureReady()` ở audio.js:584–656](../frontend/audio.js#L584-L656) hoàn tất 4 việc:

1. **Khởi tạo `AudioContext`:** Tạo (hoặc `resume()`) bối cảnh âm thanh Web Audio ([audio.js:585–586](../frontend/audio.js#L585-L586)).
2. **Chạy song song (`Promise.all`) 2 bước chuẩn bị nền ([audio.js:587–592](../frontend/audio.js#L587-L592)):**
   - [`setupAecLoopback()`](../frontend/audio.js#L467-L547): dựng một cặp kết nối WebRTC nội bộ (`pc1 ↔ pc2`) để âm thanh loa bot đi qua phần tử `<audio>` của WebRTC. Mục đích là kích hoạt bộ khử vọng phần cứng (AEC3) của trình duyệt để tiếng loa bot không dội lại micro. Nếu quá 1,5 giây hoặc lỗi, hệ thống tự fallback ra `audioCtx.destination`.
   - [`sileroVad.ensureLoaded()`](../frontend/audio.js#L183-L191): nạp mô hình `vendor/silero_vad.onnx` vào `onnxruntime-web` (WASM) để phát hiện lúc bạn nói chen (Barge-in). Nếu nạp lỗi, hệ thống chỉ ghi cảnh báo và tạm tắt Barge-in chứ không chặn thu âm.
3. **Xin quyền micro và gắn bộ lọc âm ([audio.js:597–621](../frontend/audio.js#L597-L621)):**
   - Gọi `getUserMedia` với `channelCount: 1`, `echoCancellation: true`, `noiseSuppression: true`, `autoGainControl: false`.
   - Đưa tiếng micro qua chuỗi lọc: **Highpass `85 Hz`** (lọc tiếng ù/gió trầm) → **Butterworth Lowpass bậc 4 ở `7200 Hz`** (`lp1` + `lp2`, chống nhiễu răng cưa trước khi hạ xuống 16 kHz).
4. **Nạp và nối dây `AudioWorklet` (`MicProcessor`) ([audio.js:623–651](../frontend/audio.js#L623-L651)):**
   - [`registerMicWorklet()`](../frontend/audio.js#L572-L582) tạo `Blob URL` từ mã nguồn `MIC_WORKLET_SOURCE` ngay trong `audio.js` và nạp vào luồng xử lý âm thanh riêng của trình duyệt.
   - `processorNode` được nối **2 đầu vào**:
     - **Input 0:** tiếng micro đã lọc (từ `lp2`).
     - **Input 1:** tiếng loa bot (từ `ttsGain`), để `MicProcessor` đo được lúc nào bot đang phát to hay nhỏ nhằm chống ngắt lời nhầm.
   - Đầu ra của `processorNode` nối qua một node `mute` (gain = `0`) tới `destination` để giữ luồng AudioWorklet chạy liên tục mà không phát ngược giọng bạn ra loa.

### Pha 3B — Bắt tay mở lượt giữa Trình duyệt và Backend

| Bước | Bên thực hiện | Điều gì xảy ra trong mã nguồn |
| --- | --- | --- |
| 1 | **Trình duyệt** | `ensureReady()` xong, [`btnTalk.onclick`](../frontend/app.js#L382-L383) bật `callActive = true`, gọi [`startListeningTurn()`](../frontend/app.js#L360-L363) → [`openTurnWithPreRoll()`](../frontend/app.js#L293-L304). Hàm này đặt `waitingForListening = true`, `recording = false` (lượt đầu chưa có pre-roll) và gửi JSON `{"type": "turn.start"}` qua [`sendJson()`](../frontend/app.js#L97-L102). |
| 2 | **Backend (`main.py`)** | Vòng lặp `websocket.receive()` nhận chuỗi text ([main.py:87–90](../backend/main.py#L87-L90)) → [`_handle_ws_message()`](../backend/main.py#L50-L64) giải mã `json.loads()` → chuyển cho `session.handle_event(payload)`. |
| 3 | **Backend (`voice.py`)** | [`handle_event()`](../backend/voice.py#L783-L786) gặp `turn.start` → gọi [`start_turn()`](../backend/voice.py#L738-L741) (giữ `turn_lock` để tránh đụng độ sự kiện) → [`_open_listening_turn()`](../backend/voice.py#L726-L736). |
| 4 | **Backend (`voice.py`)** | `_open_listening_turn()` tạo `TurnState` với `turn_id` mới (`turn_xxxxxxxx`), gọi [`_replace_turn()`](../backend/voice.py#L242-L249) dọn lượt cũ (nếu có), gọi [`set_state(VoiceState.LISTENING, force=True)`](../backend/voice.py#L216-L223) để gửi ngay `voice.state` (`listening`, `turn_id`) về trình duyệt, rồi **chạy nền** [`_run_stt_turn(new_turn)`](../backend/voice.py#L529-L566). |
| 5 | **Trình duyệt** | [`onMessage()`](../frontend/app.js#L210-L213) nhận `voice.state` → [`handleVoiceState()`](../frontend/app.js#L257-L283) lưu `currentTurnId`, tắt `waitingForListening`, bật `recording = true` và cập nhật nút **Gửi** sáng lên. Từ giây phút này, tiếng micro bắt đầu được gửi lên server. |

> **Tại sao bạn có thể nói ngay dù Backend vẫn đang kết nối dịch vụ STT?**
> Backend gửi `voice.state = "listening"` **trước khi** `STTClient.connect()` hoàn tất. Những khung âm thanh đầu tiên bạn nói sẽ xếp hàng theo thứ tự FIFO trong `turn.audio_queue`. Ngay khi Qwen3-ASR trả `ready`, `_run_stt_turn()` sẽ xả hết các gói đang chờ lên STT nên bạn **không bị nuốt âm tiết đầu câu**.

---

## 4. Khi bạn nói — Đường đi của âm thanh và chữ hiện dần

**Góc nhìn người dùng:** Bạn nói **“Tôi tra cứu bưu gửi ở đâu?”**. Ngay khi bạn mới nói được nửa câu, ô **Bạn** đã hiện dần *"Tôi tra cứu"*, rồi cập nhật tiếp thành cả câu.

### Đường đi của một khung âm thanh micro

```mermaid
flowchart LR
    subgraph FE["Trình duyệt (frontend/)"]
        M["MicProcessor.process()\nResample -> 16 kHz\n512 mẫu (32 ms) + refRms"]
        A["appendToStream()\nFloat32 -> Int16\nLưu pre-roll 416 ms\nGom 1600 mẫu (100 ms = 3200 B)"]
        V["Silero VAD v5\nGiữ nóng trạng thái LSTM"]
        W["app.js: onPcm()\nws.send(pcm) (Binary)"]
        M --> A --> W
        M --> V
    end

    subgraph BE["Backend (backend/)"]
        GW["main.py\n_handle_ws_message()\nnhánh bytes"]
        HF["voice.py\nhandle_audio_frame()\nĐệm 8s Smart Turn\n+ Xếp turn.audio_queue"]
        RT["voice.py\n_run_stt_turn()\nĐọc tuần tự audio_queue"]
        SC["services.py\nSTTClient.send_audio()"]
        GW --> HF --> RT --> SC
    end

    STT["Dịch vụ STT\nQwen3-ASR\n(WebSocket riêng của lượt)"]

    W -- "WebSocket #1\n/ws/voice" --> GW
    SC -- "WebSocket #2\nMở riêng cho Turn" --> STT
```

### Chi tiết từng chặng

1. **Thu & chia khung 32 ms trên luồng Audio (`audio.js`):**

   - [`MicProcessor.process()`](../frontend/audio.js#L93-L118) chạy liên tục. Nó hạ tần số lấy mẫu (resample tuyến tính) từ tần số phần cứng (thường 48 kHz) về `16 kHz`, đồng thời tính mức âm lượng trung bình của loa bot (`refRms`) ở Input 1.
   - Cứ đủ **512 mẫu (`32 ms`)**, [`_emitFrame()`](../frontend/audio.js#L84-L92) gửi mảng `Float32Array` kèm `refRms` về luồng chính qua `postMessage()`.
2. **Gom khung 100 ms & nạp bộ đệm vòng (`audio.js` → `app.js`):**

   - [`processorNode.port.onmessage`](../frontend/audio.js#L634-L642) đưa mỗi khung 32 ms đi theo 2 nhánh:
     - [`appendToStream()`](../frontend/audio.js#L416-L431): chuyển `Float32` → `Int16` (`PCM16LE`), ghi vào vòng đệm **pre-roll 416 ms** (`6656` mẫu = 13 khung) để phòng trường hợp ngắt lời hoặc chuyển lượt, đồng thời gom đủ **1.600 mẫu (`100 ms` = `3.200 byte`)** thì gọi `onPcm(pcm)`.
     - [`enqueueVadFrame()`](../frontend/audio.js#L461-L465): đẩy sang Silero VAD v5. Khi đang `listening`, `canBargeIn()` trả `false` nên VAD chỉ chạy để giữ nóng trạng thái LSTM chứ không kích hoạt ngắt lời.
   - [`onPcm` trong app.js:89–94](../frontend/app.js#L89-L94) kiểm tra WebSocket đang mở và đúng điều kiện gửi (`callActive && recording && serverState === "listening" && !audio.isPlaying()`, hoặc đang nối đuôi pre-roll lúc Barge-in / đang `flush` cuối câu) rồi gửi thẳng gói nhị phân `ws.send(pcm)`.
3. **Backend kiểm tra, đệm cho Smart Turn và xếp hàng đợi (`main.py` → `voice.py`):**

   - [main.py:65–66](../backend/main.py#L65-L66) nhận nhánh `bytes` và chuyển cho [`handle_audio_frame()` ở voice.py:682–723](../backend/voice.py#L682-L723).
   - Hàm này kiểm tra phiên đang ở `LISTENING`, chưa `finishing`, căn chẵn 2 byte (`even_len = len(pcm_data) & ~1`), kiểm tra không vượt quá **1 MiB/frame** (`MAX_AUDIO_FRAME_BYTES`) và tổng hàng đợi không vượt **960 KB** (`MAX_AUDIO_QUEUE_BYTES`, ~30 giây).
   - Nếu Smart Turn sẵn sàng, lưu bản sao vào cửa sổ trượt tối đa ~8 giây ([`turn.buffer_audio(pcm)`](../backend/voice.py#L100-L105), mặc định `256.000` byte).
   - Đẩy gói vào cuối hàng đợi: `turn.audio_queue.put_nowait(pcm)`.
4. **Task nền kết nối STT và xả hàng đợi (`voice.py` → `services.py`):**

   - Task [`_run_stt_turn()`](../backend/voice.py#L529-L555) (đã spawn từ bước mở lượt) gọi [`STTClient.connect()`](../backend/services.py#L284-L316) (có cơ chế retry tối đa 2 lần với backoff `0,5s → 1,0s` trong tổng ngân sách `10s`).
   - [`_connect_once()`](../backend/services.py#L245-L281) mở WebSocket thứ hai tới Qwen3-ASR, chạy nền [`_recv_loop()`](../backend/services.py#L183-L215), gửi gói JSON `{"type": "start", "sample_rate": 16000, "encoding": "pcm_s16le", "vad": "silero", ...}` và chờ server STT báo `ready`.
   - Khi nhận `ready`: đặt `turn.stt_ready = True`, bật thêm 2 task nền:
     - [`_forward_stt()`](../backend/voice.py#L659-L667): lắng nghe chữ tạm (`partial`) và tín hiệu giọng nói (`vad`) từ STT.
     - [`_watch_no_speech_timeout()`](../backend/voice.py#L602-L616): đếm ngược `12` giây phòng trường hợp mở mic mà không nói gì.
   - Sau đó vòng lặp `while (chunk := await turn.audio_queue.get()) is not None:` ([voice.py:542–546](../backend/voice.py#L542-L546)) rút từng gói PCM theo đúng thứ tự FIFO và gửi đi bằng [`stt.send_audio(chunk)`](../backend/services.py#L318-L326).

### Chữ hiện dần trong ô “Bạn” như thế nào?

1. Khi nhận dạng được một đoạn, Qwen3-ASR gửi JSON `{"type": "partial", "text": "Tôi tra cứu"}` qua WebSocket #2.
2. [`STTClient._recv_loop()`](../backend/services.py#L183-L197) → [`_handle_message()`](../backend/services.py#L155-L171) bỏ gói đó vào `stt.event_queue`.
3. [`_forward_stt()`](../backend/voice.py#L659-L667) đọc `stt.events()` → gọi [`_handle_stt_event()`](../backend/voice.py#L638-L649):
   - Lưu lại `turn.last_partial_text = text` (dùng làm dự phòng nếu lúc chốt câu bị timeout).
   - Nếu `text` khác rỗng: đánh dấu `turn.has_speech = True`, cập nhật `last_speech_time`, và **hủy `no_speech_task`** (vì bạn đã bắt đầu nói).
   - Gửi `transcript.partial` qua WebSocket #1 về trình duyệt.
4. [`onMessage()` ở app.js:214–216](../frontend/app.js#L214-L216) gán `youBox.textContent = m.text || ""` — **thay thế toàn bộ nội dung** (không nối chuỗi, vì `partial` của STT là văn bản cộng dồn).

---

## 5. Chốt lượt nói — Chuyển từ “Đang nghe” sang “Đang suy nghĩ”

**Góc nhìn người dùng:** Bạn dứt câu (hoặc bấm nút **Gửi**). Trạng thái chuyển sang **Đang suy nghĩ...**, ô **Bạn** chốt câu hoàn chỉnh *“Tôi tra cứu bưu gửi ở đâu?”*, còn ô **Bot** hiện dòng mờ *“Đang nhận phản hồi...”*.

### Bốn tình huống kết thúc pha nghe

```mermaid
flowchart TD
    L["Đang ở pha LISTENING"]

    P1["1. Người dùng bấm 'Gửi'\napp.js: audio.flush() -> turn.finish"]
    P2["2. Tự nhận biết dứt câu\nSTT gửi vad: speech_ended\n-> Smart Turn chấm điểm 0.3s / 1.0s / 2.0s\n-> prob >= 0.70"]
    P3["3. Đã nói rồi im lặng quá lâu\nhandle_audio_frame() kiểm tra is_silence_timeout()\n(5.0s có Smart Turn / 1.5s không có)"]
    P4["4. Từ đầu không nói gì >= 12s\n_watch_no_speech_timeout()"]

    FT["finish_turn()\nfinishing = True -> state = THINKING\nĐẩy sentinel None vào turn.audio_queue"]
    CT["cancel_turn()\nHủy lượt -> state = IDLE\n(Không gọi LLM)"]

    L --> P1 --> FT
    L --> P2 --> FT
    L --> P3 --> FT
    L --> P4 --> CT
```

Chi tiết từng đường dẫn:

1. **Bấm nút “Gửi” (chủ động):**
   [`btnFinish.onclick`](../frontend/app.js#L386-L395) tắt `recording`, gọi [`audio.flush()`](../frontend/audio.js#L387-L414) để yêu cầu `MicProcessor` đẩy nốt vài chục mili-giây âm thanh lẻ cuối câu (có timer dự phòng `500 ms`), rồi mới gửi `{"type": "turn.finish", "turn_id": ...}` → [`handle_event()`](../backend/voice.py#L789-L790) → `finish_turn()`.
2. **Tự động phát hiện dứt câu (Silero VAD ở STT + Smart Turn v3.2 ở Backend):**
   - Khi bạn đang nói, STT gửi `vad: speech_started` → [`_handle_vad()`](../backend/voice.py#L618-L625) đặt `is_vad_speaking = True`, `has_speech = True` và hủy các watcher chờ chốt câu.
   - Khi bạn ngừng nói, STT gửi `vad: speech_ended` → [`_handle_vad()`](../backend/voice.py#L626-L636) đặt `is_vad_speaking = False` và chạy nền [`_run_smart_turn()`](../backend/voice.py#L568-L600).
   - `_run_smart_turn()` kiểm tra theo **3 mốc giãn dần**: sau `0,3s`, sau thêm `0,7s` (tổng `1,0s`) và sau thêm `1,0s` (tổng `2,0s`). Ở mỗi mốc, nó lấy tối đa 8 giây âm thanh cuối qua `turn.get_audio()`, chạy [`smart_turn_detector.predict()`](../backend/services.py#L632-L649) (timeout `3,0s`). Nếu xác suất `prob >= 0,70` và bạn chưa nói tiếp → gọi `finish_turn()`.
3. **Dự phòng im lặng sau khi đã nói (`is_silence_timeout()`):**
   Mỗi khi nhận thêm khung âm thanh, [`handle_audio_frame()`](../backend/voice.py#L722-L723) kiểm tra [`is_silence_timeout()`](../backend/voice.py#L669-L680). Nếu đã có tiếng nói (`has_speech`) mà im lặng quá `5,0s` (khi có Smart Turn) hoặc `1,5s` (khi không nạp được model Smart Turn) thì tự chốt lượt. *(Nếu STT bị kẹt cờ `is_vad_speaking = True` không gửi `speech_ended`, ngưỡng tự nới lên `max(8.0, base * 2)` giây để tránh treo).*
4. **Không nói gì từ đầu (`_watch_no_speech_timeout()`):**
   Nếu sau `12,0s` từ lúc `stt_ready` mà vẫn `has_speech == False`, [`_watch_no_speech_timeout()`](../backend/voice.py#L602-L614) gọi [`cancel_turn()`](../backend/voice.py#L766-L776) đưa phiên về `IDLE` (không gọi LLM). Trình duyệt thấy chuyển `listening → idle` sẽ gọi `teardownCallState()` tắt cuộc gọi ([app.js:278–280](../frontend/app.js#L278-L280)).

### Điểm dễ bị lạc khi đọc code: `finish_turn()` không gọi LLM trực tiếp

Nếu bạn đọc [`finish_turn()` ở voice.py:751–764](../backend/voice.py#L751-L764), bạn sẽ thấy hàm kết thúc rất sớm và không hề gọi LLM. Lý do là luồng dữ liệu được dẫn tiếp qua **dấu hiệu kết thúc `None` (sentinel)** trên `turn.audio_queue`:

1. **`finish_turn()` chỉ đóng van thu âm ([voice.py:761–764](../backend/voice.py#L761-L764)):**
   - Đặt `turn.finishing = True` (từ đây `handle_audio_frame` bỏ qua mọi gói micro đến thêm).
   - Hủy các watcher (`smart_turn_task`, `no_speech_task`).
   - Gọi `set_state(VoiceState.THINKING)` → trình duyệt nhận `voice.state("thinking")` và tắt `recording`.
   - Thả `None` vào cuối `turn.audio_queue`.
2. **`_run_stt_turn()` xả nốt âm thanh rồi chốt văn bản ([voice.py:542–555](../backend/voice.py#L542-L555)):**
   - Vòng `while` gửi hết tất cả khung PCM đứng trước `None` lên STT. Khi rút trúng `None`, vòng lặp thoát sạch sẽ.
   - Dừng `_forward_stt`, gọi [`_finish_stt()`](../backend/voice.py#L498-L511) → [`stt.finish()`](../backend/services.py#L335-L362) gửi `{"type": "finish"}`, chờ tối đa `5,0s` lấy `final_text` rồi **đóng kết nối WebSocket STT**.
   - *Cơ chế cứu hộ:* nếu STT trả rỗng hoặc bị `STT_TIMEOUT` nhưng trước đó đã nhận được `last_partial_text`, `_finish_stt()` lấy ngay bản nhận dạng tạm gần nhất đó.
3. **`_respond()` chốt câu hỏi và rẽ 3 nhánh ([voice.py:513–526](../backend/voice.py#L513-L526)):**
   - Gửi `transcript.final` về trình duyệt để chốt ô **Bạn**.
   - Nếu `final_text` **rỗng** → gọi [`_speak_prompt()`](../backend/voice.py#L471-L480) đọc *"Tôi chưa nghe rõ, bạn vui lòng nói lại nhé."* (không gọi LLM, không lưu lịch sử).
   - Nếu chỉ là **từ đệm** qua [`is_filler()`](../backend/text_processing.py#L25-L27) (như *"ừm"*, *"ờm"*, *"à"*) → gọi `_speak_prompt()` đọc *"Tôi đang lắng nghe, bạn hãy nói rõ câu hỏi hoặc yêu cầu nhé."* (không gọi LLM, không lưu lịch sử).
   - Nếu có **câu hỏi thật** → gọi [`_run_pipeline(turn_id, final_text)`](../backend/voice.py#L482-L496).

---

## 6. Bot vừa hiện chữ vừa phát tiếng song song (`_run_pipeline`)

**Góc nhìn người dùng:** Chữ hiện dần từng cụm từ trong ô **Bot**. Chỉ cần câu đầu tiên hiện xong, loa lập tức cất tiếng (trạng thái chuyển sang **Bot đang nói...**) trong khi các câu sau vẫn đang tiếp tục chạy chữ. Nếu LLM nghĩ lâu hơn 2,5 giây mà chưa xong câu đầu, bot sẽ đọc một câu đệm chờ ngắn.

[`_run_pipeline()` ở voice.py:482–496](../backend/voice.py#L482-L496) dùng `asyncio.TaskGroup` để chạy **đồng thời 3 tác vụ**, nối với nhau bằng một hàng đợi câu văn bản `queue = asyncio.Queue(maxsize=8)` và một cờ tín hiệu `first_sentence_event`:

```mermaid
flowchart LR
    subgraph TG["asyncio.TaskGroup (_run_pipeline) — Chạy song song, fail-fast"]
        T1["Task 1: _produce_llm()\nGọi LLM SSE stream\n+ TTSStreamer tách/chuẩn hóa câu"]
        T2["Task 2: _maybe_enqueue_thinking_ack()\nChờ 2.5s -> câu đệm 1\nChờ thêm 5.0s -> câu đệm 2"]
        Q[("queue (maxsize=8)\n(sentence, is_ack) ... None")]
        T3["Task 3: _stream_tts()\nGọi ZeroTTS HTTP stream\nBóc WAV -> căn chẵn PCM"]

        T1 -- "Bật first_sentence_event\nkhi có câu đầu" -.-> T2
        T1 -- "(sentence, False)\ncuối cùng đẩy None" --> Q
        T2 -- "(ack_text, True)\nnếu LLM chậm" --> Q
        Q --> T3
    end

    T1 -- "assistant.text.delta\nassistant.text.done" --> FE_TXT["Ô 'Bot' (Hiển thị chữ)"]
    T3 -- "voice.state('speaking')\nassistant.audio.chunk + Binary PCM\nassistant.audio.done" --> FE_AUD["Loa trình duyệt (Phát tiếng)"]
```

### Nhiệm vụ của từng tác vụ

1. **Task 1 — Sinh câu trả lời & tách câu ([`_produce_llm()`](../backend/voice.py#L353-L395)):**

   - Gọi [`build_messages()`](../backend/voice.py#L269-L274) ghép `[system prompt] + [lịch sử tối đa 8 cặp gần nhất] + [câu hỏi hiện tại]`, rồi mở HTTP SSE stream qua [`services.llm_stream()`](../backend/services.py#L430-L465) (hàm [`_parse_sse_delta()`](../backend/services.py#L391-L412) trích `choices[0].delta.content`).
   - **Kênh hiển thị (nguyên văn):** Mỗi mảnh `delta` được gửi ngay về trình duyệt bằng `assistant.text.delta` → [app.js:222–227](../frontend/app.js#L222-L227) nối tiếp vào ô **Bot**.
   - **Kênh âm thanh (đã xử lý đọc thoại):** Song song đó, từng `delta` đi vào [`TTSStreamer.feed(delta)`](../backend/text_processing.py#L421-L433):
     - Tách câu theo dấu kết câu / xuống dòng (tránh cắt nhầm tại `TP.`, `v.v.`, `1.`, `...`).
     - Nếu gặp **bảng Markdown**, **khối code/biểu đồ** (`` ```...``` ``) hoặc **ảnh** (`![...](...)`) → [`_handle_block()`](../backend/text_processing.py#L380-L394) (bảng, biểu đồ) và [`_emit()`](../backend/text_processing.py#L396-L409) (ảnh) thay phần đọc bằng câu nhắc nhìn màn hình *(trong khi ô Bot vẫn hiện đầy đủ)*.
     - Làm sạch ký hiệu Markdown ([`clean_md()`](../backend/text_processing.py#L55-L63)), gom câu quá ngắn (`< 8` ký tự), chuẩn hóa phát âm tiếng Việt ([`normalize_tts()`](../backend/text_processing.py#L310-L316): tên dịch vụ VNPost, ngày giờ, số điện thoại, kích thước, tiền tệ, mã vận đơn) và cắt đoạn tối đa `450` ký tự ([`split_tts()`](../backend/text_processing.py#L319-L334)).
     - Ngay khi có câu đầu tiên: bật `first_sentence_event.set()` để dừng bộ đếm câu đệm chờ, rồi đưa `(sentence, False)` vào `queue`.
   - **Khi LLM viết xong ([`_finalize_llm()`](../backend/voice.py#L334-L351)):** Đẩy nốt phần chữ còn đọng trong `TTSStreamer`, gửi `assistant.text.done`, **lưu cặp `(user, assistant)` vào `session.history`** (chỉ lưu khi LLM hoàn tất trọn vẹn), rồi thả `None` vào cuối `queue` để báo hết câu.
2. **Task 2 — Câu đệm chờ khi LLM phản hồi chậm ([`_maybe_enqueue_thinking_ack()`](../backend/voice.py#L397-L417)):**

   - Theo dõi `first_sentence_event` qua tối đa **2 nấc**:
     - Nấc 1 (mặc định sau `2,5` giây): đẩy *"Dạ, bạn chờ tôi một chút để kiểm tra thông tin nhé."* vào `queue` với cờ `is_ack = True`.
     - Nấc 2 (sau thêm `5,0` giây nữa): đẩy *"Hệ thống đang tra cứu tài liệu chi tiết, bạn vui lòng chờ thêm vài giây nữa nhé."* vào `queue`.
   - Câu đệm **không** hiện chữ trên màn hình, **không** lưu vào lịch sử, và nếu dịch vụ TTS lỗi đúng lúc đọc câu đệm thì chỉ ghi log cảnh báo chứ không làm hỏng câu trả lời chính ([voice.py:433–436](../backend/voice.py#L433-L436)).
3. **Task 3 — Đọc từng câu thành âm thanh ([`_stream_tts()`](../backend/voice.py#L439-L469)):**

   - Rút từng `(sentence, is_ack)` từ `queue` cho đến khi gặp `None`.
   - Gọi [`_stream_sentence_audio()`](../backend/voice.py#L419-L437) → [`services.tts_stream(sentence)`](../backend/services.py#L522-L554) gửi HTTP POST tới ZeroTTS.
   - ZeroTTS trả về luồng WAV; [`_iter_wav_pcm()`](../backend/services.py#L497-L519) và [`_strip_wav_header()`](../backend/services.py#L471-L494) tự động bóc header `RIFF/WAVE`, đọc đúng `sample_rate` thực tế (thường `48.000 Hz`) và giữ `leftover` 1 byte giữa các gói mạng để mỗi mảnh PCM 16-bit luôn chẵn byte.
   - Khi nhận mảnh âm thanh đầu tiên: chuyển trạng thái từ `THINKING` sang `SPEAKING` (gửi `voice.state`), rồi với mỗi mảnh gọi [`emit_audio_chunk()`](../backend/voice.py#L192-L214).
   - Khi gặp `None` kết thúc hàng đợi ([voice.py:454–461](../backend/voice.py#L454-L461)): nếu đã phát tiếng (`SPEAKING`) thì gửi `assistant.audio.done`; nếu toàn bộ lượt không sinh ra âm thanh nào (`THINKING`) thì đưa về `IDLE`.

> **Xử lý lỗi trong `TaskGroup` (Fail-fast):** Nếu LLM hoặc TTS chính gặp lỗi, `TaskGroup` lập tức hủy các task còn lại trong nhóm, xả sạch `queue` và gọi [`_fail_from_exc()`](../backend/voice.py#L303-L331) → gửi `playback.stop`, `session.error` và chuyển sang trạng thái `ERROR`.

---

## 7. Trình duyệt phát loa và tự mở lượt nghe tiếp theo

**Góc nhìn người dùng:** Loa phát giọng bot liền mạch. Sau khi bot nói dứt lời khoảng hơn nửa giây, hệ thống tự chuyển về **Đang nghe...** để bạn hỏi tiếp mà không cần bấm lại nút **Bắt đầu nói**.

### Diễn biến từng bước khi phát loa và chuyển lượt

1. **[Backend] Gửi âm thanh theo từng cặp JSON + Binary không thể bị xen ngang:**
   Mỗi lần gọi [`emit_audio_chunk()` ở voice.py:192–214](../backend/voice.py#L192-L214), backend giữ `send_lock` rồi gửi liền 2 gói:

   - Gói 1 (JSON): `{"type": "assistant.audio.chunk", "turn_id": "...", "chunk_id": 1, "format": "pcm_s16le", "sample_rate": 48000, "channels": 1}`.
   - Gói 2 (Binary): dữ liệu PCM thô tương ứng.
2. **[Trình duyệt] Ghép cặp và xếp lịch phát mượt qua loa:**

   - Khi nhận gói 1, [`onMessage()` ở app.js:231–234](../frontend/app.js#L231-L234) lưu metadata vào `pendingChunkMeta` và cập nhật `audio.setSampleRate(m.sample_rate)`.
   - Khi nhận gói 2 (nhị phân), [nhánh `typeof ev.data !== "string"` ở app.js:182–188](../frontend/app.js#L182-L188) lấy `pendingChunkMeta`, kiểm tra đúng `currentTurnId` hiện tại (lọc bỏ mảnh âm thanh trễ của lượt cũ) rồi gọi [`audio.playPcm(ev.data)`](../frontend/audio.js#L658-L686).
   - `playPcm()` đổi `Int16` → `Float32`, tạo `AudioBufferSourceNode` nối vào `ttsGain` (đi qua WebRTC AEC loopback ra loa, đồng thời đưa vào Input 1 của `MicProcessor`), và dùng mốc thời gian `playHead` để xếp các đoạn nối đuôi khít nhau không bị đè hay khựng. Mỗi `source` đang chờ/phát được lưu trong tập `playingSources`.
3. **[Backend → Trình duyệt] Phân biệt “server gửi hết” và “loa phát hết”:**

   - Server gửi `assistant.audio.done` ngay khi đọc xong luồng TTS. Tuy nhiên lúc đó loa trình duyệt thường vẫn còn vài giây âm thanh đang xếp lịch trong `playingSources`.
   - Tại [app.js:235–238](../frontend/app.js#L235-L238): nếu `audio.isPlaying()` còn `true`, client đặt cờ `awaitingPlaybackEnd = true` và đợi. Khi `source` cuối cùng chạy xong (`source.onended` ở [audio.js:681–684](../frontend/audio.js#L681-L684)), `playingSources` rỗng → [`onPlaybackChange()`](../frontend/app.js#L84-L87) gọi [`queueNextTurn(true)`](../frontend/app.js#L327-L339).
4. **[Trình duyệt → Backend] Báo phát xong (`playback.done`) → về `idle`:**

   - `queueNextTurn(true)` gửi `{"type": "playback.done", "turn_id": ...}`.
   - Backend nhận tại [`handle_event()` → `complete_playback()`](../backend/voice.py#L778-L794) và gọi `set_state(VoiceState.IDLE)`.
5. **[Trình duyệt] Đợi 600 ms rồi tự động mở lượt mới:**

   - Ngay trong `queueNextTurn()`, client hẹn giờ `autoListenTimer = setTimeout(..., 600)` ([app.js:333–338](../frontend/app.js#L333-L338)). Trong 600 ms này giao diện hiện **Chờ nghe tiếp...**.
   - Hết 600 ms, nếu cuộc gọi vẫn đang hoạt động (`callActive`) và bạn chưa bấm dừng hay ngắt lời sớm, trình duyệt gọi `startListeningTurn({ includePreRoll: true })`: gửi `turn.start` kèm **416 ms âm thanh pre-roll** (`sendPreRollPcm`, [app.js:285–291](../frontend/app.js#L285-L291)) để lỡ bạn vừa mở miệng nói trong lúc chờ thì vẫn không mất đầu câu.
   - Quy trình quay lại **Mục 3 (Pha 3B)** trên cùng `session_id` với một `turn_id` mới!

---

## 8. Các nhánh rẽ quan trọng: Ngắt lời, Dừng nói và Hội thoại mới

### A. Ngắt lời tự nhiên khi bot đang suy nghĩ hoặc đang nói (Barge-in)

Micro luôn chạy **1 chế độ duy nhất** trong suốt cuộc gọi, nên kể cả khi bot đang `thinking`, `speaking` hoặc đang chờ 600 ms giữa 2 lượt, Silero VAD v5 ở trình duyệt vẫn canh liên tục:

1. **Phát hiện giọng người & lọc vọng loa (`audio.js`):**
   [`drainVadQueue()`](../frontend/audio.js#L433-L459) gọi [`sileroVad.processFrame()`](../frontend/audio.js#L215-L292) cho từng khung 32 ms. Chỉ khi [`canBargeIn()`](../frontend/app.js#L76-L79) là `true`, hệ thống mới kích hoạt ngắt lời nếu thỏa đồng thời 3 điều kiện:

   - Xác suất giọng người của Silero VAD đạt ngưỡng (`>= 0,50` lúc loa im, `>= 0,60` lúc loa đang phát).
   - Độ lớn tiếng micro (`micRms`) vượt cổng chống vọng loa (`rmsThresh`, tính từ năng lượng loa tham chiếu `ttsRefEnv` ở Input 1).
   - Duy trì liên tiếp **3 khung (`96 ms`)** khi có AEC hoặc **4 khung (`128 ms`)** khi không có AEC.
2. **Cắt loa tức thì & gửi Pre-roll (`app.js`):**
   [`handleBargeIn()` ở app.js:306–314](../frontend/app.js#L306-L314) lập tức:

   - Gọi [`stopPlayback()`](../frontend/app.js#L321-L325) cắt tiếng loa ngay tại chỗ (giảm `ttsGain` về 0, mute `<audio>`, dừng mọi `playingSources`).
   - Gọi [`openTurnWithPreRoll({ type: "turn.interrupt", turn_id: targetTurnId }, preRollPcm)`](../frontend/app.js#L293-L304): đánh dấu `ignoredTurnId = currentTurnId` (để bỏ qua mọi gói chữ/âm thanh trễ của lượt cũ trong [`shouldIgnoreEvent()`](../frontend/app.js#L118-L130)), bật `waitingForListening = true` và `recording = true`, gửi `turn.interrupt`, rồi đẩy nối đuôi ngay **416 ms âm thanh pre-roll** (chia thành các khung 3.200 byte) cùng tiếng micro đang nói tiếp.
3. **Backend hủy lượt cũ và mở lượt mới (`voice.py`):**
   [`interrupt_turn()`](../backend/voice.py#L743-L749) gọi `_open_listening_turn(emit_stop_playback=True)`: hủy toàn bộ task LLM/TTS của lượt cũ (`active_tasks`), đóng stream HTTP/STT cũ, **giữ nguyên kết nối WebSocket và lịch sử hội thoại**, phát `playback.stop` (lượt cũ) + `voice.state("listening")` (lượt mới), và đưa toàn bộ gói pre-roll vừa đến vào `audio_queue` của lượt mới để nhận dạng trọn vẹn từ đầu câu nói chen!

*(Lưu ý về lịch sử khi bị ngắt lời: nếu lượt cũ bị ngắt **trước** khi LLM sinh xong thì cặp hỏi đáp đó không lưu vào `history`; nếu LLM đã hoàn tất và chỉ đang đọc TTS thì cặp hội thoại đã được lưu ở `_finalize_llm()` vẫn được giữ lại.)*

### B. So sánh 3 thao tác điều khiển

| Thao tác | Nơi bắt đầu ở Frontend | Sự kiện gửi Backend | Xử lý ở Backend | WebSocket & Lịch sử (`history`) |
| --- | --- | --- | --- | --- |
| **Nói chen (Barge-in)** | [`drainVadQueue()`](../frontend/audio.js#L433-L452) → [`handleBargeIn()`](../frontend/app.js#L306-L314) | `turn.interrupt` + pre-roll PCM | [`interrupt_turn()`](../backend/voice.py#L743-L749) hủy task lượt cũ, mở `TurnState` mới (`LISTENING`). | **Giữ nguyên** cả kết nối lẫn lịch sử. |
| **Bấm “Dừng nói”** | [`btnStop.onclick`](../frontend/app.js#L396-L401) → `teardownCallState()` tắt micro và loa | `session.cancel` | [`cancel_turn()`](../backend/voice.py#L766-L776) hủy lượt hiện tại, gửi `playback.stop`, về `IDLE`. | **Giữ nguyên** kết nối và lịch sử (chỉ dừng cuộc gọi). |
| **Bấm “Hội thoại mới”** | [`btnReset.onclick`](../frontend/app.js#L402-L408) → `teardownCallState()` → [`connect()`](../frontend/app.js#L132-L146) | Đóng WebSocket cũ, mở WebSocket mới | Khối `finally` ở [main.py:96–97](../backend/main.py#L96-L97) gọi [`session.close()`](../backend/voice.py#L251-L258), sau đó tạo `VoiceSession` mới. | **Tạo kết nối mới**, **xóa sạch lịch sử cũ**. |

---

## 9. Tự theo dõi thực tế & Đặt điểm dừng gỡ lỗi (Debug)

### Cách xem gói tin trực tiếp trên trình duyệt

1. Mở **DevTools (`F12`) → Network → lọc `WS` → tải lại trang → chọn `voice` → tab `Messages`**.
2. Nếu muốn xem log đầy đủ mọi sự kiện JSON (kể cả `transcript.partial`, `assistant.text.delta`...) trong tab Console, nhập:

   ```js
   window.VOICEBOT_DEBUG = true
   ```

   (xem [app.js:193–202](../frontend/app.js#L193-L202)).
3. Lần đầu thử nghiệm, nên bấm nút **Gửi** để tự chủ động thời điểm chốt câu và dễ quan sát thứ tự gói tin.

### Trình tự gói tin điển hình của 1 lượt hỏi – đáp

Đọc từ trên xuống. Hai cột thể hiện hướng đi của gói tin trên WebSocket `/ws/voice` *(số gói và độ xen kẽ giữa chữ và âm thanh có thể thay đổi tùy tốc độ LLM/TTS)*:

```text
Trình duyệt gửi → Backend                    Backend gửi → Trình duyệt
-----------------------------------------    ----------------------------------------------
1. JSON: turn.start
                                             2. JSON: voice.state (listening, turn_id mới)
3. Binary: PCM từ micro (3.200 B / 100 ms)
                                             4. JSON: transcript.partial ("Tôi tra cứu")
5. Binary: PCM cuối câu (từ audio.flush)
6. JSON: turn.finish (bấm Gửi)
                                             7. JSON: voice.state (thinking)
                                             8. JSON: transcript.final ("Tôi tra cứu bưu gửi ở đâu?")
                                             9. JSON: assistant.text.delta (câu 1...)
                                            10. JSON: voice.state (speaking)
                                            11. JSON: assistant.audio.chunk (chunk_id=1)
                                            12. Binary: PCM câu 1
                                            13. JSON: assistant.text.delta (câu 2...)
                                            14. JSON: assistant.text.done (toàn văn)
                                            15. JSON: assistant.audio.chunk (chunk_id=2)
                                            16. Binary: PCM câu 2
                                            17. JSON: assistant.audio.done
18. JSON: playback.done (khi loa phát hết)
                                            19. JSON: voice.state (idle)
20. (Sau 600 ms) JSON: turn.start + Pre-roll PCM
```

### Bảng đặt điểm dừng (Breakpoint) theo câu hỏi cần kiểm tra

| Bạn muốn biết điều gì? | Đặt breakpoint tại | Giá trị nên kiểm tra |
| --- | --- | --- |
| Trang web đang kết nối tới URL nào? | [frontend/app.js:154](../frontend/app.js#L154) | `url` |
| Backend tạo phiên khi nào? | [backend/main.py:79](../backend/main.py#L79) | `websocket`, bước qua dòng này xem `session.session_id` |
| Nút bấm vừa gửi JSON gì lên server? | [frontend/app.js:101](../frontend/app.js#L101) | `str` |
| Server phân loại gói text hay binary ở đâu? | [backend/main.py:53](../backend/main.py#L53) | `message` (xem khóa `"text"` hay `"bytes"`) |
| Ai đã quyết định chốt câu nói? | [backend/voice.py:761](../backend/voice.py#L761) | Xem **Call Stack** (`handle_event`, `_run_smart_turn`, hay `handle_audio_frame`) và `turn.turn_id` |
| Câu hỏi cuối cùng đưa vào LLM là gì? | [backend/voice.py:526](../backend/voice.py#L526) | `final_text` |
| Câu nào được tách ra gửi cho TTS? | [backend/voice.py:377](../backend/voice.py#L377) | `sentence` |
| Trình duyệt phát mảnh âm thanh ở đâu? | [frontend/app.js:186](../frontend/app.js#L186) | `meta.turn_id`, `meta.chunk_id`, `ev.data.byteLength` |

### Mẹo debug không cần micro và không sợ hết timeout

Khi dừng lâu ở breakpoint trong lúc thu âm thật, kết nối STT có thể hết thời gian chờ (`STT_TIMEOUT` / `CONNECTION_CLOSED`). Nếu bạn muốn chạy từng dòng Python thật chậm mà không cần micro hay dịch vụ mạng thật, hãy mở và debug trực tiếp bài kiểm thử [`test_normal_turn_lifecycle_and_pairwise_history`](../tests/test_backend.py#L654-L700) — nơi STT, LLM và TTS đã được giả lập trọn vẹn:

```powershell
uv run python -m pytest tests/test_backend.py -k test_normal_turn_lifecycle_and_pairwise_history -v
```
