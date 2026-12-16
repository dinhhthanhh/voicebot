# Voicebot Flow Simplification Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Simplify the Voicebot orchestration, service adapters, frontend turn filtering, and test suite into a clear linear flow while preserving Smart Turn hesitation/end-of-turn detection and speaker-safe Barge-in.

**Architecture:** Unify per-turn STT audio buffering and live streaming in `backend/voice.py` around a single `asyncio.Queue[bytes | None]` consumed by one linear `_run_stt_turn` coroutine, eliminating two-phase handoff flags and rare race guards. Replace the multi-class WAV parser in `backend/services.py` with a direct async generator `tts_stream` yielding `(pcm_chunk, sample_rate)`, and collapse five overlapping turn-race flags in `frontend/app.js` into `ignoredTurnId` and `waitingForListening`.

**Tech Stack:** Python 3.11+, FastAPI, Starlette WebSockets, `websockets`, `httpx`, `onnxruntime`, `pydantic-settings`, Vanilla JS (Web Audio API + AudioWorklet), `pytest` (`anyio`), `ruff`.

**Spec:** `docs/superpowers/specs/2026-12-16-voicebot-flow-simplification-design.md`

## Global Constraints

- Python `>= 3.11`; run tests with `uv run python -m pytest` (bare `uv run pytest` omits workspace root from `sys.path`).
- Pass `uv run ruff check .` with `line-length = 100` and McCabe `max-complexity = 10` (`C901`).
- Do NOT modify `frontend/audio.js`, `frontend/mic-processor.js`, `frontend/index.html`, `frontend/style.css`, `backend/text_processing.py`, or `backend/main.py` behavior.
- Preserve WebSocket JSON/Binary wire protocol on `/ws/voice` (`turn.start`, `turn.interrupt`, `turn.finish`, `playback.done`, `session.cancel` and `voice.state`, `transcript.partial`, `transcript.final`, `assistant.text.delta`, `assistant.text.done`, `assistant.audio.chunk`, `assistant.audio.done`, `playback.stop`, `session.error`).

## Review Focus

1. **Barge-in pre-roll ordering while STT WebSocket is still connecting:** Frames pushed immediately after `turn.interrupt` before `STTClient.connect()` resolves must reach `stt.send_audio()` in strict FIFO order ahead of subsequent live frames without dropping the start of speech (`test_barge_in_streams_preroll_fifo_through_audio_queue` in Task 2).
2. **Manual `turn.finish` ("Gửi") clicked before STT finishes connecting:** Calling `finish_turn()` while `STTClient.connect()` is still in flight must queue the `None` sentinel behind buffered audio so `_run_stt_turn` still connects, flushes all queued audio, calls `stt.finish()`, and runs LLM/TTS (`test_finish_turn_before_stt_ready_flushes_queue_and_responds` in Task 2).
3. **Odd-byte TCP chunk boundaries in ZeroTTS HTTP WAV stream:** When `resp.aiter_bytes()` splits either the RIFF/WAVE header or 16-bit PCM samples on odd byte boundaries, `tts_stream()` must strip the header, detect `sample_rate` from `fmt `, and carry 1 `leftover` byte so every yielded PCM chunk has even byte length (`test_tts_stream_strips_wav_header_and_aligns_16bit_chunks` in Task 1).
4. **Hesitation pause (`prob < 0.70`) followed by resumed speech (`vad: speech_started`):** Smart Turn must keep the turn in `LISTENING` on low probability, cancel pending Smart Turn checks as soon as speech resumes, and finalize only when a later pause reaches `prob >= 0.70` (`test_smart_turn_hesitation_keeps_listening_until_complete` in Task 2).
5. **Empty or markdown-only LLM response producing zero TTS audio chunks:** When `_stream_tts()` finishes without emitting any audio chunk (`state == VoiceState.THINKING`), the session must return to `VoiceState.IDLE` instead of staying stuck in `THINKING` (`test_empty_tts_output_returns_session_from_thinking_to_idle` in Task 2).

---

### Task 1: Simplify Backend Config & Service Adapters

**Files:**
- Modify: `backend/config.py:45-104`
- Modify: `backend/.env.example:12-21`
- Modify: `backend/services.py:75-540`
- Modify: `backend/voice.py:445-470` (minimal tuple-unpack update in `_stream_tts` so callers stay compatible)
- Test: `tests/test_backend.py` (replace bloated 2,540-line file with clean Sections 1–3 covering `config`, `text_processing`, and `services`; Task 2 appends Sections 4–5)

**Interfaces:**
- Produces:
  - `backend.config.Settings` (without `stt_pending_max_audio_bytes`, `stt_pending_max_bytes`, or `stt_max_duration_seconds`)
  - `backend.services.STTClient.connect(cls, session_id: str, turn_id: str) -> STTClient`
  - `backend.services.STTClient.send_audio(self, pcm_bytes: bytes) -> None`
  - `backend.services.STTClient.finish(self, timeout: float | None = None) -> str`
  - `backend.services.tts_stream(text: str) -> AsyncIterator[tuple[bytes, int]]` (yields `(even_pcm_bytes, sample_rate)`)

- [ ] **Step 1: Rewrite `tests/test_backend.py` with clean Sections 1–3 tests (including failing tuple-based `tts_stream` and trimmed `Settings` assertions)**

Replace `tests/test_backend.py` with focused unit tests for `config.py`, `text_processing.py`, and `services.py` (~250 lines), including:
```python
def test_config_defaults_trimmed():
    assert settings.stt_sample_rate == 16000
    assert settings.turn_max_audio_bytes == 256_000
    assert not hasattr(settings, "stt_pending_max_audio_bytes")
    assert not hasattr(settings, "stt_max_duration_seconds")


@pytest.mark.anyio
async def test_tts_stream_strips_wav_header_and_aligns_16bit_chunks():
    fmt_24k = b"fmt \x10\x00\x00\x00\x01\x00\x01\x00\xc0\x5d\x00\x00\x80\xbb\x00\x00\x02\x00\x10\x00"
    junk = b"JUNK\x03\x00\x00\x00abc\x00"
    body = b"WAVE" + junk + fmt_24k + b"data\x06\x00\x00\x00"
    wav = b"RIFF" + len(body).to_bytes(4, "little") + body + b"\x01\x02\x03\x04\x05\x06"
    # Split across odd boundaries in both header and PCM payload
    wire_chunks = [wav[:7], wav[7:25], wav[25:len(wav) - 5], wav[len(wav) - 5:len(wav) - 2], wav[len(wav) - 2:]]
    # Mock get_http_client().stream(...) yielding wire_chunks
    out = [item async for item in services.tts_stream("Xin chào")]
    assert all(sr == 24000 and len(pcm) % 2 == 0 for pcm, sr in out)
    assert b"".join(pcm for pcm, _ in out) == b"\x01\x02\x03\x04\x05\x06"
```
Also include core tests for `is_filler`, `clean_md`, `normalize_tts` (brands, dates/ranges, phones/hotlines, tracking codes, currency/decimals), `split_tts`, `TTSStreamer` (sentence streaming + capping), `_parse_sse_delta`, `STTClient` (connect deadline/retry, `events()`, `finish()` timeout & error), and `SmartTurnDetector._sync_predict`.

- [ ] **Step 2: Run tests to verify failure against old `config.py` / `services.py`**

Run: `uv run python -m pytest tests/test_backend.py -v`
Expected: FAIL (`stt_pending_max_audio_bytes` still on `settings` and `tts_stream` still yields `bytes` instead of `(bytes, int)`).

- [ ] **Step 3: Trim `backend/config.py` and `backend/.env.example`**

In `backend/config.py`, remove `stt_pending_max_audio_bytes`, `stt_max_duration_seconds`, and `@property def stt_pending_max_bytes`. In `backend/.env.example`, remove `STT_PENDING_MAX_AUDIO_BYTES` and `STT_MAX_DURATION_SECONDS`.

- [ ] **Step 4: Simplify `STTClient` and `tts_stream` in `backend/services.py` (and unpack `(pcm_chunk, sample_rate)` in `backend/voice.py`)**

In `backend/services.py`:
- `STTClient.__init__`: remove `self.created_at`.
- `STTClient.send_audio(self, pcm_bytes: bytes) -> None`: check only `if not self.is_active or not self.websocket: raise STTError(...)`, then `await self.websocket.send(pcm_bytes)` (drop 600s and 1 MiB client checks).
- `STTClient.finish(self, timeout: float | None = None) -> str`: if active websocket, send `{"type": "finish"}` and `await asyncio.wait_for(self.is_done.wait(), timeout=wait_timeout)` catching `TimeoutError` (`timed_out = True`) and `websockets.ConnectionClosed`; if `not self.final_text`, call `self._raise_if_error("STT_ERROR", "Lỗi nhận dạng.")`, raise `STTError(..., code="STT_TIMEOUT")` if `timed_out`, or raise `STTError(..., code="CONNECTION_CLOSED")`; always `await self.close()` in `finally`.
- Replace `_parse_wav_header`, `_process_tts_chunk`, `_validate_tts_stream_result`, and `_TTSAudioStream` with:
  - `def _strip_wav_header(buf: bytearray) -> tuple[int | None, int]`: returns `(data_offset, sample_rate)` (`None` if header incomplete; `(0, settings.tts_sample_rate)` if non-`RIFF` or malformed).
  - `async def tts_stream(text: str) -> AsyncIterator[tuple[bytes, int]]`: streams `POST` to `settings.tts_stream_url`, strips WAV header once, aligns chunks to even byte lengths via 1-byte `leftover`, and yields `(even_pcm, sample_rate)`.
- In `backend/voice.py` `_stream_tts`: update `async for pcm_chunk, sample_rate in tts_gen:`.

- [ ] **Step 5: Run `ruff` and `pytest` to verify Task 1 passes**

Run: `uv run ruff check .` and `uv run python -m pytest tests/test_backend.py -v`
Expected: All checks passed; all Section 1–3 tests PASS.

- [ ] **Step 6: Commit Task 1**

```bash
git add backend/config.py backend/.env.example backend/services.py backend/voice.py tests/test_backend.py
git commit -m "refactor(services): simplify STTClient and TTS WAV streaming"
```

---

### Task 2: Simplify `backend/voice.py` to Single-Queue Turn Flow

**Files:**
- Modify: `backend/voice.py`
- Modify: `tests/test_backend.py` (append Sections 4–5 for `VoiceSession`, Smart Turn, Barge-in, and FastAPI Gateway)

**Interfaces:**
- Consumes: `services.STTClient`, `services.llm_stream`, `services.tts_stream(text) -> AsyncIterator[tuple[bytes, int]]`, `services.smart_turn_detector`
- Produces:
  - `TurnState` with `turn_id: str`, `audio_queue: asyncio.Queue[bytes | None]`, `stt_ready: bool`, `finishing: bool`, `has_speech: bool`, `is_vad_speaking: bool`, `started_at: float`, `last_speech_time: float`, `last_partial_text: str`, `turn_audio_buffer: deque[bytes]`, `turn_audio_bytes: int`, `stt_task: asyncio.Task[Any] | None`, `smart_turn_task: asyncio.Task[Any] | None`, `no_speech_task: asyncio.Task[Any] | None`
  - `VoiceSession` public interface preserved (`handle_event(event)`, `handle_audio_frame(pcm_data)`, `emit_event(...)`, `close()`, `state`, `history`, `current_turn`, `current_turn_id`)
  - `VoiceSession.is_active_turn(self, turn_id: str | None) -> bool` (single signature, no keyword flags)

- [ ] **Step 1: Add Section 4–5 tests to `tests/test_backend.py` targeting the new `TurnState.audio_queue` and simplified `VoiceSession` interface**

Append focused async tests (~280 lines) covering:
1. `test_normal_turn_lifecycle_and_pairwise_history`: `turn.start` -> audio frames -> STT `partial` -> `turn.finish` -> LLM tokens + TTS chunks -> `playback.done` -> `IDLE` + `history` pair saved.
2. `test_smart_turn_hesitation_keeps_listening_until_complete`: `vad: speech_ended` with `prob = 0.35` stays `LISTENING`; `vad: speech_started` cancels `smart_turn_task`; second `vad: speech_ended` with `prob = 0.85` auto-triggers `finish_turn` -> `THINKING`.
3. `test_no_speech_timeout_and_post_speech_silence_fallback`: `no_speech` cancels turn to `IDLE` only after `turn.stt_ready` is `True`; post-speech silence past fallback triggers `finish_turn`.
4. `test_empty_and_filler_transcripts_skip_llm`: empty transcript and `"ừm à"` play TTS prompt without calling `llm_stream` or mutating `history`.
5. `test_stt_finish_timeout_falls_back_to_last_partial`: `STTError(code="STT_TIMEOUT")` uses `turn.last_partial_text` when non-empty, or fails turn to `ERROR` when empty.
6. `test_empty_tts_output_returns_session_from_thinking_to_idle`: LLM returning markdown-only/empty text transitions `THINKING -> IDLE`.
7. `test_finish_turn_before_stt_ready_flushes_queue_and_responds`: `handle_audio_frame` + `finish_turn` while `STTClient.connect` is gated still delivers all buffered frames to `stt.send_audio` once connected and completes LLM/TTS.
8. `test_barge_in_streams_preroll_fifo_through_audio_queue`: during `SPEAKING`, `turn.interrupt` cancels in-flight LLM/TTS without corrupting prior `history`, emits `playback.stop` for old turn + `voice.state("listening")` for new turn, and flushes 4 pre-roll chunks + live chunk in exact FIFO order once STT connects.
9. `test_cancel_turn_and_gateway_ws_routing`: `session.cancel` resets to `IDLE`; `/health` and `main._handle_ws_message` handle valid JSON, invalid JSON (`INVALID_JSON`), non-dict JSON (`INVALID_PAYLOAD`), and binary PCM.

- [ ] **Step 2: Run `pytest` to verify the new tests fail against old `TurnState` / `VoiceSession`**

Run: `uv run python -m pytest tests/test_backend.py -v`
Expected: FAIL (`TurnState` lacks `audio_queue` / `stt_ready` / `finishing` and `is_active_turn` behavior differs).

- [ ] **Step 3: Refactor `backend/voice.py` into the linear single-queue implementation**

Implement in `backend/voice.py` (~470 lines, every function `C901 <= 10`):
- `MAX_AUDIO_QUEUE_FRAMES = 300` (~30s of 100 ms frames).
- `TurnState`:
  - `buffer_audio(pcm: bytes)` keeps 8s rolling window (`settings.turn_max_audio_bytes`).
  - `cancel_watchers()` cancels `smart_turn_task` and `no_speech_task` (skipping `_cur_task()`).
  - `clear()` cancels `stt_task`, `smart_turn_task`, `no_speech_task`, drains `audio_queue`, resets flags and `turn_audio_buffer`.
- `VoiceSession`:
  - Single `active_tasks: set[asyncio.Task[Any]]` (remove `response_tasks` and `response_only`).
  - `_safe_send`: catch `(ConnectionError, WebSocketDisconnect, ConnectionClosed, OSError, RuntimeError)` -> `self.closed = True`.
  - `is_active_turn(self, turn_id: str | None) -> bool`: `not self.closed and self.state != VoiceState.ERROR and self.current_turn is not None and bool(turn_id) and turn_id == self.current_turn.turn_id`.
  - `_run_stt_turn(self, turn: TurnState) -> None`: connects `STTClient`, enables `turn.stt_ready = True`, `turn.started_at = time.monotonic()`, `_forward_stt` and `_watch_no_speech_timeout` if still `LISTENING` and `not turn.finishing`, loops `while (chunk := await turn.audio_queue.get()) is not None: await stt.send_audio(chunk)`, cancels `forward_task`, resolves `final_text = await self._finish_stt(turn, stt)`, and awaits `self._respond(turn.turn_id, final_text)`.
  - `_stream_tts`: remove `play_cursor` and `_fallback` background sleep; when queue finishes, set `IDLE` if still `THINKING`, or emit `assistant.audio.done` if `SPEAKING`.
  - `_run_pipeline`: single `err = eg.exceptions[0]` unwrap on `except* Exception as eg:`.
  - `handle_audio_frame(pcm_data: bytes)`: trim trailing odd byte (`even_len = len(pcm_data) & ~1`), return if `even_len == 0` or `turn.finishing` or `state != LISTENING`, buffer Smart Turn audio, push to `turn.audio_queue` if `qsize() < MAX_AUDIO_QUEUE_FRAMES`, and check `if turn.stt_ready and self.is_silence_timeout():`.
  - `finish_turn(turn_id: str | None)`: under `turn_lock`, verify `is_active_turn(turn_id)` and `state == LISTENING` and `not turn.finishing`; set `turn.finishing = True`, `turn.cancel_watchers()`, `await self.set_state(VoiceState.THINKING)`, `turn.audio_queue.put_nowait(None)`.
  - `interrupt_turn(turn_id: str | None = None)` and `cancel_turn(turn_id: str | None = None)`: accept optional `turn_id` (`if turn_id and self.current_turn and turn_id != self.current_turn.turn_id: return`).

- [ ] **Step 4: Run `ruff` and `pytest` to verify all backend tests pass**

Run: `uv run ruff check .` and `uv run python -m pytest tests/test_backend.py -v`
Expected: `All checks passed!` and 100% of tests in `tests/test_backend.py` PASS.

- [ ] **Step 5: Commit Task 2**

```bash
git add backend/voice.py tests/test_backend.py
git commit -m "refactor(voice): unify turn STT streaming around single audio_queue"
```

---

### Task 3: Simplify Frontend Turn Filtering & Sync Documentation

**Files:**
- Modify: `frontend/app.js:17-435`
- Modify: `README.md:83-126`
- Modify: `docs/01_architecture.md:45-175`
- Modify: `docs/02_voice_flow.md:28-120`
- Modify: `docs/03_api_protocol.md:145-170,295-345`

**Interfaces:**
- Consumes: `/ws/voice` JSON & binary events from `backend/voice.py`; `window.createVoiceAudio(...)` from `frontend/audio.js`
- Produces: Simplified `frontend/app.js` controller and synchronized Markdown documentation

- [ ] **Step 1: Simplify state flags and event filtering in `frontend/app.js`**

In `frontend/app.js`:
- Remove `"STT_BUFFER_OVERFLOW"` from `RETRYABLE_ERROR_CODES`.
- Replace `discardedTurnId`, `interruptedTurnId`, `bargeInPending`, `turnStartPending`, and `playbackBlocked` with:
  - `let ignoredTurnId = null;`
  - `let waitingForListening = false;`
- Update `onPcm`:
  ```js
  const canSend = expectingFlush
      || (callActive && recording && (waitingForListening || (serverState === "listening" && !audio.isPlaying())));
  if (isWsOpen() && canSend) ws.send(pcm);
  ```
- Simplify `shouldIgnoreEvent(m)`:
  ```js
  function shouldIgnoreEvent(m) {
      if (m.turn_id && m.turn_id === ignoredTurnId) return true;
      if (m.type === "voice.state") {
          return waitingForListening && m.state !== "listening" && m.state !== "error";
      }
      if (m.type === "session.error") {
          return Boolean(m.turn_id && currentTurnId && m.turn_id !== currentTurnId);
      }
      return !currentTurnId || Boolean(m.turn_id && m.turn_id !== currentTurnId);
  }
  ```
- Simplify binary frame handler in `onMessage`:
  ```js
  const meta = pendingChunkMeta;
  pendingChunkMeta = null;
  if (!meta || !currentTurnId || meta.turn_id !== currentTurnId) return;
  audio.playPcm(ev.data);
  ```
- Update `handleVoiceState`, `handleBargeIn`, `stopPlayback`, `queueNextTurn`, `refreshState`, `teardownCallState`, `startListeningTurn`, `btnFinish.onclick`, and `btnStop.onclick` to use `ignoredTurnId` and `waitingForListening` consistently.

- [ ] **Step 2: Update `README.md` and `docs/01_architecture.md`, `docs/02_voice_flow.md`, `docs/03_api_protocol.md`**

- Remove `STT_PENDING_MAX_AUDIO_BYTES` and `STT_MAX_DURATION_SECONDS` from environment tables/blocks in `README.md` and `docs/03_api_protocol.md`.
- Update `docs/01_architecture.md`, `docs/02_voice_flow.md`, and `docs/03_api_protocol.md` to describe the single `turn.audio_queue` + `_run_stt_turn` flow, single `active_tasks` set, direct `tts_stream(text) -> (pcm_chunk, sample_rate)`, and `ignoredTurnId` / `waitingForListening` filtering in `frontend/app.js`.

- [ ] **Step 3: Run JS syntax checks, `ruff`, and full `pytest` suite**

Run:
- `node --check frontend/app.js`
- `node --check frontend/audio.js`
- `node --check frontend/mic-processor.js`
- `uv run ruff check .`
- `uv run python -m pytest -v`

Expected: Zero JS syntax errors, `ruff` passes, all `pytest` tests PASS.

- [ ] **Step 4: Commit Task 3**

```bash
git add frontend/app.js README.md docs/01_architecture.md docs/02_voice_flow.md docs/03_api_protocol.md
git commit -m "refactor(frontend,docs): simplify turn state filtering and sync architecture docs"
```
