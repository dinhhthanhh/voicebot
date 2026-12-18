"""Module điều phối phiên thoại (VoiceSession).

Quản lý State Machine (`idle`, `listening`, `thinking`, `speaking`, `error`), điều phối luồng
thời gian thực trên một `TurnState.audio_queue` duy nhất (Mic -> STT -> Smart Turn -> LLM -> TTS),
hỗ trợ Barge-in giữ nguyên FIFO pre-roll 416 ms và lưu lịch sử theo cặp `user`/`assistant`.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from starlette.websockets import WebSocketDisconnect
from websockets.exceptions import ConnectionClosed

from backend import services
from backend.config import settings
from backend.text_processing import TTSStreamer, is_filler, normalize_tts

logger = logging.getLogger("voice")

MAX_AUDIO_FRAME_BYTES = 1_048_576  # Tối đa 1 MiB/frame khớp giới hạn Qwen3-ASR
MAX_AUDIO_QUEUE_BYTES = 960_000    # ~30 giây audio PCM16LE 16 kHz đang chờ gửi STT


# =============================================================================
# 1. Helper chung (Queue, Task & Stream Cleanup)
# =============================================================================
def _drain_queue(queue: asyncio.Queue[Any]) -> None:
    """Xả toàn bộ phần tử còn tồn trong `asyncio.Queue` mà không block."""
    while not queue.empty():
        queue.get_nowait()


def _cur_task() -> asyncio.Task[Any] | None:
    """Trả về task asyncio hiện tại hoặc `None` nếu ngoài event loop."""
    with contextlib.suppress(RuntimeError):
        return asyncio.current_task()
    return None


async def _stop_task(task: asyncio.Task[Any] | None) -> None:
    """Hủy và chờ task nền kết thúc an toàn nếu không phải chính task đang chạy."""
    if task and not task.done() and task is not _cur_task():
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task


@contextlib.asynccontextmanager
async def _closing_stream(stream: Any):
    """Đảm bảo async generator LLM/TTS được `aclose()` ngay khi thoát hoặc bị hủy."""
    try:
        yield stream
    finally:
        if callable(aclose := getattr(stream, "aclose", None)):
            await aclose()


# =============================================================================
# 2. State Machine & Trạng thái lượt thoại (VoiceState & TurnState)
# =============================================================================
class VoiceState(StrEnum):
    """Các trạng thái hợp lệ trong State Machine của Voicebot."""

    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    ERROR = "error"


@dataclass
class TurnState:
    """Lưu trạng thái và hàng đợi âm thanh gắn với một lượt thoại (`turn`)."""

    turn_id: str
    audio_queue: asyncio.Queue[bytes | None] = field(default_factory=asyncio.Queue, repr=False)
    audio_queue_bytes: int = 0
    stt_ready: bool = False
    finishing: bool = False
    has_speech: bool = False
    is_vad_speaking: bool = False
    last_speech_time: float = 0.0
    last_partial_text: str = ""
    turn_audio_buffer: deque[bytes] = field(default_factory=deque)
    turn_audio_bytes: int = 0
    stt_task: asyncio.Task[Any] | None = field(default=None, repr=False)
    smart_turn_task: asyncio.Task[Any] | None = field(default=None, repr=False)
    no_speech_task: asyncio.Task[Any] | None = field(default=None, repr=False)

    def buffer_audio(self, pcm: bytes) -> None:
        """Đệm PCM vào cửa sổ trượt ~8s cho Smart Turn theo `turn_max_audio_bytes`."""
        self.turn_audio_buffer.append(pcm)
        self.turn_audio_bytes += len(pcm)
        while self.turn_audio_bytes > settings.turn_max_audio_bytes and self.turn_audio_buffer:
            self.turn_audio_bytes -= len(self.turn_audio_buffer.popleft())

    def get_audio(self) -> bytes:
        """Ghép các khối PCM đang đệm thành chuỗi byte liên tục cho Smart Turn."""
        return b"".join(self.turn_audio_buffer)

    def cancel_task(self, attr: str) -> None:
        """Hủy an toàn task `attr` gắn với turn nếu không phải chính task đang chạy."""
        task = getattr(self, attr)
        if task and not task.done() and task is not _cur_task():
            task.cancel()
        setattr(self, attr, None)

    def clear_current_task(self, attr: str) -> None:
        """Xóa tham chiếu task `attr` trên turn nếu khớp với task hiện tại."""
        if getattr(self, attr) is _cur_task():
            setattr(self, attr, None)

    def cancel_watchers(self) -> None:
        """Hủy các task theo dõi điểm dứt câu (`smart_turn_task`, `no_speech_task`)."""
        self.cancel_task("smart_turn_task")
        self.cancel_task("no_speech_task")

    def clear(self) -> None:
        """Hủy toàn bộ task của lượt, xả `audio_queue`, reset cờ và bộ đệm âm thanh."""
        self.cancel_task("stt_task")
        self.cancel_watchers()
        _drain_queue(self.audio_queue)
        self.audio_queue_bytes = 0
        self.stt_ready = False
        self.finishing = False
        self.has_speech = False
        self.is_vad_speaking = False
        self.turn_audio_buffer.clear()
        self.turn_audio_bytes = 0


# =============================================================================
# 3. Bộ điều phối phiên thoại (VoiceSession)
# =============================================================================
@dataclass
class VoiceSession:
    """Phiên tương tác thoại gắn với một kết nối WebSocket client."""

    session_id: str
    state: VoiceState = VoiceState.IDLE
    history: list[dict[str, str]] = field(default_factory=list)
    current_turn: TurnState | None = None
    active_tasks: set[asyncio.Task[Any]] = field(default_factory=set)
    closed: bool = False
    _cleanup_done: bool = field(default=False, repr=False)

    send_json_cb: Callable[[dict[str, Any]], Awaitable[None]] | None = None
    send_binary_cb: Callable[[bytes], Awaitable[None]] | None = None
    send_lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)
    turn_lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)

    @property
    def current_turn_id(self) -> str | None:
        return self.current_turn.turn_id if self.current_turn else None

    # --- A. Giao tiếp WebSocket & State Machine ---
    async def _safe_send(self, send: Callable[[], Awaitable[None]]) -> None:
        """Gửi WebSocket dưới `send_lock`, đánh dấu `closed` nếu kết nối đã đóng."""
        try:
            async with self.send_lock:
                if not self.closed:
                    await send()
        except (ConnectionError, WebSocketDisconnect, ConnectionClosed, OSError, RuntimeError):
            self.closed = True

    async def emit_event(
        self, event_type: str, *, active_turn_only: bool = False, **kwargs: Any
    ) -> None:
        """Gửi sự kiện JSON kèm `session_id`; kiểm tra lại turn dưới `send_lock` nếu cần."""
        if self.closed or not self.send_json_cb:
            return
        send_json = self.send_json_cb
        turn_id = kwargs.get("turn_id")
        payload = {"type": event_type, "session_id": self.session_id, **kwargs}

        async def _send() -> None:
            if not active_turn_only or self.is_active_turn(turn_id):
                await send_json(payload)

        await self._safe_send(_send)

    async def emit_audio_chunk(
        self, turn_id: str, chunk_id: int, audio_data: bytes, *, sample_rate: int | None = None
    ) -> None:
        """Gửi cặp metadata JSON + binary PCM 16-bit liền kề trong cùng một `send_lock`."""
        if self.closed or not self.send_json_cb or not self.send_binary_cb:
            return
        send_json, send_bin = self.send_json_cb, self.send_binary_cb
        meta = {
            "type": "assistant.audio.chunk",
            "session_id": self.session_id,
            "turn_id": turn_id,
            "chunk_id": chunk_id,
            "format": "pcm_s16le",
            "sample_rate": sample_rate or settings.tts_sample_rate,
            "channels": 1,
        }

        async def _send() -> None:
            if self.is_active_turn(turn_id):
                await send_json(meta)
                await send_bin(audio_data)

        await self._safe_send(_send)

    async def set_state(self, new_state: VoiceState, force: bool = False) -> None:
        """Chuyển trạng thái State Machine và phát sự kiện `voice.state` về client."""
        if not force and (self.state == new_state or self.state == VoiceState.ERROR):
            return
        self.state = new_state
        if new_state == VoiceState.ERROR and self.current_turn:
            self.current_turn.clear()
        await self.emit_event("voice.state", turn_id=self.current_turn_id, state=new_state.value)

    # --- B. Quản lý Task, Lịch sử & Đóng phiên ---
    def _spawn_task(self, coro: Coroutine[Any, Any, Any]) -> asyncio.Task[Any]:
        task = asyncio.create_task(coro)
        self.active_tasks.add(task)
        task.add_done_callback(self.active_tasks.discard)
        return task

    async def cancel_tasks(self) -> None:
        """Hủy an toàn toàn bộ task nền đang chạy của phiên (trừ task hiện tại)."""
        current = _cur_task()
        tasks = [t for t in self.active_tasks if t is not current and not t.done()]
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self.active_tasks.difference_update(t for t in list(self.active_tasks) if t.done())

    async def _replace_turn(self, new_turn: TurnState | None = None) -> str | None:
        old_turn = self.current_turn
        old_turn_id = old_turn.turn_id if old_turn else None
        self.current_turn = new_turn
        await self.cancel_tasks()
        if old_turn:
            old_turn.clear()
        return old_turn_id

    async def close(self) -> None:
        """Đóng toàn bộ phiên thoại và giải phóng tài nguyên (idempotent)."""
        if self._cleanup_done:
            return
        self.closed = True
        self._cleanup_done = True
        await self._replace_turn()
        self.history.clear()

    def add_history(self, role: str, content: str) -> None:
        max_messages = max(0, settings.voice_max_history_pairs * 2)
        if max_messages == 0:
            self.history.clear()
            return
        self.history.append({"role": role, "content": content})
        if len(self.history) > max_messages:
            self.history = self.history[-max_messages:]

    def build_messages(self) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        if settings.llm_system_prompt:
            messages.append({"role": "system", "content": settings.llm_system_prompt})
        messages.extend(self.history)
        return messages

    # --- C. Bảo vệ Turn & Xử lý lỗi ---
    def is_active_turn(self, turn_id: str | None) -> bool:
        """Kiểm tra phiên còn mở, chưa vào `ERROR` và `turn_id` khớp lượt hiện tại."""
        return (
            not self.closed
            and self.state != VoiceState.ERROR
            and self.current_turn is not None
            and bool(turn_id)
            and turn_id == self.current_turn.turn_id
        )

    async def _fail_turn(
        self, code: str, message: str, *, turn_id: str | None = None, stop_playback: bool = False
    ) -> None:
        if self.closed or self.state == VoiceState.ERROR:
            return
        if turn_id and not self.is_active_turn(turn_id):
            return
        tid = turn_id or self.current_turn_id
        active_only = bool(turn_id)
        if stop_playback and tid:
            await self.emit_event("playback.stop", turn_id=tid, active_turn_only=active_only)
        await self.emit_event(
            "session.error", code=code, message=message, turn_id=tid, active_turn_only=active_only
        )
        await self.set_state(VoiceState.ERROR)

    async def _fail_from_exc(
        self,
        turn_id: str,
        exc: BaseException,
        *,
        default_code: str = "PIPELINE_ERROR",
        stop_playback: bool = False,
    ) -> None:
        if isinstance(exc, services.ServiceError):
            if exc.raw_payload is not None:
                logger.error(
                    "Lỗi service turn [%s] (%s): %s | payload=%r",
                    turn_id,
                    exc.code,
                    exc,
                    exc.raw_payload,
                )
            else:
                logger.error("Lỗi service turn [%s] (%s): %s", turn_id, exc.code, exc)
            code = exc.code
        else:
            logger.exception("Lỗi pipeline turn [%s]: %s", turn_id, exc)
            code = default_code
        await self._fail_turn(
            code,
            services.get_client_error_message(code, exc),
            turn_id=turn_id,
            stop_playback=stop_playback or self.state == VoiceState.SPEAKING,
        )

    # --- D. Pipeline LLM -> TTS & Phản hồi lượt thoại ---
    async def _finalize_llm(
        self,
        turn_id: str,
        user_text: str,
        chunks: list[str],
        streamer: TTSStreamer,
        queue: asyncio.Queue[tuple[str, bool] | None],
    ) -> None:
        for sentence in streamer.feed():
            await queue.put((sentence, False))
        if full_text := "".join(chunks).strip():
            await self.emit_event(
                "assistant.text.done", turn_id=turn_id, text=full_text, active_turn_only=True
            )
            if self.is_active_turn(turn_id):
                self.add_history("user", user_text)
                self.add_history("assistant", full_text)
        await queue.put(None)

    async def _produce_llm(
        self,
        turn_id: str,
        queue: asyncio.Queue[tuple[str, bool] | None],
        user_text: str,
        first_sentence_event: asyncio.Event,
    ) -> None:
        """Stream token từ LLM về client đồng thời tách câu đẩy sang hàng đợi TTS."""
        streamer, chunks, flushed = TTSStreamer(), [], False
        try:
            messages = [*self.build_messages(), {"role": "user", "content": user_text}]
            async with _closing_stream(services.llm_stream(messages)) as llm_gen:
                async for raw_delta in llm_gen:
                    if not self.is_active_turn(turn_id):
                        break
                    delta = raw_delta if chunks else raw_delta.lstrip("\r\n ")
                    if not delta:
                        continue
                    chunks.append(delta)
                    await self.emit_event(
                        "assistant.text.delta", turn_id=turn_id, text=delta, active_turn_only=True
                    )
                    for sentence in streamer.feed(delta):
                        first_sentence_event.set()
                        await queue.put((sentence, False))
            first_sentence_event.set()
            if self.is_active_turn(turn_id):
                await self._finalize_llm(turn_id, user_text, chunks, streamer, queue)
                flushed = True
        except services.LLMError:
            raise
        except Exception as exc:
            logger.exception("Lỗi LLM không xác định turn [%s]: %s", turn_id, exc)
            raise services.LLMError(
                services.get_client_error_message("LLM_STREAM_ERROR"),
                code="LLM_STREAM_ERROR",
            ) from exc
        finally:
            first_sentence_event.set()
            if not flushed:
                _drain_queue(queue)
                with contextlib.suppress(Exception):
                    queue.put_nowait(None)

    async def _maybe_enqueue_thinking_ack(
        self,
        turn_id: str,
        first_sentence_event: asyncio.Event,
        queue: asyncio.Queue[tuple[str, bool] | None],
    ) -> None:
        """Phát tối đa 2 nấc câu đệm chờ qua TTS nếu LLM/Mipo lâu chưa có câu đủ để đọc."""
        stages = (
            (settings.thinking_ack_delay_seconds, settings.thinking_ack_text),
            (settings.thinking_ack_second_delay_seconds, settings.thinking_ack_second_text),
        )
        for delay, text in stages:
            if delay <= 0 or not text.strip():
                break
            try:
                await asyncio.wait_for(first_sentence_event.wait(), timeout=delay)
                return
            except TimeoutError:
                if first_sentence_event.is_set() or not self.is_active_turn(turn_id):
                    return
                await queue.put((normalize_tts(text), True))

    async def _stream_sentence_audio(
        self, turn_id: str, sentence: str, chunk_id: int, *, is_ack: bool = False
    ) -> int:
        try:
            async with _closing_stream(services.tts_stream(sentence)) as tts_gen:
                async for pcm_chunk, sample_rate in tts_gen:
                    if not self.is_active_turn(turn_id):
                        return chunk_id
                    if self.state != VoiceState.SPEAKING:
                        await self.set_state(VoiceState.SPEAKING)
                    await self.emit_audio_chunk(
                        turn_id, chunk_id, pcm_chunk, sample_rate=sample_rate
                    )
                    chunk_id += 1
        except Exception as exc:
            if not is_ack:
                raise
            logger.warning("Bỏ qua lỗi TTS câu đệm turn [%s]: %s", turn_id, exc)
        return chunk_id

    async def _stream_tts(
        self, turn_id: str, queue: asyncio.Queue[tuple[str, bool] | None]
    ) -> None:
        """Rút từng câu từ queue, phát TTS và chốt `IDLE` hoặc `assistant.audio.done`."""
        chunk_id = 1
        try:
            while self.is_active_turn(turn_id):
                item = await queue.get()
                if item is None or not self.is_active_turn(turn_id):
                    break
                sentence, is_ack = item
                chunk_id = await self._stream_sentence_audio(
                    turn_id, sentence, chunk_id, is_ack=is_ack
                )

            if not self.is_active_turn(turn_id):
                return
            if self.state == VoiceState.THINKING:
                await self.set_state(VoiceState.IDLE)
            elif self.state == VoiceState.SPEAKING:
                await self.emit_event(
                    "assistant.audio.done", turn_id=turn_id, active_turn_only=True
                )
        except services.TTSError:
            raise
        except Exception as exc:
            logger.exception("Lỗi TTS không xác định turn [%s]: %s", turn_id, exc)
            raise services.TTSError(
                services.get_client_error_message("TTS_STREAM_ERROR"),
                code="TTS_STREAM_ERROR",
            ) from exc

    async def _speak_prompt(self, turn_id: str, prompt: str) -> None:
        if not self.is_active_turn(turn_id):
            return
        await self.emit_event(
            "assistant.text.done", turn_id=turn_id, text=prompt, active_turn_only=True
        )
        queue: asyncio.Queue[tuple[str, bool] | None] = asyncio.Queue(maxsize=8)
        queue.put_nowait((normalize_tts(prompt), False))
        queue.put_nowait(None)
        await self._stream_tts(turn_id, queue)

    async def _run_pipeline(self, turn_id: str, final_text: str) -> None:
        """Chạy song song Producer (LLM), Consumer (TTS) và Thinking Ack qua `asyncio.TaskGroup`."""
        queue: asyncio.Queue[tuple[str, bool] | None] = asyncio.Queue(maxsize=8)
        first_sentence_event = asyncio.Event()
        try:
            async with asyncio.TaskGroup() as tg:
                tg.create_task(self._produce_llm(turn_id, queue, final_text, first_sentence_event))
                tg.create_task(self._stream_tts(turn_id, queue))
                tg.create_task(
                    self._maybe_enqueue_thinking_ack(turn_id, first_sentence_event, queue)
                )
        except* Exception as eg:
            err = eg.exceptions[0]
            _drain_queue(queue)
            await self._fail_from_exc(turn_id, err, stop_playback=True)

    async def _finish_stt(self, turn: TurnState, stt: services.STTClient) -> str:
        last_partial = turn.last_partial_text.strip()
        try:
            final_text = (await stt.finish()).strip()
        except services.STTError as stt_err:
            if stt_err.code == "STT_TIMEOUT" and last_partial:
                logger.warning(
                    "STT timeout [%s], dùng partial fallback (%d ký tự).",
                    turn.turn_id,
                    len(last_partial),
                )
                return last_partial
            raise
        return final_text or last_partial

    async def _respond(self, turn_id: str, final_text: str) -> None:
        if not self.is_active_turn(turn_id):
            return
        await self.emit_event(
            "transcript.final", turn_id=turn_id, text=final_text, active_turn_only=True
        )
        if not final_text:
            await self._speak_prompt(turn_id, "Tôi chưa nghe rõ, bạn vui lòng nói lại nhé.")
        elif is_filler(final_text):
            await self._speak_prompt(
                turn_id, "Tôi đang lắng nghe, bạn hãy nói rõ câu hỏi hoặc yêu cầu nhé."
            )
        else:
            await self._run_pipeline(turn_id, final_text)

    # --- E. Luồng STT tuyến tính, VAD & Smart Turn trong pha LISTENING ---
    async def _run_stt_turn(self, turn: TurnState) -> None:
        """Luồng chính của lượt: kết nối STT -> xả `audio_queue` -> chốt text -> trả lời."""
        stt: services.STTClient | None = None
        forward_task: asyncio.Task[Any] | None = None
        try:
            stt = await services.STTClient.connect(self.session_id, turn.turn_id)
            if not self.is_active_turn(turn.turn_id):
                return
            turn.stt_ready = True
            if self.state == VoiceState.LISTENING and not turn.finishing:
                forward_task = self._spawn_task(self._forward_stt(stt, turn.turn_id))
                turn.no_speech_task = self._spawn_task(self._watch_no_speech_timeout(turn.turn_id))

            while (chunk := await turn.audio_queue.get()) is not None:
                turn.audio_queue_bytes = max(0, turn.audio_queue_bytes - len(chunk))
                if not self.is_active_turn(turn.turn_id):
                    return
                await stt.send_audio(chunk)

            await _stop_task(forward_task)
            forward_task = None
            if not self.is_active_turn(turn.turn_id):
                return

            final_text = await self._finish_stt(turn, stt)
            stt = None
            await self._respond(turn.turn_id, final_text)
        except Exception as exc:
            await _stop_task(forward_task)
            forward_task = None
            await self._fail_from_exc(turn.turn_id, exc)
        finally:
            if self.state != VoiceState.ERROR:
                await _stop_task(forward_task)
            if stt:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await stt.close()
            turn.clear_current_task("stt_task")

    async def _run_smart_turn(self, turn_id: str) -> None:
        """Chạy Smart Turn ONNX theo lịch giãn dần (0.3s, 1.0s, 2.0s); dứt câu thì `finish_turn`."""
        try:
            for delay in (0.3, 0.7, 1.0):
                await asyncio.sleep(delay)
                turn = self.current_turn
                if (
                    not turn
                    or not self.is_active_turn(turn_id)
                    or self.state != VoiceState.LISTENING
                    or turn.is_vad_speaking
                ):
                    return
                prob = await asyncio.wait_for(
                    services.smart_turn_detector.predict(turn.get_audio()),
                    timeout=settings.smart_turn_inference_timeout_seconds,
                )
                logger.info("Smart Turn [%s]: %.3f", turn_id, prob)
                if (
                    prob >= settings.smart_turn_threshold
                    and self.is_active_turn(turn_id)
                    and not turn.is_vad_speaking
                    and self.state == VoiceState.LISTENING
                ):
                    await self.finish_turn(turn_id)
                    return
        except TimeoutError:
            logger.warning("Smart Turn timeout: %s", turn_id)
        except Exception:
            logger.exception("Smart Turn error: %s", turn_id)
        finally:
            if self.current_turn:
                self.current_turn.clear_current_task("smart_turn_task")

    async def _watch_no_speech_timeout(self, turn_id: str) -> None:
        try:
            await asyncio.sleep(settings.turn_no_speech_timeout_seconds)
            turn = self.current_turn
            if (
                turn
                and self.is_active_turn(turn_id)
                and self.state == VoiceState.LISTENING
                and not turn.has_speech
            ):
                logger.info("Hết thời gian chờ giọng nói turn [%s], đưa về IDLE.", turn_id)
                await self.cancel_turn(turn_id)
        finally:
            if self.current_turn:
                self.current_turn.clear_current_task("no_speech_task")

    async def _handle_vad(self, turn_id: str, vad_state: str) -> None:
        turn = self.current_turn
        if not turn or not self.is_active_turn(turn_id):
            return
        if vad_state == "speech_started":
            turn.is_vad_speaking, turn.has_speech = True, True
            turn.last_speech_time = time.monotonic()
            turn.cancel_watchers()
        elif vad_state == "speech_ended":
            turn.is_vad_speaking = False
            turn.last_speech_time = time.monotonic()
            has_pending = turn.smart_turn_task is not None and not turn.smart_turn_task.done()
            if (
                services.smart_turn_detector.is_ready
                and turn.has_speech
                and self.state == VoiceState.LISTENING
                and not has_pending
            ):
                turn.smart_turn_task = self._spawn_task(self._run_smart_turn(turn_id))

    async def _handle_stt_event(self, turn_id: str, event: dict[str, Any]) -> None:
        etype = event.get("type")
        if etype == "partial":
            text = event.get("text", "")
            if (turn := self.current_turn) and text != turn.last_partial_text:
                turn.last_partial_text = text
                if text.strip():
                    turn.has_speech, turn.last_speech_time = True, time.monotonic()
                    turn.cancel_task("no_speech_task")
                await self.emit_event(
                    "transcript.partial", turn_id=turn_id, text=text, active_turn_only=True
                )
        elif etype == "vad" and (vad_state := event.get("state") or event.get("vad_type")):
            await self._handle_vad(turn_id, vad_state)
        elif etype == "error":
            raise services.STTError(
                event.get("message", "Lỗi STT"),
                code=event.get("error_code") or event.get("code") or "STT_ERROR",
                raw_payload=event,
            )

    async def _forward_stt(self, stt: services.STTClient, turn_id: str) -> None:
        try:
            async for event in stt.events():
                if not self.is_active_turn(turn_id) or self.state != VoiceState.LISTENING:
                    break
                await self._handle_stt_event(turn_id, event)
        except Exception as exc:
            if self.is_active_turn(turn_id) and self.state == VoiceState.LISTENING:
                await self._fail_from_exc(turn_id, exc, default_code="STT_FORWARD_ERROR")

    def is_silence_timeout(self) -> bool:
        """Kiểm tra người dùng đã nói rồi nhưng im lặng vượt ngưỡng fallback."""
        turn = self.current_turn
        if not turn or not turn.has_speech or turn.last_speech_time <= 0:
            return False
        base = (
            settings.smart_turn_fallback_seconds
            if services.smart_turn_detector.is_ready
            else settings.no_smart_turn_silence_seconds
        )
        timeout = max(8.0, base * 2) if turn.is_vad_speaking else base
        return (time.monotonic() - turn.last_speech_time) >= timeout

    async def handle_audio_frame(self, pcm_data: bytes) -> None:
        """Nhận PCM từ mic: kiểm tra kích thước, đệm Smart Turn, xếp `audio_queue` và xét fallback."""
        turn = self.current_turn
        even_len = len(pcm_data) & ~1
        if (
            self.closed
            or self.state != VoiceState.LISTENING
            or not turn
            or turn.finishing
            or even_len == 0
        ):
            return
        if even_len > MAX_AUDIO_FRAME_BYTES:
            await self._fail_turn(
                "MESSAGE_TOO_LARGE",
                "Khung âm thanh vượt quá giới hạn 1 MiB.",
                turn_id=turn.turn_id,
            )
            return
        if turn.audio_queue_bytes + even_len > MAX_AUDIO_QUEUE_BYTES:
            logger.warning(
                "Tràn hàng đợi audio turn [%s] (%d + %d > %d bytes).",
                turn.turn_id,
                turn.audio_queue_bytes,
                even_len,
                MAX_AUDIO_QUEUE_BYTES,
            )
            await self._fail_turn(
                "AUDIO_QUEUE_OVERFLOW",
                "Hàng đợi âm thanh bị quá tải, vui lòng thử lại.",
                turn_id=turn.turn_id,
            )
            return

        pcm = pcm_data[:even_len]
        if services.smart_turn_detector.is_ready:
            turn.buffer_audio(pcm)
        turn.audio_queue_bytes += even_len
        turn.audio_queue.put_nowait(pcm)

        if turn.stt_ready and turn.has_speech and self.is_silence_timeout():
            await self.finish_turn(turn.turn_id)

    # --- F. Điều khiển vòng đời Turn, Barge-in & Tiếp nhận Event WebSocket ---
    async def _open_listening_turn(self, *, emit_stop_playback: bool = False) -> None:
        new_turn = TurnState(turn_id=f"turn_{uuid.uuid4().hex[:8]}")
        old_turn_id = await self._replace_turn(new_turn)
        if self.closed:
            self.current_turn = None
            return
        if emit_stop_playback and old_turn_id:
            await self.emit_event("playback.stop", turn_id=old_turn_id)
        await self.set_state(VoiceState.LISTENING, force=True)
        if not self.closed and self.current_turn is new_turn:
            new_turn.stt_task = self._spawn_task(self._run_stt_turn(new_turn))

    async def start_turn(self) -> None:
        async with self.turn_lock:
            if not self.closed:
                await self._open_listening_turn()

    async def interrupt_turn(self, turn_id: str | None = None) -> None:
        async with self.turn_lock:
            if self.closed or self.state in (VoiceState.LISTENING, VoiceState.ERROR):
                return
            if turn_id and self.current_turn and turn_id != self.current_turn.turn_id:
                return
            await self._open_listening_turn(emit_stop_playback=True)

    async def finish_turn(self, turn_id: str | None = None) -> None:
        async with self.turn_lock:
            turn = self.current_turn
            if (
                not self.is_active_turn(turn_id)
                or self.state != VoiceState.LISTENING
                or not turn
                or turn.finishing
            ):
                return
            turn.finishing = True
            turn.cancel_watchers()
            await self.set_state(VoiceState.THINKING)
            turn.audio_queue.put_nowait(None)

    async def cancel_turn(self, turn_id: str | None = None) -> None:
        async with self.turn_lock:
            if self.closed or self.state == VoiceState.ERROR:
                return
            if not self.current_turn and self.state == VoiceState.IDLE:
                return
            if turn_id and (not self.current_turn or turn_id != self.current_turn.turn_id):
                return
            old_turn_id = await self._replace_turn()
            await self.emit_event("playback.stop", turn_id=old_turn_id)
            await self.set_state(VoiceState.IDLE, force=True)

    async def complete_playback(self, turn_id: str | None = None) -> None:
        async with self.turn_lock:
            if self.is_active_turn(turn_id) and self.state == VoiceState.SPEAKING:
                await self.set_state(VoiceState.IDLE)

    async def handle_event(self, event: dict[str, Any]) -> None:
        etype = event.get("type")
        if etype == "turn.start":
            await self.start_turn()
        elif etype == "turn.interrupt":
            await self.interrupt_turn(event.get("turn_id"))
        elif etype == "turn.finish":
            await self.finish_turn(event.get("turn_id"))
        elif etype == "session.cancel":
            await self.cancel_turn(event.get("turn_id"))
        elif etype == "playback.done":
            await self.complete_playback(event.get("turn_id"))
