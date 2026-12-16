"""Module điều phối phiên thoại (VoiceSession).

Chịu trách nhiệm:
- Quản lý phiên thoại và State Machine (`idle`, `listening`, `thinking`, `speaking`, `error`).
- Điều phối luồng thời gian thực: WebSocket Audio -> STT -> Smart Turn -> LLM -> TTS.
- Hỗ trợ ngắt lời (Barge-in): hủy đúng tác vụ phản hồi LLM/TTS cũ, giữ WebSocket & lịch sử hợp lệ,
  mở kết nối STT mới ở nền và đệm FIFO pre-roll audio.
- Quản lý lịch sử hội thoại theo cặp `user` / `assistant` và dọn dẹp tài nguyên an toàn.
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


# =============================================================================
# 1. Helper chung (Queue, Current Task & Stream Cleanup)
# =============================================================================
def _drain_queue(queue: asyncio.Queue[Any]) -> None:
    """Xả toàn bộ phần tử còn tồn trong hàng đợi `asyncio.Queue` mà không block."""
    while not queue.empty():
        queue.get_nowait()


def _cur_task() -> asyncio.Task[Any] | None:
    """Trả về task asyncio hiện tại hoặc `None` nếu đang chạy ngoài event loop."""
    with contextlib.suppress(RuntimeError):
        return asyncio.current_task()
    return None


@contextlib.asynccontextmanager
async def _closing_stream(stream: Any):
    """Đảm bảo async generator LLM/TTS được `aclose()` ngay khi break, return hoặc cancel."""
    try:
        yield stream
    finally:
        aclose = getattr(stream, "aclose", None)
        if callable(aclose):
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
    """Lưu trạng thái và tài nguyên gắn với một lượt thoại (`turn`)."""

    turn_id: str                                                                  # ID định danh duy nhất của lượt thoại
    stt_client: services.STTClient | None = None                                  # Kết nối Qwen3-ASR phục vụ pha LISTENING
    stt_connecting: bool = False                                                  # Đang bắt tay STT ở nền, tạm đệm FIFO audio
    finish_requested: bool = False                                                # Người dùng đã bấm kết thúc lượt trong lúc STT đang bắt tay/xả FIFO
    failed: bool = False                                                          # Cờ chặn `_fail_turn` phát trùng `session.error` trên cùng turn
    has_speech: bool = False                                                      # Đã ghi nhận tiếng nói thật trong lượt hay chưa
    is_vad_speaking: bool = False                                                 # Cờ báo người dùng đang nói theo sự kiện VAD
    started_at: float = field(default_factory=time.monotonic)                     # Mốc monotonic bắt đầu lượt nghe
    last_speech_time: float = 0.0                                                 # Mốc monotonic gần nhất còn thấy speech/partial
    turn_audio_buffer: deque[bytes] = field(default_factory=deque)                # Bộ đệm vòng PCM gần nhất (~8s) cho Smart Turn
    turn_audio_bytes: int = 0                                                     # Tổng số byte hiện nằm trong `turn_audio_buffer`
    pending_stt_audio: deque[bytes] = field(default_factory=deque)                # Hàng đợi FIFO giữ pre-roll/PCM trong lúc STT bắt tay
    pending_stt_bytes: int = 0                                                    # Tổng số byte hiện nằm trong `pending_stt_audio`
    last_partial_text: str = ""                                                   # Bản nhận dạng tạm gần nhất (dự phòng khi STT timeout)
    smart_turn_task: asyncio.Task[Any] | None = field(default=None, repr=False)   # Task chạy dự đoán ngắt câu Smart Turn
    stt_forward_task: asyncio.Task[Any] | None = field(default=None, repr=False)  # Task đọc event từ `stt_client`
    no_speech_task: asyncio.Task[Any] | None = field(default=None, repr=False)    # Task watchdog giới hạn chờ tiếng nói đầu vào
    stt_connect_task: asyncio.Task[Any] | None = field(default=None, repr=False)  # Task mở kết nối STT và xả FIFO ở nền

    def buffer_audio(self, pcm: bytes) -> None:
        """Đệm PCM vào bộ đệm vòng cho Smart Turn và cắt phần cũ khi vượt `turn_max_audio_bytes`."""
        self.turn_audio_buffer.append(pcm)
        self.turn_audio_bytes += len(pcm)
        while self.turn_audio_bytes > settings.turn_max_audio_bytes and self.turn_audio_buffer:
            self.turn_audio_bytes -= len(self.turn_audio_buffer.popleft())

    def buffer_pending_stt(self, pcm: bytes) -> bool:
        """Đệm FIFO PCM (bao gồm pre-roll) khi STT đang bắt tay; trả `False` nếu vượt trần thay vì cắt đầu câu."""
        if self.pending_stt_bytes + len(pcm) > settings.stt_pending_max_bytes:
            return False
        self.pending_stt_audio.append(pcm)
        self.pending_stt_bytes += len(pcm)
        return True

    def get_audio(self) -> bytes:
        """Ghép các khối PCM đang đệm thành một chuỗi byte liên tục cho Smart Turn."""
        return b"".join(self.turn_audio_buffer)

    def reset_audio(self) -> None:
        """Xóa toàn bộ bộ đệm âm thanh dành cho Smart Turn."""
        self.turn_audio_buffer.clear()
        self.turn_audio_bytes = 0

    def cancel_task(self, attr: str = "smart_turn_task") -> None:
        """Hủy an toàn task gắn với lượt thoại nếu không phải chính task đang chạy."""
        task = getattr(self, attr)
        if task and not task.done() and task is not _cur_task():
            task.cancel()
        setattr(self, attr, None)

    def clear_current_task(self, attr: str) -> None:
        """Xóa tham chiếu task `attr` trên turn nếu đang khớp với task hiện tại."""
        if getattr(self, attr) is _cur_task():
            setattr(self, attr, None)

    def clear(self) -> None:
        """Hủy các task nền của pha nghe, reset trạng thái VAD và xóa bộ đệm âm thanh."""
        for attr in ("smart_turn_task", "stt_forward_task", "no_speech_task", "stt_connect_task"):
            self.cancel_task(attr)
        self.stt_connecting = False
        self.finish_requested = False
        self.has_speech = False
        self.is_vad_speaking = False
        self.reset_audio()
        self.pending_stt_audio.clear()
        self.pending_stt_bytes = 0

    async def cancel_connect(self) -> None:
        """Hủy và chờ `stt_connect_task` kết thúc hẳn để đóng sạch socket STT đang bắt tay."""
        task, self.stt_connect_task = self.stt_connect_task, None
        if task and not task.done() and task is not _cur_task():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

    async def close(self) -> None:
        """Dọn toàn bộ tài nguyên nội bộ của turn và đóng kết nối STT nếu còn giữ."""
        await self.cancel_connect()
        self.clear()
        stt, self.stt_client = self.stt_client, None
        if stt:
            with contextlib.suppress(Exception):
                await stt.close()


# =============================================================================
# 3. Bộ điều phối phiên thoại (VoiceSession)
# =============================================================================
@dataclass
class VoiceSession:
    """Phiên tương tác thoại gắn với một kết nối WebSocket client."""

    session_id: str                                                              # ID định danh phiên kết nối
    state: VoiceState = VoiceState.IDLE                                          # Trạng thái hiện tại của State Machine
    history: list[dict[str, str]] = field(default_factory=list)                  # Lịch sử hội thoại gửi kèm cho LLM
    current_turn: TurnState | None = None                                        # Lượt thoại đang hoạt động
    active_tasks: set[asyncio.Task[Any]] = field(default_factory=set)            # Tập toàn bộ task chạy nền trong phiên
    response_tasks: set[asyncio.Task[Any]] = field(default_factory=set, repr=False)  # Tập con chỉ gồm task phản hồi (LLM/TTS/fallback) để hủy khi Barge-in
    closed: bool = False                                                         # Cờ báo kết nối WebSocket đã đóng
    _cleanup_done: bool = field(default=False, repr=False)                       # Đảm bảo `close()` chỉ giải phóng 1 lần

    send_json_cb: Callable[[dict[str, Any]], Awaitable[None]] | None = None      # Callback gửi gói JSON sự kiện
    send_binary_cb: Callable[[bytes], Awaitable[None]] | None = None             # Callback gửi byte PCM nhị phân
    send_lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)    # Khóa tuần tự hóa ghi WebSocket
    turn_lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)    # Khóa bảo vệ chuyển đổi start/interrupt/finish/cancel turn

    @property
    def current_turn_id(self) -> str | None:
        """ID của lượt thoại đang hoạt động (nếu có)."""
        return self.current_turn.turn_id if self.current_turn else None

    # -------------------------------------------------------------------------
    # A. Giao tiếp WebSocket & State Machine
    # -------------------------------------------------------------------------
    async def _safe_send(self, send: Callable[[], Awaitable[None]]) -> None:
        """Gửi WebSocket an toàn dưới `send_lock`, đánh dấu `closed` nếu client đã ngắt kết nối."""
        try:
            async with self.send_lock:
                if not self.closed:
                    await send()
        except (ConnectionError, WebSocketDisconnect, ConnectionClosed, OSError):
            self.closed = True
        except Exception as exc:
            detail = f"{type(exc).__name__}: {exc}".lower()
            if any(k in detail for k in ("disconnect", "closed", "close message", "not connected")):
                self.closed = True
            else:
                logger.warning("Lỗi gửi WebSocket (%s): %s", type(exc).__name__, exc)

    async def emit_event(
        self, event_type: str, *, active_turn_only: bool = False, **kwargs: Any
    ) -> None:
        """Gửi một sự kiện JSON có gắn `session_id` về client; kiểm tra lại turn dưới `send_lock` nếu cần."""
        if self.closed or not self.send_json_cb:
            return
        send_json = self.send_json_cb
        turn_id = kwargs.get("turn_id")
        payload = {"type": event_type, "session_id": self.session_id, **kwargs}

        async def _send() -> None:
            if active_turn_only and not self.is_active_turn(turn_id, not_error=True):
                return
            await send_json(payload)

        await self._safe_send(_send)

    async def emit_audio_chunk(
        self, turn_id: str, chunk_id: int, audio_data: bytes, *, sample_rate: int | None = None
    ) -> None:
        """Gửi cặp metadata JSON + binary PCM 16-bit liền kề trong cùng 1 lần giữ `send_lock`."""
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

        # Gửi metadata và binary liên tiếp trong 1 lock, đồng thời kiểm tra lại turn để chặn chunk cũ sau Barge-in
        async def _send() -> None:
            if not self.is_active_turn(turn_id, not_error=True):
                return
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

    # -------------------------------------------------------------------------
    # B. Quản lý Task, Lịch sử & Đóng phiên
    # -------------------------------------------------------------------------
    def _spawn_task(self, coro: Coroutine[Any, Any, Any], *, response: bool = False) -> asyncio.Task[Any]:
        """Khởi tạo task chạy nền và tự động gỡ khỏi tập theo dõi khi kết thúc."""
        task = asyncio.create_task(coro)
        self.active_tasks.add(task)
        task.add_done_callback(self.active_tasks.discard)
        if response:
            self.response_tasks.add(task)
            task.add_done_callback(self.response_tasks.discard)
        return task

    async def cancel_tasks(self, *, response_only: bool = False) -> None:
        """Hủy an toàn task nền (mặc định toàn bộ `active_tasks`, hoặc chỉ `response_tasks` khi Barge-in)."""
        target = self.response_tasks if response_only else self.active_tasks
        current = _cur_task()
        tasks = [t for t in target if t is not current and not t.done()]
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        # Xóa tại chỗ để giữ nguyên object `set` đã bind cho `add_done_callback`
        target.difference_update(t for t in list(target) if t.done())
        if not response_only:
            self.response_tasks.difference_update(t for t in list(self.response_tasks) if t.done())

    async def _replace_turn(
        self, new_turn: TurnState | None = None, *, response_only: bool = False
    ) -> str | None:
        """Thay `current_turn`, hủy task liên quan và đóng sạch turn cũ; trả về `old_turn_id`."""
        old_turn = self.current_turn
        old_turn_id = old_turn.turn_id if old_turn else None
        self.current_turn = new_turn
        await self.cancel_tasks(response_only=response_only)
        if old_turn:
            await old_turn.close()
        return old_turn_id

    async def close(self) -> None:
        """Đóng toàn bộ phiên thoại và giải phóng tài nguyên (chạy tối đa 1 lần)."""
        if self._cleanup_done:
            return
        self.closed = True
        self._cleanup_done = True
        await self._replace_turn()
        self.history.clear()

    def add_history(self, role: str, content: str) -> None:
        """Lưu lượt hỏi/đáp vào lịch sử và cắt bớt theo giới hạn `voice_max_history_pairs`."""
        max_messages = max(0, settings.voice_max_history_pairs * 2)
        if max_messages == 0:
            self.history.clear()
            return
        self.history.append({"role": role, "content": content})
        if len(self.history) > max_messages:
            self.history = self.history[-max_messages:]

    def build_messages(self) -> list[dict[str, str]]:
        """Tạo danh sách message chuẩn Chat Completions (kèm system prompt) để gửi LLM."""
        messages: list[dict[str, str]] = []
        if settings.llm_system_prompt:
            messages.append({"role": "system", "content": settings.llm_system_prompt})
        messages.extend(self.history)
        return messages

    # -------------------------------------------------------------------------
    # C. Bảo vệ Turn & Xử lý lỗi
    # -------------------------------------------------------------------------
    def is_active_turn(
        self, turn_id: str | None, *, allow_empty: bool = False, not_error: bool = False
    ) -> bool:
        """Kiểm tra phiên còn mở và `turn_id` khớp với lượt thoại hiện tại."""
        if self.closed or not self.current_turn or (not_error and self.state == VoiceState.ERROR):
            return False
        # Chỉ kiểm tra `isinstance(..., str)` 1 lần; từ chối kiểu dữ liệu lạ (int, list...) đến từ JSON
        if isinstance(turn_id, str):
            return turn_id == self.current_turn.turn_id if turn_id.strip() else allow_empty
        return allow_empty and turn_id is None

    async def _fail_turn(
        self,
        code: str,
        message: str,
        turn_id: str | None = None,
        stop_playback: bool = False,
        queue: asyncio.Queue[Any] | None = None,
    ) -> None:
        """Dừng phát loa (nếu cần), xả queue, báo `session.error` và đưa phiên về `ERROR`."""
        if self.state == VoiceState.ERROR or (turn_id and not self.is_active_turn(turn_id)):
            return
        turn = self.current_turn
        if turn is not None:
            if turn.failed:
                return
            turn.failed = True
        if queue is not None:
            _drain_queue(queue)
        # Chỉ đóng tài nguyên bên trong turn và giữ nguyên `current_turn` để `voice.state` còn mang `turn_id`
        if turn:
            await turn.close()
        tid = turn_id or self.current_turn_id
        active_only = bool(turn_id)
        if stop_playback and tid:
            await self.emit_event("playback.stop", turn_id=tid, active_turn_only=active_only)
        await self.emit_event(
            "session.error", code=code, message=message, turn_id=tid, active_turn_only=active_only
        )
        await self.set_state(VoiceState.ERROR)

    # -------------------------------------------------------------------------
    # D. Pipeline LLM -> TTS & Thực thi lượt thoại
    # -------------------------------------------------------------------------
    # --- Các hàm nhánh hỗ trợ cho LLM & TTS ---
    async def _finalize_llm(
        self,
        turn_id: str,
        user_text: str,
        chunks: list[str],
        streamer: TTSStreamer,
        queue: asyncio.Queue[str | None],
    ) -> None:
        """Vét phần câu cuối từ `TTSStreamer`, phát `assistant.text.done` và lưu cặp lịch sử."""
        for sentence in streamer.feed():
            await queue.put(sentence)
        if full_text := "".join(chunks).strip():
            await self.emit_event(
                "assistant.text.done", turn_id=turn_id, text=full_text, active_turn_only=True
            )
            if self.is_active_turn(turn_id, not_error=True):
                self.add_history("user", user_text)
                self.add_history("assistant", full_text)
        await queue.put(None)

    async def _produce_llm(self, turn_id: str, queue: asyncio.Queue[str | None], user_text: str) -> None:
        """Stream token từ LLM về client đồng thời tách câu đẩy sang hàng đợi TTS."""
        streamer, chunks, flushed = TTSStreamer(), [], False
        try:
            messages = self.build_messages() + [{"role": "user", "content": user_text}]
            async with _closing_stream(services.llm_stream(messages)) as llm_gen:
                async for raw_delta in llm_gen:
                    if not self.is_active_turn(turn_id, not_error=True):
                        break
                    # Cắt khoảng trắng/xuống dòng thừa ở token đầu tiên để UI hiển thị gọn
                    delta = raw_delta if chunks else raw_delta.lstrip("\r\n ")
                    if not delta:
                        continue
                    chunks.append(delta)
                    await self.emit_event(
                        "assistant.text.delta", turn_id=turn_id, text=delta, active_turn_only=True
                    )
                    for sentence in streamer.feed(delta):
                        await queue.put(sentence)

            if self.is_active_turn(turn_id, not_error=True):
                await self._finalize_llm(turn_id, user_text, chunks, streamer, queue)
                flushed = True
        except services.LLMError:
            # Cho phép LLMError đi thẳng lên TaskGroup giữ nguyên mã lỗi gốc
            raise
        except Exception as exc:
            logger.exception("Lỗi LLM không xác định turn [%s]: %s", turn_id, exc)
            raise services.LLMError(f"Lỗi LLM stream: {exc}", code="LLM_STREAM_ERROR") from exc
        finally:
            # Nếu stream bị hủy ngang (fail-fast hoặc Barge-in), xả hết câu dở để TTS dừng ngay
            if not flushed:
                _drain_queue(queue)
                with contextlib.suppress(Exception):
                    queue.put_nowait(None)

    async def _finish_tts(self, turn_id: str, remaining_duration: float = 0.0) -> None:
        """Kết thúc pha TTS: chuyển về `IDLE` ngay nếu rỗng, hoặc đợi client phát xong âm thanh."""
        # Edge case: LLM trả về rỗng/toàn ký tự bị lọc hoặc TTS không sinh chunk audio nào -> vẫn ở THINKING
        if self.state == VoiceState.THINKING:
            await self.set_state(VoiceState.IDLE)
            return
        if self.state != VoiceState.SPEAKING:
            return
        await self.emit_event("assistant.audio.done", turn_id=turn_id, active_turn_only=True)

        # Phòng trường hợp gói `playback.done` từ browser bị trễ/rớt, tự đưa về IDLE sau khi hết buffer
        async def _fallback() -> None:
            await asyncio.sleep(max(0.0, remaining_duration) + 0.8)
            if self.is_active_turn(turn_id) and self.state == VoiceState.SPEAKING:
                await self.set_state(VoiceState.IDLE)

        self._spawn_task(_fallback(), response=True)

    async def _stream_tts(self, turn_id: str, queue: asyncio.Queue[str | None]) -> None:
        """Rút từng câu từ queue, gọi ZeroTTS và stream raw PCM 16-bit kèm sample rate về client."""
        chunk_id, play_cursor = 1, 0.0
        try:
            while self.is_active_turn(turn_id, not_error=True):
                sentence = await queue.get()
                if sentence is None or not self.is_active_turn(turn_id, not_error=True):
                    break
                async with _closing_stream(services.tts_stream(sentence)) as tts_gen:
                    async for pcm_chunk, sample_rate in tts_gen:
                        if not self.is_active_turn(turn_id, not_error=True):
                            return
                        if self.state != VoiceState.SPEAKING:
                            await self.set_state(VoiceState.SPEAKING)
                        # Cộng dồn mốc dự kiến loa client phát hết audio đã gửi (PCM 16-bit mono)
                        play_cursor = max(play_cursor, time.monotonic()) + (
                            len(pcm_chunk) / (sample_rate * 2)
                        )
                        await self.emit_audio_chunk(
                            turn_id, chunk_id, pcm_chunk, sample_rate=sample_rate
                        )
                        chunk_id += 1

            if self.is_active_turn(turn_id, not_error=True):
                await self._finish_tts(turn_id, max(0.0, play_cursor - time.monotonic()))
        except services.TTSError:
            # Giữ nguyên mã lỗi TTSError chuyên biệt (HTTP_*, TTS_TIMEOUT...) thay vì bọc thành TTS_STREAM_ERROR
            raise
        except Exception as exc:
            logger.exception("Lỗi TTS không xác định turn [%s]: %s", turn_id, exc)
            raise services.TTSError(f"Lỗi TTS stream: {exc}", code="TTS_STREAM_ERROR") from exc

    async def _speak_prompt(self, turn_id: str, prompt: str) -> None:
        """Phát câu thoại cố định qua TTS (khi không nghe rõ hoặc chỉ nói từ đệm) mà không gọi LLM."""
        if not self.is_active_turn(turn_id):
            return
        await self.emit_event("assistant.text.done", turn_id=turn_id, text=prompt, active_turn_only=True)
        queue: asyncio.Queue[str | None] = asyncio.Queue(maxsize=8)
        queue.put_nowait(normalize_tts(prompt))
        queue.put_nowait(None)
        await self._stream_tts(turn_id, queue)

    async def _run_pipeline(self, turn_id: str, final_text: str) -> None:
        """Chạy song song Producer (LLM) và Consumer (TTS) qua `asyncio.TaskGroup` fail-fast."""
        queue: asyncio.Queue[str | None] = asyncio.Queue(maxsize=8)
        try:
            async with asyncio.TaskGroup() as tg:
                tg.create_task(self._produce_llm(turn_id, queue, final_text))
                tg.create_task(self._stream_tts(turn_id, queue))
        except* Exception as eg:
            # Mở lớp ExceptionGroup (kể cả lồng nhau) để lấy mã lỗi gốc (`ServiceError.code`)
            err: BaseException = eg
            while isinstance(err, BaseExceptionGroup):
                err = err.exceptions[0]
            if isinstance(err, services.ServiceError):
                logger.error("Lỗi service trong TaskGroup turn [%s]: %s", turn_id, err)
                code = err.code
            else:
                logger.exception("Lỗi pipeline turn [%s]: %s", turn_id, err)
                code = "PIPELINE_ERROR"
            await self._fail_turn(code, str(err), turn_id=turn_id, stop_playback=True, queue=queue)

    async def _finish_stt(self, turn_id: str, stt: services.STTClient | None) -> str:
        """Chốt transcript cuối từ STT, fallback sang bản partial nếu gặp `STT_TIMEOUT`."""
        turn = self.current_turn
        last_partial = turn.last_partial_text.strip() if turn else ""
        if not stt:
            return last_partial
        try:
            final_text = await stt.finish()
        except services.STTError as stt_err:
            if stt_err.code == "STT_TIMEOUT" and last_partial:
                logger.warning("STT timeout turn [%s], dùng partial dự phòng: '%s'", turn_id, last_partial)
                return last_partial
            raise
        return final_text or last_partial

    # --- Hàm chính điều phối xử lý trọn 1 lượt thoại ---
    async def _process_turn(self, turn_id: str, stt: services.STTClient | None) -> None:
        """Chốt văn bản đầu vào, lọc trường hợp rỗng/từ đệm và kích hoạt pipeline LLM -> TTS."""
        try:
            if not self.is_active_turn(turn_id):
                return
            final_text = await self._finish_stt(turn_id, stt)
            if not self.is_active_turn(turn_id):
                return

            if not final_text:
                await self.emit_event("transcript.final", turn_id=turn_id, text="", active_turn_only=True)
                await self._speak_prompt(turn_id, "Tôi chưa nghe rõ, bạn vui lòng nói lại nhé.")
                return

            await self.emit_event("transcript.final", turn_id=turn_id, text=final_text, active_turn_only=True)
            if is_filler(final_text):
                await self._speak_prompt(turn_id, "Tôi đang lắng nghe, bạn hãy nói rõ câu hỏi hoặc yêu cầu nhé.")
                return
            await self._run_pipeline(turn_id, final_text)
        except services.ServiceError as err:
            logger.error("Lỗi service turn [%s]: %s", turn_id, err)
            await self._fail_turn(err.code, str(err), turn_id=turn_id)
        except Exception as exc:
            logger.exception("Lỗi pipeline turn [%s]: %s", turn_id, exc)
            await self._fail_turn("PIPELINE_ERROR", str(exc), turn_id=turn_id)
        finally:
            if stt:
                with contextlib.suppress(Exception):
                    await stt.close()

    # -------------------------------------------------------------------------
    # E. Luồng STT, VAD & Smart Turn trong pha LISTENING
    # -------------------------------------------------------------------------
    # --- Các hàm nhánh xử lý sự kiện âm thanh/VAD ---
    async def _run_smart_turn(self, turn_id: str) -> None:
        """Chạy Smart Turn ONNX theo lịch giãn dần (0.3s, 1.0s, 2.0s); nếu dứt câu (>= threshold) thì gọi `finish_turn`."""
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
                logger.info("Smart Turn [%s]: %.3f (threshold=%.2f)", turn_id, prob, settings.smart_turn_threshold)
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
        """Hủy lượt nghe nếu người dùng hoàn toàn im lặng vượt quá `turn_no_speech_timeout_seconds`."""
        try:
            await asyncio.sleep(settings.turn_no_speech_timeout_seconds)
            turn = self.current_turn
            if (
                turn
                and self.is_active_turn(turn_id)
                and self.state == VoiceState.LISTENING
                and not turn.has_speech
            ):
                logger.info("Hết thời gian chờ giọng nói đầu vào turn [%s], đưa về IDLE.", turn_id)
                await self.cancel_turn(turn_id)
        finally:
            if self.current_turn:
                self.current_turn.clear_current_task("no_speech_task")

    async def _handle_vad(self, turn_id: str, vad_state: str) -> None:
        """Cập nhật trạng thái đang nói (`speech_started` / `speech_ended`) để bật hoặc hủy Smart Turn."""
        turn = self.current_turn
        if not turn or not self.is_active_turn(turn_id):
            return
        if vad_state == "speech_started":
            turn.is_vad_speaking, turn.has_speech = True, True
            turn.last_speech_time = time.monotonic()
            turn.cancel_task("no_speech_task")
            turn.cancel_task("smart_turn_task")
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
        """Phân phối sự kiện STT (`partial`, `vad`, `error`) khi đang ở pha `LISTENING`."""
        etype = event.get("type")
        if etype == "partial":
            text = event.get("text", "")
            if (turn := self.current_turn) and text != turn.last_partial_text:
                turn.last_partial_text = text
                if text.strip():
                    turn.has_speech, turn.last_speech_time = True, time.monotonic()
                    turn.cancel_task("no_speech_task")
                await self.emit_event("transcript.partial", turn_id=turn_id, text=text, active_turn_only=True)
        elif etype == "vad" and (vad_state := event.get("state") or event.get("vad_type")):
            logger.info("STT VAD event: %s", event)
            await self._handle_vad(turn_id, vad_state)
        elif etype == "error":
            raise services.STTError(
                event.get("message", "Lỗi STT"),
                code=event.get("error_code") or event.get("code") or "STT_ERROR",
            )

    async def _forward_stt(self, stt: services.STTClient, turn_id: str) -> None:
        """Lắng nghe liên tục event từ `STTClient` trong suốt pha `LISTENING` của turn."""
        try:
            async for event in stt.events():
                if not self.is_active_turn(turn_id) or self.state != VoiceState.LISTENING:
                    break
                await self._handle_stt_event(turn_id, event)
        except Exception as exc:
            code = exc.code if isinstance(exc, services.STTError) else "STT_FORWARD_ERROR"
            logger.error("Lỗi STT turn [%s]: %s", turn_id, exc)
            if self.is_active_turn(turn_id) and self.state == VoiceState.LISTENING:
                await self._fail_turn(code, str(exc), turn_id=turn_id)
        finally:
            if self.current_turn:
                self.current_turn.clear_current_task("stt_forward_task")

    def is_silence_timeout(self) -> bool:
        """Kiểm tra hết thời gian chờ giọng nói đầu vào hoặc đã ngừng nói quá ngưỡng fallback."""
        turn = self.current_turn
        if not turn:
            return False
        now = time.monotonic()
        if not turn.has_speech:
            return turn.started_at > 0 and (now - turn.started_at) >= settings.turn_no_speech_timeout_seconds
        if turn.last_speech_time <= 0:
            return False
        # Nếu thiếu model Smart Turn ONNX, dùng ngưỡng im lặng ngắn hơn để không chờ lâu
        base = (
            settings.smart_turn_fallback_seconds
            if services.smart_turn_detector.is_ready
            else settings.no_smart_turn_silence_seconds
        )
        timeout = max(8.0, base * 2) if turn.is_vad_speaking else base
        return (now - turn.last_speech_time) >= timeout

    # --- Hàm chính tiếp nhận audio từ mic ---
    async def handle_audio_frame(self, pcm_data: bytes) -> None:
        """Nhận frame PCM từ mic: lưu đệm Smart Turn, đệm FIFO hoặc gửi STT và kiểm tra timeout."""
        turn = self.current_turn
        if self.closed or self.state != VoiceState.LISTENING or not turn or not pcm_data:
            return
        if len(pcm_data) % 2 != 0:
            # Chuyển lỗi ngay thay vì cắt byte lẻ (làm lệch mẫu 16-bit) hoặc để state LISTENING flood error
            await self._fail_turn("INVALID_AUDIO_FORMAT", "Byte frame phải là số chẵn.", turn_id=turn.turn_id)
            return

        if services.smart_turn_detector.is_ready:
            turn.buffer_audio(pcm_data)
        if turn.stt_connecting:
            if not turn.buffer_pending_stt(pcm_data):
                logger.error(
                    "Bộ đệm chờ STT vượt giới hạn (%d bytes) turn [%s].",
                    settings.stt_pending_max_bytes,
                    turn.turn_id,
                )
                await self._fail_turn(
                    "STT_BUFFER_OVERFLOW",
                    "Kết nối nhận dạng giọng nói quá chậm khiến bộ đệm âm thanh bị đầy, vui lòng thử lại.",
                    turn_id=turn.turn_id,
                )
            return
        if turn.stt_client and turn.stt_client.is_active:
            try:
                await turn.stt_client.send_audio(pcm_data)
            except services.STTError as err:
                logger.error("Lỗi gửi audio tới STT turn [%s]: %s", turn.turn_id, err)
                await self._fail_turn(err.code, str(err), turn_id=turn.turn_id)
                return

        if (
            self.is_active_turn(turn.turn_id)
            and self.state == VoiceState.LISTENING
            and self.is_silence_timeout()
        ):
            if not turn.has_speech:
                logger.info("Hết thời gian chờ giọng nói đầu vào turn [%s], đưa về IDLE.", turn.turn_id)
                await self.cancel_turn(turn.turn_id)
            else:
                await self.finish_turn(turn.turn_id)

    # -------------------------------------------------------------------------
    # F. Điều khiển vòng đời Turn, Barge-in & Tiếp nhận Event WebSocket
    # -------------------------------------------------------------------------
    def _can_flush_stt(self, turn: TurnState) -> bool:
        """Kiểm tra `turn` còn hợp lệ để tiếp tục xả FIFO audio sang kết nối STT mới."""
        can_flush = self.state == VoiceState.LISTENING or (
            self.state == VoiceState.THINKING and turn.finish_requested
        )
        return self.is_active_turn(turn.turn_id) and can_flush

    async def _flush_stt_queue(self, turn: TurnState, stt: services.STTClient) -> bool:
        """Gắn listener STT và xả toàn bộ bộ đệm FIFO pre-roll; trả `True` khi bàn giao xong."""
        async with self.turn_lock:
            if not self._can_flush_stt(turn):
                return False
            if not turn.finish_requested:
                turn.started_at = time.monotonic()
                turn.stt_forward_task = self._spawn_task(self._forward_stt(stt, turn.turn_id))
                turn.no_speech_task = self._spawn_task(self._watch_no_speech_timeout(turn.turn_id))

        while True:
            async with self.turn_lock:
                if not self._can_flush_stt(turn):
                    return False
                if not turn.pending_stt_audio:
                    if turn.finish_requested:
                        turn.clear()
                        self._spawn_task(self._process_turn(turn.turn_id, stt), response=True)
                    else:
                        turn.stt_client, turn.stt_connecting = stt, False
                    return True
                chunk = turn.pending_stt_audio.popleft()
                turn.pending_stt_bytes -= len(chunk)
            await stt.send_audio(chunk)

    async def _connect_stt(self, turn: TurnState) -> None:
        """Mở kết nối Qwen3-ASR ở nền cho `turn`, xả FIFO và đóng sạch socket nếu lượt đã bị hủy."""
        stt: services.STTClient | None = None
        attached = False
        try:
            stt = await services.STTClient.connect(self.session_id, turn.turn_id)
            attached = await self._flush_stt_queue(turn, stt)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            async with self.turn_lock:
                if self.is_active_turn(turn.turn_id):
                    code = exc.code if isinstance(exc, services.ServiceError) else "STT_CONNECT_FAILED"
                    logger.error("Lỗi khởi tạo STT turn [%s]: %s", turn.turn_id, exc)
                    await self._fail_turn(code, str(exc), turn_id=turn.turn_id)
        finally:
            if stt and not attached:
                with contextlib.suppress(Exception):
                    await stt.close()
            turn.clear_current_task("stt_connect_task")

    async def _open_listening_turn(self, *, cancel_all: bool, emit_stop_playback: bool = False) -> None:
        """Khởi tạo lượt nghe mới ở trạng thái `LISTENING` ngay lập tức và mở STT ở nền kèm đệm FIFO."""
        new_turn = TurnState(turn_id=f"turn_{uuid.uuid4().hex[:8]}", stt_connecting=True)
        # Barge-in chỉ hủy `response_tasks` (LLM/TTS/fallback); `start_turn` hủy toàn bộ `active_tasks`
        old_turn_id = await self._replace_turn(new_turn, response_only=not cancel_all)
        if self.closed:
            self.current_turn = None
            return

        if emit_stop_playback and old_turn_id:
            await self.emit_event("playback.stop", turn_id=old_turn_id)
        await self.set_state(VoiceState.LISTENING, force=True)
        if not self.closed and self.current_turn is new_turn:
            new_turn.stt_connect_task = self._spawn_task(self._connect_stt(new_turn))

    async def interrupt_turn(self, turn_id: str | None = None) -> None:
        """Xử lý Barge-in: bỏ qua nếu đang nghe/lỗi hoặc lệch `turn_id`, ngược lại hủy phản hồi cũ và mở lượt nghe mới."""
        async with self.turn_lock:
            if self.closed or self.state in (VoiceState.LISTENING, VoiceState.ERROR):
                return
            if turn_id is not None and not isinstance(turn_id, str):
                return
            if isinstance(turn_id, str) and turn_id.strip() and self.current_turn and turn_id != self.current_turn.turn_id:
                return
            await self._open_listening_turn(cancel_all=False, emit_stop_playback=True)

    async def start_turn(self) -> None:
        """Bắt đầu lượt thoại mới: dọn lượt cũ, chuyển sang `LISTENING` ngay và kết nối STT ở nền."""
        async with self.turn_lock:
            if not self.closed:
                await self._open_listening_turn(cancel_all=True)

    async def finish_turn(self, turn_id: str | None = None, *, require_turn_id: bool = False) -> None:
        """Kết thúc pha nghe (`LISTENING` -> `THINKING`) và giao kết nối STT sang `_process_turn`."""
        async with self.turn_lock:
            if not self.is_active_turn(turn_id, allow_empty=not require_turn_id):
                return
            if self.state != VoiceState.LISTENING or not (turn := self.current_turn):
                return
            # Nếu STT vẫn đang bắt tay/xả FIFO: đánh dấu chờ hoàn tất để giữ nguyên audio đã đệm
            if turn.stt_connecting and turn.stt_connect_task and not turn.stt_connect_task.done():
                turn.finish_requested = True
                turn.cancel_task("smart_turn_task")
                turn.cancel_task("no_speech_task")
                await self.set_state(VoiceState.THINKING)
                return

            # Tách quyền sở hữu `stt` trước khi dọn `turn` để `_process_turn` tự `finish()` và đóng kết nối
            stt = turn.stt_client
            turn.stt_client = None
            await turn.cancel_connect()
            turn.clear()

            await self.set_state(VoiceState.THINKING)
            self._spawn_task(self._process_turn(turn.turn_id, stt), response=True)

    async def cancel_turn(self, turn_id: str | None = None) -> None:
        """Hủy lượt thoại hiện tại, đóng STT, dừng phát loa client và đưa phiên về `IDLE`."""
        async with self.turn_lock:
            if not self.is_active_turn(turn_id, allow_empty=True):
                return
            old_turn_id = await self._replace_turn()
            await self.emit_event("playback.stop", turn_id=old_turn_id)
            await self.set_state(VoiceState.IDLE, force=True)

    async def handle_event(self, event: dict[str, Any]) -> None:
        """Điểm vào điều phối các sự kiện JSON điều khiển nhận từ WebSocket client."""
        etype = event.get("type")
        if etype == "turn.start":
            await self.start_turn()
        elif etype == "turn.interrupt":
            await self.interrupt_turn(event.get("turn_id"))
        elif etype == "turn.finish":
            await self.finish_turn(event.get("turn_id"), require_turn_id=True)
        elif etype == "session.cancel":
            await self.cancel_turn(event.get("turn_id"))
        elif (
            etype == "playback.done"
            and self.is_active_turn(event.get("turn_id"))
            and self.state == VoiceState.SPEAKING
        ):
            await self.set_state(VoiceState.IDLE)
