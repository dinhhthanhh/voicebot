"""Module điều phối phiên thoại (VoiceSession).

Chịu trách nhiệm:
- Quản lý phiên thoại và State Machine (`idle`, `listening`, `thinking`, `speaking`, `error`).
- Điều phối luồng thời gian thực: WebSocket Audio -> STT -> Smart Turn -> LLM -> TTS.
- Quản lý lịch sử hội thoại theo cặp `user` / `assistant` và hủy tác vụ an toàn.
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
# 1. Helper chung (Queue & Current Task)
# =============================================================================
def _drain_queue(queue: asyncio.Queue[Any]) -> None:
    """Xả sạch hàng đợi ngay lập tức khi hủy luồng hoặc phát sinh lỗi."""
    while not queue.empty():
        with contextlib.suppress(asyncio.QueueEmpty):
            queue.get_nowait()


def _cur_task() -> asyncio.Task[Any] | None:
    """Trả về task asyncio hiện tại hoặc `None` nếu đang chạy ngoài event loop."""
    with contextlib.suppress(RuntimeError):
        return asyncio.current_task()
    return None


def _sanitize_agent_messages(new_messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Lọc sạch `new_messages` từ `agent.template` để lưu lịch sử (bỏ `additional_data` của UI)."""
    cleaned: list[dict[str, Any]] = []
    for m in new_messages:
        role = m.get("role")
        if role not in ("assistant", "tool"):
            continue
        item: dict[str, Any] = {"role": role, "content": str(m.get("content") or "")}
        if role == "assistant" and isinstance(m.get("tool_calls"), list) and m["tool_calls"]:
            item["tool_calls"] = m["tool_calls"]
        elif role == "tool" and m.get("tool_call_id"):
            item["tool_call_id"] = str(m["tool_call_id"])
        cleaned.append(item)
    return cleaned


def _last_assistant_text(messages: list[dict[str, Any]]) -> str:
    """Lấy nội dung phản hồi cuối của assistant trong `new_messages` (dự phòng khi sub-agent non-stream)."""
    for m in reversed(messages):
        if m.get("role") == "assistant" and isinstance(c := m.get("content"), str) and c.strip():
            return c.strip()
    return ""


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

    turn_id: str                                                        # ID định danh duy nhất của lượt thoại
    stt_client: services.STTClient | None = None                        # Kết nối Qwen3-ASR phục vụ pha LISTENING
    has_speech: bool = False                                            # Đã ghi nhận tiếng nói thật trong lượt hay chưa
    is_vad_speaking: bool = False                                       # Cờ báo người dùng đang nói theo sự kiện VAD
    started_at: float = field(default_factory=time.monotonic)           # Mốc monotonic bắt đầu lượt nghe
    last_speech_time: float = 0.0                                       # Mốc monotonic gần nhất còn thấy speech/partial
    turn_audio_buffer: deque[bytes] = field(default_factory=deque)      # Bộ đệm vòng PCM gần nhất cho Smart Turn
    turn_audio_bytes: int = 0                                           # Tổng số byte hiện nằm trong `turn_audio_buffer`
    last_partial_text: str = ""                                         # Bản nhận dạng tạm gần nhất (dự phòng khi STT timeout)
    smart_turn_task: asyncio.Task[Any] | None = field(default=None, repr=False)   # Task chạy dự đoán ngắt câu Smart Turn
    stt_forward_task: asyncio.Task[Any] | None = field(default=None, repr=False)  # Task đọc event từ `stt_client`
    no_speech_task: asyncio.Task[Any] | None = field(default=None, repr=False)    # Task watchdog giới hạn chờ tiếng nói đầu vào

    def buffer_audio(self, pcm: bytes) -> None:
        """Đệm PCM vào cuối hàng đợi O(1) và cắt phần đầu nếu vượt quá giới hạn bộ nhớ."""
        self.turn_audio_buffer.append(pcm)
        self.turn_audio_bytes += len(pcm)
        while self.turn_audio_bytes > settings.turn_max_audio_bytes and self.turn_audio_buffer:
            self.turn_audio_bytes -= len(self.turn_audio_buffer.popleft())

    def get_audio(self) -> bytes:
        """Ghép các khối PCM đang đệm thành một chuỗi byte liên tục cho Smart Turn."""
        return b"".join(self.turn_audio_buffer)

    def reset_audio(self) -> None:
        """Xóa sạch bộ đệm âm thanh Smart Turn."""
        self.turn_audio_buffer.clear()
        self.turn_audio_bytes = 0

    def cancel_task(self, attr: str = "smart_turn_task") -> None:
        """Hủy an toàn task gắn với lượt thoại nếu không phải chính task đang chạy."""
        task = getattr(self, attr)
        if task and not task.done() and task is not _cur_task():
            task.cancel()
        setattr(self, attr, None)

    def clear(self) -> None:
        """Hủy toàn bộ task nền của turn, reset cờ VAD và xóa bộ đệm âm thanh."""
        self.cancel_task("smart_turn_task")
        self.cancel_task("stt_forward_task")
        self.cancel_task("no_speech_task")
        self.has_speech = False
        self.is_vad_speaking = False
        self.reset_audio()

    async def close(self) -> None:
        """Dọn tài nguyên nội bộ của turn và đóng kết nối STT nếu còn giữ."""
        self.clear()
        stt = self.stt_client
        self.stt_client = None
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
    history: list[dict[str, Any]] = field(default_factory=list)                  # Lịch sử hội thoại gửi kèm cho LLM / Agent
    user_id: str | None = None                                                   # Định danh người dùng (OTel / Langfuse)
    allowed_agents: list[str] = field(                                           # Danh sách A2A sub-agent được phép gọi
        default_factory=lambda: list(settings.agent_allowed_agents)
    )
    extra_meta: dict[str, Any] = field(default_factory=dict)                     # Metadata bổ sung gửi sang `agent.template`
    current_turn: TurnState | None = None                                        # Lượt thoại đang hoạt động
    active_tasks: set[asyncio.Task[Any]] = field(default_factory=set)            # Tập các task chạy nền trong phiên
    closed: bool = False                                                         # Cờ báo kết nối WebSocket đã đóng
    _cleanup_done: bool = field(default=False, repr=False)                       # Đảm bảo `close()` chỉ giải phóng 1 lần

    send_json_cb: Callable[[dict[str, Any]], Awaitable[None]] | None = None      # Callback gửi gói JSON sự kiện
    send_binary_cb: Callable[[bytes], Awaitable[None]] | None = None             # Callback gửi byte PCM nhị phân
    send_lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)    # Khóa tuần tự hóa ghi WebSocket
    turn_lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)    # Khóa bảo vệ chuyển đổi start/finish/cancel turn

    @property
    def current_turn_id(self) -> str | None:
        """ID của lượt thoại đang hoạt động (nếu có)."""
        return self.current_turn.turn_id if self.current_turn else None

    # -------------------------------------------------------------------------
    # A. Giao tiếp WebSocket & State Machine
    # -------------------------------------------------------------------------
    async def _safe_send(self, send: Callable[[], Awaitable[None]]) -> None:
        """Thực thi thao tác gửi WebSocket dưới `send_lock`, tự đánh dấu đóng nếu socket rớt."""
        try:
            async with self.send_lock:
                if not self.closed:
                    await send()
        except (ConnectionError, WebSocketDisconnect, ConnectionClosed, OSError):
            self.closed = True
        except RuntimeError as exc:
            detail = str(exc).lower()
            if any(k in detail for k in ("disconnect", "closed", "close message", "not connected")):
                self.closed = True
            else:
                logger.warning("Lỗi gửi WebSocket (RuntimeError): %s", exc)
        except Exception as exc:
            # Bắt thêm ngoại lệ phát sinh từ ASGI/Starlette khi gửi sau lúc close/disconnect
            detail = f"{type(exc).__name__}: {exc}".lower()
            if any(k in detail for k in ("disconnect", "closed", "close message", "not connected")):
                self.closed = True
            else:
                logger.warning("Lỗi gửi WebSocket (%s): %s", type(exc).__name__, exc)

    async def emit_event(self, event_type: str, **kwargs: Any) -> None:
        """Gửi một sự kiện JSON có gắn `session_id` về client."""
        if self.closed or not self.send_json_cb:
            return
        send_json = self.send_json_cb
        payload = {"type": event_type, "session_id": self.session_id, **kwargs}
        await self._safe_send(lambda: send_json(payload))

    async def emit_audio_chunk(self, turn_id: str, chunk_id: int, audio_data: bytes) -> None:
        """Gửi cặp metadata JSON + binary PCM 16-bit về client trong cùng 1 lần giữ `send_lock`."""
        if self.closed or not self.send_json_cb or not self.send_binary_cb:
            return
        meta = {
            "type": "assistant.audio.chunk",
            "session_id": self.session_id,
            "turn_id": turn_id,
            "chunk_id": chunk_id,
            "format": "pcm_s16le",
            "sample_rate": settings.tts_sample_rate,
            "channels": 1,
        }
        send_json, send_bin = self.send_json_cb, self.send_binary_cb

        # Gửi metadata và binary liên tiếp trong 1 lock để event khác không chèn ngang giữa cặp
        async def _send() -> None:
            await send_json(meta)
            await send_bin(audio_data)

        await self._safe_send(_send)

    async def set_state(self, new_state: VoiceState, force: bool = False) -> None:
        """Chuyển trạng thái State Machine và phát sự kiện `voice.state` về client."""
        if self.state == new_state and not force:
            return
        # Khóa cứng trạng thái ERROR, chỉ thoát khi bắt đầu phiên/lượt mới (`force=True`)
        if self.state == VoiceState.ERROR and not force:
            return
        self.state = new_state
        if new_state == VoiceState.ERROR and self.current_turn:
            self.current_turn.clear()
        await self.emit_event("voice.state", turn_id=self.current_turn_id, state=new_state.value)

    # -------------------------------------------------------------------------
    # B. Quản lý Task, Lịch sử & Đóng phiên
    # -------------------------------------------------------------------------
    def _spawn_task(self, coro: Coroutine[Any, Any, Any]) -> asyncio.Task[Any]:
        """Khởi tạo task chạy nền và tự động gỡ khỏi `active_tasks` khi kết thúc."""
        task = asyncio.create_task(coro)
        self.active_tasks.add(task)
        task.add_done_callback(self.active_tasks.discard)
        return task

    async def cancel_tasks(self) -> None:
        """Hủy an toàn toàn bộ task nền đang chạy trong phiên (trừ chính task gọi hàm này)."""
        current_task = _cur_task()
        tasks = [t for t in self.active_tasks if t is not current_task and not t.done()]
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        # Xóa tại chỗ để giữ nguyên object `set` đã bind cho `add_done_callback(self.active_tasks.discard)`
        self.active_tasks.difference_update(t for t in list(self.active_tasks) if t.done())

    async def close(self) -> None:
        """Đóng toàn bộ phiên thoại và giải phóng tài nguyên (chạy tối đa 1 lần)."""
        if self._cleanup_done:
            return
        self.closed = True
        self._cleanup_done = True
        if self.current_turn:
            await self.current_turn.close()
            self.current_turn = None
        await self.cancel_tasks()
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

    def build_messages(self) -> list[dict[str, Any]]:
        """Tạo danh sách message chuẩn Chat Completions (kèm system prompt) để gửi LLM trực tiếp."""
        messages: list[dict[str, Any]] = []
        if settings.llm_system_prompt:
            messages.append({"role": "system", "content": settings.llm_system_prompt})
        messages.extend(self.history)
        return messages

    def configure_session(self, event: dict[str, Any]) -> None:
        """Cập nhật định danh phiên/người dùng và danh sách sub-agent cho `agent.template`."""
        if isinstance(uid := event.get("user_id"), str) and uid.strip():
            self.user_id = uid.strip()
        if isinstance(cid := event.get("conversation_id"), str) and cid.strip():
            self.extra_meta["session_id"] = cid.strip()
        if isinstance(agents := event.get("allowed_agents"), list):
            self.allowed_agents = [str(a).strip() for a in agents if str(a).strip()]
        if isinstance(meta := event.get("meta"), dict):
            self.extra_meta.update({k: v for k, v in meta.items() if not str(k).startswith("_")})

    def commit_agent_turn(
        self, user_text: str, new_messages: list[dict[str, Any]], fallback_text: str
    ) -> None:
        """Lưu trọn vẹn lượt thoại Multi-Agent (user + tool_calls + tool + assistant) theo ranh giới lượt."""
        max_turns = max(0, settings.voice_max_history_pairs)
        if max_turns == 0:
            self.history.clear()
            return
        cleaned = _sanitize_agent_messages(new_messages)
        if not cleaned and fallback_text:
            cleaned = [{"role": "assistant", "content": fallback_text}]
        if not cleaned:
            return
        self.history.append({"role": "user", "content": user_text})
        self.history.extend(cleaned)
        user_starts = [i for i, m in enumerate(self.history) if m.get("role") == "user"]
        if len(user_starts) > max_turns:
            self.history = self.history[user_starts[-max_turns] :]

    def build_agent_messages(self, user_text: str) -> list[dict[str, Any]]:
        """Dựng danh sách message gửi sang `/chat/stream` của `agent.template` (kèm chỉ dẫn kênh thoại)."""
        messages: list[dict[str, Any]] = []
        if settings.agent_voice_style_prompt:
            messages.append({"role": "system", "content": settings.agent_voice_style_prompt})
        messages.extend(self.history)
        messages.append({"role": "user", "content": user_text})
        return messages

    def build_agent_meta(self, turn_id: str) -> dict[str, Any]:
        """Dựng `meta` chuẩn của `agent.template` (OTel `session_id`/`user_id`, `allowed_agents`, `channel`)."""
        meta: dict[str, Any] = {
            "session_id": self.session_id,
            "turn_id": turn_id,
            "channel": "voice",
            "temperature": settings.llm_temperature,
            **self.extra_meta,
        }
        if self.user_id:
            meta["user_id"] = self.user_id
        if self.allowed_agents:
            meta["allowed_agents"] = list(self.allowed_agents)
        if settings.llm_reasoning_effort:
            meta.setdefault("reasoning_effort", settings.llm_reasoning_effort)
        return meta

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

    @staticmethod
    async def _close_stt(stt: services.STTClient | None) -> None:
        """Đóng an toàn kết nối `STTClient` và bỏ qua ngoại lệ khi dọn dẹp."""
        if stt:
            with contextlib.suppress(Exception):
                await stt.close()

    async def _fail_turn(
        self,
        code: str,
        message: str,
        turn_id: str | None = None,
        stop_playback: bool = False,
        queue: asyncio.Queue[Any] | None = None,
    ) -> None:
        """Dừng phát loa (nếu cần), xả queue, báo `session.error` và đưa phiên về `ERROR`."""
        if turn_id and not self.is_active_turn(turn_id):
            return
        if queue is not None:
            _drain_queue(queue)
        # Chỉ đóng tài nguyên bên trong turn và giữ nguyên `current_turn` để `voice.state` còn mang `turn_id`
        if self.current_turn:
            await self.current_turn.close()
        tid = turn_id or self.current_turn_id
        if stop_playback and tid:
            await self.emit_event("playback.stop", turn_id=tid)
        await self.emit_event("session.error", code=code, message=message)
        await self.set_state(VoiceState.ERROR)

    # -------------------------------------------------------------------------
    # D. Pipeline LLM -> TTS & Thực thi lượt thoại
    # -------------------------------------------------------------------------
    # --- Các hàm nhánh hỗ trợ cho LLM / Agent & TTS ---
    async def _emit_text_delta(
        self,
        turn_id: str,
        raw_delta: str,
        chunks: list[str],
        streamer: TTSStreamer,
        queue: asyncio.Queue[str | None],
    ) -> None:
        """Đẩy mẩu văn bản mới lên UI (`assistant.text.delta`) và tách câu nạp vào hàng đợi TTS."""
        delta = raw_delta if chunks else raw_delta.lstrip("\r\n ")
        if not delta:
            return
        chunks.append(delta)
        await self.emit_event("assistant.text.delta", turn_id=turn_id, text=delta)
        for sentence in streamer.feed(delta):
            await queue.put(sentence)

    async def _finalize_llm(
        self,
        turn_id: str,
        user_text: str,
        chunks: list[str],
        streamer: TTSStreamer,
        queue: asyncio.Queue[str | None],
    ) -> None:
        """Vét phần câu cuối từ `TTSStreamer`, phát `assistant.text.done` và lưu lịch sử."""
        for sentence in streamer.feed():
            await queue.put(sentence)
        if full_text := "".join(chunks).strip():
            await self.emit_event("assistant.text.done", turn_id=turn_id, text=full_text)
            self.add_history("user", user_text)
            self.add_history("assistant", full_text)
        await queue.put(None)

    async def _produce_llm(self, turn_id: str, queue: asyncio.Queue[str | None], user_text: str) -> None:
        """Stream token từ LLM trực tiếp về client đồng thời tách câu đẩy sang hàng đợi TTS."""
        streamer, chunks, flushed = TTSStreamer(), [], False
        try:
            messages = self.build_messages() + [{"role": "user", "content": user_text}]
            async for raw_delta in services.llm_stream(messages):
                if not self.is_active_turn(turn_id, not_error=True):
                    break
                await self._emit_text_delta(turn_id, raw_delta, chunks, streamer, queue)

            if self.is_active_turn(turn_id, not_error=True):
                await self._finalize_llm(turn_id, user_text, chunks, streamer, queue)
                flushed = True
        except services.LLMError:
            # Cho phép LLMError đi thẳng lên TaskGroup giữ nguyên mã lỗi gốc, tránh bị bọc lại thành LLM_STREAM_ERROR
            raise
        except Exception as exc:
            logger.exception("Lỗi LLM không xác định turn [%s]: %s", turn_id, exc)
            raise services.LLMError(f"Lỗi LLM stream: {exc}", code="LLM_STREAM_ERROR") from exc
        finally:
            # Nếu stream bị hủy ngang (fail-fast hoặc cancel), xả hết câu dở để TTS dừng ngay
            if not flushed:
                _drain_queue(queue)
                with contextlib.suppress(Exception):
                    queue.put_nowait(None)

    async def _start_filler_timer(
        self, turn_id: str, queue: asyncio.Queue[str | None], state_box: dict[str, Any]
    ) -> None:
        """Kích hoạt hẹn giờ đọc câu đệm (tối đa 1 lần/turn) khi Agent bắt đầu gọi Tool/RAG/Sub-Agent."""
        if (
            state_box.get("filler_spoken")
            or state_box.get("token_started")
            or "filler_task" in state_box
            or settings.agent_filler_delay_seconds <= 0
            or not settings.agent_filler_phrase.strip()
        ):
            return

        async def _watchdog() -> None:
            await asyncio.sleep(settings.agent_filler_delay_seconds)
            if (
                not state_box.get("token_started")
                and not state_box.get("filler_spoken")
                and self.is_active_turn(turn_id, not_error=True)
            ):
                state_box["filler_spoken"] = True
                await queue.put(normalize_tts(settings.agent_filler_phrase))

        state_box["filler_task"] = asyncio.create_task(_watchdog())

    async def _handle_agent_event(
        self,
        turn_id: str,
        ev: services.AgentStreamEvent,
        chunks: list[str],
        streamer: TTSStreamer,
        queue: asyncio.Queue[str | None],
        state_box: dict[str, Any],
    ) -> None:
        """Xử lý từng sự kiện SSE (`token`, `tool_start`, `tool_result`, `done`) từ `agent.template`."""
        if ev.type == "token":
            state_box["token_started"] = True
            await self._cancel_filler(state_box)
            delta = f"\n{ev.content.lstrip()}" if state_box.pop("need_sep", False) else ev.content
            await self._emit_text_delta(turn_id, delta, chunks, streamer, queue)
        elif ev.type == "tool_start":
            await self._start_filler_timer(turn_id, queue, state_box)
            await self.emit_event(
                "assistant.agent.status", turn_id=turn_id, status="tool_start", tools=ev.tools
            )
        elif ev.type == "tool_result":
            if chunks:
                state_box["need_sep"] = True
            await self.emit_event(
                "assistant.agent.status", turn_id=turn_id, status="tool_result", tool=ev.tool_name
            )
        elif ev.type == "done":
            state_box["done_event"] = ev

    async def _finalize_agent(
        self,
        turn_id: str,
        user_text: str,
        chunks: list[str],
        streamer: TTSStreamer,
        queue: asyncio.Queue[str | None],
        done_ev: services.AgentStreamEvent | None,
    ) -> None:
        """Chốt lượt `agent.template`: cứu văn bản non-stream (nếu có), phát `additional_data` và lưu lịch sử."""
        new_msgs = done_ev.new_messages if done_ev else []
        if not "".join(chunks).strip() and (fallback := _last_assistant_text(new_msgs)):
            await self._emit_text_delta(turn_id, fallback, chunks, streamer, queue)
        for sentence in streamer.feed():
            await queue.put(sentence)
        if done_ev and done_ev.additional_data:
            await self.emit_event(
                "assistant.additional_data", turn_id=turn_id, data=done_ev.additional_data
            )
        if full_text := "".join(chunks).strip():
            await self.emit_event("assistant.text.done", turn_id=turn_id, text=full_text)
            self.commit_agent_turn(user_text, new_msgs, full_text)
        await queue.put(None)

    @staticmethod
    async def _cancel_filler(state_box: dict[str, Any]) -> None:
        """Hủy an toàn task hẹn giờ đọc câu đệm chờ Agent/RAG."""
        if filler := state_box.pop("filler_task", None):
            filler.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await filler

    async def _produce_agent(
        self, turn_id: str, queue: asyncio.Queue[str | None], user_text: str
    ) -> None:
        """Stream từ `agent.template` (`/chat/stream`), phát câu đệm khi chạy Tool/RAG/Sub-Agent lâu."""
        streamer, chunks, flushed = TTSStreamer(), [], False
        state_box: dict[str, Any] = {"token_started": False, "filler_spoken": False}
        try:
            messages = self.build_agent_messages(user_text)
            meta = self.build_agent_meta(turn_id)
            async for ev in services.agent_stream(messages, meta):
                if not self.is_active_turn(turn_id, not_error=True):
                    break
                await self._handle_agent_event(turn_id, ev, chunks, streamer, queue, state_box)

            await self._cancel_filler(state_box)
            if self.is_active_turn(turn_id, not_error=True):
                await self._finalize_agent(
                    turn_id, user_text, chunks, streamer, queue, state_box.get("done_event")
                )
                flushed = True
        except services.LLMError:
            raise
        except Exception as exc:
            logger.exception("Lỗi Agent stream không xác định turn [%s]: %s", turn_id, exc)
            raise services.LLMError(f"Lỗi Agent stream: {exc}", code="AGENT_STREAM_ERROR") from exc
        finally:
            await self._cancel_filler(state_box)
            if not flushed:
                _drain_queue(queue)
                with contextlib.suppress(Exception):
                    queue.put_nowait(None)

    async def _finish_tts(self, turn_id: str, remaining_duration: float = 0.0) -> None:
        """Kết thúc pha TTS: chuyển về IDLE ngay nếu rỗng, hoặc đợi client phát xong âm thanh."""
        # Edge case: LLM trả về rỗng/toàn ký tự bị lọc hoặc TTS không sinh chunk audio nào -> vẫn ở THINKING
        if self.state == VoiceState.THINKING:
            await self.set_state(VoiceState.IDLE)
            return
        if self.state != VoiceState.SPEAKING:
            return
        await self.emit_event("assistant.audio.done", turn_id=turn_id)

        # Phòng trường hợp gói `playback.done` từ browser bị trễ/rớt, tự đưa về IDLE sau khi hết buffer
        async def _fallback() -> None:
            await asyncio.sleep(max(0.0, remaining_duration) + 0.8)
            if self.is_active_turn(turn_id) and self.state == VoiceState.SPEAKING:
                await self.set_state(VoiceState.IDLE)

        self._spawn_task(_fallback())

    async def _stream_tts(self, turn_id: str, queue: asyncio.Queue[str | None]) -> None:
        """Rút từng câu từ queue, gọi ZeroTTS và stream PCM 16-bit về client."""
        chunk_id, play_cursor = 1, 0.0
        bytes_per_sec = settings.tts_sample_rate * 2  # PCM 16-bit mono = 2 byte / sample
        try:
            while self.is_active_turn(turn_id, not_error=True):
                sentence = await queue.get()
                if sentence is None or not self.is_active_turn(turn_id, not_error=True):
                    break
                async for pcm_chunk in services.tts_stream(sentence):
                    if not self.is_active_turn(turn_id, not_error=True):
                        return
                    if self.state != VoiceState.SPEAKING:
                        await self.set_state(VoiceState.SPEAKING)
                    # Cộng dồn mốc dự kiến loa client phát hết audio đã gửi
                    play_cursor = max(play_cursor, time.monotonic()) + (len(pcm_chunk) / bytes_per_sec)
                    await self.emit_audio_chunk(turn_id, chunk_id, pcm_chunk)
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
        await self.emit_event("assistant.text.done", turn_id=turn_id, text=prompt)
        queue: asyncio.Queue[str | None] = asyncio.Queue(maxsize=8)
        queue.put_nowait(normalize_tts(prompt))
        queue.put_nowait(None)
        await self._stream_tts(turn_id, queue)

    async def _run_pipeline(self, turn_id: str, final_text: str) -> None:
        """Chạy song song Producer (`agent.template` hoặc vLLM) và Consumer (TTS) qua TaskGroup fail-fast."""
        queue: asyncio.Queue[str | None] = asyncio.Queue(maxsize=8)
        producer = (
            self._produce_agent if settings.llm_backend == "agent_template" else self._produce_llm
        )
        try:
            async with asyncio.TaskGroup() as tg:
                tg.create_task(producer(turn_id, queue, final_text))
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
                logger.warning(
                    "STT timeout turn [%s], dùng transcript partial dự phòng: '%s'",
                    turn_id,
                    last_partial,
                )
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
                await self.emit_event("transcript.final", turn_id=turn_id, text="")
                await self._speak_prompt(turn_id, "Tôi chưa nghe rõ, bạn vui lòng nói lại nhé.")
                return

            await self.emit_event("transcript.final", turn_id=turn_id, text=final_text)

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
            await self._close_stt(stt)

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
                audio = turn.get_audio()
                prob = await asyncio.wait_for(
                    services.smart_turn_detector.predict(audio),
                    timeout=settings.smart_turn_inference_timeout_seconds,
                )
                logger.info(
                    "Smart Turn [%s]: %.3f (threshold=%.2f)",
                    turn_id,
                    prob,
                    settings.smart_turn_threshold,
                )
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
            current_task = _cur_task()
            if self.current_turn and current_task and self.current_turn.smart_turn_task is current_task:
                self.current_turn.smart_turn_task = None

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
            current_task = _cur_task()
            if self.current_turn and current_task and self.current_turn.no_speech_task is current_task:
                self.current_turn.no_speech_task = None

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
            has_pending_smart_turn = turn.smart_turn_task is not None and not turn.smart_turn_task.done()
            if (
                services.smart_turn_detector.is_ready
                and turn.has_speech
                and self.state == VoiceState.LISTENING
                and not has_pending_smart_turn
            ):
                turn.smart_turn_task = self._spawn_task(self._run_smart_turn(turn_id))

    async def _handle_stt_event(self, turn_id: str, event: dict[str, Any]) -> None:
        """Phân phối sự kiện STT (`partial`, `vad`, `error`) khi đang ở pha LISTENING."""
        etype = event.get("type")
        if etype == "partial":
            text = event.get("text", "")
            if (turn := self.current_turn) and text != turn.last_partial_text:
                turn.last_partial_text = text
                if text.strip():
                    turn.has_speech, turn.last_speech_time = True, time.monotonic()
                    turn.cancel_task("no_speech_task")
                await self.emit_event("transcript.partial", turn_id=turn_id, text=text)
        elif etype == "vad" and (vad_state := event.get("state") or event.get("vad_type")):
            logger.info("STT VAD event: %s", event)
            await self._handle_vad(turn_id, vad_state)
        elif etype == "error":
            raise services.STTError(
                event.get("message", "Lỗi STT"),
                code=event.get("error_code") or event.get("code") or "STT_ERROR",
            )

    async def _forward_stt(self, stt: services.STTClient, turn_id: str) -> None:
        """Lắng nghe liên tục event từ `STTClient` trong suốt pha LISTENING của turn."""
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
            current_task = _cur_task()
            if self.current_turn and current_task and self.current_turn.stt_forward_task is current_task:
                self.current_turn.stt_forward_task = None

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
        elapsed = now - turn.last_speech_time
        if turn.is_vad_speaking:
            # Bảo vệ chống kẹt khi server VAD phát `speech_started` nhưng mất gói `speech_ended`
            max_stuck_vad = max(8.0, settings.smart_turn_fallback_seconds * 2)
            return elapsed >= max_stuck_vad
        return elapsed >= settings.smart_turn_fallback_seconds

    # --- Hàm chính tiếp nhận audio từ mic ---
    async def handle_audio_frame(self, pcm_data: bytes) -> None:
        """Nhận frame PCM từ mic: lưu đệm cho Smart Turn, gửi tới STT và kiểm tra timeout im lặng."""
        if self.closed:
            return
        turn = self.current_turn
        if self.state != VoiceState.LISTENING or not turn or not pcm_data:
            return
        if len(pcm_data) % 2 != 0:
            # Chuyển lỗi ngay thay vì cắt byte lẻ (làm lệch mẫu 16-bit) hoặc để state LISTENING tiếp tục flood error
            await self._fail_turn("INVALID_AUDIO_FORMAT", "Byte frame phải là số chẵn.", turn_id=turn.turn_id)
            return

        if services.smart_turn_detector.is_ready:
            turn.buffer_audio(pcm_data)
        if turn.stt_client and turn.stt_client.is_active:
            try:
                await turn.stt_client.send_audio(pcm_data)
            except services.STTError as err:
                logger.error("Lỗi gửi audio tới STT turn [%s]: %s", turn.turn_id, err)
                await self._fail_turn(err.code, str(err), turn_id=turn.turn_id)
                return

        if self.is_silence_timeout():
            if not turn.has_speech:
                logger.info("Hết thời gian chờ giọng nói đầu vào turn [%s], đưa về IDLE.", turn.turn_id)
                await self.cancel_turn(turn.turn_id)
            else:
                await self.finish_turn(turn.turn_id)

    # -------------------------------------------------------------------------
    # F. Điều khiển vòng đời Turn & Tiếp nhận Event WebSocket
    # -------------------------------------------------------------------------
    async def start_turn(self) -> None:
        """Bắt đầu lượt thoại mới: dọn lượt cũ, kết nối STT và chuyển sang `LISTENING`."""
        async with self.turn_lock:
            if self.closed:
                return
            turn_id = f"turn_{uuid.uuid4().hex[:8]}"
            await self.cancel_tasks()
            if self.current_turn:
                await self.current_turn.close()
            turn = TurnState(turn_id=turn_id)
            self.current_turn = turn

        # Nhả `turn_lock` trong lúc chờ bắt tay WebSocket STT để không chặn lệnh `session.cancel`
        try:
            stt = await services.STTClient.connect(self.session_id, turn_id)
        except Exception as exc:
            async with self.turn_lock:
                if self.is_active_turn(turn_id):
                    if isinstance(exc, services.ServiceError):
                        logger.error("Lỗi khởi tạo STT turn [%s]: %s", turn_id, exc)
                        code = exc.code
                    else:
                        logger.exception("Lỗi khởi tạo STT turn [%s]: %s", turn_id, exc)
                        code = "STT_CONNECT_FAILED"
                    await self._fail_turn(code, str(exc), turn_id=turn_id)
            return

        async with self.turn_lock:
            # Nếu lượt đã bị hủy hoặc ghi đè trong lúc đang connect -> đóng ngay STT mồ côi
            if not self.is_active_turn(turn_id):
                await self._close_stt(stt)
                return
            turn.stt_client = stt
            turn.started_at = time.monotonic()
            turn.stt_forward_task = self._spawn_task(self._forward_stt(stt, turn_id))
            turn.no_speech_task = self._spawn_task(self._watch_no_speech_timeout(turn_id))
            await self.set_state(VoiceState.LISTENING, force=True)

    async def finish_turn(self, turn_id: str | None = None, *, require_turn_id: bool = False) -> None:
        """Kết thúc pha nghe (`LISTENING` -> `THINKING`) và giao kết nối STT sang `_process_turn`."""
        async with self.turn_lock:
            if not self.is_active_turn(turn_id, allow_empty=not require_turn_id):
                return
            if self.state != VoiceState.LISTENING or not (turn := self.current_turn):
                return

            # Tách quyền sở hữu `stt` trước khi dọn `turn` để `_process_turn` tự chịu trách nhiệm `finish()` / đóng
            stt = turn.stt_client
            turn.stt_client = None
            turn.clear()

            await self.set_state(VoiceState.THINKING)
            self._spawn_task(self._process_turn(turn.turn_id, stt))

    async def cancel_turn(self, turn_id: str | None = None) -> None:
        """Hủy lượt thoại hiện tại, đóng STT, dừng phát loa client và đưa phiên về `IDLE`."""
        async with self.turn_lock:
            if self.is_active_turn(turn_id, allow_empty=True):
                old_turn_id = self.current_turn_id
                if self.current_turn:
                    await self.current_turn.close()
                    self.current_turn = None
                await self.cancel_tasks()
                await self.emit_event("playback.stop", turn_id=old_turn_id)
                await self.set_state(VoiceState.IDLE, force=True)

    async def reset_session(self) -> None:
        """Hủy lượt thoại hiện tại (nếu có) và xóa sạch lịch sử hội thoại trong phiên."""
        await self.cancel_turn()
        self.history.clear()

    async def handle_event(self, event: dict[str, Any]) -> None:
        """Điểm vào điều phối các sự kiện JSON điều khiển nhận từ WebSocket client."""
        event_type = event.get("type")
        if event_type == "session.init":
            self.configure_session(event)
        elif event_type == "session.reset":
            await self.reset_session()
        elif event_type == "turn.start":
            await self.start_turn()
        elif event_type == "turn.finish":
            await self.finish_turn(event.get("turn_id"), require_turn_id=True)
        elif event_type == "session.cancel":
            await self.cancel_turn(event.get("turn_id"))
        elif (
            event_type == "playback.done"
            and self.is_active_turn(event.get("turn_id"))
            and self.state == VoiceState.SPEAKING
        ):
            await self.set_state(VoiceState.IDLE)
