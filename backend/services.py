"""Module Service Adapters (STT / LLM / TTS / Smart Turn).

Đóng gói toàn bộ giao tiếp với các dịch vụ bên ngoài và mô hình suy luận:
- `STTClient`: Quản lý kết nối WebSocket streaming tới Qwen3-ASR.
- `llm_stream`: Gọi HTTP SSE streaming tới LLM (chuẩn OpenAI Chat Completions).
- `tts_stream`: Gọi HTTP streaming tới ZeroTTS, tách header WAV và căn chẵn PCM 16-bit.
- `SmartTurnDetector`: Dự đoán điểm ngắt câu (turn-taking) cục bộ bằng ONNX Smart Turn v3.2.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import threading
import time
import uuid
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, cast

import httpx
import numpy as np
import onnxruntime as ort
import websockets
from transformers import WhisperFeatureExtractor
from websockets.asyncio.client import ClientConnection

from backend.config import settings

logger = logging.getLogger("services")

# Ánh xạ mã lỗi kỹ thuật sang thông báo tiếng Việt chung an toàn cho client
_CLIENT_ERROR_MESSAGES: dict[str, str] = {
    "OVERLOADED": "Dịch vụ nhận dạng giọng nói đang quá tải, vui lòng thử lại sau ít giây.",
    "QUEUE_TIMEOUT": "Dịch vụ nhận dạng giọng nói đang quá tải, vui lòng thử lại sau ít giây.",
    "AUDIO_TOO_LONG": "Câu nói quá dài (tối đa 600 giây).",
    "INVALID_AUDIO_FORMAT": "Lỗi định dạng âm thanh (sai sample rate, kênh hoặc frame byte lẻ).",
    "MODEL_INFERENCE_FAILED": "Dịch vụ nhận dạng giọng nói gặp lỗi xử lý, vui lòng thử lại.",
    "STT_CONNECT_FAILED": "Không thể kết nối tới dịch vụ nhận dạng giọng nói.",
    "STT_START_FAILED": "Không thể khởi tạo phiên nhận dạng giọng nói.",
    "STT_TIMEOUT": "Hết thời gian chờ phản hồi từ dịch vụ nhận dạng giọng nói.",
    "STT_RECV_ERROR": "Lỗi nhận dữ liệu từ dịch vụ nhận dạng giọng nói.",
    "STT_FORWARD_ERROR": "Lỗi xử lý luồng nhận dạng giọng nói.",
    "STT_ERROR": "Lỗi dịch vụ nhận dạng giọng nói.",
    "CONNECTION_CLOSED": "Kết nối tới dịch vụ nhận dạng giọng nói bị gián đoạn.",
    "LLM_TIMEOUT": "Hết thời gian chờ phản hồi từ trợ lý AI.",
    "LLM_CONNECTION_ERROR": "Không thể kết nối tới dịch vụ AI.",
    "LLM_STREAM_ERROR": "Lỗi trong quá trình nhận phản hồi từ dịch vụ AI.",
    "TTS_TIMEOUT": "Hết thời gian chờ tạo giọng nói phản hồi.",
    "TTS_CONNECTION_ERROR": "Không thể kết nối tới dịch vụ đọc giọng nói.",
    "TTS_EMPTY_AUDIO": "Dịch vụ đọc giọng nói không trả về âm thanh.",
    "TTS_INVALID_AUDIO": "Dữ liệu âm thanh phản hồi không hợp lệ.",
    "TTS_STREAM_ERROR": "Lỗi trong quá trình phát giọng nói phản hồi.",
    "CONFIG_ERROR": "Hệ thống chưa được cấu hình đầy đủ, vui lòng liên hệ quản trị viên.",
    "PIPELINE_ERROR": "Hệ thống gặp lỗi khi xử lý yêu cầu.",
}


def get_client_error_message(code: str, exc: BaseException | None = None) -> str:
    """Trả về thông báo chung an toàn cho client theo mã lỗi/loại ngoại lệ, tránh rò rỉ chi tiết nội bộ."""
    if msg := _CLIENT_ERROR_MESSAGES.get(code):
        return msg
    if code.startswith("HTTP_"):
        if isinstance(exc, TTSError):
            return "Dịch vụ đọc giọng nói tạm thời không khả dụng."
        if isinstance(exc, LLMError):
            return "Dịch vụ AI tạm thời không khả dụng."
        return "Dịch vụ bên ngoài tạm thời không khả dụng."
    for err_cls, fallback_code in (
        (STTError, "STT_ERROR"),
        (LLMError, "LLM_STREAM_ERROR"),
        (TTSError, "TTS_STREAM_ERROR"),
    ):
        if isinstance(exc, err_cls):
            return _CLIENT_ERROR_MESSAGES[fallback_code]
    return _CLIENT_ERROR_MESSAGES["PIPELINE_ERROR"]


# =============================================================================
# 1. Các ngoại lệ chuẩn hóa (Service Exceptions)
# =============================================================================
class ServiceError(Exception):
    """Ngoại lệ gốc cho toàn bộ lỗi giao tiếp dịch vụ bên ngoài."""

    def __init__(self, message: str, code: str = "SERVICE_ERROR", raw_payload: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.raw_payload = raw_payload


class STTError(ServiceError):
    """Ngoại lệ STT tự động ánh xạ mã lỗi phổ biến thành câu thông báo thân thiện."""

    def __init__(self, message: str, code: str = "STT_ERROR", raw_payload: Any = None) -> None:
        super().__init__(
            _CLIENT_ERROR_MESSAGES.get(code, message),
            code=code,
            raw_payload=raw_payload,
        )


class LLMError(ServiceError):
    """Ngoại lệ khi gọi hoặc đọc stream từ LLM."""


class TTSError(ServiceError):
    """Ngoại lệ khi gọi hoặc giải mã audio stream từ TTS."""


# =============================================================================
# 2. STT Client Adapter (Qwen3-ASR WebSocket)
# =============================================================================
_RETRYABLE_STT_CONNECT_CODES = frozenset({"OVERLOADED", "QUEUE_TIMEOUT", "CONNECTION_CLOSED"})


def _should_retry_stt_connect(exc: Exception, attempt: int, retries: int) -> bool:
    """Chỉ retry các lỗi tạm thời khi vẫn còn lượt thử."""
    if attempt >= retries:
        return False
    return not isinstance(exc, STTError) or exc.code in _RETRYABLE_STT_CONNECT_CODES


class STTClient:
    """Quản lý vòng đời một phiên WebSocket streaming tới máy chủ STT Qwen3-ASR."""

    def __init__(self, session_id: str, turn_id: str, request_id: str) -> None:
        self.session_id, self.turn_id, self.request_id = session_id, turn_id, request_id
        self.is_active = True                              # Còn mở để nhận/gửi audio hay không
        self.websocket: ClientConnection | None = None     # Kết nối WebSocket tới server STT
        self.event_queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self.recv_task: asyncio.Task[None] | None = None   # Task nền chạy `_recv_loop`
        self.is_ready = asyncio.Event()                    # Bật khi server phản hồi `ready`
        self.is_done = asyncio.Event()                     # Bật khi nhận `final` hoặc đóng kết nối
        self.final_text = ""                               # Kết quả nhận dạng cuối cùng
        self._has_final = False                            # Đã nhận gói `final` từ server hay chưa
        self.error_payload: dict[str, Any] | None = None   # Payload lỗi từ server hoặc đường truyền
        self._closed = False                               # Cờ idempotent đảm bảo chỉ đóng một lần

    # --- Các hàm nhánh nội bộ ---
    def _raise_if_error(self, default_code: str, default_msg: str) -> None:
        """Ném `STTError` nếu đã ghi nhận `error_payload` từ server hoặc sự cố đường truyền."""
        if self.error_payload:
            code = str(self.error_payload.get("error_code") or self.error_payload.get("code") or default_code)
            raw_msg = str(self.error_payload.get("message") or default_msg)
            logger.error("STT [%s/%s] báo lỗi (%s): %s", self.session_id, self.turn_id, code, raw_msg)
            raise STTError(
                raw_msg,
                code=code,
                raw_payload=self.error_payload,
            )

    async def _handle_message(self, message: dict[str, Any]) -> bool:
        """Phân loại một gói tin JSON từ STT; trả về `True` nếu đã tới gói kết thúc (`final`/`error`)."""
        message_type = message.get("type")
        if message_type == "ready":
            self.is_ready.set()
        elif message_type == "final":
            self.final_text = message.get("text", "")
            self._has_final = True
            self.is_done.set()
        elif message_type == "error":
            self.error_payload = message
            # Đánh thức cả 2 Event để `connect()` lẫn `finish()` không bị treo chờ timeout
            self.is_done.set()
            self.is_ready.set()
        if message_type in ("partial", "vad", "error"):
            await self.event_queue.put(message)
        return message_type in ("final", "error")

    async def _on_disconnect(self, message: str) -> None:
        """Ghi nhận lỗi mất kết nối nếu WebSocket đóng trước khi có kết quả `final` hoặc lỗi."""
        if not self._has_final and not self.error_payload:
            self.error_payload = {
                "type": "error",
                "error_code": "CONNECTION_CLOSED",
                "message": message,
            }
            await self.event_queue.put(self.error_payload)

    async def _recv_loop(self) -> None:
        """Vòng lặp chạy nền đọc JSON từ WebSocket STT và đẩy sự kiện vào `event_queue`."""
        if not self.websocket:
            return
        try:
            async for raw_message in self.websocket:
                if isinstance(raw_message, bytes):
                    continue
                try:
                    payload = json.loads(raw_message)
                except json.JSONDecodeError:
                    logger.debug("STT [%s/%s] bỏ qua gói JSON không hợp lệ", self.session_id, self.turn_id)
                    continue
                if await self._handle_message(payload):
                    return
            # Server đóng WebSocket sạch sẽ nhưng không gửi gói `final` -> coi như rớt giữa chừng
            await self._on_disconnect("Kết nối STT bị đóng trước khi nhận kết quả hoàn tất.")
        except websockets.ConnectionClosed as cc:
            await self._on_disconnect(f"Mất kết nối STT (mã: {cc.code})")
        except Exception as exc:
            logger.warning("Lỗi nhận dữ liệu STT [%s/%s]: %s", self.session_id, self.turn_id, exc)
            if not self.error_payload:
                self.error_payload = {
                    "type": "error",
                    "error_code": "STT_RECV_ERROR",
                    "message": _CLIENT_ERROR_MESSAGES["STT_RECV_ERROR"],
                }
                await self.event_queue.put(self.error_payload)
        finally:
            self.is_done.set()
            self.is_ready.set()
            self.is_active = False
            await self.event_queue.put(None)  # Sentinel kết thúc iterator `events()`

    # --- Các hàm chính quản lý vòng đời STT ---
    async def close(self) -> None:
        """Đóng an toàn task nhận dữ liệu và WebSocket (idempotent trên single event loop)."""
        if self._closed:
            return
        # Đặt `_closed = True` trước khi `await` nên các lời gọi lặp lại trên cùng event loop thoát ngay
        self._closed = True
        self.is_active = False
        self.is_done.set()
        self.is_ready.set()

        current_task = asyncio.current_task()

        recv_task = self.recv_task
        self.recv_task = None
        # Tránh tự hủy nếu `close()` tình cờ được gọi từ chính task `_recv_loop`
        if recv_task and not recv_task.done() and recv_task is not current_task:
            recv_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await recv_task

        ws = self.websocket
        self.websocket = None
        if ws:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await ws.close(code=1000, reason="Turn closed")

    @classmethod
    async def _connect_once(
        cls, session_id: str, turn_id: str, request_id: str, deadline: float
    ) -> STTClient:
        """Thực hiện đúng 1 lần bắt tay WebSocket STT và chờ `ready` trong phần thời gian còn lại."""
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Hết thời gian chờ kết nối STT.")
        client = cls(session_id=session_id, turn_id=turn_id, request_id=request_id)
        try:
            async with asyncio.timeout(remaining):
                client.websocket = await websockets.connect(
                    settings.stt_ws_url,
                    max_size=10 * 1024 * 1024,
                    open_timeout=remaining,
                    close_timeout=2.0,
                )
                client.recv_task = asyncio.create_task(client._recv_loop())
                await client.websocket.send(
                    json.dumps(
                        {
                            "type": "start",
                            "request_id": client.request_id,
                            "model": settings.stt_model,
                            "language": settings.stt_language,
                            "sample_rate": settings.stt_sample_rate,
                            "encoding": "pcm_s16le",
                            "channels": 1,
                            "vad": settings.stt_vad,
                        }
                    )
                )
                await client.is_ready.wait()
            client._raise_if_error("STT_START_FAILED", "Lỗi khởi tạo STT")
            return client
        except BaseException:
            await client.close()
            raise

    @classmethod
    async def connect(cls, session_id: str, turn_id: str) -> STTClient:
        """Mở kết nối STT mới tới Qwen3-ASR, hỗ trợ retry theo backoff trong tổng ngân sách `stt_connect_timeout`."""
        req_id = str(uuid.uuid4())
        retries = max(0, settings.stt_max_retries)
        deadline = time.monotonic() + settings.stt_connect_timeout
        last_error: Exception | None = None
        attempts = 0

        for attempt in range(retries + 1):
            attempts = attempt + 1
            # Gắn thêm chỉ số lần thử để server STT phân biệt từng request retry
            request_id = f"{req_id}_{attempt}" if attempt > 0 else req_id
            try:
                return await cls._connect_once(session_id, turn_id, request_id, deadline)
            except Exception as exc:
                if not _should_retry_stt_connect(exc, attempt, retries):
                    if isinstance(exc, STTError):
                        raise
                    last_error = exc
                    break
                last_error = exc
                delay = 0.5 * (2**attempt)
                if (deadline - time.monotonic()) <= delay:
                    break
                await asyncio.sleep(delay)

        if isinstance(last_error, STTError):
            raise last_error
        logger.error("Không thể kết nối dịch vụ STT sau %d lần thử: %s", attempts, last_error)
        raise STTError(
            _CLIENT_ERROR_MESSAGES["STT_CONNECT_FAILED"],
            code="STT_CONNECT_FAILED",
        )

    async def send_audio(self, pcm_bytes: bytes) -> None:
        """Gửi một khung âm thanh PCM 16-bit lên kết nối STT đang hoạt động."""
        if not self.is_active or not self.websocket:
            raise STTError("STT session đã đóng hoặc không hoạt động.", code="CONNECTION_CLOSED")
        try:
            await self.websocket.send(pcm_bytes)
        except websockets.ConnectionClosed as exc:
            self.is_active = False
            raise STTError("Kết nối STT bị ngắt khi gửi audio.", code="CONNECTION_CLOSED") from exc

    async def events(self) -> AsyncIterator[dict[str, Any]]:
        """Yield lần lượt các sự kiện `partial`, `vad`, `error` nhận từ Qwen3-ASR."""
        while (event := await self.event_queue.get()) is not None:
            yield event
            if event.get("type") == "error":
                break

    async def finish(self, timeout: float | None = None) -> str:
        """Gửi lệnh kết thúc thu âm, chờ transcript `final` từ server rồi tự động đóng kết nối."""
        wait_timeout = timeout if timeout is not None else settings.stt_finish_timeout
        timed_out = False
        try:
            if self.is_active and self.websocket:
                try:
                    await self.websocket.send(json.dumps({"type": "finish"}))
                    await asyncio.wait_for(self.is_done.wait(), timeout=wait_timeout)
                except TimeoutError:
                    timed_out = True
                except websockets.ConnectionClosed:
                    self.is_active = False

            if not self._has_final:
                self._raise_if_error("STT_ERROR", "Lỗi nhận dạng.")
                if timed_out:
                    raise STTError(
                        f"Hết thời gian chờ phản hồi STT sau {wait_timeout}s.",
                        code="STT_TIMEOUT",
                    )
                raise STTError(
                    "Kết nối STT đã mất hoặc không hoạt động trước khi hoàn tất.",
                    code="CONNECTION_CLOSED",
                )
            return self.final_text
        finally:
            await self.close()


# =============================================================================
# 3. HTTP Client Pool & LLM Adapter
# =============================================================================
_http_client: httpx.AsyncClient | None = None


# --- Các hàm nhánh hỗ trợ ---
def get_http_client() -> httpx.AsyncClient:
    """Lấy (hoặc khởi tạo mới) HTTP AsyncClient dùng chung keep-alive pool cho LLM và TTS."""
    global _http_client
    if _http_client is None or _http_client.is_closed:
        _http_client = httpx.AsyncClient(
            limits=httpx.Limits(max_keepalive_connections=20, max_connections=50),
            timeout=httpx.Timeout(90.0, connect=10.0),
        )
    return _http_client


async def close_http_client() -> None:
    """Đóng HTTP AsyncClient dùng chung khi Gateway tắt."""
    global _http_client
    client, _http_client = _http_client, None
    if client and not client.is_closed:
        await client.aclose()


def _parse_sse_delta(data_str: str) -> str | None:
    """Tách chuỗi `choices[0].delta.content` từ một dòng SSE JSON và kiểm tra gói báo lỗi."""
    try:
        chunk = json.loads(data_str)
    except json.JSONDecodeError:
        return None
    if not isinstance(chunk, dict):
        return None
    if (err := chunk.get("error")) is not None:
        err_msg = err.get("message") if isinstance(err, dict) else str(err)
        logger.error("LLM trả về lỗi stream: %s", err_msg)
        raise LLMError(
            _CLIENT_ERROR_MESSAGES["LLM_STREAM_ERROR"],
            code="LLM_STREAM_ERROR",
            raw_payload=err,
        )

    choices = chunk.get("choices")
    first = choices[0] if isinstance(choices, list) and choices else None
    delta = first.get("delta") if isinstance(first, dict) else None
    content = delta.get("content") if isinstance(delta, dict) else None
    return content if isinstance(content, str) else None


def _build_llm_payload(messages: list[dict[str, str]]) -> dict[str, Any]:
    """Đóng gói JSON payload chuẩn OpenAI Chat Completions cho yêu cầu streaming."""
    payload: dict[str, Any] = {
        "messages": messages,
        "temperature": settings.llm_temperature,
        "stream": True,
    }
    if settings.llm_model:
        payload["model"] = settings.llm_model
    if settings.llm_reasoning_effort:
        payload["reasoning_effort"] = settings.llm_reasoning_effort
    return payload


# --- Hàm chính gọi LLM ---
async def llm_stream(messages: list[dict[str, str]]) -> AsyncIterator[str]:
    """Gọi API Chat Completions dạng SSE streaming và yield từng mẩu text trả về."""
    if not settings.llm_chat_completions_url:
        raise LLMError("LLM_CHAT_COMPLETIONS_URL chưa cấu hình.", code="CONFIG_ERROR")
    timeout = settings.llm_timeout_seconds
    client = get_http_client()
    try:
        async with client.stream(
            "POST",
            settings.llm_chat_completions_url,
            json=_build_llm_payload(messages),
            timeout=httpx.Timeout(timeout, connect=10.0),
        ) as resp:
            if resp.status_code != 200:
                err_body = (await resp.aread()).decode("utf-8", errors="replace")[:300]
                logger.error("LLM trả về HTTP %s: %s", resp.status_code, err_body)
                raise LLMError(
                    f"LLM trả về HTTP {resp.status_code}.",
                    code=f"HTTP_{resp.status_code}",
                )
            async for line in resp.aiter_lines():
                line = line.strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                if delta := _parse_sse_delta(data_str):
                    yield delta
    except httpx.TimeoutException as exc:
        raise LLMError(f"Hết thời gian chờ phản hồi LLM sau {timeout}s.", code="LLM_TIMEOUT") from exc
    except httpx.RequestError as exc:
        logger.error("Lỗi kết nối tới LLM: %s", exc)
        raise LLMError(
            _CLIENT_ERROR_MESSAGES["LLM_CONNECTION_ERROR"], code="LLM_CONNECTION_ERROR"
        ) from exc


# =============================================================================
# 4. TTS Adapter (ZeroTTS HTTP Stream)
# =============================================================================
def _strip_wav_header(buf: bytearray) -> tuple[int | None, int]:
    """Tách RIFF/WAVE header để lấy `(data_offset, sample_rate)`; trả `None` nếu chưa đủ byte."""
    default_sr = settings.tts_sample_rate
    buf_len = len(buf)
    if not buf.startswith(b"RIFF"[: min(buf_len, 4)]):
        return 0, default_sr
    if buf_len < 12:
        return None, default_sr
    if buf[8:12] != b"WAVE":
        return 0, default_sr

    offset, sample_rate = 12, default_sr
    while offset + 8 <= buf_len:
        chunk_id = bytes(buf[offset : offset + 4])
        chunk_size = int.from_bytes(buf[offset + 4 : offset + 8], "little")
        if chunk_id == b"data":
            return offset + 8, sample_rate
        next_offset = offset + 8 + chunk_size + (chunk_size % 2)
        if next_offset > buf_len:
            break
        if chunk_id == b"fmt " and chunk_size >= 16:
            sample_rate = int.from_bytes(buf[offset + 12 : offset + 16], "little") or default_sr
        offset = next_offset
    return (0, default_sr) if buf_len > 65536 else (None, sample_rate)


async def _iter_wav_pcm(resp: httpx.Response) -> AsyncIterator[tuple[bytes, int]]:
    """Tách header WAV, căn chẵn PCM 16-bit và báo lỗi nếu stream rỗng hoặc header bị cắt."""
    header_parsed, header_buf, leftover = False, bytearray(), b""
    sample_rate, yielded = settings.tts_sample_rate, False
    async for raw_chunk in resp.aiter_bytes():
        if not header_parsed:
            header_buf.extend(raw_chunk)
            data_offset, sample_rate = _strip_wav_header(header_buf)
            if data_offset is None:
                continue
            raw_chunk = bytes(header_buf[data_offset:])
            header_buf.clear()
            header_parsed = True
        pcm = leftover + raw_chunk
        even_len = len(pcm) & ~1
        leftover = pcm[even_len:]
        if even_len:
            yielded = True
            yield pcm[:even_len], sample_rate
    if not header_parsed and header_buf:
        raise TTSError("ZeroTTS trả về header WAV không hợp lệ.", code="TTS_INVALID_AUDIO")
    if not yielded:
        raise TTSError("ZeroTTS trả về luồng âm thanh rỗng.", code="TTS_EMPTY_AUDIO")


async def tts_stream(text: str) -> AsyncIterator[tuple[bytes, int]]:
    """Gọi ZeroTTS HTTP stream, tách WAV header và yield `(even_pcm_bytes, sample_rate)`."""
    if not settings.tts_base_url:
        raise TTSError("TTS_BASE_URL chưa cấu hình.", code="CONFIG_ERROR")
    clean_text = text.strip()
    if not clean_text:
        return
    timeout = settings.tts_timeout_seconds
    try:
        async with get_http_client().stream(
            "POST",
            settings.tts_stream_url,
            json={"text": clean_text, "voice": settings.tts_voice},
            timeout=httpx.Timeout(timeout, connect=10.0),
        ) as resp:
            if resp.status_code != 200:
                err_body = (await resp.aread()).decode("utf-8", errors="replace")[:200]
                logger.error("ZeroTTS trả về HTTP %s: %s", resp.status_code, err_body)
                raise TTSError(
                    f"ZeroTTS trả về HTTP {resp.status_code}.",
                    code=f"HTTP_{resp.status_code}",
                )
            async for item in _iter_wav_pcm(resp):
                yield item
    except httpx.TimeoutException as exc:
        raise TTSError(
            f"Hết thời gian chờ phản hồi TTS sau {timeout}s.", code="TTS_TIMEOUT"
        ) from exc
    except httpx.RequestError as exc:
        logger.error("Lỗi kết nối tới TTS: %s", exc)
        raise TTSError(
            _CLIENT_ERROR_MESSAGES["TTS_CONNECTION_ERROR"], code="TTS_CONNECTION_ERROR"
        ) from exc


# =============================================================================
# 5. Smart Turn Adapter (Smart Turn v3.2 ONNX Model)
# =============================================================================
class SmartTurnDetector:
    """Bộ nhận diện dứt câu thông minh (end-of-turn) sử dụng mô hình ONNX Smart Turn v3.2."""

    def __init__(self, model_path: Path | str | None = None) -> None:
        self.model_path = Path(model_path or settings.smart_turn_model_path)
        self.session: ort.InferenceSession | None = None
        self.feature_extractor: WhisperFeatureExtractor | None = None
        self._load_lock = threading.Lock()  # Đảm bảo chỉ nạp model ONNX đúng 1 lần
        self._attempted = False             # Đánh dấu đã thử nạp model (tránh retry lặp lại khi thiếu file)
        self._executor = ThreadPoolExecutor(
            max_workers=settings.smart_turn_max_workers,
            thread_name_prefix="smart-turn-worker",
        )

    # --- Các hàm nhánh chuẩn bị và suy luận đồng bộ ---
    @property
    def is_ready(self) -> bool:
        """Kiểm tra mô hình ONNX và bộ trích xuất đặc trưng đã sẵn sàng hay chưa."""
        return self.session is not None and self.feature_extractor is not None

    def load_model(self) -> None:
        """Nạp mô hình ONNX Smart Turn và bộ trích xuất đặc trưng Whisper (thread-safe)."""
        with self._load_lock:
            if self._attempted:
                return
            try:
                if not self.model_path.is_file():
                    logger.warning("Không tìm thấy mô hình Smart Turn: %s", self.model_path)
                    return
                so = ort.SessionOptions()
                so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                so.intra_op_num_threads = 1
                so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                session = ort.InferenceSession(str(self.model_path), sess_options=so)
                extractor = WhisperFeatureExtractor(chunk_length=8)
                self.session, self.feature_extractor = session, extractor
                logger.info("Đã nạp mô hình Smart Turn: %s", self.model_path.name)
            except Exception as exc:
                self.session = None
                self.feature_extractor = None
                logger.error("Lỗi khi khởi tạo Smart Turn ONNX: %s", exc)
            finally:
                self._attempted = True

    def _sync_predict(self, audio_bytes: bytes, sample_rate: int = 16000) -> float:
        """Tiền xử lý tối đa 8 giây âm thanh cuối và chạy suy luận ONNX đồng bộ."""
        if self.session is None or self.feature_extractor is None:
            return 0.0
        # Cắt tối đa 8 giây cuối trước khi chuyển sang float32
        max_samples = 8 * sample_rate
        max_bytes = max_samples * 2
        if len(audio_bytes) > max_bytes:
            audio_bytes = audio_bytes[-max_bytes:]
        if not audio_bytes:
            return 0.0
        audio_f32 = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        # Chuẩn hóa zero-mean, unit-variance trước khi pad trái đúng yêu cầu của Smart Turn v3.2
        centered = audio_f32 - np.mean(audio_f32)
        audio_f32 = centered / np.sqrt(np.mean(centered * centered) + 1e-7)
        if len(audio_f32) < max_samples:
            audio_f32 = np.pad(audio_f32, (max_samples - len(audio_f32), 0), mode="constant")

        inputs = self.feature_extractor(
            audio_f32, sampling_rate=sample_rate, return_tensors="np", padding="do_not_pad", truncation=False, do_normalize=False
        )
        outputs = cast(
            list[np.ndarray],
            self.session.run(None, {"input_features": inputs["input_features"].astype(np.float32)}),
        )
        return max(0.0, min(1.0, float(outputs[0][0].item())))

    # --- Các hàm chính ---
    async def predict(self, audio_bytes: bytes) -> float:
        """Dự đoán xác suất người dùng đã dứt câu [0.0..1.0] trên thread pool riêng."""
        if not self._attempted:
            await asyncio.to_thread(self.load_model)
        # Bỏ qua đoạn âm thanh quá ngắn (< 0.1s ở 16kHz = 3200 bytes)
        if not self.is_ready or len(audio_bytes) < 3200:
            return 0.0
        try:
            return await asyncio.get_running_loop().run_in_executor(
                self._executor, self._sync_predict, audio_bytes)
        except Exception as exc:
            logger.warning(
                "Lỗi suy luận Smart Turn (audio_len=%d): %s",
                len(audio_bytes),
                exc,
                exc_info=True,
            )
            return 0.0

    def shutdown(self) -> None:
        """Giải phóng ThreadPoolExecutor khi ứng dụng tắt."""
        self._executor.shutdown(wait=False)


smart_turn_detector = SmartTurnDetector()
