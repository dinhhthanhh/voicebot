"""Gateway chính của Voicebot MVP (FastAPI + WebSocket Gateway)."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections.abc import Mapping
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from backend import services
from backend.config import settings
from backend.voice import VoiceSession

logging.basicConfig(
    level=getattr(logging, settings.app_log_level.upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger("gateway")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Khởi tạo Smart Turn đồng bộ trước khi nhận request và dọn dẹp HTTP client khi tắt."""
    logger.info("Khởi động Voicebot Gateway tại %s:%s", settings.app_host, settings.app_port)
    await asyncio.to_thread(services.smart_turn_detector.load_model)
    yield
    logger.info("Tắt Voicebot Gateway.")
    services.smart_turn_detector.shutdown()
    await services.close_http_client()


app = FastAPI(lifespan=lifespan)


@app.get("/health")
async def health_check() -> dict[str, Any]:
    return {
        "status": "ok",
        "smart_turn_ready": services.smart_turn_detector.is_ready,
    }


@app.get("/models/silero_vad.onnx")
async def get_silero_vad_model() -> FileResponse:
    """Phục vụ model Silero VAD v5 đặt trong `models/` cho Frontend tải qua HTTP/CORS."""
    model_path = settings.silero_vad_model_path
    if not model_path.is_file():
        raise HTTPException(status_code=404, detail="Không tìm thấy model silero_vad.onnx.")
    return FileResponse(
        model_path,
        media_type="application/octet-stream",
        headers={
            "Access-Control-Allow-Origin": "*",
            "Cache-Control": "public, max-age=86400",
        },
    )


async def _handle_ws_message(session: VoiceSession, message: Mapping[str, Any]) -> None:
    if session.closed:
        return
    if (text := message.get("text")) is not None:
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            await session.emit_event("session.error", code="INVALID_JSON", message="JSON không hợp lệ.")
            return
        if not isinstance(payload, dict):
            await session.emit_event(
                "session.error", code="INVALID_PAYLOAD", message="Payload phải là JSON object."
            )
            return
        await session.handle_event(payload)
    elif (pcm_bytes := message.get("bytes")) is not None:
        await session.handle_audio_frame(pcm_bytes)


@app.websocket("/ws/voice")
async def websocket_voice_endpoint(websocket: WebSocket):
    await websocket.accept()

    async def send_json(data: dict[str, Any]) -> None:
        await websocket.send_text(json.dumps(data, ensure_ascii=False))

    async def send_binary(data: bytes) -> None:
        await websocket.send_bytes(data)

    session = VoiceSession(
        session_id=f"session_{uuid.uuid4().hex[:8]}",
        send_json_cb=send_json,
        send_binary_cb=send_binary,
    )

    try:
        while not session.closed:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break
            await _handle_ws_message(session, message)
    except (WebSocketDisconnect, asyncio.CancelledError):
        pass
    except Exception as exc:
        if "disconnect" not in f"{type(exc).__name__}: {exc}".lower():
            logger.exception("Lỗi trong WebSocket loop: %s", exc)
    finally:
        await session.close()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend.main:app",
        host=settings.app_host,
        port=settings.app_port,
        log_level=settings.app_log_level.lower(),
        reload=settings.app_reload,
    )
