"""Unit tests cho backend Voicebot MVP (Sections 1–3: config, text_processing, services)."""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
import websockets

from backend import services
from backend.config import Settings, get_settings, settings
from backend.text_processing import (
    REMAINDER_NOTE,
    TTSStreamer,
    clean_md,
    is_filler,
    normalize_tts,
    split_tts,
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _mock_http_stream(
    monkeypatch: pytest.MonkeyPatch,
    *,
    chunks: list[bytes] | None = None,
    lines: list[str] | None = None,
) -> None:
    class MockResp:
        status_code = 200

        async def aiter_bytes(self):
            for chunk in chunks or []:
                yield chunk

        async def aiter_lines(self):
            for line in lines or []:
                yield line

    class MockClient:
        @asynccontextmanager
        async def stream(self, *_args, **_kwargs):
            yield MockResp()

    monkeypatch.setattr(services, "get_http_client", lambda: MockClient())


class _FakeSTTWebSocket:
    """WebSocket giả lập cho kịch bản bắt tay và nhận sự kiện từ Qwen3-ASR."""

    def __init__(
        self,
        incoming: list[str | bytes],
        *,
        delay: float = 0.0,
        final_on_finish: str | None = None,
        hold_open: bool = False,
    ) -> None:
        self._queue: asyncio.Queue[str | bytes | None] = asyncio.Queue()
        for item in incoming:
            self._queue.put_nowait(item)
        if final_on_finish is None and not hold_open:
            self._queue.put_nowait(None)
        self._delay = delay
        self._final_on_finish = final_on_finish
        self.sent: list[str | bytes] = []
        self.closed = False

    async def send(self, data: str | bytes) -> None:
        if self.closed:
            raise websockets.ConnectionClosed(None, None)
        self.sent.append(data)
        if (
            self._final_on_finish is not None
            and isinstance(data, str)
            and json.loads(data).get("type") == "finish"
        ):
            self._queue.put_nowait(json.dumps({"type": "final", "text": self._final_on_finish}))
            self._queue.put_nowait(None)

    async def close(self, code: int = 1000, reason: str = "") -> None:
        _ = (code, reason)
        self.closed = True
        self._queue.put_nowait(None)

    def __aiter__(self) -> _FakeSTTWebSocket:
        return self

    async def __anext__(self) -> str | bytes:
        if self._delay:
            await asyncio.sleep(self._delay)
        item = await self._queue.get()
        if item is None:
            raise StopAsyncIteration
        return item


# =============================================================================
# 1. Tests cho Module Cấu hình (backend/config.py)
# =============================================================================
def test_config_defaults_trimmed():
    assert settings.stt_sample_rate == 16000
    assert settings.turn_max_audio_bytes == 256_000
    assert not hasattr(settings, "stt_pending_max_audio_bytes")
    assert not hasattr(settings, "stt_pending_max_bytes")
    assert not hasattr(settings, "stt_max_duration_seconds")
    assert settings.tts_stream_url.endswith(settings.tts_stream_path)
    assert get_settings() is settings


def test_config_prompt_and_model_path_validators():
    custom = Settings(
        llm_system_prompt="Prompt tùy chỉnh",
        smart_turn_model_path=Path("models/custom.onnx"),
    )
    assert custom.llm_system_prompt == "Prompt tùy chỉnh"
    assert custom.smart_turn_model_path.is_absolute()
    assert len(settings.llm_system_prompt) > 20


# =============================================================================
# 2. Tests cho Text Processing & Chuẩn hóa TTS (backend/text_processing.py)
# =============================================================================
def test_is_filler():
    assert is_filler("") is True
    assert is_filler("ừm ờm à") is True
    assert is_filler("à mà, ừ thì...") is True
    assert is_filler("ừ") is False
    assert is_filler("ờ") is False
    assert is_filler("hả") is False
    assert is_filler("chào bạn tôi cần gửi hàng") is False


def test_clean_md():
    assert clean_md("") == ""
    assert clean_md("**chữ đậm** và *chữ nghiêng*") == "chữ đậm và chữ nghiêng"
    assert clean_md("# Tiêu đề lớn") == "Tiêu đề lớn"
    assert clean_md("- Gạch đầu dòng") == "Gạch đầu dòng"
    assert clean_md("1. Gửi hàng tại bưu cục") == "Gửi hàng tại bưu cục"
    assert clean_md("Xem tại [VNPost](https://vnpost.vn) nhé") == "Xem tại VNPost nhé"
    assert clean_md("Xem tại https://vnpost.vn/tra-cuu.") == "Xem tại vnpost.vn."
    assert clean_md("Tra cứu (https://vnpost.vn) ngay") == "Tra cứu ngay"
    assert clean_md("Định dạng `code` và ~~gạch~~") == "Định dạng code và gạch"
    assert clean_md("| 0 - 500g | 15.000đ |") == "0 - 500g, 15.000đ"


def test_normalize_tts():
    # Thương hiệu, viết tắt nghiệp vụ & 24/7
    brand_res = normalize_tts("Gửi EMS có COD và BHXH 24/7 qua VNPost tại TP. HCM")
    assert "e mờ ét" in brand_res
    assert "xê ô đê" in brand_res
    assert "bảo hiểm xã hội" in brand_res
    assert "hai tư trên bảy" in brand_res
    assert "vi en pốt" in brand_res
    assert "thành phố hồ chí minh" in brand_res

    # Ngày tháng, khoảng ngày giao hàng & giờ
    date_res = normalize_tts("Mở lúc 7h5, hẹn giao 12-15/5 hoặc ngày 19/11/2026")
    assert "bảy giờ không năm" in date_res
    assert "giao ngày mười hai đến ngày mười lăm tháng năm" in date_res
    assert "ngày mười chín tháng mười một năm hai nghìn không trăm hai mươi sáu" in date_res

    # SĐT di động & tổng đài VNPost
    phone_res = normalize_tts("Gọi 1900 545481 hoặc SĐT 0912345678")
    assert "một chín không không, năm bốn năm bốn tám một" in phone_res
    assert "số điện thoại không chín một hai, ba bốn năm, sáu bảy tám" in phone_res

    # Mã vận đơn S10 & mã bưu chính 5 chữ số
    code_res = normalize_tts("Mã vận đơn EB123456789VN về mã bưu chính 12345")
    assert "e bê, một hai ba, bốn năm sáu, bảy tám chín, vê nờ" in code_res
    assert "một hai ba bốn năm" in code_res

    # Tiền tệ, nấc cước, kích thước & số thập phân
    num_res = normalize_tts(
        "Cước từ 15,000 đến 25.000 đồng, gói 1.000.000.000 đồng, nặng 2.05kg, hộp 30x20cm"
    )
    assert "từ mười lăm nghìn đến hai mươi lăm nghìn đồng" in num_res
    assert "một tỷ đồng" in num_res
    assert "hai phẩy không năm ki lô gam" in num_res
    assert "ba mươi nhân hai mươi xen ti mét" in num_res


def test_split_tts():
    long_text = "Một đoạn văn bản rất dài cần tách câu, " * 12
    parts = split_tts(long_text, limit=90)
    assert len(parts) > 1
    assert all(len(part) <= 90 for part in parts)


def test_tts_streamer_streaming_and_capping():
    streamer = TTSStreamer(min_chars=8, max_sentences=8, max_chars=600)
    chunks = streamer.feed("Dạ! ") + streamer.feed("Tôi là trợ lý VNPost tại TP. HCM. ")
    chunks += streamer.feed("Bạn cần gửi hàng gì ạ?") + streamer.flush()
    joined = " ".join(chunks)
    assert "Dạ! Tôi là trợ lý vi en pốt tại thành phố hồ chí minh." in joined
    assert "Bạn cần gửi hàng gì ạ?" in joined

    capped = TTSStreamer(min_chars=4, max_sentences=2, max_chars=50)
    out = capped.feed("Câu thứ nhất rất là dài. Câu thứ hai tiếp tục dài. Câu thứ ba bị cắt.")
    out += capped.flush()
    assert out[-1] == REMAINDER_NOTE
    assert len(out) == 3
    assert capped.feed("Thêm câu nữa.") == []


# =============================================================================
# 3. Tests cho Service Adapters (backend/services.py)
# =============================================================================
@pytest.mark.anyio
async def test_parse_sse_delta_and_llm_stream(monkeypatch: pytest.MonkeyPatch):
    assert services._parse_sse_delta('{"choices": [{"delta": {"content": "Chào"}}]}') == "Chào"
    assert services._parse_sse_delta('{"choices": [{"delta": {"reasoning_content": "x"}}]}') is None
    assert services._parse_sse_delta("not-json") is None
    with pytest.raises(services.LLMError) as exc_info:
        services._parse_sse_delta('{"error": {"message": "overloaded"}}')
    assert exc_info.value.code == "LLM_STREAM_ERROR"

    _mock_http_stream(
        monkeypatch,
        lines=[
            'data: {"choices": [{"delta": {"content": "Xin "}}]}',
            'data: {"choices": [{"delta": {"content": "chào"}}]}',
            "data: [DONE]",
        ],
    )
    tokens = [tok async for tok in services.llm_stream([{"role": "user", "content": "alo"}])]
    assert tokens == ["Xin ", "chào"]


@pytest.mark.anyio
async def test_stt_client_connect_retry_and_deadline(monkeypatch: pytest.MonkeyPatch):
    # Case 1: Lần đầu OVERLOADED, retry lần 2 thành công nhận `ready`
    attempts = 0

    async def fake_retry_connect(*_args, **_kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return _FakeSTTWebSocket(
                ['{"type": "error", "error_code": "OVERLOADED", "message": "busy"}']
            )
        return _FakeSTTWebSocket(['{"type": "ready"}'], delay=0.01, hold_open=True)

    monkeypatch.setattr(
        services, "settings", Settings(stt_connect_timeout=2.0, stt_max_retries=2)
    )
    monkeypatch.setattr(services.websockets, "connect", fake_retry_connect)
    client = await services.STTClient.connect("sess_1", "turn_1")
    assert attempts == 2
    assert not hasattr(client, "created_at")
    await client.close()

    # Case 2: Handshake treo vượt tổng ngân sách `stt_connect_timeout` -> dừng đúng deadline
    hang_attempts = 0

    async def fake_hang_connect(*_args, **_kwargs):
        nonlocal hang_attempts
        hang_attempts += 1
        return _FakeSTTWebSocket([], delay=5.0, hold_open=True)

    monkeypatch.setattr(
        services, "settings", Settings(stt_connect_timeout=0.2, stt_max_retries=2)
    )
    monkeypatch.setattr(services.websockets, "connect", fake_hang_connect)
    t0 = time.monotonic()
    with pytest.raises(services.STTError) as exc_info:
        await services.STTClient.connect("sess_2", "turn_2")
    assert exc_info.value.code == "STT_CONNECT_FAILED"
    assert hang_attempts == 1
    assert (time.monotonic() - t0) < 0.6


@pytest.mark.anyio
async def test_stt_client_events_send_and_finish():
    # Luồng sự kiện partial + vad, sau đó gửi `finish` nhận `final`
    ws = _FakeSTTWebSocket(
        [
            '{"type": "partial", "text": "xin"}',
            '{"type": "vad", "state": "speech_ended"}',
        ],
        delay=0.01,
        final_on_finish="xin chào",
    )
    stt = services.STTClient("sess_ok", "turn_ok", "req_ok")
    stt.websocket = ws  # type: ignore[assignment]
    stt.recv_task = asyncio.create_task(stt._recv_loop())

    await stt.send_audio(b"\x01\x02\x03\x04")
    assert ws.sent[0] == b"\x01\x02\x03\x04"

    events_iter = stt.events()
    first_two = [await anext(events_iter), await anext(events_iter)]
    assert [e["type"] for e in first_two] == ["partial", "vad"]

    assert await stt.finish(timeout=0.5) == "xin chào"
    assert [ev async for ev in events_iter] == []
    assert json.loads(ws.sent[1].decode() if isinstance(ws.sent[1], bytes) else ws.sent[1]) == {
        "type": "finish"
    }
    assert stt.is_active is False

    # Sau khi đóng, gọi `send_audio` phải báo STTError
    with pytest.raises(services.STTError):
        await stt.send_audio(b"\x01\x02")

    # `finish()` timeout -> STT_TIMEOUT và luôn đóng client
    stt_timeout = services.STTClient("sess_to", "turn_to", "req_to")
    stt_timeout.websocket = _FakeSTTWebSocket([], hold_open=True)  # type: ignore[assignment]
    with pytest.raises(services.STTError) as to_exc:
        await stt_timeout.finish(timeout=0.02)
    assert to_exc.value.code == "STT_TIMEOUT"
    assert stt_timeout._closed is True

    # `finish()` khi server báo lỗi -> ném đúng mã lỗi từ server
    stt_err = services.STTClient("sess_err", "turn_err", "req_err")
    await stt_err._handle_message(
        {"type": "error", "error_code": "INVALID_AUDIO_FORMAT", "message": "bad"}
    )
    with pytest.raises(services.STTError) as err_exc:
        await stt_err.finish(timeout=0.05)
    assert err_exc.value.code == "INVALID_AUDIO_FORMAT"

    # `finish()` khi kết nối đã đóng trước khi có `final` -> CONNECTION_CLOSED
    stt_closed = services.STTClient("sess_cl", "turn_cl", "req_cl")
    stt_closed.is_active = False
    with pytest.raises(services.STTError) as cl_exc:
        await stt_closed.finish(timeout=0.05)
    assert cl_exc.value.code == "CONNECTION_CLOSED"

    # `finish()` khi server trả gói `final` rỗng -> trả về chuỗi rỗng ""
    stt_empty = services.STTClient("sess_emp", "turn_emp", "req_emp")
    await stt_empty._handle_message({"type": "final", "text": ""})
    assert await stt_empty.finish(timeout=0.05) == ""


@pytest.mark.anyio
async def test_tts_stream_strips_wav_header_and_aligns_16bit_chunks(
    monkeypatch: pytest.MonkeyPatch,
):
    fmt_24k = b"fmt \x10\x00\x00\x00\x01\x00\x01\x00\xc0\x5d\x00\x00\x80\xbb\x00\x00\x02\x00\x10\x00"
    junk = b"JUNK\x03\x00\x00\x00abc\x00"
    body = b"WAVE" + junk + fmt_24k + b"data\x06\x00\x00\x00"
    wav = b"RIFF" + len(body).to_bytes(4, "little") + body + b"\x01\x02\x03\x04\x05\x06"
    # Split across odd boundaries in both header and PCM payload
    wire_chunks = [
        wav[:7],
        wav[7:25],
        wav[25 : len(wav) - 5],
        wav[len(wav) - 5 : len(wav) - 2],
        wav[len(wav) - 2 :],
    ]
    _mock_http_stream(monkeypatch, chunks=wire_chunks)
    out = [item async for item in services.tts_stream("Xin chào")]
    assert all(sr == 24000 and len(pcm) % 2 == 0 for pcm, sr in out)
    assert b"".join(pcm for pcm, _ in out) == b"\x01\x02\x03\x04\x05\x06"

    # Fallback cho stream PCM thô không có RIFF header, malformed RIFF + chuỗi rỗng
    assert services._strip_wav_header(bytearray(b"RIFF\x00\x00\x00\x00AVI ")) == (
        0,
        settings.tts_sample_rate,
    )
    _mock_http_stream(monkeypatch, chunks=[b"\x0a\x0b\x0c", b"\x0d"])
    raw_out = [item async for item in services.tts_stream("Alo")]
    expected_raw = [
        (b"\x0a\x0b", settings.tts_sample_rate),
        (b"\x0c\x0d", settings.tts_sample_rate),
    ]
    assert raw_out == expected_raw
    assert [item async for item in services.tts_stream("   ")] == []


def test_smart_turn_detector_sync_predict():
    unloaded = services.SmartTurnDetector(model_path="non_existent_model.onnx")
    assert unloaded._sync_predict(b"\x00" * 3200) == 0.0

    class FakeExtractor:
        def __call__(self, audio, **_kwargs):
            assert len(audio) == 8 * 16000
            return {"input_features": services.np.zeros((1, 80, 800), dtype=services.np.float32)}

    class FakeSession:
        def run(self, *_args, **_kwargs):
            return [services.np.array([[0.85]], dtype=services.np.float32)]

    detector = services.SmartTurnDetector(model_path="dummy.onnx")
    detector.feature_extractor = FakeExtractor()  # type: ignore[assignment]
    detector.session = FakeSession()  # type: ignore[assignment]

    assert detector._sync_predict(b"", sample_rate=16000) == 0.0
    assert abs(detector._sync_predict(b"\x01\x02" * 4000, sample_rate=16000) - 0.85) < 1e-5
    assert abs(detector._sync_predict(b"\x01\x02" * 130_000, sample_rate=16000) - 0.85) < 1e-5
