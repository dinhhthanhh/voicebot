"""Unit tests cho backend Voicebot MVP (Sections 1–5)."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
import websockets
from pydantic import ValidationError

from backend import main, services, voice
from backend.config import Settings, get_settings, settings
from backend.text_processing import (
    CHART_NOTE,
    IMAGE_NOTE,
    TABLE_NOTE,
    TTSStreamer,
    clean_md,
    is_filler,
    normalize_tts,
    split_tts,
)
from backend.voice import TurnState, VoiceSession, VoiceState


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _mock_http_stream(
    monkeypatch: pytest.MonkeyPatch,
    *,
    chunks: list[bytes] | None = None,
    lines: list[str] | None = None,
    status_code: int = 200,
    body: bytes = b"",
) -> None:
    resp_status = status_code

    class MockResp:
        status_code = resp_status

        async def aread(self) -> bytes:
            return body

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


def test_config_validation_bounds_and_split_tts_guard():
    defaults = Settings(_env_file=None)
    assert defaults.tts_split_limit == 450
    assert defaults.tts_min_chars == 8
    assert Settings(_env_file=None, stt_sample_rate="16000").stt_sample_rate == 16000  # type: ignore[arg-type]

    for bad_kwargs in (
        {"tts_split_limit": 0},
        {"tts_min_chars": 0},
        {"stt_sample_rate": 8000},
        {"stt_sample_rate": 48000},
        {"smart_turn_threshold": 1.5},
        {"smart_turn_threshold": -0.1},
        {"smart_turn_max_workers": 0},
        {"turn_no_speech_timeout_seconds": 0},
        {"thinking_ack_delay_seconds": -0.1},
        {"thinking_ack_second_delay_seconds": -0.1},
    ):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, **bad_kwargs)

    with pytest.raises(ValueError, match="limit"):
        split_tts("Xin chào", limit=0)
    with pytest.raises(ValueError, match="limit"):
        split_tts("Xin chào", limit=-1)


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

    # Mã vận đơn S10, mã không chuẩn, mã bưu chính 5 chữ số & địa chỉ dạng ngõ/ngách
    code_res = normalize_tts("Mã vận đơn EB123456789VN, mã EMS2026 về mã bưu chính 12345 tại ngõ 12/34")
    assert "e bê, một hai ba, bốn năm sáu, bảy tám chín, vê nờ" in code_res
    assert "e mờ ét hai không hai sáu" in code_res
    assert "một hai ba bốn năm" in code_res
    assert "mười hai trên ba mươi bốn" in code_res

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


def test_tts_streamer_streams_full_response_without_capping():
    streamer = TTSStreamer(min_chars=8)
    chunks = streamer.feed("Dạ! ") + streamer.feed("Tôi là trợ lý VNPost tại TP. HCM. ")
    chunks += streamer.feed("Bạn cần gửi hàng gì ạ?") + streamer.flush()
    joined = " ".join(chunks)
    assert "Dạ! Tôi là trợ lý vi en pốt tại thành phố hồ chí minh." in joined
    assert "Bạn cần gửi hàng gì ạ?" in joined

    # Đọc đầy đủ mọi câu dài thay vì cắt bỏ; người dùng có thể Barge-in bất cứ lúc nào
    full_streamer = TTSStreamer(min_chars=4)
    sentences = [f"Đây là câu thông tin quan trọng thứ {i} cho khách hàng." for i in range(1, 11)]
    out = full_streamer.feed(" ".join(sentences)) + full_streamer.flush()
    assert len(out) == 10
    assert "thứ mười" in out[-1]


def test_tts_streamer_replaces_tables_charts_and_images_with_screen_notes():
    md_reply = (
        "Bảng giá tham khảo như sau:\n"
        "| Khối lượng | Nội tỉnh | Liên tỉnh |\n"
        "| :--- | :--- | :--- |\n"
        "| 0 - 500g | 15.000đ | 25.000đ |\n"
        "| 500g - 1kg | 20.000đ | 30.000đ |\n"
        "Sơ đồ quy trình gửi hàng:\n"
        "```mermaid\n"
        "flowchart TD\n"
        "A[Tạo đơn. Nhập mã] --> B[Gửi bưu cục]\n"
        "```\n"
        "![Ảnh đóng gói 1](https://vnpost.vn/a.png)\n"
        "![Ảnh đóng gói 2](https://vnpost.vn/b.png)\n"
        "Bạn có thể mang hàng ra bưu cục gần nhất nhé."
    )
    streamer = TTSStreamer(min_chars=4)
    # Stream theo từng đoạn nhỏ giống token LLM thực tế
    out: list[str] = []
    for i in range(0, len(md_reply), 11):
        out.extend(streamer.feed(md_reply[i : i + 11]))
    out.extend(streamer.flush())

    joined = " ".join(out)
    assert "Bảng giá tham khảo như sau:" in joined
    assert "Sơ đồ quy trình gửi hàng:" in joined
    assert "Bạn có thể mang hàng ra bưu cục gần nhất nhé." in joined
    assert out.count(TABLE_NOTE) == 1
    assert out.count(CHART_NOTE) == 1
    assert out.count(IMAGE_NOTE) == 1
    # Không đọc ô bảng hay mã Mermaid thành tiếng
    assert "Khối lượng" not in joined
    assert "mermaid" not in joined.lower()
    assert "flowchart" not in joined.lower()

    # Đường phân cách Markdown (---) KHÔNG được nhận diện nhầm là bảng
    hr_reply = "Thông tin gói cước.\n\n---\n\nBạn có thể tham khảo thêm."
    hr_streamer = TTSStreamer(min_chars=4)
    hr_out = hr_streamer.feed(hr_reply) + hr_streamer.flush()
    assert TABLE_NOTE not in hr_out
    assert hr_out == ["Thông tin gói cước.", "Bạn có thể tham khảo thêm."]


# =============================================================================
# 3. Tests cho Service Adapters (backend/services.py)
# =============================================================================
@pytest.mark.anyio
async def test_parse_sse_delta_and_llm_stream(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    assert services._parse_sse_delta('{"choices": [{"delta": {"content": "Chào"}}]}') == "Chào"
    assert (
        services._parse_sse_delta('{"error": null, "choices": [{"delta": {"content": "Ổn"}}]}')
        == "Ổn"
    )
    assert services._parse_sse_delta('{"error": null}') is None
    assert services._parse_sse_delta('{"choices": [{"delta": {"reasoning_content": "x"}}]}') is None
    assert services._parse_sse_delta("not-json") is None
    with caplog.at_level("ERROR", logger="services"), pytest.raises(services.LLMError) as exc_info:
        services._parse_sse_delta('{"error": {"message": "overloaded http://10.0.0.9/internal"}}')
    assert exc_info.value.code == "LLM_STREAM_ERROR"
    assert "http://10.0.0.9" not in str(exc_info.value)
    assert "overloaded http://10.0.0.9/internal" in caplog.text

    _mock_http_stream(
        monkeypatch,
        lines=[
            'data: {"error": null, "choices": [{"delta": {"content": "Xin "}}]}',
            'data: {"choices": [{"delta": {"content": "chào"}}]}',
            "data: [DONE]",
        ],
    )
    tokens = [tok async for tok in services.llm_stream([{"role": "user", "content": "alo"}])]
    assert tokens == ["Xin ", "chào"]

    # HTTP error từ LLM/TTS phải log chi tiết ở server nhưng không đưa err_body vào message exception
    caplog.clear()
    _mock_http_stream(
        monkeypatch, status_code=502, body=b"upstream http://10.2.3.4:8001/v1/secret failed"
    )
    with caplog.at_level("ERROR", logger="services"), pytest.raises(services.LLMError) as llm_http:
        _ = [tok async for tok in services.llm_stream([{"role": "user", "content": "alo"}])]
    assert llm_http.value.code == "HTTP_502"
    assert "10.2.3.4" not in str(llm_http.value)
    assert "10.2.3.4:8001/v1/secret" in caplog.text

    caplog.clear()
    _mock_http_stream(
        monkeypatch, status_code=503, body=b"tts http://10.2.3.5:9000/internal traceback"
    )
    with caplog.at_level("ERROR", logger="services"), pytest.raises(services.TTSError) as tts_http:
        _ = [item async for item in services.tts_stream("Xin chào")]
    assert tts_http.value.code == "HTTP_503"
    assert "10.2.3.5" not in str(tts_http.value)
    assert "10.2.3.5:9000/internal" in caplog.text


@pytest.mark.anyio
async def test_fail_from_exc_sanitizes_client_error_messages(caplog: pytest.LogCaptureFixture):
    cases = [
        (
            services.LLMError("secret http://10.9.9.1/vllm", code="HTTP_502"),
            "HTTP_502",
            "10.9.9.1",
        ),
        (
            services.TTSError("secret http://10.9.9.2/tts", code="HTTP_503"),
            "HTTP_503",
            "10.9.9.2",
        ),
        (
            services.STTError(
                "CUDA OOM /srv/models/secret",
                code="CUSTOM_UPSTREAM",
                raw_payload={"type": "error", "message": "CUDA OOM /srv/models/secret"},
            ),
            "CUSTOM_UPSTREAM",
            "CUDA OOM",
        ),
        (
            RuntimeError("DB_PASSWORD=topsecret /app/internal.py"),
            "PIPELINE_ERROR",
            "topsecret",
        ),
    ]
    with caplog.at_level("ERROR", logger="voice"):
        for idx, (exc, expected_code, secret) in enumerate(cases):
            session, events, _chunks = _make_session(f"sess_sanitize_{idx}")
            session.current_turn = TurnState(turn_id="turn_err")
            session.state = VoiceState.THINKING
            await session._fail_from_exc("turn_err", exc)
            err_events = [e for e in events if e["type"] == "session.error"]
            assert len(err_events) == 1
            assert err_events[0]["code"] == expected_code
            assert secret not in err_events[0]["message"]
            assert err_events[0]["message"]
            await session.close()
    assert "topsecret" in caplog.text
    assert "CUDA OOM /srv/models/secret" in caplog.text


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

    # HTTP 200 nhưng body rỗng, WAV chỉ có header hoặc WAV header bị cắt phải báo TTSError
    _mock_http_stream(monkeypatch, chunks=[])
    with pytest.raises(services.TTSError) as empty_exc:
        [item async for item in services.tts_stream("Xin chào")]
    assert empty_exc.value.code == "TTS_EMPTY_AUDIO"

    header_only_wav = b"RIFF" + len(body).to_bytes(4, "little") + body
    _mock_http_stream(monkeypatch, chunks=[header_only_wav])
    with pytest.raises(services.TTSError) as hdr_only_exc:
        [item async for item in services.tts_stream("Xin chào")]
    assert hdr_only_exc.value.code == "TTS_EMPTY_AUDIO"

    _mock_http_stream(monkeypatch, chunks=[b"RIFF\x24\x00\x00\x00WAVEfmt "])
    with pytest.raises(services.TTSError) as trunc_exc:
        [item async for item in services.tts_stream("Xin chào")]
    assert trunc_exc.value.code == "TTS_INVALID_AUDIO"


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


# =============================================================================
# 4. Tests cho VoiceSession, Smart Turn & Barge-in (backend/voice.py)
# =============================================================================
class _FakeSTTClient:
    """STTClient giả lập phục vụ kiểm thử luồng `TurnState.audio_queue` và `VoiceSession`."""

    def __init__(
        self,
        *,
        final_text: str = "",
        finish_error: Exception | None = None,
        finish_gate: asyncio.Event | None = None,
    ) -> None:
        self.final_text = final_text
        self.finish_error = finish_error
        self.finish_gate = finish_gate
        self.audio_sent: list[bytes] = []
        self.event_queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self.is_active = True
        self.closed = False

    def push_event(self, event: dict[str, Any]) -> None:
        self.event_queue.put_nowait(event)

    async def send_audio(self, pcm_bytes: bytes) -> None:
        self.audio_sent.append(pcm_bytes)

    async def events(self) -> AsyncIterator[dict[str, Any]]:
        while (ev := await self.event_queue.get()) is not None:
            yield ev

    async def finish(self, timeout: float | None = None) -> str:
        _ = timeout
        if self.finish_gate is not None:
            await self.finish_gate.wait()
        await self.close()
        if self.finish_error is not None:
            raise self.finish_error
        return self.final_text

    async def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.is_active = False
            self.event_queue.put_nowait(None)


def _make_session(
    session_id: str = "sess_voice",
) -> tuple[VoiceSession, list[dict[str, Any]], list[bytes]]:
    events: list[dict[str, Any]] = []
    audio_chunks: list[bytes] = []

    async def send_json(payload: dict[str, Any]) -> None:
        events.append(payload)

    async def send_bin(data: bytes) -> None:
        audio_chunks.append(data)

    session = VoiceSession(
        session_id=session_id,
        send_json_cb=send_json,
        send_binary_cb=send_bin,
    )
    return session, events, audio_chunks


async def _wait_until(predicate: Callable[[], bool], timeout: float = 1.5) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("Hết thời gian chờ điều kiện bất đồng bộ trong test.")
        await asyncio.sleep(0.005)


@pytest.mark.anyio
async def test_normal_turn_lifecycle_and_pairwise_history(monkeypatch: pytest.MonkeyPatch):
    fake_stt = _FakeSTTClient(final_text="Giá cước EMS đi Đà Nẵng bao nhiêu?")
    monkeypatch.setattr(
        services.STTClient, "connect", staticmethod(lambda *_a: asyncio.sleep(0, fake_stt))
    )

    async def fake_llm(_messages: list[dict[str, str]]) -> AsyncIterator[str]:
        yield "Dạ cước "
        yield "EMS từ 15.000 đồng ạ."

    async def fake_tts(_text: str) -> AsyncIterator[tuple[bytes, int]]:
        yield b"\x01\x02" * 40, 24000

    monkeypatch.setattr(services, "llm_stream", fake_llm)
    monkeypatch.setattr(services, "tts_stream", fake_tts)

    session, events, audio_chunks = _make_session()
    await session.handle_event({"type": "turn.start"})
    turn = session.current_turn
    assert isinstance(turn, TurnState)
    assert isinstance(turn.audio_queue, asyncio.Queue)
    assert turn.finishing is False
    assert session.is_active_turn(turn.turn_id) is True
    assert session.is_active_turn(None) is False
    assert session.is_active_turn("") is False
    await _wait_until(lambda: turn.stt_ready is True)

    await session.handle_audio_frame(b"\x10\x00" * 50)
    await session.handle_audio_frame(b"\x20\x00\xff")  # Byte lẻ cuối được cắt chẵn thay vì fail
    fake_stt.push_event({"type": "partial", "text": "Giá cước EMS"})
    await _wait_until(lambda: any(e["type"] == "transcript.partial" for e in events))
    assert turn.has_speech is True

    await session.handle_event({"type": "turn.finish", "turn_id": turn.turn_id})
    await _wait_until(lambda: any(e["type"] == "assistant.audio.done" for e in events))
    assert fake_stt.audio_sent == [b"\x10\x00" * 50, b"\x20\x00"]
    assert fake_stt.closed is True
    assert session.state == VoiceState.SPEAKING
    assert len(audio_chunks) >= 1
    assert session.history == [
        {"role": "user", "content": "Giá cước EMS đi Đà Nẵng bao nhiêu?"},
        {"role": "assistant", "content": "Dạ cước EMS từ 15.000 đồng ạ."},
    ]

    await session.handle_event({"type": "playback.done", "turn_id": turn.turn_id})
    assert session.state == VoiceState.IDLE
    await session.close()


@pytest.mark.anyio
async def test_smart_turn_hesitation_keeps_listening_until_complete(
    monkeypatch: pytest.MonkeyPatch,
):
    finish_gate = asyncio.Event()
    fake_stt = _FakeSTTClient(final_text="Cho tôi gửi bưu phẩm", finish_gate=finish_gate)
    monkeypatch.setattr(
        services.STTClient, "connect", staticmethod(lambda *_a: asyncio.sleep(0, fake_stt))
    )

    probs = iter([0.35, 0.85])
    predict_calls = 0

    class FakeDetector:
        is_ready = True

        async def predict(self, _audio: bytes) -> float:
            nonlocal predict_calls
            predict_calls += 1
            return next(probs)

    monkeypatch.setattr(services, "smart_turn_detector", FakeDetector())

    session, _events, _chunks = _make_session()
    await session.handle_event({"type": "turn.start"})
    turn = session.current_turn
    assert turn is not None
    await _wait_until(lambda: turn.stt_ready is True)

    await session.handle_audio_frame(b"\x02\x00" * 2000)
    fake_stt.push_event({"type": "vad", "state": "speech_started"})
    fake_stt.push_event({"type": "vad", "state": "speech_ended"})
    await _wait_until(lambda: predict_calls == 1)
    assert session.state == VoiceState.LISTENING
    assert turn.smart_turn_task is not None and not turn.smart_turn_task.done()

    # Người dùng nói tiếp -> hủy ngay `smart_turn_task` đang chờ vòng kiểm tra tiếp theo
    fake_stt.push_event({"type": "vad", "state": "speech_started"})
    await _wait_until(lambda: turn.is_vad_speaking is True and turn.smart_turn_task is None)

    # Dứt câu lần 2 với xác suất 0.85 >= 0.70 -> tự động gọi `finish_turn` chuyển sang `THINKING`
    fake_stt.push_event({"type": "vad", "state": "speech_ended"})
    await _wait_until(lambda: session.state == VoiceState.THINKING, timeout=1.5)
    assert predict_calls == 2
    assert turn.finishing is True
    finish_gate.set()
    await session.close()


@pytest.mark.anyio
async def test_no_speech_timeout_and_post_speech_silence_fallback(
    monkeypatch: pytest.MonkeyPatch,
):
    fast_cfg = Settings(
        turn_no_speech_timeout_seconds=0.06,
        no_smart_turn_silence_seconds=0.06,
        smart_turn_fallback_seconds=0.06,
    )
    monkeypatch.setattr(voice, "settings", fast_cfg)

    connect_gate = asyncio.Event()
    stt_1 = _FakeSTTClient()

    async def gated_connect(*_args: Any) -> _FakeSTTClient:
        await connect_gate.wait()
        return stt_1

    monkeypatch.setattr(services.STTClient, "connect", staticmethod(gated_connect))

    session, _events, _chunks = _make_session()
    await session.handle_event({"type": "turn.start"})
    turn_1 = session.current_turn
    assert turn_1 is not None and turn_1.stt_ready is False

    # Khi STT chưa sẵn sàng (`stt_ready=False`), kể cả quá 0.06s vẫn chưa kích hoạt no-speech timeout
    await asyncio.sleep(0.08)
    await session.handle_audio_frame(b"\x00\x00" * 160)
    assert session.state == VoiceState.LISTENING

    connect_gate.set()
    await _wait_until(lambda: session.state == VoiceState.IDLE)
    assert session.current_turn is None

    # Sau khi đã có tiếng nói, im lặng vượt ngưỡng fallback sẽ tự chốt `finish_turn` -> `THINKING`
    finish_gate = asyncio.Event()
    stt_2 = _FakeSTTClient(final_text="Alo bưu điện", finish_gate=finish_gate)
    monkeypatch.setattr(
        services.STTClient, "connect", staticmethod(lambda *_a: asyncio.sleep(0, stt_2))
    )
    await session.handle_event({"type": "turn.start"})
    turn_2 = session.current_turn
    assert turn_2 is not None
    await _wait_until(lambda: turn_2.stt_ready is True)

    stt_2.push_event({"type": "partial", "text": "Alo"})
    await _wait_until(lambda: turn_2.has_speech is True)
    turn_2.last_speech_time = time.monotonic() - 5.0
    await session.handle_audio_frame(b"\x00\x00" * 160)
    assert session.state == VoiceState.THINKING
    assert turn_2.finishing is True
    finish_gate.set()
    await session.close()


@pytest.mark.anyio
async def test_empty_and_filler_transcripts_skip_llm(monkeypatch: pytest.MonkeyPatch):
    stt_queue = iter([_FakeSTTClient(final_text=""), _FakeSTTClient(final_text="ừm à")])
    monkeypatch.setattr(
        services.STTClient,
        "connect",
        staticmethod(lambda *_a: asyncio.sleep(0, next(stt_queue))),
    )

    llm_calls = 0
    tts_inputs: list[str] = []

    async def forbidden_llm(_messages: list[dict[str, str]]) -> AsyncIterator[str]:
        nonlocal llm_calls
        llm_calls += 1
        yield "không được gọi"

    async def fake_tts(text: str) -> AsyncIterator[tuple[bytes, int]]:
        tts_inputs.append(text)
        yield b"\x03\x04" * 20, 24000

    monkeypatch.setattr(services, "llm_stream", forbidden_llm)
    monkeypatch.setattr(services, "tts_stream", fake_tts)

    session, events, _chunks = _make_session()
    for expected_final in ("", "ừm à"):
        events.clear()
        await session.handle_event({"type": "turn.start"})
        turn = session.current_turn
        assert turn is not None
        await _wait_until(lambda t=turn: t.stt_ready is True)
        await session.handle_event({"type": "turn.finish", "turn_id": turn.turn_id})
        await _wait_until(lambda: any(e["type"] == "assistant.audio.done" for e in events))
        finals = [e["text"] for e in events if e["type"] == "transcript.final"]
        assert finals == [expected_final]
        await session.handle_event({"type": "playback.done", "turn_id": turn.turn_id})
        assert session.state == VoiceState.IDLE

    assert llm_calls == 0
    assert len(tts_inputs) == 2
    assert session.history == []
    await session.close()


@pytest.mark.anyio
async def test_stt_finish_timeout_falls_back_to_last_partial(monkeypatch: pytest.MonkeyPatch):
    stt_with_partial = _FakeSTTClient(
        finish_error=services.STTError("timeout", code="STT_TIMEOUT")
    )
    stt_without_partial = _FakeSTTClient(
        finish_error=services.STTError("timeout", code="STT_TIMEOUT")
    )
    stts = iter([stt_with_partial, stt_without_partial])
    monkeypatch.setattr(
        services.STTClient, "connect", staticmethod(lambda *_a: asyncio.sleep(0, next(stts)))
    )

    async def fake_llm(_messages: list[dict[str, str]]) -> AsyncIterator[str]:
        yield "Đã tra cứu bưu cục gần nhất ạ."

    async def fake_tts(_text: str) -> AsyncIterator[tuple[bytes, int]]:
        yield b"\x01\x02" * 20, 24000

    monkeypatch.setattr(services, "llm_stream", fake_llm)
    monkeypatch.setattr(services, "tts_stream", fake_tts)

    session, events, _chunks = _make_session()

    # Case 1: Có `last_partial_text` -> dùng bản partial dự phòng thay vì báo lỗi
    await session.handle_event({"type": "turn.start"})
    turn_1 = session.current_turn
    assert turn_1 is not None
    await _wait_until(lambda: turn_1.stt_ready is True)
    stt_with_partial.push_event({"type": "partial", "text": "tra cứu bưu cục"})
    await _wait_until(lambda: turn_1.last_partial_text == "tra cứu bưu cục")
    await session.handle_event({"type": "turn.finish", "turn_id": turn_1.turn_id})
    await _wait_until(lambda: any(e["type"] == "assistant.audio.done" for e in events))
    assert session.history[0] == {"role": "user", "content": "tra cứu bưu cục"}
    await session.handle_event({"type": "playback.done", "turn_id": turn_1.turn_id})

    # Case 2: Không có partial nào -> chuyển phiên sang `ERROR` với mã `STT_TIMEOUT`
    events.clear()
    await session.handle_event({"type": "turn.start"})
    turn_2 = session.current_turn
    assert turn_2 is not None
    await _wait_until(lambda: turn_2.stt_ready is True)
    await session.handle_event({"type": "turn.finish", "turn_id": turn_2.turn_id})
    await _wait_until(lambda: session.state == VoiceState.ERROR)
    err_events = [e for e in events if e["type"] == "session.error"]
    assert len(err_events) == 1 and err_events[0]["code"] == "STT_TIMEOUT"
    await session.close()


@pytest.mark.anyio
async def test_empty_tts_output_returns_session_from_thinking_to_idle(
    monkeypatch: pytest.MonkeyPatch,
):
    fake_stt = _FakeSTTClient(final_text="xin chào")
    monkeypatch.setattr(
        services.STTClient, "connect", staticmethod(lambda *_a: asyncio.sleep(0, fake_stt))
    )

    async def md_only_llm(_messages: list[dict[str, str]]) -> AsyncIterator[str]:
        yield "***"

    async def empty_tts(_text: str) -> AsyncIterator[tuple[bytes, int]]:
        if False:
            yield b"", 24000

    monkeypatch.setattr(services, "llm_stream", md_only_llm)
    monkeypatch.setattr(services, "tts_stream", empty_tts)

    session, events, _chunks = _make_session()
    await session.handle_event({"type": "turn.start"})
    turn = session.current_turn
    assert turn is not None
    await _wait_until(lambda: turn.stt_ready is True)
    await session.handle_event({"type": "turn.finish", "turn_id": turn.turn_id})
    await _wait_until(lambda: session.state == VoiceState.IDLE)

    states = [e["state"] for e in events if e["type"] == "voice.state"]
    assert states == ["listening", "thinking", "idle"]
    await session.close()


@pytest.mark.anyio
async def test_finish_turn_before_stt_ready_flushes_queue_and_responds(
    monkeypatch: pytest.MonkeyPatch,
):
    connect_gate = asyncio.Event()
    fake_stt = _FakeSTTClient(final_text="gửi hàng hỏa tốc")

    async def gated_connect(*_args: Any) -> _FakeSTTClient:
        await connect_gate.wait()
        return fake_stt

    async def fake_llm(_messages: list[dict[str, str]]) -> AsyncIterator[str]:
        yield "Dạ mời bạn mang bưu gửi ra bưu cục ạ."

    async def fake_tts(_text: str) -> AsyncIterator[tuple[bytes, int]]:
        yield b"\x07\x08" * 20, 24000

    monkeypatch.setattr(services.STTClient, "connect", staticmethod(gated_connect))
    monkeypatch.setattr(services, "llm_stream", fake_llm)
    monkeypatch.setattr(services, "tts_stream", fake_tts)

    session, events, _chunks = _make_session()
    await session.handle_event({"type": "turn.start"})
    turn = session.current_turn
    assert turn is not None and turn.stt_ready is False

    queued_frames = [b"\x01\x00" * 60, b"\x02\x00" * 60, b"\x03\x00" * 60]
    for frame in queued_frames:
        await session.handle_audio_frame(frame)

    # Bấm kết thúc lượt trước khi `STTClient.connect` hoàn tất bắt tay
    await session.handle_event({"type": "turn.finish", "turn_id": turn.turn_id})
    assert session.state == VoiceState.THINKING
    assert turn.finishing is True
    await session.handle_audio_frame(b"\x99\x00" * 60)  # Frame trễ sau finish bị bỏ qua

    connect_gate.set()
    await _wait_until(lambda: any(e["type"] == "assistant.audio.done" for e in events))
    assert fake_stt.audio_sent == queued_frames
    assert fake_stt.closed is True
    assert session.history[-1]["content"] == "Dạ mời bạn mang bưu gửi ra bưu cục ạ."
    await session.close()


@pytest.mark.anyio
async def test_barge_in_streams_preroll_fifo_through_audio_queue(
    monkeypatch: pytest.MonkeyPatch,
):
    stt_1 = _FakeSTTClient(final_text="câu hỏi dài")
    stt_2 = _FakeSTTClient(final_text="câu hỏi mới sau barge in")
    turn2_gate = asyncio.Event()
    connect_count = 0

    async def fake_connect(*_args: Any) -> _FakeSTTClient:
        nonlocal connect_count
        connect_count += 1
        if connect_count == 1:
            return stt_1
        await turn2_gate.wait()
        return stt_2

    llm1_hold = asyncio.Event()
    llm1_closed = False
    llm_call = 0

    async def fake_llm(_messages: list[dict[str, str]]) -> AsyncIterator[str]:
        nonlocal llm1_closed, llm_call
        llm_call += 1
        if llm_call == 1:
            try:
                yield "Câu trả lời đầu tiên đang đọc dở. "
                await llm1_hold.wait()
            finally:
                llm1_closed = True
            return
        yield "Đã nhận câu mới ạ."

    async def fake_tts(_text: str) -> AsyncIterator[tuple[bytes, int]]:
        yield b"\x11\x22" * 30, 24000

    monkeypatch.setattr(services.STTClient, "connect", staticmethod(fake_connect))
    monkeypatch.setattr(services, "llm_stream", fake_llm)
    monkeypatch.setattr(services, "tts_stream", fake_tts)

    session, events, _chunks = _make_session()
    prior_history = [
        {"role": "user", "content": "lượt trước"},
        {"role": "assistant", "content": "phản hồi trước"},
    ]
    session.history = list(prior_history)

    await session.handle_event({"type": "turn.start"})
    turn_1 = session.current_turn
    assert turn_1 is not None
    await _wait_until(lambda: turn_1.stt_ready is True)
    await session.handle_event({"type": "turn.finish", "turn_id": turn_1.turn_id})
    await _wait_until(lambda: session.state == VoiceState.SPEAKING)

    # Barge-in khi bot đang SPEAKING: hủy LLM/TTS cũ, giữ nguyên `prior_history`
    events.clear()
    await session.handle_event({"type": "turn.interrupt", "turn_id": turn_1.turn_id})
    turn_2 = session.current_turn
    assert turn_2 is not None and turn_2.turn_id != turn_1.turn_id
    assert session.state == VoiceState.LISTENING
    assert llm1_closed is True
    assert session.history == prior_history
    assert events[0]["type"] == "playback.stop" and events[0]["turn_id"] == turn_1.turn_id
    assert events[1]["type"] == "voice.state" and events[1]["state"] == "listening"
    assert events[1]["turn_id"] == turn_2.turn_id

    # Đẩy 4 chunk pre-roll (400 ms) + 1 chunk live ngay trong lúc STT lượt mới đang bắt tay
    preroll = [bytes([idx, 0]) * 80 for idx in range(1, 5)]
    live_chunk = b"\x05\x00" * 80
    for chunk in [*preroll, live_chunk]:
        await session.handle_audio_frame(chunk)
    assert turn_2.audio_queue.qsize() == 5

    turn2_gate.set()
    await _wait_until(lambda: len(stt_2.audio_sent) == 5)
    assert stt_2.audio_sent == [*preroll, live_chunk]

    await session.handle_event({"type": "turn.finish", "turn_id": turn_2.turn_id})
    await _wait_until(lambda: any(e["type"] == "assistant.audio.done" for e in events))
    assert len(session.history) == 4
    await session.close()


# =============================================================================
# 5. Tests cho Huỷ phiên & FastAPI Gateway Routing (backend/main.py)
# =============================================================================
@pytest.mark.anyio
async def test_cancel_turn_and_gateway_ws_routing(monkeypatch: pytest.MonkeyPatch):
    fake_stt = _FakeSTTClient()
    monkeypatch.setattr(
        services.STTClient, "connect", staticmethod(lambda *_a: asyncio.sleep(0, fake_stt))
    )

    health = await main.health_check()
    assert health == {
        "status": "ok",
        "smart_turn_ready": services.smart_turn_detector.is_ready,
    }

    session, events, _chunks = _make_session()
    await main._handle_ws_message(session, {"text": "{not-valid-json"})
    await main._handle_ws_message(session, {"text": "[1, 2, 3]"})
    err_codes = [e["code"] for e in events if e["type"] == "session.error"]
    assert err_codes == ["INVALID_JSON", "INVALID_PAYLOAD"]

    await main._handle_ws_message(session, {"text": json.dumps({"type": "turn.start"})})
    turn = session.current_turn
    assert turn is not None and session.state == VoiceState.LISTENING
    await _wait_until(lambda: turn.stt_ready is True)

    await main._handle_ws_message(session, {"bytes": b"\x09\x00" * 40})
    await _wait_until(lambda: fake_stt.audio_sent == [b"\x09\x00" * 40])

    # `session.cancel` lệch `turn_id` bị bỏ qua; đúng lượt (hoặc không `turn_id`) reset về `IDLE`
    await main._handle_ws_message(
        session, {"text": json.dumps({"type": "session.cancel", "turn_id": "stale_turn"})}
    )
    assert session.state == VoiceState.LISTENING
    await main._handle_ws_message(session, {"text": json.dumps({"type": "session.cancel"})})
    assert session.state == VoiceState.IDLE
    assert session.current_turn is None
    assert fake_stt.closed is True
    await session.close()


@pytest.mark.anyio
async def test_audio_frame_size_limit_and_queue_byte_overflow(monkeypatch: pytest.MonkeyPatch):
    connect_gate = asyncio.Event()
    fake_stt = _FakeSTTClient()

    async def gated_connect(*_args: Any) -> _FakeSTTClient:
        await connect_gate.wait()
        return fake_stt

    monkeypatch.setattr(services.STTClient, "connect", staticmethod(gated_connect))

    # Case 1: Frame vượt quá 1 MiB -> MESSAGE_TOO_LARGE
    session, events, _chunks = _make_session()
    await session.handle_event({"type": "turn.start"})
    await session.handle_audio_frame(b"\x01\x00" * (voice.MAX_AUDIO_FRAME_BYTES // 2 + 1))
    assert session.state == VoiceState.ERROR
    assert any(
        e["type"] == "session.error" and e["code"] == "MESSAGE_TOO_LARGE" for e in events
    )
    await session.close()

    # Case 2: Tổng dung lượng audio_queue vượt MAX_AUDIO_QUEUE_BYTES -> AUDIO_QUEUE_OVERFLOW
    monkeypatch.setattr(voice, "MAX_AUDIO_QUEUE_BYTES", 6400)
    session2, events2, _chunks2 = _make_session("sess_overflow")
    await session2.handle_event({"type": "turn.start"})
    await session2.handle_audio_frame(b"\x01\x00" * 1600)  # 3200 B
    await session2.handle_audio_frame(b"\x02\x00" * 1600)  # 6400 B (vừa khít)
    assert session2.state == VoiceState.LISTENING
    await session2.handle_audio_frame(b"\x03\x00" * 1600)  # 9600 B > 6400 B -> overflow
    assert session2.state == VoiceState.ERROR
    assert any(
        e["type"] == "session.error" and e["code"] == "AUDIO_QUEUE_OVERFLOW" for e in events2
    )
    connect_gate.set()
    await session2.close()


@pytest.mark.anyio
async def test_thinking_ack_fires_only_on_slow_llm_and_excludes_history(
    monkeypatch: pytest.MonkeyPatch,
):
    # Case 1: LLM chậm (> 0.04s) -> phát câu đệm trước, nối tiếp câu trả lời thật; không lưu ack vào text/history
    slow_cfg = Settings(_env_file=None, thinking_ack_delay_seconds=0.04)
    monkeypatch.setattr(voice, "settings", slow_cfg)
    stt_1 = _FakeSTTClient(final_text="Cước gửi hàng bao nhiêu?")
    monkeypatch.setattr(
        services.STTClient, "connect", staticmethod(lambda *_a: asyncio.sleep(0, stt_1))
    )

    tts_calls: list[str] = []

    async def slow_llm(_messages: list[dict[str, str]]) -> AsyncIterator[str]:
        await asyncio.sleep(0.12)
        yield "Dạ cước gửi là 20 nghìn đồng."

    async def record_tts(text: str) -> AsyncIterator[tuple[bytes, int]]:
        tts_calls.append(text)
        yield b"\x01\x02" * 16, 48000

    monkeypatch.setattr(services, "llm_stream", slow_llm)
    monkeypatch.setattr(services, "tts_stream", record_tts)

    session, events, _chunks = _make_session("sess_ack_slow")
    await session.handle_event({"type": "turn.start"})
    turn_1 = session.current_turn
    assert turn_1 is not None
    await _wait_until(lambda: turn_1.stt_ready is True)
    await session.handle_event({"type": "turn.finish", "turn_id": turn_1.turn_id})
    await _wait_until(lambda: any(e["type"] == "assistant.audio.done" for e in events))

    assert len(tts_calls) == 2
    assert tts_calls[0] == normalize_tts(slow_cfg.thinking_ack_text)
    assert "cước gửi" in tts_calls[1].lower()
    text_done = [e["text"] for e in events if e["type"] == "assistant.text.done"]
    assert text_done == ["Dạ cước gửi là 20 nghìn đồng."]
    assert session.history == [
        {"role": "user", "content": "Cước gửi hàng bao nhiêu?"},
        {"role": "assistant", "content": "Dạ cước gửi là 20 nghìn đồng."},
    ]
    await session.close()

    # Case 2: LLM phản hồi nhanh (< 0.5s) -> KHÔNG phát câu đệm và TaskGroup thoát ngay (< 0.2s)
    fast_cfg = Settings(_env_file=None, thinking_ack_delay_seconds=0.5)
    monkeypatch.setattr(voice, "settings", fast_cfg)
    stt_2 = _FakeSTTClient(final_text="Xin chào")
    monkeypatch.setattr(
        services.STTClient, "connect", staticmethod(lambda *_a: asyncio.sleep(0, stt_2))
    )
    tts_calls.clear()

    async def fast_llm(_messages: list[dict[str, str]]) -> AsyncIterator[str]:
        yield "Dạ chào bạn ạ."

    monkeypatch.setattr(services, "llm_stream", fast_llm)
    session2, events2, _chunks2 = _make_session("sess_ack_fast")
    await session2.handle_event({"type": "turn.start"})
    turn_2 = session2.current_turn
    assert turn_2 is not None
    await _wait_until(lambda: turn_2.stt_ready is True)
    await session2.handle_event({"type": "turn.finish", "turn_id": turn_2.turn_id})
    await _wait_until(lambda: turn_2.stt_task is None, timeout=0.25)
    assert any(e["type"] == "assistant.audio.done" for e in events2)
    assert len(tts_calls) == 1
    await session2.close()

    # Case 3: LLM lỗi nhanh (< 0.5s) & chế độ tắt ack (delay=0.0) -> KHÔNG phát ack thừa
    stt_err = _FakeSTTClient(final_text="Kiểm tra giúp")
    monkeypatch.setattr(
        services.STTClient, "connect", staticmethod(lambda *_a: asyncio.sleep(0, stt_err))
    )
    tts_calls.clear()

    async def failing_llm(_messages: list[dict[str, str]]) -> AsyncIterator[str]:
        raise services.LLMError("Lỗi upstream", code="LLM_STREAM_ERROR")
        if False:
            yield ""

    monkeypatch.setattr(services, "llm_stream", failing_llm)
    session_err, events_err, _chunks_err = _make_session("sess_ack_err")
    await session_err.handle_event({"type": "turn.start"})
    turn_err = session_err.current_turn
    assert turn_err is not None
    await _wait_until(lambda: turn_err.stt_ready is True)
    await session_err.handle_event({"type": "turn.finish", "turn_id": turn_err.turn_id})
    await _wait_until(lambda: turn_err.stt_task is None, timeout=0.25)
    assert session_err.state == VoiceState.ERROR
    assert tts_calls == []
    assert any(e["type"] == "session.error" and e["code"] == "LLM_STREAM_ERROR" for e in events_err)
    await session_err.close()

    off_cfg = Settings(_env_file=None, thinking_ack_delay_seconds=0.0)
    monkeypatch.setattr(voice, "settings", off_cfg)
    stt_off = _FakeSTTClient(final_text="Chờ chậm nhưng tắt ack")
    monkeypatch.setattr(
        services.STTClient, "connect", staticmethod(lambda *_a: asyncio.sleep(0, stt_off))
    )
    monkeypatch.setattr(services, "llm_stream", slow_llm)
    tts_calls.clear()
    session_off, _events_off, _chunks_off = _make_session("sess_ack_off")
    await session_off.handle_event({"type": "turn.start"})
    turn_off = session_off.current_turn
    assert turn_off is not None
    await _wait_until(lambda: turn_off.stt_ready is True)
    await session_off.handle_event({"type": "turn.finish", "turn_id": turn_off.turn_id})
    await _wait_until(lambda: turn_off.stt_task is None, timeout=0.5)
    assert len(tts_calls) == 1
    await session_off.close()

    # Case 4: Barge-in khi đang chờ LLM chậm và ack TTS đang phát dở -> hủy sạch cả LLM lẫn TTS & không ghi history
    monkeypatch.setattr(voice, "settings", slow_cfg)
    stt_3a = _FakeSTTClient(final_text="Tra cứu hộ tôi")
    stt_3b = _FakeSTTClient()
    stts = iter([stt_3a, stt_3b])
    monkeypatch.setattr(
        services.STTClient, "connect", staticmethod(lambda *_a: asyncio.sleep(0, next(stts)))
    )
    llm_closed = False
    tts_closed = False

    async def stalled_llm(_messages: list[dict[str, str]]) -> AsyncIterator[str]:
        nonlocal llm_closed
        try:
            await asyncio.sleep(10.0)
            yield "không bao giờ tới"
        finally:
            llm_closed = True

    async def streaming_ack_tts(text: str) -> AsyncIterator[tuple[bytes, int]]:
        nonlocal tts_closed
        tts_calls.append(text)
        try:
            yield b"\x01\x02" * 16, 48000
            await asyncio.sleep(10.0)
        finally:
            tts_closed = True

    monkeypatch.setattr(services, "llm_stream", stalled_llm)
    monkeypatch.setattr(services, "tts_stream", streaming_ack_tts)
    session3, events3, _chunks3 = _make_session("sess_ack_bargein")
    await session3.handle_event({"type": "turn.start"})
    turn_3 = session3.current_turn
    assert turn_3 is not None
    await _wait_until(lambda: turn_3.stt_ready is True)
    await session3.handle_event({"type": "turn.finish", "turn_id": turn_3.turn_id})
    await _wait_until(lambda: session3.state == VoiceState.SPEAKING)

    events3.clear()
    await session3.handle_event({"type": "turn.interrupt", "turn_id": turn_3.turn_id})
    assert llm_closed is True
    assert tts_closed is True
    assert session3.history == []
    assert session3.state == VoiceState.LISTENING
    assert events3[0]["type"] == "playback.stop" and events3[0]["turn_id"] == turn_3.turn_id
    assert session3.current_turn is not None and session3.current_turn.turn_id != turn_3.turn_id
    await session3.close()


@pytest.mark.anyio
async def test_thinking_ack_two_stage_partial_prefix_and_ack_tts_error(
    monkeypatch: pytest.MonkeyPatch,
):
    tts_calls: list[str] = []

    async def record_tts(text: str) -> AsyncIterator[tuple[bytes, int]]:
        tts_calls.append(text)
        yield b"\x01\x02" * 16, 48000

    # Case 1: Mipo chờ rất lâu -> phát đủ 2 nấc câu đệm rồi nối tiếp câu trả lời thật (không lưu ack)
    two_stage_cfg = Settings(
        _env_file=None,
        thinking_ack_delay_seconds=0.03,
        thinking_ack_second_delay_seconds=0.04,
    )
    monkeypatch.setattr(voice, "settings", two_stage_cfg)
    stt_5 = _FakeSTTClient(final_text="Tra cứu quy định gửi pin")
    monkeypatch.setattr(
        services.STTClient, "connect", staticmethod(lambda *_a: asyncio.sleep(0, stt_5))
    )

    async def very_slow_llm(_messages: list[dict[str, str]]) -> AsyncIterator[str]:
        await asyncio.sleep(0.14)
        yield "Pin rời cần đóng gói chống chập cực theo quy định."

    monkeypatch.setattr(services, "llm_stream", very_slow_llm)
    monkeypatch.setattr(services, "tts_stream", record_tts)
    session5, events5, _chunks5 = _make_session("sess_ack_2stage")
    await session5.handle_event({"type": "turn.start"})
    turn_5 = session5.current_turn
    assert turn_5 is not None
    await _wait_until(lambda: turn_5.stt_ready is True)
    await session5.handle_event({"type": "turn.finish", "turn_id": turn_5.turn_id})
    await _wait_until(lambda: turn_5.stt_task is None, timeout=1.0)

    assert len(tts_calls) == 3
    assert tts_calls[0] == normalize_tts(two_stage_cfg.thinking_ack_text)
    assert tts_calls[1] == normalize_tts(two_stage_cfg.thinking_ack_second_text)
    assert "pin rời" in tts_calls[2].lower()
    text_done_5 = [e["text"] for e in events5 if e["type"] == "assistant.text.done"]
    assert text_done_5 == ["Pin rời cần đóng gói chống chập cực theo quy định."]
    assert len(session5.history) == 2
    await session5.close()

    # Case 2: Chatbot trả sớm mẩu chưa thành câu ("Dạ, ") rồi gọi tool lâu -> Ack VẪN phát trong lúc chờ;
    # đồng thời nếu TTS của câu đệm gặp lỗi thì chỉ bỏ qua câu đệm, KHÔNG hủy kết quả chatbot thật
    slow_cfg = Settings(_env_file=None, thinking_ack_delay_seconds=0.04)
    monkeypatch.setattr(voice, "settings", slow_cfg)
    stt_6 = _FakeSTTClient(final_text="Đơn hàng của tôi đâu?")
    monkeypatch.setattr(
        services.STTClient, "connect", staticmethod(lambda *_a: asyncio.sleep(0, stt_6))
    )
    tts_calls.clear()

    async def prefix_then_tool_llm(_messages: list[dict[str, str]]) -> AsyncIterator[str]:
        yield "Dạ, "
        await asyncio.sleep(0.12)
        yield "đơn hàng của bạn đang được vận chuyển."

    async def fail_ack_then_ok_tts(text: str) -> AsyncIterator[tuple[bytes, int]]:
        tts_calls.append(text)
        if text == normalize_tts(slow_cfg.thinking_ack_text):
            raise services.TTSError("ZeroTTS lỗi tạm lúc đọc ack", code="TTS_TIMEOUT")
        yield b"\x03\x04" * 16, 48000

    monkeypatch.setattr(services, "llm_stream", prefix_then_tool_llm)
    monkeypatch.setattr(services, "tts_stream", fail_ack_then_ok_tts)
    session6, events6, _chunks6 = _make_session("sess_ack_partial_and_err")
    await session6.handle_event({"type": "turn.start"})
    turn_6 = session6.current_turn
    assert turn_6 is not None
    await _wait_until(lambda: turn_6.stt_ready is True)
    await session6.handle_event({"type": "turn.finish", "turn_id": turn_6.turn_id})
    await _wait_until(lambda: turn_6.stt_task is None, timeout=1.0)

    assert len(tts_calls) == 2
    assert tts_calls[0] == normalize_tts(slow_cfg.thinking_ack_text)
    assert "đang được vận chuyển" in tts_calls[1].lower()
    assert session6.state == VoiceState.SPEAKING
    assert any(e["type"] == "assistant.audio.done" for e in events6)
    assert not any(e["type"] == "session.error" for e in events6)
    assert session6.history == [
        {"role": "user", "content": "Đơn hàng của tôi đâu?"},
        {"role": "assistant", "content": "Dạ, đơn hàng của bạn đang được vận chuyển."},
    ]
    await session6.close()
