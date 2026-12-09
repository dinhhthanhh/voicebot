"""Module cấu hình ứng dụng Voicebot MVP.

Đọc biến môi trường và cung cấp settings cho toàn bộ hệ thống.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

_BACKEND_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _BACKEND_DIR.parent

for env_path in (_BACKEND_DIR / ".env", _ROOT_DIR / ".env"):
    if env_path.is_file():
        load_dotenv(env_path)
        break

_PROMPT_FILE = _BACKEND_DIR / "prompt.txt"
DEFAULT_SYSTEM_PROMPT = (
    _PROMPT_FILE.read_text(encoding="utf-8")
    if _PROMPT_FILE.is_file()
    else "Bạn là trợ lý giọng nói tiếng Việt của Tổng công ty Bưu điện Việt Nam (VNPost). Trả lời tự nhiên, lịch sự và ngắn gọn."
)
DEFAULT_AGENT_VOICE_STYLE_PROMPT = (
    "[CHỈ DẪN KÊNH THOẠI - VOICE CHANNEL]\n"
    "Người dùng đang trò chuyện qua giọng nói (STT -> Agent -> TTS):\n"
    "1. Nếu khách đọc rời chữ cái/chữ số của mã vận đơn, số điện thoại, CCCD hoặc mã bưu chính "
    "(ví dụ 'e bê một hai ba...', 'không chín một hai...'), hãy ghép thành mã/số chuẩn trước khi gọi tool hoặc agent khác; "
    "nếu khách đọc nhầm rồi sửa lại thì chỉ lấy thông tin sau cùng.\n"
    "2. Trả lời đúng trọng tâm, ngắn gọn, tự nhiên như hội thoại trực tiếp; hạn chế bảng Markdown dài, "
    "ký hiệu trang trí hoặc emoji vì câu trả lời sẽ được đọc thành tiếng qua TTS.\n"
    "3. Thực hiện đầy đủ việc gọi tool (MCP/RAG) và chuyển tiếp remote agent theo đúng nghiệp vụ."
)


def _parse_csv_env(name: str) -> tuple[str, ...]:
    """Tách biến môi trường dạng danh sách phân cách dấu phẩy thành tuple chuỗi gọn."""
    raw = os.getenv(name, "")
    return tuple(item.strip() for item in raw.split(",") if item.strip())


@dataclass(frozen=True)
class Settings:
    """Cấu hình tập trung cho Voicebot MVP."""

    # Server Gateway
    app_host: str = field(default_factory=lambda: os.getenv("APP_HOST", "127.0.0.1"))
    app_port: int = field(default_factory=lambda: int(os.getenv("APP_PORT", "8000")))
    app_log_level: str = field(default_factory=lambda: os.getenv("APP_LOG_LEVEL", "INFO"))
    app_reload: bool = field(
        default_factory=lambda: os.getenv("APP_RELOAD", "false").lower() in ("true", "1", "yes")
    )

    # LLM & Agent Template Settings
    llm_backend: str = field(
        default_factory=lambda: os.getenv("LLM_BACKEND", "agent_template").strip().lower()
    )
    agent_chat_stream_url: str = field(
        default_factory=lambda: os.getenv(
            "AGENT_CHAT_STREAM_URL",
            "http://127.0.0.1:11001/chat/stream",
        )
    )
    agent_allowed_agents: tuple[str, ...] = field(
        default_factory=lambda: _parse_csv_env("AGENT_ALLOWED_AGENTS")
    )
    agent_voice_style_prompt: str = field(
        default_factory=lambda: os.getenv(
            "AGENT_VOICE_STYLE_PROMPT", DEFAULT_AGENT_VOICE_STYLE_PROMPT
        )
    )
    agent_filler_delay_seconds: float = field(
        default_factory=lambda: float(os.getenv("AGENT_FILLER_DELAY_SECONDS", "1.2"))
    )
    agent_filler_phrase: str = field(
        default_factory=lambda: os.getenv(
            "AGENT_FILLER_PHRASE",
            "Dạ, bạn chờ tôi một chút để tôi kiểm tra thông tin nhé.",
        )
    )
    llm_chat_completions_url: str = field(
        default_factory=lambda: os.getenv(
            "LLM_CHAT_COMPLETIONS_URL",
            "https://ai.vnpost.vn/vllm-qwen38-27b/v1/chat/completions",
        )
    )
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", ""))
    llm_temperature: float = field(default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0")))
    llm_reasoning_effort: str = field(
        default_factory=lambda: os.getenv("LLM_REASONING_EFFORT", "low")
    )
    llm_timeout_seconds: float = field(
        default_factory=lambda: float(os.getenv("LLM_TIMEOUT_SECONDS", "90"))
    )
    llm_system_prompt: str = field(
        default_factory=lambda: os.getenv("LLM_SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT)
    )

    # STT Settings
    stt_ws_url: str = field(
        default_factory=lambda: os.getenv(
            "STT_WS_URL", "wss://ai.vnpost.vn/qwen3-asr-1p7b/v1/stream"
        )
    )
    stt_model: str = field(default_factory=lambda: os.getenv("STT_MODEL", "qwen3-asr-1p7b-ft"))
    stt_language: str = field(default_factory=lambda: os.getenv("STT_LANGUAGE", "Vietnamese"))
    stt_sample_rate: int = field(default_factory=lambda: int(os.getenv("STT_SAMPLE_RATE", "16000")))
    stt_vad: str = field(default_factory=lambda: os.getenv("STT_VAD", "silero"))
    stt_max_retries: int = field(default_factory=lambda: int(os.getenv("STT_MAX_RETRIES", "2")))
    stt_connect_timeout: float = field(
        default_factory=lambda: float(os.getenv("STT_CONNECT_TIMEOUT", "10.0"))
    )
    stt_finish_timeout: float = field(
        default_factory=lambda: float(os.getenv("STT_FINISH_TIMEOUT", "5.0"))
    )
    stt_max_duration_seconds: float = field(
        default_factory=lambda: float(os.getenv("STT_MAX_DURATION_SECONDS", "600"))
    )

    # TTS Settings
    tts_base_url: str = field(
        default_factory=lambda: os.getenv("TTS_BASE_URL", "https://ai.vnpost.vn/zero-tts")
    )
    tts_stream_path: str = field(
        default_factory=lambda: os.getenv("TTS_STREAM_PATH", "/tts/stream")
    )
    tts_voice: str = field(default_factory=lambda: os.getenv("TTS_VOICE", "maichi"))
    tts_timeout_seconds: float = field(
        default_factory=lambda: float(os.getenv("TTS_TIMEOUT_SECONDS", "90"))
    )
    tts_sample_rate: int = field(default_factory=lambda: int(os.getenv("TTS_SAMPLE_RATE", "48000")))
    tts_split_limit: int = field(default_factory=lambda: int(os.getenv("TTS_SPLIT_LIMIT", "450")))
    tts_min_chars: int = field(default_factory=lambda: int(os.getenv("TTS_MIN_CHARS", "8")))
    tts_max_sentences: int = field(default_factory=lambda: int(os.getenv("TTS_MAX_SENTENCES", "8")))
    tts_max_chars: int = field(default_factory=lambda: int(os.getenv("TTS_MAX_CHARS", "600")))

    # Orchestrator & Session Settings
    voice_max_history_pairs: int = field(
        default_factory=lambda: int(os.getenv("VOICE_MAX_HISTORY_PAIRS", "8"))
    )
    turn_max_audio_bytes: int = field(
        default_factory=lambda: int(os.getenv("TURN_MAX_AUDIO_BYTES", "256000"))
    )
    turn_no_speech_timeout_seconds: float = field(
        default_factory=lambda: float(os.getenv("TURN_NO_SPEECH_TIMEOUT_SECONDS", "12.0"))
    )

    # Thư mục frontend và models
    frontend_dir: Path = field(default_factory=lambda: _ROOT_DIR / "frontend")
    smart_turn_model_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("SMART_TURN_MODEL_PATH", str(_ROOT_DIR / "models" / "smart-turn-v3.2-cpu.onnx"))
        )
    )
    smart_turn_threshold: float = field(
        default_factory=lambda: float(os.getenv("SMART_TURN_THRESHOLD", "0.70"))
    )
    smart_turn_inference_timeout_seconds: float = field(
        default_factory=lambda: float(os.getenv("SMART_TURN_INFERENCE_TIMEOUT_SECONDS", "3.0"))
    )
    smart_turn_fallback_seconds: float = field(
        default_factory=lambda: float(os.getenv("SMART_TURN_FALLBACK_SECONDS", "5.0"))
    )
    smart_turn_max_workers: int = field(
        default_factory=lambda: int(os.getenv("SMART_TURN_MAX_WORKERS", "2"))
    )

    def validate_config(self) -> list[str]:
        """Kiểm tra tính hợp lệ của cấu hình, trả về danh sách cảnh báo."""
        warnings: list[str] = []
        llm_url_entry = (
            ("AGENT_CHAT_STREAM_URL", self.agent_chat_stream_url)
            if self.llm_backend == "agent_template"
            else ("LLM_CHAT_COMPLETIONS_URL", self.llm_chat_completions_url)
        )
        required_urls = [
            ("STT_WS_URL", self.stt_ws_url),
            llm_url_entry,
            ("TTS_BASE_URL", self.tts_base_url),
        ]
        for name, val in required_urls:
            if not val:
                warnings.append(f"{name} chưa được thiết lập.")

        rules: list[tuple[bool, str]] = [
            (
                self.llm_backend not in ("agent_template", "openai"),
                f"LLM_BACKEND ({self.llm_backend}) phải là 'agent_template' hoặc 'openai'.",
            ),
            (
                self.agent_filler_delay_seconds < 0,
                f"AGENT_FILLER_DELAY_SECONDS ({self.agent_filler_delay_seconds}) phải >= 0.",
            ),
            (not (1 <= self.app_port <= 65535), f"APP_PORT ({self.app_port}) phải nằm trong khoảng [1, 65535]."),
            (self.stt_sample_rate <= 0, f"STT_SAMPLE_RATE ({self.stt_sample_rate}) phải lớn hơn 0."),
            (self.tts_sample_rate <= 0, f"TTS_SAMPLE_RATE ({self.tts_sample_rate}) phải lớn hơn 0."),
            (self.stt_connect_timeout <= 0, f"STT_CONNECT_TIMEOUT ({self.stt_connect_timeout}) phải lớn hơn 0."),
            (self.stt_max_duration_seconds <= 0, f"STT_MAX_DURATION_SECONDS ({self.stt_max_duration_seconds}) phải lớn hơn 0."),
            (self.tts_min_chars < 0, f"TTS_MIN_CHARS ({self.tts_min_chars}) phải >= 0."),
            (self.voice_max_history_pairs < 0, f"VOICE_MAX_HISTORY_PAIRS ({self.voice_max_history_pairs}) phải >= 0."),
            (not (0 < self.smart_turn_threshold <= 1.0), f"SMART_TURN_THRESHOLD ({self.smart_turn_threshold}) nên nằm trong khoảng (0, 1.0]."),
            (self.smart_turn_inference_timeout_seconds <= 0, f"SMART_TURN_INFERENCE_TIMEOUT_SECONDS ({self.smart_turn_inference_timeout_seconds}) phải lớn hơn 0."),
            (self.smart_turn_fallback_seconds <= 0, f"SMART_TURN_FALLBACK_SECONDS ({self.smart_turn_fallback_seconds}) phải lớn hơn 0."),
            (self.llm_timeout_seconds <= 0, f"LLM_TIMEOUT_SECONDS ({self.llm_timeout_seconds}) phải lớn hơn 0."),
            (self.tts_timeout_seconds <= 0, f"TTS_TIMEOUT_SECONDS ({self.tts_timeout_seconds}) phải lớn hơn 0."),
            (self.tts_split_limit < 10, f"TTS_SPLIT_LIMIT ({self.tts_split_limit}) phải >= 10."),
            (self.tts_max_sentences < 1, f"TTS_MAX_SENTENCES ({self.tts_max_sentences}) phải >= 1."),
            (self.tts_max_chars < 10, f"TTS_MAX_CHARS ({self.tts_max_chars}) phải >= 10."),
            (self.tts_min_chars > self.tts_max_chars, f"TTS_MIN_CHARS ({self.tts_min_chars}) không nên lớn hơn TTS_MAX_CHARS ({self.tts_max_chars})."),
            (self.stt_finish_timeout <= 0, f"STT_FINISH_TIMEOUT ({self.stt_finish_timeout}) phải lớn hơn 0."),
            (self.smart_turn_max_workers < 1, f"SMART_TURN_MAX_WORKERS ({self.smart_turn_max_workers}) phải >= 1."),
            (self.turn_max_audio_bytes < 3200, f"TURN_MAX_AUDIO_BYTES ({self.turn_max_audio_bytes}) phải >= 3200."),
            (self.turn_no_speech_timeout_seconds <= 0, f"TURN_NO_SPEECH_TIMEOUT_SECONDS ({self.turn_no_speech_timeout_seconds}) phải lớn hơn 0."),
        ]
        for condition, msg in rules:
            if condition:
                warnings.append(msg)
        return warnings


settings = Settings()
