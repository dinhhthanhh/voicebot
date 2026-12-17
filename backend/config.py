"""Module cấu hình ứng dụng Voicebot MVP."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_BACKEND_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _BACKEND_DIR.parent
_PROMPT_FILE = _BACKEND_DIR / "prompt.txt"
_FALLBACK_PROMPT = (
    "Bạn là trợ lý giọng nói tiếng Việt của Tổng công ty Bưu điện Việt Nam (VNPost). "
    "Trả lời tự nhiên, lịch sự và ngắn gọn."
)


class Settings(BaseSettings):
    """Cấu hình tập trung cho Voicebot MVP (đọc từ env / .env)."""

    model_config = SettingsConfigDict(
        # File đứng sau có ưu tiên cao hơn; biến môi trường thật luôn cao nhất.
        env_file=(_ROOT_DIR / ".env", _BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    # --- Server Gateway ---
    app_host: str = "127.0.0.1"
    app_port: int = Field(default=8000, ge=1, le=65535)
    app_log_level: str = "INFO"
    app_reload: bool = False

    # --- LLM ---
    llm_chat_completions_url: str = "https://ai.vnpost.vn/vllm-qwen38-27b/v1/chat/completions"
    llm_model: str = ""
    llm_temperature: float = 0.0
    llm_reasoning_effort: str = "low"
    llm_timeout_seconds: float = Field(default=90.0, gt=0)
    llm_system_prompt: str = Field(default="", validate_default=True)  # rỗng -> đọc prompt.txt

    # --- STT ---
    stt_ws_url: str = "wss://ai.vnpost.vn/qwen3-asr-1p7b/v1/stream"
    stt_model: str = "qwen3-asr-1p7b-ft"
    stt_language: str = "Vietnamese"
    stt_sample_rate: int = Field(default=16000, ge=16000, le=16000)  # Cố định 16 kHz đồng bộ FE + Smart Turn + ASR
    stt_vad: str = "silero"
    stt_max_retries: int = Field(default=2, ge=0)
    stt_connect_timeout: float = Field(default=10.0, gt=0)
    stt_finish_timeout: float = Field(default=5.0, gt=0)

    # --- TTS ---
    tts_base_url: str = "https://ai.vnpost.vn/zero-tts"
    tts_stream_path: str = "/tts/stream"
    tts_voice: str = "maichi"
    tts_timeout_seconds: float = Field(default=90.0, gt=0)
    tts_sample_rate: int = Field(default=48000, gt=0)
    tts_split_limit: int = Field(default=450, gt=0)
    tts_min_chars: int = Field(default=8, ge=1)

    # --- Orchestrator & Session ---
    voice_max_history_pairs: int = Field(default=8, ge=0)
    turn_max_audio_bytes: int = Field(default=256_000, ge=3200)
    turn_no_speech_timeout_seconds: float = Field(default=12.0, gt=0)
    thinking_ack_delay_seconds: float = Field(default=2.5, ge=0.0)
    thinking_ack_text: str = "Dạ, bạn chờ tôi một chút để kiểm tra thông tin nhé."
    thinking_ack_second_delay_seconds: float = Field(default=5.0, ge=0.0)
    thinking_ack_second_text: str = (
        "Hệ thống đang tra cứu tài liệu chi tiết, bạn vui lòng chờ thêm vài giây nữa nhé."
    )

    # --- Smart Turn ---
    smart_turn_model_path: Path = _ROOT_DIR / "models" / "smart-turn-v3.2-cpu.onnx"
    smart_turn_threshold: float = Field(default=0.70, ge=0.0, le=1.0)
    smart_turn_inference_timeout_seconds: float = Field(default=3.0, gt=0)
    smart_turn_fallback_seconds: float = Field(default=5.0, gt=0)
    no_smart_turn_silence_seconds: float = Field(default=1.5, gt=0)
    smart_turn_max_workers: int = Field(default=2, ge=1)

    @field_validator("smart_turn_model_path")
    @classmethod
    def _resolve_model_path(cls, v: Path) -> Path:
        return v if v.is_absolute() else _ROOT_DIR / v

    @field_validator("llm_system_prompt")
    @classmethod
    def _load_default_prompt(cls, v: str) -> str:
        if v:
            return v
        if _PROMPT_FILE.is_file():
            return _PROMPT_FILE.read_text(encoding="utf-8")
        return _FALLBACK_PROMPT

    @property
    def tts_stream_url(self) -> str:
        return f"{self.tts_base_url.rstrip('/')}/{self.tts_stream_path.lstrip('/')}"


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
