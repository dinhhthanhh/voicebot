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
    app_port: int = 8000
    app_log_level: str = "INFO"
    app_reload: bool = False

    # --- LLM ---
    llm_chat_completions_url: str = "https://ai.vnpost.vn/vllm-qwen38-27b/v1/chat/completions"
    llm_model: str = ""
    llm_temperature: float = 0.0
    llm_reasoning_effort: str = "low"
    llm_timeout_seconds: float = 90.0
    llm_system_prompt: str = Field(default="", validate_default=True)  # rỗng -> đọc prompt.txt

    # --- STT ---
    stt_ws_url: str = "wss://ai.vnpost.vn/qwen3-asr-1p7b/v1/stream"
    stt_model: str = "qwen3-asr-1p7b-ft"
    stt_language: str = "Vietnamese"
    stt_sample_rate: int = 16000
    stt_vad: str = "silero"
    stt_max_retries: int = 2
    stt_connect_timeout: float = 10.0
    stt_pending_max_audio_bytes: int = 0  # 0 -> tự tính theo stt_connect_timeout + 2s dư pre-roll
    stt_finish_timeout: float = 5.0
    stt_max_duration_seconds: float = 600.0

    # --- TTS ---
    tts_base_url: str = "https://ai.vnpost.vn/zero-tts"
    tts_stream_path: str = "/tts/stream"
    tts_voice: str = "maichi"
    tts_timeout_seconds: float = 90.0
    tts_sample_rate: int = 48000
    tts_split_limit: int = 450
    tts_min_chars: int = 8
    tts_max_sentences: int = 8
    tts_max_chars: int = 600

    # --- Orchestrator & Session ---
    voice_max_history_pairs: int = 8
    turn_max_audio_bytes: int = 256_000
    turn_no_speech_timeout_seconds: float = 12.0

    # --- Smart Turn ---
    smart_turn_model_path: Path = _ROOT_DIR / "models" / "smart-turn-v3.2-cpu.onnx"
    smart_turn_threshold: float = 0.70
    smart_turn_inference_timeout_seconds: float = 3.0
    smart_turn_fallback_seconds: float = 5.0
    no_smart_turn_silence_seconds: float = 1.5
    smart_turn_max_workers: int = 2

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
    def stt_pending_max_bytes(self) -> int:
        if self.stt_pending_max_audio_bytes > 0:
            return self.stt_pending_max_audio_bytes
        return max(
            self.turn_max_audio_bytes,
            int((self.stt_connect_timeout + 2.0) * self.stt_sample_rate * 2),
        )

    @property
    def tts_stream_url(self) -> str:
        return f"{self.tts_base_url.rstrip('/')}/{self.tts_stream_path.lstrip('/')}"


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
