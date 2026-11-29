"""Application configuration loaded from environment variables."""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["groq", "openai"]

GROQ_BASE_URL = "https://api.groq.com/openai/v1"


class Settings(BaseSettings):
    """Runtime settings for speech-to-text, LLM, and subtitle formatting."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    stt_provider: Provider = "groq"
    llm_provider: Provider = "groq"

    groq_api_key: str = ""
    openai_api_key: str = ""

    groq_stt_model: str = "whisper-large-v3-turbo"
    groq_llm_model: str = "openai/gpt-oss-120b"

    openai_stt_model: str = "whisper-1"
    openai_llm_model: str = "gpt-4o-mini"

    max_upload_mb: int = 25
    default_max_chars_per_caption: int = 42
    default_max_words_per_caption: int = 7

    def get_stt_credentials(self) -> tuple[str, str | None, str]:
        """Return (api_key, base_url, model) for the configured STT provider."""
        if self.stt_provider == "groq":
            return self.groq_api_key, GROQ_BASE_URL, self.groq_stt_model
        return self.openai_api_key, None, self.openai_stt_model

    def get_llm_credentials(self) -> tuple[str, str | None, str]:
        """Return (api_key, base_url, model) for the configured LLM provider."""
        if self.llm_provider == "groq":
            return self.groq_api_key, GROQ_BASE_URL, self.groq_llm_model
        return self.openai_api_key, None, self.openai_llm_model


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
