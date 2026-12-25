from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All of Atlas's configuration, read from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: SecretStr
    tavily_api_key: SecretStr
    chat_model: str = "gpt-5.4-mini"
    embedding_model: str = "text-embedding-3-small"

    log_level: str = "INFO"
    checkpoint_db: Path = Path("data/atlas.sqlite")


@lru_cache
def get_settings() -> Settings:
    """Create Settings once and reuse the same object everywhere."""
    load_dotenv()  # copy .env into os.environ, so libraries like LangSmith can see it
    return Settings()
