from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")
    app_name: str = "Saddle"
    environment: Literal["local", "development", "staging", "production"] = "local"

    debug: bool = False
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    database_url: str = "postgresql+asyncpg://saddle:saddle@localhost:5432/saddle"
    redis_url: str = "redis://localhost:6379/0"

    encryption_key: SecretStr


@lru_cache
def get_settings() -> Settings:
    return Settings()
