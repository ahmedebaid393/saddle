from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from saddle.schemas.providers import ProviderType


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")
    app_name: str = "Saddle"
    environment: Literal["local", "development", "staging", "production"] = "local"

    debug: bool = False
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    database_url: str = "postgresql+asyncpg://saddle:saddle@localhost:5432/saddle"
    redis_url: str = "redis://localhost:6379/0"

    encryption_key: SecretStr
    auth_enabled: bool = False
    admin_bootstrap_key: SecretStr | None = None

    default_llm_provider: ProviderType = "ollama"
    default_llm_model: str = "qwen2.5-coder:14b"
    ollama_base_url: str = "http://localhost:11434"
    max_revisions: int = 3

    gemini_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    github_token: SecretStr | None = None

    aws_enabled: bool = False
    aws_endpoint_url: str | None = "http://localhost:4566"
    aws_region: str = "us-east-1"
    aws_access_key_id: str = "test"
    aws_secret_access_key: SecretStr = SecretStr("test")
    aws_s3_bucket: str = "saddle-artifacts"
    aws_sns_topic_arn: str | None = None
    aws_encryption_secret_name: str | None = None
    otel_exporter_otlp_endpoint: str | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()
