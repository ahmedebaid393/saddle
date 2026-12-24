from functools import lru_cache
from typing import Literal, Self

from pydantic import SecretStr, field_validator, model_validator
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
    # Fail closed by default; set AUTH_ENABLED=false explicitly only for local/development.
    auth_enabled: bool = True
    admin_bootstrap_key: SecretStr | None = None
    admin_bootstrap_mode: Literal["one_time", "break_glass"] = "one_time"

    default_llm_provider: ProviderType = "ollama"
    default_llm_model: str = "qwen2.5-coder:14b"
    ollama_base_url: str = "http://localhost:11434"
    max_revisions: int = 3
    default_estimated_run_cost_usd: float = 0.05
    budget_reservation_ttl_seconds: int = 900
    budget_abandoned_run_ttl_seconds: int = 86_400
    worker_lease_ttl_seconds: int = 180
    worker_max_execution_attempts: int = 3
    outbox_max_attempts: int = 8
    outbox_base_backoff_seconds: int = 5
    outbox_max_backoff_seconds: int = 300
    rate_limit_failure_mode: Literal["fail_open", "fail_closed", "local_fallback"] = "fail_closed"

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

    @field_validator("admin_bootstrap_key", mode="before")
    @classmethod
    def _empty_bootstrap_key_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @model_validator(mode="after")
    def validate_security_posture(self) -> Self:
        if self.environment in ("staging", "production"):
            if not self.auth_enabled:
                raise ValueError(f"AUTH_ENABLED must be true when ENVIRONMENT='{self.environment}'")
            if self.debug:
                raise ValueError(f"DEBUG must be false when ENVIRONMENT='{self.environment}'")
            if "saddle:saddle@" in self.database_url:
                raise ValueError(
                    "Default database credentials ('saddle:saddle') are forbidden in "
                    f"ENVIRONMENT='{self.environment}'"
                )
            if self.aws_enabled and self.aws_secret_access_key.get_secret_value() == "test":
                raise ValueError(
                    "Default AWS credentials ('test') are forbidden when AWS_ENABLED=true in "
                    f"ENVIRONMENT='{self.environment}'"
                )
            if self.admin_bootstrap_key is not None and (
                len(self.admin_bootstrap_key.get_secret_value().strip()) < 24
            ):
                raise ValueError(
                    "ADMIN_BOOTSTRAP_KEY must be at least 24 characters in "
                    f"ENVIRONMENT='{self.environment}'"
                )
            if self.environment in ("staging", "production") and (
                self.rate_limit_failure_mode == "fail_open"
            ):
                raise ValueError(
                    "RATE_LIMIT_FAILURE_MODE='fail_open' is forbidden in "
                    f"ENVIRONMENT='{self.environment}'"
                )
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
