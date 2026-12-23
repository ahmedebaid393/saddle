import uuid
from dataclasses import dataclass
from typing import Literal, Protocol, cast, get_args

from cryptography.fernet import InvalidToken
from pydantic import SecretStr

from saddle.config import Settings
from saddle.db.models import ProviderConfig
from saddle.exceptions import ConfigurationError, NotFoundError
from saddle.schemas.providers import ProviderType
from saddle.security import decrypt_secret

_VALID_PROVIDERS: frozenset[str] = frozenset(get_args(ProviderType))


class ProviderConfigStore(Protocol):
    """Minimal persistence contract required to resolve provider configs (DIP)."""

    async def get_by_id(self, provider_id: uuid.UUID) -> ProviderConfig | None: ...

    async def get_default(self) -> ProviderConfig | None: ...


@dataclass(frozen=True, slots=True)
class ResolvedProviderConfig:
    provider: ProviderType
    model: str
    api_key: SecretStr | None = None
    base_url: str | None = None
    source: Literal["database", "env"] = "env"
    config_id: uuid.UUID | None = None

    def __post_init__(self) -> None:
        if self.provider != "ollama" and (
            self.api_key is None or not self.api_key.get_secret_value().strip()
        ):
            raise ConfigurationError(
                f"API key is required for provider {self.provider!r} (source={self.source})"
            )


def _env_api_key_for_provider(provider: ProviderType, settings: Settings) -> SecretStr | None:
    key_map: dict[ProviderType, SecretStr | None] = {
        "openai": settings.openai_api_key,
        "anthropic": settings.anthropic_api_key,
        "gemini": settings.gemini_api_key,
        "ollama": None,
    }
    return key_map[provider]


def _from_db_row(
    row: ProviderConfig,
    settings: Settings,
    *,
    encryption_key: str | None = None,
) -> ResolvedProviderConfig:
    if row.provider not in _VALID_PROVIDERS:
        raise ConfigurationError(f"Unsupported LLM provider in database: {row.provider!r}")

    provider = cast(ProviderType, row.provider)
    api_key: SecretStr | None = None
    if row.encrypted_api_key is not None:
        key_value = encryption_key or settings.encryption_key.get_secret_value()
        try:
            plaintext = decrypt_secret(row.encrypted_api_key, key_value)
        except InvalidToken as exc:
            raise ConfigurationError(
                f"Failed to decrypt API key for provider config {row.id}; check ENCRYPTION_KEY"
            ) from exc
        api_key = SecretStr(plaintext)

    base_url = row.base_url
    if provider == "ollama" and not base_url:
        base_url = settings.ollama_base_url

    return ResolvedProviderConfig(
        provider=provider,
        model=row.model,
        api_key=api_key,
        base_url=base_url,
        source="database",
        config_id=row.id,
    )


async def resolve_provider_config(
    repo: ProviderConfigStore,
    settings: Settings,
    provider_config_id: uuid.UUID | None = None,
    *,
    tenant_id: str = "default",
    encryption_key: str | None = None,
) -> ResolvedProviderConfig:
    if provider_config_id is not None:
        try:
            row = await repo.get_by_id(provider_config_id, tenant_id=tenant_id)  # type: ignore[call-arg]
        except TypeError:
            row = await repo.get_by_id(provider_config_id)
        if row is None:
            raise NotFoundError(f"Provider config {provider_config_id} not found")
        return _from_db_row(row, settings, encryption_key=encryption_key)

    try:
        default_row = await repo.get_default(tenant_id=tenant_id)  # type: ignore[call-arg]
    except TypeError:
        default_row = await repo.get_default()
    if default_row is not None:
        return _from_db_row(default_row, settings, encryption_key=encryption_key)

    provider = settings.default_llm_provider
    return ResolvedProviderConfig(
        provider=provider,
        model=settings.default_llm_model,
        api_key=_env_api_key_for_provider(provider, settings),
        base_url=settings.ollama_base_url if provider == "ollama" else None,
        source="env",
        config_id=None,
    )
