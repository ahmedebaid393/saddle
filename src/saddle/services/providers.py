import uuid

from saddle.config import Settings
from saddle.db.models import ProviderConfig
from saddle.exceptions import NotFoundError
from saddle.repositories.providers import ProviderRepository
from saddle.schemas.providers import ProviderCreate, ProviderResponse
from saddle.security import decrypt_secret, encrypt_secret, mask_secret, validate_outbound_url


class ProviderService:
    def __init__(
        self,
        repo: ProviderRepository,
        settings: Settings,
        *,
        encryption_key: str | None = None,
    ) -> None:
        self._repo = repo
        self._settings = settings
        self._encryption_key = encryption_key or settings.encryption_key.get_secret_value()

    def _to_response(self, row: ProviderConfig) -> ProviderResponse:
        masked_key = (
            mask_secret(decrypt_secret(row.encrypted_api_key, self._encryption_key))
            if row.encrypted_api_key is not None
            else None
        )
        return ProviderResponse(
            id=row.id,
            name=row.name,
            provider=row.provider,  # type: ignore[arg-type]
            model=row.model,
            base_url=row.base_url,
            masked_api_key=masked_key,
            is_default=row.is_default,
            created_at=row.created_at,
            updated_at=row.updated_at,
        )

    async def create(self, payload: ProviderCreate) -> ProviderResponse:
        validated_base_url = (
            validate_outbound_url(
                payload.base_url,
                allow_private=self._settings.environment == "local",
            )
            if payload.base_url is not None
            else None
        )

        if payload.is_default:
            await self._repo.clear_defaults()

        encrypted_key = (
            encrypt_secret(payload.api_key.get_secret_value(), self._encryption_key)
            if payload.api_key is not None
            else None
        )
        row = ProviderConfig(
            name=payload.name,
            provider=payload.provider,
            model=payload.model,
            base_url=validated_base_url,
            encrypted_api_key=encrypted_key,
            is_default=payload.is_default,
        )
        created = await self._repo.create(row)
        return self._to_response(created)

    async def list_all(self) -> list[ProviderResponse]:
        rows = await self._repo.list_all()
        return [self._to_response(row) for row in rows]

    async def delete(self, provider_id: uuid.UUID) -> None:
        row = await self._repo.get_by_id(provider_id)
        if row is None:
            raise NotFoundError("Provider not found")
        await self._repo.delete(row)
