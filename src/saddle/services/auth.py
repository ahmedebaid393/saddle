import hashlib
import secrets
import uuid

from saddle.db.models import ApiKey
from saddle.exceptions import NotFoundError
from saddle.repositories.auth import ApiKeyRepository
from saddle.schemas.auth import ApiKeyCreate, ApiKeyCreatedResponse, ApiKeyResponse


def hash_api_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def generate_api_key() -> tuple[str, str, str]:
    """Return (plaintext_key, display_prefix, sha256_hash)."""
    token = f"sdl_{secrets.token_urlsafe(32)}"
    return token, token[:12], hash_api_key(token)


class AuthService:
    def __init__(self, repo: ApiKeyRepository) -> None:
        self._repo = repo

    async def create_key(self, payload: ApiKeyCreate) -> ApiKeyCreatedResponse:
        raw_key, prefix, digest = generate_api_key()
        row = ApiKey(
            tenant_id=payload.tenant_id,
            name=payload.name,
            key_prefix=prefix,
            key_hash=digest,
            role=payload.role,
            is_active=True,
        )
        created = await self._repo.create(row)
        return ApiKeyCreatedResponse(
            **ApiKeyResponse.model_validate(created).model_dump(),
            api_key=raw_key,
        )

    async def list_keys(self, tenant_id: str) -> list[ApiKeyResponse]:
        rows = await self._repo.list_by_tenant(tenant_id)
        return [ApiKeyResponse.model_validate(r) for r in rows]

    async def revoke_key(self, key_id: uuid.UUID, *, tenant_id: str) -> None:
        row = await self._repo.get_by_id(key_id, tenant_id=tenant_id)
        if row is None:
            raise NotFoundError("API key not found")
        await self._repo.revoke(row)
