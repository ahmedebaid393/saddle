import uuid
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from saddle.db.models import ApiKey


class ApiKeyRepository:
    def __init__(self, db: AsyncSession) -> None:
        self._db = db

    async def create(self, key: ApiKey) -> ApiKey:
        self._db.add(key)
        await self._db.commit()
        await self._db.refresh(key)
        return key

    async def get_active_by_hash(self, key_hash: str) -> ApiKey | None:
        stmt = select(ApiKey).where(ApiKey.key_hash == key_hash, ApiKey.is_active.is_(True))
        return await self._db.scalar(stmt)

    async def has_active_admin_key(self) -> bool:
        stmt = select(ApiKey.id).where(ApiKey.role == "admin", ApiKey.is_active.is_(True)).limit(1)
        return (await self._db.scalar(stmt)) is not None

    async def touch_last_used(self, key: ApiKey) -> None:
        key.last_used_at = datetime.now(UTC)
        await self._db.commit()

    async def list_by_tenant(self, tenant_id: str) -> list[ApiKey]:
        stmt = (
            select(ApiKey).where(ApiKey.tenant_id == tenant_id).order_by(ApiKey.created_at.desc())
        )
        return list((await self._db.scalars(stmt)).all())

    async def get_by_id(self, key_id: uuid.UUID, *, tenant_id: str | None = None) -> ApiKey | None:
        stmt = select(ApiKey).where(ApiKey.id == key_id)
        if tenant_id is not None:
            stmt = stmt.where(ApiKey.tenant_id == tenant_id)
        return await self._db.scalar(stmt)

    async def revoke(self, key: ApiKey) -> None:
        key.is_active = False
        await self._db.commit()
