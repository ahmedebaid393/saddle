import uuid

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from saddle.db.models import ProviderConfig
from saddle.exceptions import ConflictError


class ProviderRepository:
    def __init__(self, db: AsyncSession) -> None:
        self._db = db

    async def clear_defaults(self, *, tenant_id: str = "default") -> None:
        await self._db.execute(
            update(ProviderConfig)
            .where(
                ProviderConfig.tenant_id == tenant_id,
                ProviderConfig.is_default.is_(True),
            )
            .values(is_default=False)
        )

    async def create(self, provider: ProviderConfig) -> ProviderConfig:
        self._db.add(provider)
        try:
            await self._db.commit()
        except IntegrityError as exc:
            await self._db.rollback()
            raise ConflictError("Provider with this name already exists") from exc
        await self._db.refresh(provider)
        return provider

    async def list_all(self, *, tenant_id: str = "default") -> list[ProviderConfig]:
        stmt = (
            select(ProviderConfig)
            .where(ProviderConfig.tenant_id == tenant_id)
            .order_by(ProviderConfig.created_at.desc())
        )
        return list((await self._db.scalars(stmt)).all())

    async def get_by_id(
        self,
        provider_id: uuid.UUID,
        *,
        tenant_id: str | None = None,
    ) -> ProviderConfig | None:
        stmt = select(ProviderConfig).where(ProviderConfig.id == provider_id)
        if tenant_id is not None:
            stmt = stmt.where(ProviderConfig.tenant_id == tenant_id)
        return await self._db.scalar(stmt)

    async def delete(self, provider: ProviderConfig) -> None:
        await self._db.delete(provider)
        await self._db.commit()

    async def get_default(self, *, tenant_id: str = "default") -> ProviderConfig | None:
        stmt = (
            select(ProviderConfig)
            .where(
                ProviderConfig.tenant_id == tenant_id,
                ProviderConfig.is_default.is_(True),
            )
            .limit(1)
        )
        return (await self._db.scalars(stmt)).first()
