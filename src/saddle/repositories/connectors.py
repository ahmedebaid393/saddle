import uuid

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from saddle.db.models import ToolConnector
from saddle.exceptions import ConflictError


class ToolConnectorRepository:
    def __init__(self, db: AsyncSession) -> None:
        self._db = db

    async def create(self, connector: ToolConnector) -> ToolConnector:
        self._db.add(connector)
        try:
            await self._db.commit()
        except IntegrityError as exc:
            await self._db.rollback()
            raise ConflictError(
                f"Tool connector '{connector.name}' already exists in namespace "
                f"'{connector.namespace}'"
            ) from exc
        await self._db.refresh(connector)
        return connector

    async def list_all(
        self,
        *,
        tenant_id: str = "default",
        namespace: str | None = None,
    ) -> list[ToolConnector]:
        stmt = (
            select(ToolConnector)
            .where(ToolConnector.tenant_id == tenant_id, ToolConnector.is_active.is_(True))
            .order_by(ToolConnector.created_at.desc())
        )
        if namespace is not None:
            stmt = stmt.where(ToolConnector.namespace == namespace)
        return list((await self._db.scalars(stmt)).all())

    async def get_by_id(
        self,
        connector_id: uuid.UUID,
        *,
        tenant_id: str | None = None,
    ) -> ToolConnector | None:
        stmt = select(ToolConnector).where(ToolConnector.id == connector_id)
        if tenant_id is not None:
            stmt = stmt.where(ToolConnector.tenant_id == tenant_id)
        return await self._db.scalar(stmt)

    async def delete(self, connector: ToolConnector) -> None:
        await self._db.delete(connector)
        await self._db.commit()
