import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from saddle.db.models import GovernanceRun, RunEvent
from saddle.exceptions import ConflictError


class RunRepository:
    def __init__(self, db: AsyncSession) -> None:
        self._db = db

    async def get_by_id(self, run_id: uuid.UUID) -> GovernanceRun | None:
        return await self._db.get(GovernanceRun, run_id)

    async def get_by_idempotency_key(self, idempotency_key: str) -> GovernanceRun | None:
        stmt = select(GovernanceRun).where(GovernanceRun.idempotency_key == idempotency_key)
        return await self._db.scalar(stmt)

    async def create_with_event(
        self,
        run: GovernanceRun,
        *,
        event_type: str,
        event_payload: dict[str, Any],
        node_name: str | None = None,
    ) -> GovernanceRun:
        self._db.add(run)
        await self._db.flush()
        self._db.add(
            RunEvent(
                run_id=run.id,
                event_type=event_type,
                node_name=node_name,
                payload=event_payload,
            )
        )
        try:
            await self._db.commit()
        except IntegrityError as exc:
            await self._db.rollback()
            raise ConflictError("Could not create run due to a conflict") from exc
        await self._db.refresh(run)
        return run

    async def list_events(self, run_id: uuid.UUID) -> list[RunEvent]:
        stmt = select(RunEvent).where(RunEvent.run_id == run_id).order_by(RunEvent.id.asc())
        return list((await self._db.scalars(stmt)).all())
