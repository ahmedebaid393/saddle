import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from saddle.db.models import GovernanceRun, HumanDecision, RunEvent
from saddle.exceptions import ConflictError, NotFoundError


class RunRepository:
    def __init__(self, db: AsyncSession) -> None:
        self._db = db

    async def get_by_id(
        self,
        run_id: uuid.UUID,
        *,
        tenant_id: str | None = None,
        fresh: bool = False,
    ) -> GovernanceRun | None:
        stmt = select(GovernanceRun).where(GovernanceRun.id == run_id)
        if tenant_id is not None:
            stmt = stmt.where(GovernanceRun.tenant_id == tenant_id)
        if fresh:
            stmt = stmt.execution_options(populate_existing=True)
        return await self._db.scalar(stmt)

    async def get_by_id_for_update(
        self,
        run_id: uuid.UUID,
        *,
        tenant_id: str | None = None,
    ) -> GovernanceRun | None:
        stmt = select(GovernanceRun).where(GovernanceRun.id == run_id).with_for_update()
        if tenant_id is not None:
            stmt = stmt.where(GovernanceRun.tenant_id == tenant_id)
        return await self._db.scalar(stmt)

    async def list_runs(
        self,
        *,
        tenant_id: str = "default",
        namespace: str | None = None,
        status: str | None = None,
        limit: int = 50,
    ) -> list[GovernanceRun]:
        stmt = (
            select(GovernanceRun)
            .where(GovernanceRun.tenant_id == tenant_id)
            .order_by(GovernanceRun.created_at.desc())
            .limit(limit)
        )
        if namespace is not None:
            stmt = stmt.where(GovernanceRun.namespace == namespace)
        if status is not None:
            stmt = stmt.where(GovernanceRun.status == status)
        return list((await self._db.scalars(stmt)).all())

    async def get_by_idempotency_key(
        self,
        idempotency_key: str,
        *,
        tenant_id: str = "default",
    ) -> GovernanceRun | None:
        stmt = select(GovernanceRun).where(
            GovernanceRun.tenant_id == tenant_id,
            GovernanceRun.idempotency_key == idempotency_key,
        )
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

    async def append_event(
        self,
        run_id: uuid.UUID,
        *,
        event_type: str,
        payload: dict[str, Any],
        node_name: str | None = None,
    ) -> RunEvent:
        event = RunEvent(
            run_id=run_id,
            event_type=event_type,
            node_name=node_name,
            payload=payload,
        )
        self._db.add(event)
        await self._db.commit()
        await self._db.refresh(event)
        return event

    async def update_run(
        self,
        run_id: uuid.UUID,
        *,
        status: str | None = None,
        verdict: str | None = None,
        risk_score: float | None = None,
        revision_count: int | None = None,
        final_output: dict[str, Any] | None = None,
        token_usage: dict[str, Any] | None = None,
        estimated_cost_usd: float | None = None,
        latency_ms: int | None = None,
    ) -> GovernanceRun:
        run = await self.get_by_id(run_id)
        if run is None:
            raise NotFoundError(f"Governance run {run_id} not found")

        if status is not None:
            run.status = status
        if verdict is not None:
            run.verdict = verdict
        if risk_score is not None:
            run.risk_score = risk_score
        if revision_count is not None:
            run.revision_count = revision_count
        if final_output is not None:
            run.final_output = final_output
        if token_usage is not None:
            run.token_usage = token_usage
        if estimated_cost_usd is not None:
            run.estimated_cost_usd = estimated_cost_usd
        if latency_ms is not None:
            run.latency_ms = latency_ms

        await self._db.commit()
        await self._db.refresh(run)
        return run

    async def list_events(self, run_id: uuid.UUID) -> list[RunEvent]:
        stmt = select(RunEvent).where(RunEvent.run_id == run_id).order_by(RunEvent.id.asc())
        return list((await self._db.scalars(stmt)).all())

    async def list_events_after(self, run_id: uuid.UUID, after_id: int = 0) -> list[RunEvent]:
        stmt = (
            select(RunEvent)
            .where(RunEvent.run_id == run_id, RunEvent.id > after_id)
            .order_by(RunEvent.id.asc())
        )
        return list((await self._db.scalars(stmt)).all())

    async def create_decision_with_event(
        self,
        decision: HumanDecision,
        *,
        event_payload: dict[str, Any],
    ) -> HumanDecision:
        run = await self.get_by_id(decision.run_id)
        if run is not None:
            run.status = "queued"
        self._db.add(decision)
        await self._db.flush()
        self._db.add(
            RunEvent(
                run_id=decision.run_id,
                event_type="human.decision_submitted",
                node_name="hitl_gate",
                payload={"decision_id": str(decision.id), **event_payload},
            )
        )
        await self._db.commit()
        await self._db.refresh(decision)
        return decision

    async def get_decision(self, decision_id: uuid.UUID) -> HumanDecision | None:
        return await self._db.get(HumanDecision, decision_id)

    async def list_decisions(self, run_id: uuid.UUID) -> list[HumanDecision]:
        stmt = (
            select(HumanDecision)
            .where(HumanDecision.run_id == run_id)
            .order_by(HumanDecision.created_at.asc())
        )
        return list((await self._db.scalars(stmt)).all())

    async def delete(self, run: GovernanceRun) -> None:
        await self._db.delete(run)
        await self._db.commit()

    async def get_monthly_spend_usd(self, *, tenant_id: str, namespace: str) -> float:
        now = datetime.now(UTC)
        month_start = datetime(now.year, now.month, 1, tzinfo=UTC)
        stmt = select(func.coalesce(func.sum(GovernanceRun.estimated_cost_usd), 0.0)).where(
            GovernanceRun.tenant_id == tenant_id,
            GovernanceRun.namespace == namespace,
            GovernanceRun.created_at >= month_start,
        )
        total = await self._db.scalar(stmt)
        return float(total or 0.0)
