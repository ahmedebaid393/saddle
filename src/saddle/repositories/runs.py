import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from saddle.db.models import GovernanceRun, HumanDecision, OutboxJob, RunEvent
from saddle.exceptions import ConflictError, NotFoundError


class RunRepository:
    def __init__(self, db: AsyncSession) -> None:
        self._db = db

    async def get_by_id(
        self,
        run_id: uuid.UUID,
        *,
        tenant_id: str,
        fresh: bool = False,
    ) -> GovernanceRun | None:
        stmt = select(GovernanceRun).where(
            GovernanceRun.id == run_id,
            GovernanceRun.tenant_id == tenant_id,
        )
        if fresh:
            stmt = stmt.execution_options(populate_existing=True)
        return await self._db.scalar(stmt)

    async def get_by_id_internal(
        self,
        run_id: uuid.UUID,
        *,
        fresh: bool = False,
    ) -> GovernanceRun | None:
        """Internal worker lookup by primary key (never exposed to untrusted API callers)."""
        stmt = select(GovernanceRun).where(GovernanceRun.id == run_id)
        if fresh:
            stmt = stmt.execution_options(populate_existing=True)
        return await self._db.scalar(stmt)

    async def get_by_id_for_update(
        self,
        run_id: uuid.UUID,
        *,
        tenant_id: str,
    ) -> GovernanceRun | None:
        stmt = (
            select(GovernanceRun)
            .where(
                GovernanceRun.id == run_id,
                GovernanceRun.tenant_id == tenant_id,
            )
            .with_for_update()
        )
        return await self._db.scalar(stmt)

    async def claim_for_execution(
        self,
        run_id: uuid.UUID,
        *,
        tenant_id: str | None = None,
    ) -> GovernanceRun | None:
        """Atomically transition a run from `queued` -> `running` so only one worker claims it."""
        conditions = [
            GovernanceRun.id == run_id,
            GovernanceRun.status == "queued",
        ]
        if tenant_id is not None:
            conditions.append(GovernanceRun.tenant_id == tenant_id)
        stmt = (
            update(GovernanceRun)
            .where(*conditions)
            .values(status="running", updated_at=datetime.now(UTC))
            .returning(GovernanceRun)
        )
        claimed = await self._db.scalar(stmt)
        if claimed is None:
            await self._db.rollback()
            return None
        await self._db.commit()
        await self._db.refresh(claimed)
        return claimed

    async def claim_decision_for_resume(
        self,
        run_id: uuid.UUID,
        decision_id: uuid.UUID,
        *,
        tenant_id: str,
    ) -> HumanDecision | None:
        """Atomically verify & consume a pending decision for a queued HITL resume.

        Guarantees:
          - `run` belongs to `tenant_id` and is currently in `queued` state.
          - `decision.run_id == run_id` and `decision.consumed_at IS NULL`.
          - `decision` is the latest pending decision for `run_id`.
          - Transitions `run.status` -> `running` and stamps `decision.consumed_at` atomically.
        """
        run = await self.get_by_id_for_update(run_id, tenant_id=tenant_id)
        if run is None or run.status != "queued":
            await self._db.rollback()
            return None

        decision = await self._db.scalar(
            select(HumanDecision)
            .where(
                HumanDecision.id == decision_id,
                HumanDecision.run_id == run_id,
            )
            .with_for_update()
        )
        if decision is None or decision.consumed_at is not None:
            await self._db.rollback()
            return None

        latest_decision_id = await self._db.scalar(
            select(HumanDecision.id)
            .where(HumanDecision.run_id == run_id)
            .order_by(HumanDecision.created_at.desc(), HumanDecision.id.desc())
            .limit(1)
        )
        if latest_decision_id != decision_id:
            await self._db.rollback()
            return None

        now = datetime.now(UTC)
        decision.consumed_at = now
        run.status = "running"
        run.updated_at = now
        await self._db.commit()
        await self._db.refresh(decision)
        return decision

    async def list_runs(
        self,
        *,
        tenant_id: str,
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
        tenant_id: str,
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
        enqueue_outbox: bool = True,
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
        if enqueue_outbox:
            self._db.add(
                OutboxJob(
                    job_type="execute_run",
                    dedup_key=f"run:{run.id}",
                    run_id=run.id,
                    status="pending",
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
        run = await self.get_by_id_internal(run_id)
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
        enqueue_outbox: bool = True,
    ) -> HumanDecision:
        run = await self.get_by_id_internal(decision.run_id)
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
        if enqueue_outbox:
            self._db.add(
                OutboxJob(
                    job_type="resume_run",
                    dedup_key=f"resume:{decision.run_id}:{decision.id}",
                    run_id=decision.run_id,
                    decision_id=decision.id,
                    status="pending",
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

    async def list_pending_outbox(self, *, limit: int = 50) -> list[OutboxJob]:
        stmt = (
            select(OutboxJob)
            .where(OutboxJob.status == "pending")
            .order_by(OutboxJob.created_at.asc())
            .limit(limit)
        )
        return list((await self._db.scalars(stmt)).all())

    async def mark_outbox_dispatched(self, job_id: object) -> None:
        now = datetime.now(UTC)
        await self._db.execute(
            update(OutboxJob)
            .where(OutboxJob.id == job_id)
            .values(status="dispatched", dispatched_at=now, updated_at=now)
        )
        await self._db.commit()

    async def mark_outbox_failed(self, job_id: object, error: str) -> None:
        now = datetime.now(UTC)
        await self._db.execute(
            update(OutboxJob)
            .where(OutboxJob.id == job_id)
            .values(
                attempts=OutboxJob.attempts + 1,
                last_error=error[:1000],
                updated_at=now,
            )
        )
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
