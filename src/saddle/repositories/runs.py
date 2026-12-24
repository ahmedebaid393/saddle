import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import and_, case, func, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from saddle.db.models import GovernanceRun, HumanDecision, OutboxJob, RunEvent
from saddle.exceptions import ConflictError, NotFoundError

DEFAULT_LEASE_TTL_SECONDS = 180
DEFAULT_MAX_EXECUTION_ATTEMPTS = 3
_UNSET: Any = object()


class RunRepository:
    def __init__(self, db: AsyncSession) -> None:
        self._db = db
        self._committed_events: list[RunEvent] = []

    def pop_committed_events(self) -> list[RunEvent]:
        """Return and clear events committed by the most recent repository mutation."""
        events = list(self._committed_events)
        self._committed_events.clear()
        return events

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
        tenant_id: str,
        worker_id: str = "worker",
        lease_ttl_seconds: int = DEFAULT_LEASE_TTL_SECONDS,
        max_attempts: int = DEFAULT_MAX_EXECUTION_ATTEMPTS,
    ) -> GovernanceRun | None:
        """Atomically claim a `queued` run or reclaim an expired `running` lease.

        Safety invariants:
          - Unexpired `running` leases cannot be stolen.
          - Runs with `side_effect_in_progress = true` are NEVER blindly reclaimed.
          - `execution_attempts` counts ONLY worker crash/recovery attempts (reclaiming an
            expired `running` lease), NOT legitimate initial claims or HITL resumes.
          - Runs at or above `max_attempts` are NEVER reclaimed.
          - Exactly one competing worker succeeds via Postgres row-level locking on UPDATE.
        """
        now = datetime.now(UTC)
        lease_expiry = now + timedelta(seconds=lease_ttl_seconds)
        legacy_cutoff = now - timedelta(seconds=lease_ttl_seconds)
        is_reclaim = and_(
            GovernanceRun.status == "running",
            or_(
                and_(
                    GovernanceRun.lease_expires_at.is_not(None),
                    GovernanceRun.lease_expires_at <= now,
                ),
                and_(
                    GovernanceRun.lease_expires_at.is_(None),
                    GovernanceRun.updated_at <= legacy_cutoff,
                ),
            ),
        )
        claimable = or_(GovernanceRun.status == "queued", is_reclaim)
        stmt = (
            update(GovernanceRun)
            .where(
                GovernanceRun.id == run_id,
                GovernanceRun.tenant_id == tenant_id,
                claimable,
                GovernanceRun.pending_decision_id.is_(None),
                GovernanceRun.side_effect_in_progress.is_(False),
                GovernanceRun.execution_attempts < max_attempts,
            )
            .values(
                status="running",
                lease_owner=worker_id,
                lease_expires_at=lease_expiry,
                execution_attempts=case(
                    (is_reclaim, GovernanceRun.execution_attempts + 1),
                    else_=GovernanceRun.execution_attempts,
                ),
                updated_at=now,
            )
            .returning(GovernanceRun)
        )
        claimed = await self._db.scalar(stmt)
        if claimed is None:
            await self._db.rollback()
            return None
        await self._db.commit()
        await self._db.refresh(claimed)
        return claimed

    async def renew_lease(
        self,
        run_id: uuid.UUID,
        *,
        worker_id: str,
        lease_ttl_seconds: int = DEFAULT_LEASE_TTL_SECONDS,
    ) -> bool:
        """Extend the lease ONLY if `worker_id` is still the current owner (fencing check)."""
        now = datetime.now(UTC)
        stmt = (
            update(GovernanceRun)
            .where(
                GovernanceRun.id == run_id,
                GovernanceRun.status == "running",
                GovernanceRun.lease_owner == worker_id,
                GovernanceRun.lease_expires_at > now,
            )
            .values(
                lease_expires_at=now + timedelta(seconds=lease_ttl_seconds),
                updated_at=now,
            )
        )
        result = await self._db.execute(stmt)
        await self._db.commit()
        return int(getattr(result, "rowcount", 0) or 0) == 1

    async def mark_side_effect_in_progress(
        self,
        run_id: uuid.UUID,
        *,
        worker_id: str,
    ) -> bool:
        """Persist non-idempotent side-effect marker before external tool execution."""
        now = datetime.now(UTC)
        stmt = (
            update(GovernanceRun)
            .where(
                GovernanceRun.id == run_id,
                GovernanceRun.status == "running",
                GovernanceRun.lease_owner == worker_id,
                GovernanceRun.lease_expires_at > now,
            )
            .values(side_effect_in_progress=True, updated_at=now)
        )
        result = await self._db.execute(stmt)
        await self._db.commit()
        return int(getattr(result, "rowcount", 0) or 0) == 1

    async def reap_expired_leases(
        self,
        *,
        max_attempts: int = DEFAULT_MAX_EXECUTION_ATTEMPTS,
        legacy_cutoff_seconds: int = DEFAULT_LEASE_TTL_SECONDS,
        limit: int = 50,
        now: datetime | None = None,
    ) -> tuple[int, int]:
        """Recover expired `running` leases (including legacy NULL leases) safely.

        - Legacy `running` rows with `lease_expires_at IS NULL` are only reclaimed when
          `updated_at <= now - legacy_cutoff_seconds` so live workers are never interrupted.
        - If `pending_decision_id` is set, recovery enqueues a `resume_run` outbox job
          carrying the EXACT original decision instead of an ordinary `execute_run`.
        - Runs with `side_effect_in_progress = true` or retry exhaustion fail explicitly.

        Returns `(requeued, failed)` counts.
        """
        ts = now or datetime.now(UTC)
        legacy_cutoff = ts - timedelta(seconds=legacy_cutoff_seconds)
        rows = list(
            (
                await self._db.scalars(
                    select(GovernanceRun)
                    .where(
                        GovernanceRun.status == "running",
                        or_(
                            and_(
                                GovernanceRun.lease_expires_at.is_not(None),
                                GovernanceRun.lease_expires_at <= ts,
                            ),
                            and_(
                                GovernanceRun.lease_expires_at.is_(None),
                                GovernanceRun.updated_at <= legacy_cutoff,
                            ),
                        ),
                    )
                    .order_by(GovernanceRun.updated_at.asc())
                    .limit(limit)
                    .with_for_update(skip_locked=True)
                )
            ).all()
        )
        requeued = 0
        failed = 0
        reaped_events: list[RunEvent] = []
        for run in rows:
            is_legacy = run.lease_expires_at is None
            if run.side_effect_in_progress:
                reason = (
                    "Worker lease expired during external tool execution; "
                    "refusing blind replay of non-idempotent side effects"
                )
                run.status = "failed"
                run.lease_owner = None
                run.lease_expires_at = None
                run.pending_decision_id = None
                run.final_output = {"error": reason}
                run.updated_at = ts
                ev = RunEvent(
                    run_id=run.id,
                    event_type="run.failed",
                    node_name="lease_reaper",
                    payload={
                        "error": reason,
                        "attempts": run.execution_attempts,
                        "legacy_null_lease": is_legacy,
                    },
                )
                self._db.add(ev)
                reaped_events.append(ev)
                failed += 1
            elif int(run.execution_attempts or 0) + 1 >= max_attempts:
                reason = (
                    f"Maximum worker execution attempts ({max_attempts}) exceeded "
                    "after lease expiry"
                )
                run.execution_attempts = int(run.execution_attempts or 0) + 1
                run.status = "failed"
                run.lease_owner = None
                run.lease_expires_at = None
                run.pending_decision_id = None
                run.final_output = {"error": reason}
                run.updated_at = ts
                ev = RunEvent(
                    run_id=run.id,
                    event_type="run.failed",
                    node_name="lease_reaper",
                    payload={
                        "error": reason,
                        "attempts": run.execution_attempts,
                        "legacy_null_lease": is_legacy,
                    },
                )
                self._db.add(ev)
                reaped_events.append(ev)
                failed += 1
            else:
                run.execution_attempts = int(run.execution_attempts or 0) + 1
                run.status = "queued"
                run.lease_owner = None
                run.lease_expires_at = None
                run.updated_at = ts
                if run.pending_decision_id is not None:
                    job_type = "resume_run"
                    dedup_key = (
                        f"resume:{run.id}:{run.pending_decision_id}:retry:{run.execution_attempts}"
                    )
                    decision_id = run.pending_decision_id
                else:
                    job_type = "execute_run"
                    dedup_key = f"run:{run.id}:retry:{run.execution_attempts}"
                    decision_id = None
                ev = RunEvent(
                    run_id=run.id,
                    event_type="run.lease_requeued",
                    node_name="lease_reaper",
                    payload={
                        "attempts": run.execution_attempts,
                        "recovery_job_type": job_type,
                        "pending_decision_id": str(decision_id) if decision_id else None,
                        "legacy_null_lease": is_legacy,
                    },
                )
                self._db.add(ev)
                reaped_events.append(ev)
                self._db.add(
                    OutboxJob(
                        job_type=job_type,
                        dedup_key=dedup_key,
                        run_id=run.id,
                        decision_id=decision_id,
                        status="pending",
                    )
                )
                requeued += 1

        if rows:
            await self._db.commit()
            for ev in reaped_events:
                await self._db.refresh(ev)
            self._committed_events.extend(reaped_events)
        return requeued, failed

    async def claim_decision_for_resume(
        self,
        run_id: uuid.UUID,
        decision_id: uuid.UUID,
        *,
        tenant_id: str,
        worker_id: str = "worker",
        lease_ttl_seconds: int = DEFAULT_LEASE_TTL_SECONDS,
        max_attempts: int = DEFAULT_MAX_EXECUTION_ATTEMPTS,
        expected_interrupt_id: str | None = None,
    ) -> HumanDecision | None:
        """Atomically verify, bind (for fresh legacy decisions), consume, and lease a resume.

        Guarantees:
          - `run` belongs to `tenant_id` and is eligible for fresh resume or exact recovery.
          - `decision.run_id == run_id` and is the latest eligible decision for `run_id`.
          - Existing `interrupt_id` bindings on both `run` and `decision` are validated.
          - For fresh legacy decisions with NULL interrupt IDs, `expected_interrupt_id`
            (extracted from the active LangGraph checkpoint before claiming) is bound onto
            both `run.current_interrupt_id` and `decision.interrupt_id` in the SAME atomic
            transaction as `decision.consumed_at`, `run.pending_decision_id`, and lease ownership.
          - Already-consumed legacy decisions with NULL `interrupt_id` fail closed explicitly.
        """
        now = datetime.now(UTC)
        run = await self.get_by_id_for_update(run_id, tenant_id=tenant_id)
        if run is None or run.side_effect_in_progress:
            await self._db.rollback()
            return None

        legacy_cutoff = now - timedelta(seconds=lease_ttl_seconds)
        is_reclaim_same_decision = (
            run.status == "running"
            and run.pending_decision_id == decision_id
            and (
                (run.lease_expires_at is not None and run.lease_expires_at <= now)
                or (run.lease_expires_at is None and run.updated_at <= legacy_cutoff)
            )
        )
        is_requeued_same_decision = (
            run.status == "queued" and run.pending_decision_id == decision_id
        )
        is_fresh_resume = run.status == "queued" and run.pending_decision_id is None

        if not (is_fresh_resume or is_requeued_same_decision or is_reclaim_same_decision):
            await self._db.rollback()
            return None

        if is_reclaim_same_decision and int(run.execution_attempts or 0) >= max_attempts:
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
        if decision is None:
            await self._db.rollback()
            return None

        # A decision may only be consumed once normally, OR recovered using the exact
        # durable `run.pending_decision_id` after a worker crash before persistence.
        if is_fresh_resume and decision.consumed_at is not None:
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

        if (
            decision.interrupt_id is not None
            and run.current_interrupt_id is not None
            and decision.interrupt_id != run.current_interrupt_id
        ):
            await self._db.rollback()
            return None

        # Never silently treat a missing interrupt_id as proof on an already-consumed
        # recovery decision: fail closed explicitly so it cannot replay against a newer interrupt.
        if (
            is_requeued_same_decision or is_reclaim_same_decision
        ) and decision.interrupt_id is None:
            reason = (
                f"Unrecoverable legacy HITL resume: decision {decision.id} was already "
                "consumed without a recorded interrupt_id; refusing replay to avoid "
                "applying it to a newer interrupt"
            )
            run.status = "failed"
            run.lease_owner = None
            run.lease_expires_at = None
            run.pending_decision_id = None
            run.final_output = {"error": reason}
            run.updated_at = now
            failed_event = RunEvent(
                run_id=run.id,
                event_type="run.failed",
                node_name="hitl_gate",
                payload={
                    "error": reason,
                    "decision_id": str(decision.id),
                    "reason_code": "legacy_decision_missing_interrupt_id",
                },
            )
            self._db.add(failed_event)
            await self._db.commit()
            await self._db.refresh(failed_event)
            self._committed_events.append(failed_event)
            return None

        if expected_interrupt_id is not None:
            if decision.interrupt_id is not None and decision.interrupt_id != expected_interrupt_id:
                await self._db.rollback()
                return None
            if (
                run.current_interrupt_id is not None
                and run.current_interrupt_id != expected_interrupt_id
            ):
                await self._db.rollback()
                return None
            if is_fresh_resume:
                if run.current_interrupt_id is None:
                    run.current_interrupt_id = expected_interrupt_id
                if decision.interrupt_id is None:
                    decision.interrupt_id = expected_interrupt_id

        if decision.consumed_at is None:
            decision.consumed_at = now
        if is_reclaim_same_decision:
            run.execution_attempts = int(run.execution_attempts or 0) + 1
        # Legitimate HITL resumes do NOT consume the worker crash/recovery retry budget.
        run.status = "running"
        run.pending_decision_id = decision.id
        run.lease_owner = worker_id
        run.lease_expires_at = now + timedelta(seconds=lease_ttl_seconds)
        run.updated_at = now
        await self._db.commit()
        await self._db.refresh(decision)
        return decision

    async def fail_queued_run_if_unclaimed(
        self,
        run_id: uuid.UUID,
        *,
        tenant_id: str,
        reason: str,
        decision_id: uuid.UUID | None = None,
        reason_code: str = "legacy_decision_missing_interrupt_id",
        node_name: str = "hitl_gate",
    ) -> tuple[GovernanceRun | None, bool, RunEvent | None]:
        """Atomically fail a run ONLY if it is still queued, unclaimed, and unleased.

        Persists the `run.failed` event in the same transaction and returns it so the
        caller can broadcast the exact persisted event to the live event bus after commit.
        If another worker has already claimed, leased, or advanced the run, nothing is
        mutated and `(actual_run, False, None)` is returned.
        """
        now = datetime.now(UTC)
        run = await self._db.scalar(
            select(GovernanceRun)
            .where(
                GovernanceRun.id == run_id,
                GovernanceRun.tenant_id == tenant_id,
                GovernanceRun.status == "queued",
                GovernanceRun.pending_decision_id.is_(None),
                or_(
                    GovernanceRun.lease_owner.is_(None),
                    and_(
                        GovernanceRun.lease_expires_at.is_not(None),
                        GovernanceRun.lease_expires_at <= now,
                    ),
                ),
            )
            .with_for_update()
        )
        if run is None:
            await self._db.rollback()
            actual = await self.get_by_id(run_id, tenant_id=tenant_id, fresh=True)
            return actual, False, None

        run.status = "failed"
        run.lease_owner = None
        run.lease_expires_at = None
        run.final_output = {"error": reason}
        run.updated_at = now
        event = RunEvent(
            run_id=run.id,
            event_type="run.failed",
            node_name=node_name,
            payload={
                "error": reason,
                "decision_id": str(decision_id) if decision_id else None,
                "reason_code": reason_code,
            },
        )
        self._db.add(event)
        await self._db.commit()
        await self._db.refresh(run)
        await self._db.refresh(event)
        return run, True, event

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
        current_interrupt_id: Any = _UNSET,
        clear_lease: bool = False,
        expected_lease_owner: str | None = None,
    ) -> GovernanceRun:
        now = datetime.now(UTC)
        if expected_lease_owner is not None:
            run = await self._db.scalar(
                select(GovernanceRun)
                .where(
                    GovernanceRun.id == run_id,
                    GovernanceRun.status == "running",
                    GovernanceRun.lease_owner == expected_lease_owner,
                    GovernanceRun.lease_expires_at.is_not(None),
                    GovernanceRun.lease_expires_at > now,
                )
                .with_for_update()
            )
            if run is None:
                await self._db.rollback()
                raise ConflictError(
                    f"Run {run_id} lease is no longer active or owned by worker "
                    f"'{expected_lease_owner}'"
                )
        else:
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
        if current_interrupt_id is not _UNSET:
            run.current_interrupt_id = current_interrupt_id
        if clear_lease:
            run.lease_owner = None
            run.lease_expires_at = None
            run.side_effect_in_progress = False
            run.pending_decision_id = None
            if current_interrupt_id is _UNSET and status != "waiting_approval":
                run.current_interrupt_id = None
        run.updated_at = now

        await self._db.commit()
        await self._db.refresh(run)
        return run

    async def update_run_with_event(
        self,
        run_id: uuid.UUID,
        *,
        event_type: str,
        event_payload: dict[str, Any],
        node_name: str | None = None,
        status: str | None = None,
        verdict: str | None = None,
        risk_score: float | None = None,
        revision_count: int | None = None,
        final_output: dict[str, Any] | None = None,
        token_usage: dict[str, Any] | None = None,
        estimated_cost_usd: float | None = None,
        latency_ms: int | None = None,
        current_interrupt_id: Any = _UNSET,
        clear_lease: bool = False,
        expected_lease_owner: str | None = None,
    ) -> tuple[GovernanceRun, RunEvent]:
        """Atomically update run state (with lease fencing) and persist its RunEvent.

        Both the state transition and the durable `RunEvent` commit together in ONE
        PostgreSQL transaction so a crash can never leave a terminal/paused run without
        its corresponding durable event. Returns `(run, event)` so the caller can
        broadcast the exact committed event via `publish_existing()`.
        """
        now = datetime.now(UTC)
        if expected_lease_owner is not None:
            run = await self._db.scalar(
                select(GovernanceRun)
                .where(
                    GovernanceRun.id == run_id,
                    GovernanceRun.status == "running",
                    GovernanceRun.lease_owner == expected_lease_owner,
                    GovernanceRun.lease_expires_at.is_not(None),
                    GovernanceRun.lease_expires_at > now,
                )
                .with_for_update()
            )
            if run is None:
                await self._db.rollback()
                raise ConflictError(
                    f"Run {run_id} lease is no longer active or owned by worker "
                    f"'{expected_lease_owner}'"
                )
        else:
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
        if current_interrupt_id is not _UNSET:
            run.current_interrupt_id = current_interrupt_id
        if clear_lease:
            run.lease_owner = None
            run.lease_expires_at = None
            run.side_effect_in_progress = False
            run.pending_decision_id = None
            if current_interrupt_id is _UNSET and status != "waiting_approval":
                run.current_interrupt_id = None
        run.updated_at = now

        event = RunEvent(
            run_id=run_id,
            event_type=event_type,
            node_name=node_name,
            payload=event_payload,
        )
        self._db.add(event)
        try:
            await self._db.commit()
        except Exception:
            await self._db.rollback()
            raise
        await self._db.refresh(run)
        await self._db.refresh(event)
        return run, event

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
            run.lease_owner = None
            run.lease_expires_at = None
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

    async def list_pending_outbox(
        self,
        *,
        limit: int = 50,
        now: datetime | None = None,
    ) -> list[OutboxJob]:
        ts = now or datetime.now(UTC)
        stmt = (
            select(OutboxJob)
            .where(
                OutboxJob.status == "pending",
                or_(OutboxJob.next_retry_at.is_(None), OutboxJob.next_retry_at <= ts),
            )
            .order_by(OutboxJob.next_retry_at.asc().nulls_first(), OutboxJob.created_at.asc())
            .limit(limit)
            .with_for_update(skip_locked=True)
        )
        return list((await self._db.scalars(stmt)).all())

    async def count_pending_outbox(self) -> int:
        total = await self._db.scalar(
            select(func.count()).select_from(OutboxJob).where(OutboxJob.status == "pending")
        )
        return int(total or 0)

    async def mark_outbox_dispatched(self, job_id: object) -> None:
        now = datetime.now(UTC)
        await self._db.execute(
            update(OutboxJob)
            .where(OutboxJob.id == job_id)
            .values(status="dispatched", dispatched_at=now, next_retry_at=None, updated_at=now)
        )
        await self._db.commit()

    async def mark_outbox_failed(
        self,
        job_id: object,
        error: str,
        *,
        base_backoff_seconds: int = 5,
        max_backoff_seconds: int = 300,
    ) -> str:
        """Record failure with bounded exponential backoff; mark `failed` at max_attempts."""
        job = await self._db.scalar(
            select(OutboxJob).where(OutboxJob.id == job_id).with_for_update()
        )
        if job is None:
            return "missing"
        now = datetime.now(UTC)
        job.attempts = int(job.attempts or 0) + 1
        job.last_error = error[:1000]
        job.updated_at = now
        if job.attempts >= int(job.max_attempts or 8):
            job.status = "failed"
            job.next_retry_at = None
            outcome = "failed"
        else:
            delay = min(max_backoff_seconds, base_backoff_seconds * (2 ** (job.attempts - 1)))
            job.status = "pending"
            job.next_retry_at = now + timedelta(seconds=delay)
            outcome = "retried"
        await self._db.commit()
        return outcome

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
