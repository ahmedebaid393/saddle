import asyncio
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr

from saddle.config import Settings
from saddle.db.models import GovernanceRun, OutboxJob, ProviderConfig, RunEvent
from saddle.exceptions import ConflictError
from saddle.schemas.runs import RunCreate
from saddle.services.runs import RunService
from saddle.worker import LangGraphRunExecutor, RunEventPublisher
from saddle.worker.outbox import (
    OUTBOX_EVENTS_TOTAL,
    OUTBOX_PENDING_GAUGE,
    OutboxDispatcher,
)
from saddle.worker.tasks import WorkerSettings


def _settings(**overrides: Any) -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        encryption_key=SecretStr(Fernet.generate_key().decode()),
        **overrides,
    )


class _LeaseFakeRunStore:
    def __init__(self, run: GovernanceRun) -> None:
        self.runs = {run.id: run}
        self.events: list[RunEvent] = []
        self._lock = asyncio.Lock()

    async def get_by_id(
        self, run_id: uuid.UUID, *, tenant_id: str, fresh: bool = False
    ) -> GovernanceRun | None:
        del fresh
        r = self.runs.get(run_id)
        if r is None or r.tenant_id != tenant_id:
            return None
        return r

    async def get_by_id_internal(self, run_id: uuid.UUID) -> GovernanceRun | None:
        return self.runs.get(run_id)

    async def claim_for_execution(
        self,
        run_id: uuid.UUID,
        *,
        tenant_id: str,
        worker_id: str,
        lease_ttl_seconds: int = 180,
        max_attempts: int = 3,
    ) -> GovernanceRun | None:
        async with self._lock:
            now = datetime.now(UTC)
            r = self.runs.get(run_id)
            if r is None or r.tenant_id != tenant_id:
                return None
            if r.side_effect_in_progress or int(r.execution_attempts or 0) >= max_attempts:
                return None
            expired = r.lease_expires_at is None or r.lease_expires_at <= now
            if r.status == "queued" or (r.status == "running" and expired):
                is_reclaim = r.status == "running" and expired
                r.status = "running"
                r.lease_owner = worker_id
                r.lease_expires_at = now + timedelta(seconds=lease_ttl_seconds)
                if is_reclaim:
                    r.execution_attempts = int(r.execution_attempts or 0) + 1
                r.updated_at = now
                return r
            return None

    async def renew_lease(
        self, run_id: uuid.UUID, *, worker_id: str, lease_ttl_seconds: int = 180
    ) -> bool:
        async with self._lock:
            r = self.runs.get(run_id)
            if r is None or r.status != "running" or r.lease_owner != worker_id:
                return False
            r.lease_expires_at = datetime.now(UTC) + timedelta(seconds=lease_ttl_seconds)
            return True

    async def mark_side_effect_in_progress(self, run_id: uuid.UUID, *, worker_id: str) -> bool:
        async with self._lock:
            r = self.runs.get(run_id)
            if r is None or r.status != "running" or r.lease_owner != worker_id:
                return False
            r.side_effect_in_progress = True
            return True

    async def update_run(
        self,
        run_id: uuid.UUID,
        *,
        clear_lease: bool = False,
        expected_lease_owner: str | None = None,
        **kwargs: Any,
    ) -> GovernanceRun:
        async with self._lock:
            r = self.runs[run_id]
            if expected_lease_owner is not None and r.lease_owner != expected_lease_owner:
                raise ConflictError(f"Lease owned by {r.lease_owner}, not {expected_lease_owner}")
            for k, v in kwargs.items():
                if v is not None:
                    setattr(r, k, v)
            if clear_lease:
                r.lease_owner = None
                r.lease_expires_at = None
                r.side_effect_in_progress = False
            r.updated_at = datetime.now(UTC)
            return r

    async def append_event(
        self,
        run_id: uuid.UUID,
        *,
        event_type: str,
        payload: dict[str, Any],
        node_name: str | None = None,
    ) -> RunEvent:
        ev = RunEvent(
            id=len(self.events) + 1,
            run_id=run_id,
            event_type=event_type,
            node_name=node_name,
            payload=payload,
            created_at=datetime.now(UTC),
        )
        self.events.append(ev)
        return ev


async def test_unexpired_lease_cannot_be_stolen_and_expired_lease_is_reclaimed_by_one_worker() -> (
    None
):
    now = datetime.now(UTC)
    run = GovernanceRun(
        id=uuid.uuid4(),
        tenant_id="acme",
        namespace="support",
        input_payload={"message": "hello"},
        status="queued",
        revision_count=0,
        execution_attempts=0,
        side_effect_in_progress=False,
        created_at=now,
        updated_at=now,
    )
    store = _LeaseFakeRunStore(run)

    # Worker A claims the run
    claimed_a = await store.claim_for_execution(
        run.id, tenant_id="acme", worker_id="worker-a", lease_ttl_seconds=180
    )
    assert claimed_a is not None
    assert run.lease_owner == "worker-a"
    assert run.execution_attempts == 0  # Initial queued claim does NOT consume recovery budget

    # Unexpired lease CANNOT be stolen by Worker B
    assert (
        await store.claim_for_execution(
            run.id, tenant_id="acme", worker_id="worker-b", lease_ttl_seconds=180
        )
        is None
    )

    # Simulate Worker A crashing -> lease expires -> Workers B & C race to reclaim
    run.lease_expires_at = datetime.now(UTC) - timedelta(seconds=1)
    results = await asyncio.gather(
        store.claim_for_execution(run.id, tenant_id="acme", worker_id="worker-b"),
        store.claim_for_execution(run.id, tenant_id="acme", worker_id="worker-c"),
    )
    winners = [r for r in results if r is not None]
    assert len(winners) == 1
    assert run.lease_owner in ("worker-b", "worker-c")
    assert run.execution_attempts == 1  # Reclaim of expired running lease increments recovery count

    # Stale Worker A CANNOT renew or update run after losing lease
    assert await store.renew_lease(run.id, worker_id="worker-a") is False
    with pytest.raises(ConflictError, match="no longer owned|Lease owned by"):
        await store.update_run(
            run.id,
            status="completed",
            expected_lease_owner="worker-a",
            clear_lease=True,
        )


async def test_stale_worker_side_effect_guard_prevents_blind_replay() -> None:
    now = datetime.now(UTC)
    run = GovernanceRun(
        id=uuid.uuid4(),
        tenant_id="acme",
        namespace="support",
        input_payload={"message": "refund"},
        status="running",
        lease_owner="crashed-worker",
        lease_expires_at=now - timedelta(seconds=10),
        revision_count=0,
        execution_attempts=1,
        side_effect_in_progress=True,
        created_at=now,
        updated_at=now,
    )
    store = _LeaseFakeRunStore(run)

    # Even though lease is expired, side_effect_in_progress=True blocks automatic reclaim!
    reclaimed = await store.claim_for_execution(
        run.id, tenant_id="acme", worker_id="worker-b", max_attempts=3
    )
    assert reclaimed is None


async def test_executor_heartbeat_cancels_stale_worker_on_lease_loss() -> None:
    now = datetime.now(UTC)
    run = GovernanceRun(
        id=uuid.uuid4(),
        tenant_id="acme",
        namespace="support",
        input_payload={"message": "slow"},
        status="running",
        lease_owner="worker-a",
        lease_expires_at=now + timedelta(seconds=3),
        revision_count=0,
        execution_attempts=1,
        side_effect_in_progress=False,
        created_at=now,
        updated_at=now,
    )
    store = _LeaseFakeRunStore(run)

    class _NoopProv:
        async def get_by_id(self, _pid: uuid.UUID, **_kw: Any) -> ProviderConfig | None:
            return None

        async def get_default(self, **_kw: Any) -> ProviderConfig | None:
            return None

    executor = LangGraphRunExecutor(
        run_store=store,  # type: ignore[arg-type]
        provider_store=_NoopProv(),  # type: ignore[arg-type]
        publisher=RunEventPublisher(store=store),  # type: ignore[arg-type]
        settings=_settings(worker_lease_ttl_seconds=3, budget_reservation_ttl_seconds=3),
        worker_id="worker-a",
    )

    # Simulate lease stolen by another worker right before heartbeat fires
    run.lease_owner = "worker-b"

    async def _slow_graph() -> dict[str, Any]:
        await asyncio.sleep(5)
        return {}

    with pytest.raises(ConflictError, match="lease was replaced"):
        await executor._run_with_heartbeat(run.id, _slow_graph())


def test_worker_settings_schedules_automatic_periodic_outbox_and_reaper_crons() -> None:
    names = {c.name for c in WorkerSettings.cron_jobs}
    assert any("dispatch_pending_outbox" in (n or "") for n in names)
    assert any("recover_expired_leases" in (n or "") for n in names)
    assert all(c.run_at_startup for c in WorkerSettings.cron_jobs)
    assert all(c.unique for c in WorkerSettings.cron_jobs)


async def test_idempotent_retry_dispatches_existing_pending_outbox_and_backoff_limits() -> None:
    now = datetime.now(UTC)
    run_id = uuid.uuid4()
    run = GovernanceRun(
        id=run_id,
        tenant_id="acme",
        idempotency_key="idem-outbox-1",
        namespace="support",
        input_payload={"message": "hi"},
        status="queued",
        revision_count=0,
        created_at=now,
        updated_at=now,
    )
    job = OutboxJob(
        id=uuid.uuid4(),
        job_type="execute_run",
        dedup_key=f"run:{run_id}",
        run_id=run_id,
        status="pending",
        attempts=0,
        max_attempts=2,
        next_retry_at=None,
        created_at=now,
        updated_at=now,
    )

    class _OutboxRunRepo:
        async def get_by_idempotency_key(self, key: str, *, tenant_id: str) -> GovernanceRun | None:
            return run if (key == "idem-outbox-1" and tenant_id == "acme") else None

        async def list_pending_outbox(self, *, limit: int = 50) -> list[OutboxJob]:
            del limit
            ts = datetime.now(UTC)
            if job.status != "pending":
                return []
            if job.next_retry_at is not None and job.next_retry_at > ts:
                return []
            return [job]

        async def count_pending_outbox(self) -> int:
            return 1 if job.status == "pending" else 0

        async def mark_outbox_dispatched(self, _jid: object) -> None:
            job.status = "dispatched"
            job.next_retry_at = None

        async def mark_outbox_failed(
            self,
            _jid: object,
            error: str,
            *,
            base_backoff_seconds: int = 5,
            max_backoff_seconds: int = 300,
        ) -> str:
            job.attempts += 1
            job.last_error = error
            if job.attempts >= job.max_attempts:
                job.status = "failed"
                job.next_retry_at = None
                return "failed"
            delay = min(max_backoff_seconds, base_backoff_seconds * (2 ** (job.attempts - 1)))
            job.next_retry_at = datetime.now(UTC) + timedelta(seconds=delay)
            return "retried"

    class _FlakyQueue:
        def __init__(self) -> None:
            self.online = False
            self.submitted: list[uuid.UUID] = []

        async def enqueue_run(self, rid: uuid.UUID) -> None:
            if not self.online:
                raise ConnectionError("Redis offline")
            self.submitted.append(rid)

        async def enqueue_resume(self, _rid: uuid.UUID, _did: uuid.UUID) -> None:
            return None

        async def close(self) -> None:
            return None

    repo = _OutboxRunRepo()
    queue = _FlakyQueue()

    class _NoProv:
        async def get_by_id(self, _p: uuid.UUID, **_kw: Any) -> None:
            return None

        async def get_default(self, **_kw: Any) -> None:
            return None

    svc = RunService(
        run_repo=repo,  # type: ignore[arg-type]
        provider_repo=_NoProv(),  # type: ignore[arg-type]
        job_queue=queue,
    )

    retried_before = OUTBOX_EVENTS_TOTAL.labels(
        job_type="execute_run", outcome="retried"
    )._value.get()
    dispatched_before = OUTBOX_EVENTS_TOTAL.labels(
        job_type="execute_run", outcome="dispatched"
    )._value.get()

    # 1. Idempotent retry while Redis is offline records attempt=1 + future backoff (stays pending)
    r1 = await svc.create_run(
        RunCreate(namespace="support", input_payload={"message": "hi"}),
        idempotency_key="idem-outbox-1",
        tenant_id="acme",
    )
    assert r1.id == run_id
    assert job.status == "pending"
    assert job.attempts == 1
    assert job.next_retry_at is not None and job.next_retry_at > datetime.now(UTC)
    assert (
        OUTBOX_EVENTS_TOTAL.labels(job_type="execute_run", outcome="retried")._value.get()
        == retried_before + 1
    )

    # 2. Before backoff elapses, dispatcher skips it (avoids tight retry loop!)
    dispatcher = OutboxDispatcher(repo, queue)
    queue.online = True
    assert await dispatcher.dispatch_pending() == (0, 0)

    # 3. Once backoff elapses & Redis is online, scheduled dispatcher submits it once
    job.next_retry_at = datetime.now(UTC) - timedelta(seconds=1)
    assert await dispatcher.dispatch_pending() == (1, 0)
    assert job.status == "dispatched"
    assert queue.submitted == [run_id]
    assert OUTBOX_PENDING_GAUGE._value.get() == 0
    assert (
        OUTBOX_EVENTS_TOTAL.labels(job_type="execute_run", outcome="dispatched")._value.get()
        == dispatched_before + 1
    )

    # 4. Already-dispatched entry is never submitted again
    assert await dispatcher.dispatch_pending() == (0, 0)
    assert queue.submitted == [run_id]

    # 5. Terminal failure once max_attempts is reached
    job.status = "pending"
    job.attempts = 1
    job.next_retry_at = None
    queue.online = False
    assert await dispatcher.dispatch_pending() == (0, 1)
    assert job.status == "failed"
    assert job.attempts == 2
