import asyncio
import uuid
from datetime import UTC, datetime, timedelta

import pytest

from saddle.db.models import BudgetReservation, GovernanceRun, PolicyProfile, RunEvent
from saddle.exceptions import RateLimitExceededError
from saddle.repositories.budgets import current_billing_period
from saddle.schemas.runs import RunCreate
from saddle.services.runs import RunService


class _AtomicInMemoryBudgetLedger:
    """Thread/task-safe in-memory mirror of BudgetReservationRepository locking semantics."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self.rows: dict[uuid.UUID, BudgetReservation] = {}

    def expire_stale(self, now: datetime) -> None:
        for r in self.rows.values():
            if r.status == "reserved" and r.expires_at <= now:
                r.status = "released"
                r.actual_usd = 0.0

    def committed_usd(self, tenant_id: str, namespace: str, period: str, now: datetime) -> float:
        total = 0.0
        for r in self.rows.values():
            if r.tenant_id != tenant_id or r.namespace != namespace or r.billing_period != period:
                continue
            if r.status == "reconciled":
                total += float(r.actual_usd or 0.0)
            elif r.status == "reserved" and r.expires_at > now:
                total += r.reserved_usd
        return total

    async def reserve_for_run(
        self,
        *,
        tenant_id: str,
        namespace: str,
        run_id: uuid.UUID,
        estimated_usd: float,
        monthly_budget_usd: float,
        ttl_seconds: int = 900,
    ) -> BudgetReservation:
        async with self._lock:
            now = datetime.now(UTC)
            period = current_billing_period(now)
            if run_id in self.rows:
                return self.rows[run_id]
            self.expire_stale(now)
            committed = self.committed_usd(tenant_id, namespace, period, now)
            if round(committed + estimated_usd, 6) > monthly_budget_usd + 1e-9:
                raise RateLimitExceededError(
                    f"Monthly budget (${monthly_budget_usd:.2f}) would be exceeded "
                    f"(committed=${committed:.4f}, estimated=${estimated_usd:.4f})"
                )
            res = BudgetReservation(
                id=uuid.uuid4(),
                tenant_id=tenant_id,
                namespace=namespace,
                billing_period=period,
                run_id=run_id,
                reserved_usd=round(estimated_usd, 6),
                actual_usd=None,
                status="reserved",
                expires_at=now + timedelta(seconds=ttl_seconds),
                created_at=now,
                updated_at=now,
            )
            self.rows[run_id] = res
            return res

    async def reconcile_run(
        self, run_id: uuid.UUID, *, actual_usd: float
    ) -> BudgetReservation | None:
        async with self._lock:
            res = self.rows.get(run_id)
            if res is None:
                return None
            res.actual_usd = round(max(0.0, actual_usd), 6)
            res.status = "reconciled"
            return res

    async def release_run(self, run_id: uuid.UUID) -> BudgetReservation | None:
        async with self._lock:
            res = self.rows.get(run_id)
            if res is None or res.status == "reconciled":
                return res
            res.status = "released"
            res.actual_usd = 0.0
            return res


class _FakeRunRepo:
    def __init__(self) -> None:
        self.runs: dict[uuid.UUID, GovernanceRun] = {}
        self.events: list[RunEvent] = []

    async def get_by_idempotency_key(
        self, key: str, *, tenant_id: str = "default"
    ) -> GovernanceRun | None:
        for r in self.runs.values():
            if r.tenant_id == tenant_id and r.idempotency_key == key:
                return r
        return None

    async def create_with_event(
        self,
        run: GovernanceRun,
        *,
        event_type: str,
        event_payload: dict[str, object],
        **_kw: object,
    ) -> GovernanceRun:
        now = datetime.now(UTC)
        run.id = run.id or uuid.uuid4()
        run.revision_count = 0
        run.created_at = now
        run.updated_at = now
        self.runs[run.id] = run
        self.events.append(
            RunEvent(
                id=len(self.events) + 1,
                run_id=run.id,
                event_type=event_type,
                payload=event_payload,
                created_at=now,
            )
        )
        return run

    async def delete(self, run: GovernanceRun) -> None:
        self.runs.pop(run.id, None)


class _ProfileRepo:
    def __init__(self, budget_usd: float) -> None:
        self._budget = budget_usd

    async def get_by_namespace(
        self, namespace: str, *, tenant_id: str = "default"
    ) -> PolicyProfile:
        now = datetime.now(UTC)
        return PolicyProfile(
            id=uuid.uuid4(),
            tenant_id=tenant_id,
            namespace=namespace,
            description="",
            max_revisions=3,
            risk_review_threshold=0.5,
            grounding_min_score=0.6,
            rules=[],
            rate_limit_rpm=1000,
            monthly_budget_usd=self._budget,
            created_at=now,
            updated_at=now,
        )


class _EmptyProvRepo:
    async def get_by_id(self, _pid: uuid.UUID, *, tenant_id: str | None = None) -> None:
        return None


def _make_service(
    ledger: _AtomicInMemoryBudgetLedger,
    repo: _FakeRunRepo,
    budget_usd: float,
) -> RunService:
    return RunService(
        run_repo=repo,  # type: ignore[arg-type]
        provider_repo=_EmptyProvRepo(),  # type: ignore[arg-type]
        profile_repo=_ProfileRepo(budget_usd),  # type: ignore[arg-type]
        budget_ledger=ledger,
        default_estimated_cost_usd=10.0,
    )


async def test_budget_rejects_incoming_cost_that_would_overshoot_and_allows_exact_boundary() -> (
    None
):
    ledger = _AtomicInMemoryBudgetLedger()
    repo = _FakeRunRepo()
    service = _make_service(ledger, repo, budget_usd=100.0)

    # Prior reconciled spend = $98
    r0 = await ledger.reserve_for_run(
        tenant_id="acme",
        namespace="support",
        run_id=uuid.uuid4(),
        estimated_usd=98.0,
        monthly_budget_usd=100.0,
    )
    await ledger.reconcile_run(r0.run_id, actual_usd=98.0)

    # $15 incoming run would project to $113 -> REJECTED!
    with pytest.raises(RateLimitExceededError, match="would be exceeded"):
        await service.create_run(
            RunCreate(
                namespace="support",
                input_payload={"message": "expensive"},
                estimated_cost_usd=15.0,
            ),
            tenant_id="acme",
        )
    assert repo.runs == {}  # Rolled back / deleted cleanly

    # $2.00 incoming run projects to exact $100.00 boundary -> ALLOWED!
    ok = await service.create_run(
        RunCreate(
            namespace="support",
            input_payload={"message": "exact boundary"},
            estimated_cost_usd=2.0,
        ),
        tenant_id="acme",
    )
    assert ok.id in ledger.rows


async def test_budget_concurrent_requests_cannot_overspend() -> None:
    ledger = _AtomicInMemoryBudgetLedger()
    repo = _FakeRunRepo()
    service = _make_service(ledger, repo, budget_usd=100.0)

    # 5 concurrent $40 runs competing for $100 budget -> exactly 2 succeed, 3 rejected!
    outcomes = await asyncio.gather(
        *(
            service.create_run(
                RunCreate(
                    namespace="support",
                    input_payload={"message": f"req-{i}"},
                    estimated_cost_usd=40.0,
                ),
                tenant_id="acme",
            )
            for i in range(5)
        ),
        return_exceptions=True,
    )
    succeeded = [o for o in outcomes if not isinstance(o, BaseException)]
    rejected = [o for o in outcomes if isinstance(o, RateLimitExceededError)]
    assert len(succeeded) == 2
    assert len(rejected) == 3


async def test_budget_idempotency_expired_reservations_and_actual_cost_overage() -> None:
    ledger = _AtomicInMemoryBudgetLedger()
    repo = _FakeRunRepo()
    service = _make_service(ledger, repo, budget_usd=50.0)

    # 1. Retried request with same Idempotency-Key reserves ONLY ONCE
    first = await service.create_run(
        RunCreate(
            namespace="support",
            input_payload={"message": "retry-me"},
            estimated_cost_usd=20.0,
        ),
        idempotency_key="idem-budget-1",
        tenant_id="acme",
    )
    second = await service.create_run(
        RunCreate(
            namespace="support",
            input_payload={"message": "retry-me"},
            estimated_cost_usd=20.0,
        ),
        idempotency_key="idem-budget-1",
        tenant_id="acme",
    )
    assert first.id == second.id
    assert len(ledger.rows) == 1

    # 2. Expired reservation frees budget automatically
    ledger.rows[first.id].expires_at = datetime.now(UTC) - timedelta(seconds=1)
    fresh = await service.create_run(
        RunCreate(
            namespace="support",
            input_payload={"message": "after-expiry"},
            estimated_cost_usd=40.0,
        ),
        tenant_id="acme",
    )
    assert fresh.id in ledger.rows
    assert ledger.rows[first.id].status == "released"

    # 3. Actual cost exceeding estimate ($48 actual > $40 estimated) is recorded accurately
    await ledger.reconcile_run(fresh.id, actual_usd=48.0)
    with pytest.raises(RateLimitExceededError, match="would be exceeded"):
        await service.create_run(
            RunCreate(
                namespace="support",
                input_payload={"message": "would-push-to-53"},
                estimated_cost_usd=5.0,
            ),
            tenant_id="acme",
        )
