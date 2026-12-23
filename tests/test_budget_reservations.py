import asyncio
import uuid
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr

from saddle.api.auth import AuthContext, get_auth_context
from saddle.api.dependencies import get_run_service
from saddle.config import Settings
from saddle.db.models import (
    BudgetReservation,
    GovernanceRun,
    PolicyProfile,
    ProviderConfig,
    RunEvent,
)
from saddle.exceptions import RateLimitExceededError
from saddle.llm.metrics import estimate_max_run_cost_usd
from saddle.main import create_app
from saddle.repositories.budgets import current_billing_period
from saddle.schemas.runs import RunCreate
from saddle.services.runs import RunService


class _AtomicInMemoryBudgetLedger:
    """Thread/task-safe in-memory mirror of BudgetReservationRepository locking semantics."""

    def __init__(self, runs: dict[uuid.UUID, GovernanceRun] | None = None) -> None:
        self._lock = asyncio.Lock()
        self.rows: dict[uuid.UUID, BudgetReservation] = {}
        self._runs = runs if runs is not None else {}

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
    def __init__(self, budget_usd: float, *, max_revisions: int = 3) -> None:
        self._budget = budget_usd
        self._max_revisions = max_revisions

    async def get_by_namespace(
        self, namespace: str, *, tenant_id: str = "default"
    ) -> PolicyProfile:
        now = datetime.now(UTC)
        return PolicyProfile(
            id=uuid.uuid4(),
            tenant_id=tenant_id,
            namespace=namespace,
            description="",
            max_revisions=self._max_revisions,
            risk_review_threshold=0.5,
            grounding_min_score=0.6,
            rules=[],
            rate_limit_rpm=1000,
            monthly_budget_usd=self._budget,
            created_at=now,
            updated_at=now,
        )


class _FakeProvRepo:
    def __init__(self, providers: dict[uuid.UUID, ProviderConfig] | None = None) -> None:
        self._providers = providers or {}

    async def get_by_id(
        self, pid: uuid.UUID, *, tenant_id: str | None = None
    ) -> ProviderConfig | None:
        p = self._providers.get(pid)
        if p is None or (tenant_id is not None and p.tenant_id != tenant_id):
            return None
        return p

    async def get_default(self, *, tenant_id: str = "default") -> ProviderConfig | None:
        for p in self._providers.values():
            if p.tenant_id == tenant_id and p.is_default:
                return p
        return None


def _make_service(
    ledger: _AtomicInMemoryBudgetLedger,
    repo: _FakeRunRepo,
    budget_usd: float,
    *,
    default_estimated_cost_usd: float = 10.0,
    provider_repo: _FakeProvRepo | None = None,
    max_revisions: int = 3,
) -> RunService:
    return RunService(
        run_repo=repo,  # type: ignore[arg-type]
        provider_repo=provider_repo or _FakeProvRepo(),  # type: ignore[arg-type]
        profile_repo=_ProfileRepo(budget_usd, max_revisions=max_revisions),  # type: ignore[arg-type]
        budget_ledger=ledger,
        default_estimated_cost_usd=default_estimated_cost_usd,
        max_revisions=max_revisions,
    )


async def test_budget_rejects_incoming_cost_that_would_overshoot_and_allows_exact_boundary() -> (
    None
):
    ledger = _AtomicInMemoryBudgetLedger()
    repo = _FakeRunRepo()
    service = _make_service(ledger, repo, budget_usd=100.0, default_estimated_cost_usd=15.0)

    # Prior reconciled spend = $98
    r0 = await ledger.reserve_for_run(
        tenant_id="acme",
        namespace="support",
        run_id=uuid.uuid4(),
        estimated_usd=98.0,
        monthly_budget_usd=100.0,
    )
    await ledger.reconcile_run(r0.run_id, actual_usd=98.0)

    # Server-side $15 estimate would project to $113 -> REJECTED!
    with pytest.raises(RateLimitExceededError, match="would be exceeded"):
        await service.create_run(
            RunCreate(namespace="support", input_payload={"message": "expensive"}),
            tenant_id="acme",
        )
    assert repo.runs == {}  # Rolled back / deleted cleanly

    # Server-side $2.00 estimate projects to exact $100.00 boundary -> ALLOWED!
    boundary_service = _make_service(ledger, repo, budget_usd=100.0, default_estimated_cost_usd=2.0)
    ok = await boundary_service.create_run(
        RunCreate(namespace="support", input_payload={"message": "exact boundary"}),
        tenant_id="acme",
    )
    assert ok.id in ledger.rows
    assert ledger.rows[ok.id].reserved_usd == 2.0


async def test_client_estimated_cost_cannot_bypass_reduce_or_inflate_budget() -> None:
    """S1 regression: client-supplied estimated_cost_usd (0, tiny, or huge) is ignored."""
    assert "estimated_cost_usd" not in RunCreate.model_fields

    ledger = _AtomicInMemoryBudgetLedger()
    repo = _FakeRunRepo()
    service = _make_service(ledger, repo, budget_usd=10.0, default_estimated_cost_usd=6.0)

    # Pre-spend $6 so only $4 remains (server estimate is $6 -> must reject)
    r0 = await ledger.reserve_for_run(
        tenant_id="acme",
        namespace="support",
        run_id=uuid.uuid4(),
        estimated_usd=6.0,
        monthly_budget_usd=10.0,
    )
    await ledger.reconcile_run(r0.run_id, actual_usd=6.0)

    # 1. HTTP POST /runs with estimated_cost_usd=0 CANNOT bypass budget -> 429
    app = create_app()
    app.dependency_overrides[get_auth_context] = lambda: AuthContext(
        tenant_id="acme", principal="acme:runner", role="runner", auth_enabled=True
    )
    app.dependency_overrides[get_run_service] = lambda: service

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp_zero = await client.post(
            "/runs",
            json={
                "namespace": "support",
                "input_payload": {"message": "bypass attempt"},
                "estimated_cost_usd": 0.0,
            },
        )
        assert resp_zero.status_code == 429

        # 2. Extremely small client estimate (1e-9) CANNOT reduce the reservation -> 429
        resp_tiny = await client.post(
            "/runs",
            json={
                "namespace": "support",
                "input_payload": {"message": "tiny estimate"},
                "estimated_cost_usd": 1e-9,
            },
        )
        assert resp_tiny.status_code == 429

    # 3. Huge client estimate (999999.0) CANNOT inflate reservation or break accounting
    service_room = _make_service(ledger, repo, budget_usd=20.0, default_estimated_cost_usd=6.0)
    app.dependency_overrides[get_run_service] = lambda: service_room
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp_huge = await client.post(
            "/runs",
            json={
                "namespace": "support",
                "input_payload": {"message": "huge estimate"},
                "estimated_cost_usd": 999_999.0,
            },
        )
        assert resp_huge.status_code == 202
        created_id = uuid.UUID(resp_huge.json()["id"])
        assert ledger.rows[created_id].reserved_usd == 6.0


async def test_server_side_estimate_applies_to_every_provider_and_reconciles() -> None:
    """S1 regression: server-side estimate scales by provider/model/revisions and reconciles."""
    now = datetime.now(UTC)
    provider_specs = [
        ("openai", "gpt-4o"),
        ("anthropic", "claude-opus-4"),
        ("gemini", "gemini-2.5-pro"),
        ("ollama", "qwen2.5-coder:14b"),
        ("openai", "future-unlisted-model-v9"),
    ]
    providers: dict[uuid.UUID, ProviderConfig] = {}
    for prov, model in provider_specs:
        pid = uuid.uuid4()
        providers[pid] = ProviderConfig(
            id=pid,
            tenant_id="acme",
            name=f"{prov}-{model}",
            provider=prov,
            model=model,
            is_default=False,
            created_at=now,
            updated_at=now,
        )

    ledger = _AtomicInMemoryBudgetLedger()
    repo = _FakeRunRepo()
    service = _make_service(
        ledger,
        repo,
        budget_usd=500.0,
        default_estimated_cost_usd=0.05,
        provider_repo=_FakeProvRepo(providers),
        max_revisions=3,
    )

    reserved_by_model: dict[str, float] = {}
    for pid, cfg in providers.items():
        created = await service.create_run(
            RunCreate(
                namespace="support",
                input_payload={"message": "evaluate policy compliance"},
                provider_config_id=pid,
            ),
            tenant_id="acme",
        )
        reserved = ledger.rows[created.id].reserved_usd
        expected = estimate_max_run_cost_usd(
            provider=cfg.provider,  # type: ignore[arg-type]
            model=cfg.model,
            max_revisions=3,
            input_payload_bytes=len(b'{"message": "evaluate policy compliance"}'),
            default_floor_usd=0.05,
        )
        assert reserved == expected
        assert reserved >= 0.05
        reserved_by_model[cfg.model] = reserved

        # Reconcile actual provider spend (e.g., 0.0 for ollama, 0.03 for cloud)
        actual = 0.0 if cfg.provider == "ollama" else 0.03
        rec = await ledger.reconcile_run(created.id, actual_usd=actual)
        assert rec is not None
        assert rec.status == "reconciled"
        assert rec.actual_usd == actual

    # Pricier models reserve strictly more than cheaper / local models
    assert reserved_by_model["claude-opus-4"] > reserved_by_model["gpt-4o"]
    assert reserved_by_model["gpt-4o"] > reserved_by_model["qwen2.5-coder:14b"]
    # Higher max_revisions produces higher conservative reservation for cloud models
    low_rev = estimate_max_run_cost_usd(provider="openai", model="gpt-4o", max_revisions=0)
    high_rev = estimate_max_run_cost_usd(provider="openai", model="gpt-4o", max_revisions=5)
    assert high_rev > low_rev


async def test_budget_concurrent_requests_cannot_overspend() -> None:
    ledger = _AtomicInMemoryBudgetLedger()
    repo = _FakeRunRepo()
    service = _make_service(ledger, repo, budget_usd=100.0, default_estimated_cost_usd=40.0)

    # 5 concurrent $40 runs competing for $100 budget -> exactly 2 succeed, 3 rejected!
    outcomes = await asyncio.gather(
        *(
            service.create_run(
                RunCreate(namespace="support", input_payload={"message": f"req-{i}"}),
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
    service = _make_service(ledger, repo, budget_usd=50.0, default_estimated_cost_usd=20.0)

    # 1. Retried request with same Idempotency-Key reserves ONLY ONCE
    first = await service.create_run(
        RunCreate(namespace="support", input_payload={"message": "retry-me"}),
        idempotency_key="idem-budget-1",
        tenant_id="acme",
    )
    second = await service.create_run(
        RunCreate(namespace="support", input_payload={"message": "retry-me"}),
        idempotency_key="idem-budget-1",
        tenant_id="acme",
    )
    assert first.id == second.id
    assert len(ledger.rows) == 1

    # 2. Expired reservation frees budget automatically
    ledger.rows[first.id].expires_at = datetime.now(UTC) - timedelta(seconds=1)
    service_40 = _make_service(ledger, repo, budget_usd=50.0, default_estimated_cost_usd=40.0)
    fresh = await service_40.create_run(
        RunCreate(namespace="support", input_payload={"message": "after-expiry"}),
        tenant_id="acme",
    )
    assert fresh.id in ledger.rows
    assert ledger.rows[first.id].status == "released"

    # 3. Actual cost exceeding estimate ($48 actual > $40 estimated) is recorded accurately
    await ledger.reconcile_run(fresh.id, actual_usd=48.0)
    service_5 = _make_service(ledger, repo, budget_usd=50.0, default_estimated_cost_usd=5.0)
    with pytest.raises(RateLimitExceededError, match="would be exceeded"):
        await service_5.create_run(
            RunCreate(namespace="support", input_payload={"message": "would-push-to-53"}),
            tenant_id="acme",
        )


def test_settings_unused_sanity() -> None:
    # Sanity: Fernet & SecretStr import guard for Settings in test module
    s = Settings(_env_file=None, encryption_key=SecretStr(Fernet.generate_key().decode()))  # type: ignore[call-arg]
    assert s.default_estimated_run_cost_usd > 0
