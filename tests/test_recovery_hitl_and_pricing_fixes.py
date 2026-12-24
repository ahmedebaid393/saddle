import asyncio
import uuid
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr

from saddle.config import Settings
from saddle.db.models import GovernanceRun, RunEvent
from saddle.exceptions import ConflictError
from saddle.llm.metrics import (
    CONSERVATIVE_UNKNOWN_CLOUD_PRICING,
    UNKNOWN_MODEL_PRICING_FALLBACKS_TOTAL,
    estimate_cost_usd,
    run_agent_tracked,
)
from saddle.worker import LangGraphRunExecutor, RunEventPublisher


def _settings(**overrides: Any) -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        encryption_key=SecretStr(Fernet.generate_key().decode()),
        **overrides,
    )


# ---------------------------------------------------------------------------
# Issue 1: Queued run at retry exhaustion is marked failed (never stranded)
# ---------------------------------------------------------------------------
async def test_queued_run_with_exhausted_recovery_attempts_fails_explicitly() -> None:
    now = datetime.now(UTC)
    run = GovernanceRun(
        id=uuid.uuid4(),
        tenant_id="acme",
        namespace="support",
        input_payload={"message": "hi"},
        status="queued",
        revision_count=0,
        execution_attempts=3,
        side_effect_in_progress=False,
        created_at=now,
        updated_at=now,
    )
    events: list[RunEvent] = []

    class _ExhaustedStore:
        async def get_by_id(self, _rid: uuid.UUID, **_kw: Any) -> GovernanceRun:
            return run

        async def get_by_id_internal(self, _rid: uuid.UUID) -> GovernanceRun:
            return run

        async def claim_for_execution(self, _rid: uuid.UUID, **_kw: Any) -> None:
            return None

        async def update_run(self, _rid: uuid.UUID, **kwargs: Any) -> GovernanceRun:
            for k, v in kwargs.items():
                if v is not None:
                    setattr(run, k, v)
            return run

        async def append_event(
            self,
            run_id: uuid.UUID,
            *,
            event_type: str,
            payload: dict[str, Any],
            node_name: str | None = None,
        ) -> RunEvent:
            ev = RunEvent(
                id=len(events) + 1,
                run_id=run_id,
                event_type=event_type,
                node_name=node_name,
                payload=payload,
                created_at=datetime.now(UTC),
            )
            events.append(ev)
            return ev

    store = _ExhaustedStore()
    executor = LangGraphRunExecutor(
        run_store=store,  # type: ignore[arg-type]
        provider_store=object(),  # type: ignore[arg-type]
        publisher=RunEventPublisher(store=store),  # type: ignore[arg-type]
        settings=_settings(worker_max_execution_attempts=3),
    )

    out = await executor.execute(run.id)
    assert out.status == "failed"
    assert any(e.event_type == "run.failed" for e in events)
    assert "recovery attempts" in str(run.final_output)


# ---------------------------------------------------------------------------
# Issue 4: Unknown cloud model fallback pricing & metric/log observability
# ---------------------------------------------------------------------------
def test_estimate_cost_usd_uses_conservative_fallback_for_unknown_cloud_models(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # 1. Known cloud model without provider-reported cost
    known_cost = estimate_cost_usd("openai", "gpt-4o-mini", 1_000_000, 1_000_000)
    assert known_cost == round(0.15 + 0.60, 6)

    # 2. Unknown cloud model without provider-reported cost -> conservative fallback + metric + log
    before = UNKNOWN_MODEL_PRICING_FALLBACKS_TOTAL.labels(
        provider="openai", model="gpt-99-unlisted"
    )._value.get()
    with caplog.at_level("WARNING"):
        unknown_cost = estimate_cost_usd("openai", "gpt-99-unlisted", 1_000_000, 1_000_000)
    expected_fallback = round(
        CONSERVATIVE_UNKNOWN_CLOUD_PRICING.input_per_1m_usd
        + CONSERVATIVE_UNKNOWN_CLOUD_PRICING.output_per_1m_usd,
        6,
    )
    assert unknown_cost == expected_fallback
    assert unknown_cost > 0
    assert (
        UNKNOWN_MODEL_PRICING_FALLBACKS_TOTAL.labels(
            provider="openai", model="gpt-99-unlisted"
        )._value.get()
        == before + 1
    )
    assert any("conservative fallback" in r.getMessage() for r in caplog.records)

    # 3. Local Ollama and test providers remain zero-cost
    assert estimate_cost_usd("ollama", "qwen2.5-coder:14b", 50_000, 10_000) == 0.0
    assert estimate_cost_usd("test", "synthetic-stub", 50_000, 10_000) == 0.0


async def test_run_agent_tracked_uses_provider_cost_when_reported_else_fallback() -> None:
    class _AgentWithCost:
        async def run(self, _p: str, **_kw: Any) -> Any:
            return SimpleNamespace(
                output="ok",
                usage=SimpleNamespace(
                    input_tokens=1_000,
                    output_tokens=500,
                    total_tokens=1_500,
                    requests=1,
                    cost=0.123456,
                ),
            )

    class _AgentWithoutCost:
        async def run(self, _p: str, **_kw: Any) -> Any:
            return SimpleNamespace(
                output="ok",
                usage=SimpleNamespace(
                    input_tokens=10_000,
                    output_tokens=2_000,
                    total_tokens=12_000,
                    requests=1,
                    cost=None,
                ),
            )

    r_reported = await run_agent_tracked(
        _AgentWithCost(),  # type: ignore[arg-type]
        "hi",
        provider="anthropic",
        model_name="claude-unknown-x",
    )
    assert r_reported.metrics.estimated_cost_usd == 0.123456

    r_fallback = await run_agent_tracked(
        _AgentWithoutCost(),  # type: ignore[arg-type]
        "hi",
        provider="gemini",
        model_name="gemini-unknown-x",
    )
    assert r_fallback.metrics.estimated_cost_usd > 0.0


# ---------------------------------------------------------------------------
# Issue 5: Heartbeat renewal must fail closed & clean up tasks
# ---------------------------------------------------------------------------
def _make_heartbeat_executor(renew_lease_fn: Any, *, lease_ttl: int = 3) -> LangGraphRunExecutor:
    class _Store:
        async def get_by_id(self, _rid: uuid.UUID) -> None:
            return None

        async def update_run(self, _rid: uuid.UUID, **_kw: Any) -> None:
            return None

        async def renew_lease(self, run_id: uuid.UUID, **kw: Any) -> bool:
            return await renew_lease_fn(run_id, **kw)

        async def mark_side_effect_in_progress(self, _rid: uuid.UUID, **_kw: Any) -> bool:
            return True

    return LangGraphRunExecutor(
        run_store=_Store(),  # type: ignore[arg-type]
        provider_store=object(),  # type: ignore[arg-type]
        publisher=RunEventPublisher(store=_Store()),  # type: ignore[arg-type]
        settings=_settings(worker_lease_ttl_seconds=lease_ttl, budget_reservation_ttl_seconds=3),
        worker_id="worker-a",
    )


async def test_heartbeat_fails_closed_on_repeated_db_exceptions() -> None:
    calls = 0
    work_cancelled = False

    async def _always_fail(_rid: uuid.UUID, **_kw: Any) -> bool:
        nonlocal calls
        calls += 1
        raise RuntimeError("db connection lost")

    async def _slow_work() -> dict[str, Any]:
        nonlocal work_cancelled
        try:
            await asyncio.sleep(10.0)
            return {"final_status": "completed"}
        except asyncio.CancelledError:
            work_cancelled = True
            raise

    executor = _make_heartbeat_executor(_always_fail, lease_ttl=3)
    with pytest.raises(ConflictError, match="failed closed"):
        await executor._run_with_heartbeat(uuid.uuid4(), _slow_work())

    assert calls == 2
    assert work_cancelled is True


async def test_heartbeat_recovers_after_single_transient_error_within_safe_window() -> None:
    calls = 0

    async def _flaky_once(_rid: uuid.UUID, **_kw: Any) -> bool:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("transient blip")
        return True

    async def _work() -> dict[str, Any]:
        await asyncio.sleep(2.3)
        return {"final_status": "completed"}

    executor = _make_heartbeat_executor(_flaky_once, lease_ttl=3)
    result = await executor._run_with_heartbeat(uuid.uuid4(), _work())
    assert result == {"final_status": "completed"}
    assert calls >= 2


async def test_heartbeat_cancels_when_competing_worker_replaces_lease() -> None:
    work_cancelled = False

    async def _replaced(_rid: uuid.UUID, **_kw: Any) -> bool:
        return False

    async def _slow_work() -> dict[str, Any]:
        nonlocal work_cancelled
        try:
            await asyncio.sleep(10.0)
            return {"final_status": "completed"}
        except asyncio.CancelledError:
            work_cancelled = True
            raise

    executor = _make_heartbeat_executor(_replaced, lease_ttl=3)
    with pytest.raises(ConflictError, match="replaced by another worker"):
        await executor._run_with_heartbeat(uuid.uuid4(), _slow_work())

    assert work_cancelled is True


async def test_heartbeat_cleans_up_tasks_on_external_cancellation() -> None:
    work_cancelled = False

    async def _healthy(_rid: uuid.UUID, **_kw: Any) -> bool:
        return True

    async def _slow_work() -> dict[str, Any]:
        nonlocal work_cancelled
        try:
            await asyncio.sleep(10.0)
            return {"final_status": "completed"}
        except asyncio.CancelledError:
            work_cancelled = True
            raise

    executor = _make_heartbeat_executor(_healthy, lease_ttl=3)
    task = asyncio.create_task(executor._run_with_heartbeat(uuid.uuid4(), _slow_work()))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert work_cancelled is True


async def test_heartbeat_normal_renewal_succeeds() -> None:
    renewals = 0

    async def _healthy(_rid: uuid.UUID, **_kw: Any) -> bool:
        nonlocal renewals
        renewals += 1
        return True

    async def _work() -> dict[str, Any]:
        await asyncio.sleep(1.3)
        return {"final_status": "completed"}

    executor = _make_heartbeat_executor(_healthy, lease_ttl=3)
    result = await executor._run_with_heartbeat(uuid.uuid4(), _work())
    assert result == {"final_status": "completed"}
    assert renewals >= 1


async def test_side_effect_blocked_when_lease_lost_event_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    side_effect_db_called = False
    captured_hook: Any = None

    class _TrackingStore:
        async def get_by_id(self, _rid: uuid.UUID) -> None:
            return None

        async def update_run(self, _rid: uuid.UUID, **_kw: Any) -> None:
            return None

        async def mark_side_effect_in_progress(self, _rid: uuid.UUID, **_kw: Any) -> bool:
            nonlocal side_effect_db_called
            side_effect_db_called = True
            return True

    def _capture_graph(deps: Any, **_kw: Any) -> object:
        nonlocal captured_hook
        captured_hook = deps.on_side_effect_start
        return object()

    monkeypatch.setattr("saddle.worker.executor.build_governance_graph", _capture_graph)
    store = _TrackingStore()
    executor = LangGraphRunExecutor(
        run_store=store,  # type: ignore[arg-type]
        provider_store=object(),  # type: ignore[arg-type]
        publisher=RunEventPublisher(store=store),  # type: ignore[arg-type]
        settings=_settings(),
        worker_id="worker-a",
    )
    lost_event = asyncio.Event()
    lost_event.set()
    executor._build_graph(
        run_id=uuid.uuid4(),
        draft_model=object(),  # type: ignore[arg-type]
        judge_model=object(),  # type: ignore[arg-type]
        provider_label="test",
        model_name="test",
        lease_lost_event=lost_event,
    )
    assert captured_hook is not None
    with pytest.raises(ConflictError, match="lease ownership lost"):
        await captured_hook()
    assert side_effect_db_called is False
