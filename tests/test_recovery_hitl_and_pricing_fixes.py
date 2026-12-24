import asyncio
import time
import uuid
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from cryptography.fernet import Fernet
from langgraph.checkpoint.memory import MemorySaver
from pydantic import SecretStr
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from saddle.config import Settings
from saddle.db.models import GovernanceRun, HumanDecision, RunEvent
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


async def test_heartbeat_times_out_when_renewal_never_returns() -> None:
    work_cancelled = False
    hang_forever = asyncio.Event()

    async def _stalled_renew(_rid: uuid.UUID, **_kw: Any) -> bool:
        await hang_forever.wait()
        return True

    async def _slow_work() -> dict[str, Any]:
        nonlocal work_cancelled
        try:
            await asyncio.sleep(10.0)
            return {"final_status": "completed"}
        except asyncio.CancelledError:
            work_cancelled = True
            raise

    executor = _make_heartbeat_executor(_stalled_renew, lease_ttl=1)
    started = time.monotonic()
    with pytest.raises(ConflictError, match="timed out"):
        await executor._run_with_heartbeat(uuid.uuid4(), _slow_work())
    elapsed = time.monotonic() - started

    assert work_cancelled is True
    # Must abort well before the full 1.0s lease TTL (safe window = 2/3s).
    assert elapsed < 0.95


async def test_heartbeat_aborts_when_renewal_exceeds_remaining_lease_window() -> None:
    work_cancelled = False

    async def _too_slow_renew(_rid: uuid.UUID, **_kw: Any) -> bool:
        await asyncio.sleep(2.0)
        return True

    async def _slow_work() -> dict[str, Any]:
        nonlocal work_cancelled
        try:
            await asyncio.sleep(10.0)
            return {"final_status": "completed"}
        except asyncio.CancelledError:
            work_cancelled = True
            raise

    executor = _make_heartbeat_executor(_too_slow_renew, lease_ttl=1)
    started = time.monotonic()
    with pytest.raises(ConflictError, match="timed out"):
        await executor._run_with_heartbeat(uuid.uuid4(), _slow_work())
    elapsed = time.monotonic() - started

    assert work_cancelled is True
    assert elapsed < 0.95


async def test_execute_aborts_before_graph_start_when_lease_already_expired(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
    graph_invoked = False

    class _ExpiredBeforeGraphStore:
        async def get_by_id_internal(self, _rid: uuid.UUID) -> GovernanceRun:
            return run

        async def claim_for_execution(self, _rid: uuid.UUID, **_kw: Any) -> GovernanceRun:
            run.status = "running"
            run.lease_owner = "worker-a"
            run.lease_expires_at = datetime.now(UTC) - timedelta(seconds=1)
            return run

        async def renew_lease(self, _rid: uuid.UUID, **_kw: Any) -> bool:
            return False

        async def update_run(self, _rid: uuid.UUID, **_kw: Any) -> GovernanceRun:
            return run

        async def append_event(self, _rid: uuid.UUID, **_kw: Any) -> RunEvent:
            return RunEvent(
                id=1,
                run_id=_rid,
                event_type="run.started",
                node_name="worker",
                payload={},
                created_at=datetime.now(UTC),
            )

    class _FakeGraph:
        async def aget_state(self, _cfg: Any) -> None:
            return None

        async def ainvoke(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            nonlocal graph_invoked
            graph_invoked = True
            return {"final_status": "completed"}

    monkeypatch.setattr(
        "saddle.worker.executor.build_governance_graph", lambda *_a, **_kw: _FakeGraph()
    )
    store = _ExpiredBeforeGraphStore()
    executor = LangGraphRunExecutor(
        run_store=store,  # type: ignore[arg-type]
        provider_store=object(),  # type: ignore[arg-type]
        publisher=RunEventPublisher(store=store),  # type: ignore[arg-type]
        settings=_settings(worker_lease_ttl_seconds=1),
        draft_model_override=object(),  # type: ignore[arg-type]
        judge_model_override=object(),  # type: ignore[arg-type]
        worker_id="worker-a",
    )

    with pytest.raises(ConflictError, match="before graph start"):
        await executor.execute(run.id)
    assert graph_invoked is False


# ---------------------------------------------------------------------------
# Issue 1: Bind HITL decisions to exact graph interrupt across crash recovery
# ---------------------------------------------------------------------------
async def test_revise_crash_before_waiting_persistence_does_not_reapply_to_next_interrupt() -> None:
    now = datetime.now(UTC)
    run = GovernanceRun(
        id=uuid.uuid4(),
        tenant_id="acme",
        namespace="support",
        input_payload={"message": "Refund $120 for order ORD-1001"},
        status="queued",
        revision_count=0,
        execution_attempts=0,
        side_effect_in_progress=False,
        created_at=now,
        updated_at=now,
    )
    decisions: dict[uuid.UUID, HumanDecision] = {}
    events: list[RunEvent] = []
    crash_next_persist = False

    class _InterruptAwareStore:
        async def get_by_id_internal(self, _rid: uuid.UUID) -> GovernanceRun:
            return run

        async def claim_for_execution(
            self, _rid: uuid.UUID, *, worker_id: str = "w", **_kw: Any
        ) -> GovernanceRun | None:
            if run.status != "queued":
                return None
            run.status = "running"
            run.lease_owner = worker_id
            run.lease_expires_at = datetime.now(UTC) + timedelta(seconds=180)
            return run

        async def claim_decision_for_resume(
            self,
            _rid: uuid.UUID,
            decision_id: uuid.UUID,
            *,
            worker_id: str = "w",
            **_kw: Any,
        ) -> HumanDecision | None:
            dec = decisions.get(decision_id)
            if dec is None:
                return None
            if (
                dec.interrupt_id is not None
                and run.current_interrupt_id is not None
                and dec.interrupt_id != run.current_interrupt_id
            ):
                return None
            if dec.consumed_at is None:
                dec.consumed_at = datetime.now(UTC)
            run.status = "running"
            run.pending_decision_id = dec.id
            run.lease_owner = worker_id
            run.lease_expires_at = datetime.now(UTC) + timedelta(seconds=180)
            return dec

        async def renew_lease(self, _rid: uuid.UUID, *, worker_id: str, **_kw: Any) -> bool:
            return (
                run.status == "running"
                and run.lease_owner == worker_id
                and run.lease_expires_at is not None
                and run.lease_expires_at > datetime.now(UTC)
            )

        async def update_run(self, _rid: uuid.UUID, **kwargs: Any) -> GovernanceRun:
            nonlocal crash_next_persist
            if crash_next_persist:
                crash_next_persist = False
                raise ConflictError("Simulated worker crash right before DB persistence")
            expected = kwargs.pop("expected_lease_owner", None)
            clear_lease = kwargs.pop("clear_lease", False)
            if expected is not None and run.lease_owner != expected:
                raise ConflictError("Lease lost")
            for k, v in kwargs.items():
                if v is not None or k == "current_interrupt_id":
                    setattr(run, k, v)
            if clear_lease:
                run.lease_owner = None
                run.lease_expires_at = None
                run.pending_decision_id = None
                run.side_effect_in_progress = False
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

    draft_calls = 0

    def _draft_fn(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal draft_calls
        draft_calls += 1
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args={
                        "draft_response": f"Draft v{draft_calls} for refund",
                        "proposed_tool_calls": [],
                        "reasoning": "Needs approval",
                    },
                )
            ]
        )

    def _judge_fn(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args={
                        "verdict": "needs_review",
                        "risk_score": 0.75,
                        "grounding_score": 0.9,
                        "policy_violations": ["refund_over_50"],
                        "rationale": "Requires supervisor approval",
                    },
                )
            ]
        )

    checkpointer = MemorySaver()
    store = _InterruptAwareStore()
    worker_1 = LangGraphRunExecutor(
        run_store=store,  # type: ignore[arg-type]
        provider_store=object(),  # type: ignore[arg-type]
        publisher=RunEventPublisher(store=store),  # type: ignore[arg-type]
        settings=_settings(worker_lease_ttl_seconds=60),
        checkpointer=checkpointer,
        draft_model_override=FunctionModel(_draft_fn),
        judge_model_override=FunctionModel(_judge_fn),
        worker_id="worker-1",
    )

    # 1. Initial execution pauses at Interrupt #1 (revision_count=0)
    await worker_1.execute(run.id)
    assert run.status == "waiting_approval"
    assert run.revision_count == 0
    interrupt_1_id = run.current_interrupt_id
    assert interrupt_1_id is not None
    assert draft_calls == 1

    # 2. Submit a `revise` decision bound to Interrupt #1
    revise_dec = HumanDecision(
        id=uuid.uuid4(),
        run_id=run.id,
        reviewer="alice",
        action="revise",
        feedback="Clarify 30-day policy",
        interrupt_id=interrupt_1_id,
        created_at=datetime.now(UTC),
    )
    decisions[revise_dec.id] = revise_dec
    run.status = "queued"

    # 3. Worker 1 resumes the graph (advancing checkpoint to Interrupt #2, revision_count=1)
    #    and crashes right before persisting the new `waiting_approval` DB state!
    crash_next_persist = True
    with pytest.raises(ConflictError, match="Simulated worker crash"):
        await worker_1.resume(
            run.id,
            action="revise",
            reviewer="alice",
            feedback="Clarify 30-day policy",
            decision_id=revise_dec.id,
            expected_interrupt_id=interrupt_1_id,
        )
    assert draft_calls == 2
    assert run.status == "running"
    assert run.pending_decision_id == revise_dec.id
    assert run.current_interrupt_id == interrupt_1_id

    # Simulate lease expiry so Worker 2 can recover
    run.lease_expires_at = datetime.now(UTC) - timedelta(seconds=5)

    # 4. Worker 2 recovers the crashed resume job using the original `revise_dec`
    worker_2 = LangGraphRunExecutor(
        run_store=store,  # type: ignore[arg-type]
        provider_store=object(),  # type: ignore[arg-type]
        publisher=RunEventPublisher(store=store),  # type: ignore[arg-type]
        settings=_settings(worker_lease_ttl_seconds=60),
        checkpointer=checkpointer,
        draft_model_override=FunctionModel(_draft_fn),
        judge_model_override=FunctionModel(_judge_fn),
        worker_id="worker-2",
    )
    recovered = await worker_2.resume(
        run.id,
        action="revise",
        reviewer="alice",
        feedback="Clarify 30-day policy",
        decision_id=revise_dec.id,
        expected_interrupt_id=interrupt_1_id,
    )

    # Previous `revise` decision MUST NOT be applied to Interrupt #2!
    assert draft_calls == 2  # Graph was NOT re-invoked!
    assert recovered.status == "waiting_approval"
    assert recovered.revision_count == 1  # Stayed at 1 (not revised again to 2!)
    assert recovered.current_interrupt_id is not None
    assert recovered.current_interrupt_id != interrupt_1_id
    assert recovered.pending_decision_id is None

    # 5. A new `approve` decision bound to Interrupt #2 completes cleanly
    approve_dec = HumanDecision(
        id=uuid.uuid4(),
        run_id=run.id,
        reviewer="bob",
        action="approve",
        feedback="Approved after revision",
        interrupt_id=recovered.current_interrupt_id,
        created_at=datetime.now(UTC),
    )
    decisions[approve_dec.id] = approve_dec
    run.status = "queued"

    final = await worker_2.resume(
        run.id,
        action="approve",
        reviewer="bob",
        feedback="Approved after revision",
        decision_id=approve_dec.id,
        expected_interrupt_id=approve_dec.interrupt_id,
    )
    assert final.status == "completed"
    assert final.verdict == "allow"
    assert final.current_interrupt_id is None


# ---------------------------------------------------------------------------
# Durable SSE Delivery (keepalive DB catch-up, dedup, terminal closure)
# ---------------------------------------------------------------------------
async def test_sse_keepalive_recovers_missed_pubsub_events_and_closes_on_terminal() -> None:
    from contextlib import asynccontextmanager

    from saddle.services.streaming import RunStreamService

    run_id = uuid.uuid4()
    now = datetime.now(UTC)
    run = GovernanceRun(
        id=run_id,
        tenant_id="acme",
        namespace="support",
        input_payload={"message": "hi"},
        status="running",
        revision_count=0,
        created_at=now,
        updated_at=now,
    )
    stored_events = [
        RunEvent(id=1, run_id=run_id, event_type="run.queued", payload={}, created_at=now),
    ]

    class _FakeReader:
        async def get_by_id(self, _rid: uuid.UUID, **_kw: Any) -> GovernanceRun:
            return run

        async def list_events_after(self, _rid: uuid.UUID, after_id: int = 0) -> list[RunEvent]:
            return [e for e in stored_events if e.id > after_id]

    class _MissedPubSubSubscriber:
        @asynccontextmanager
        async def subscribe(self, _channel: str) -> Any:
            async def _gen() -> Any:
                # Simulate missed Pub/Sub: events persisted to DB while subscriber only ticks
                stored_events.append(
                    RunEvent(
                        id=2,
                        run_id=run_id,
                        event_type="node.completed",
                        node_name="draft",
                        payload={},
                        created_at=now,
                    )
                )
                stored_events.append(
                    RunEvent(
                        id=3,
                        run_id=run_id,
                        event_type="run.failed",
                        node_name="lease_reaper",
                        payload={"error": "expired"},
                        created_at=now,
                    )
                )
                run.status = "failed"
                yield ""  # keepalive tick triggers DB catch-up & terminal closure
                yield ""  # must never be reached

            yield _gen()

    service = RunStreamService(
        run_reader=_FakeReader(),  # type: ignore[arg-type]
        subscriber=_MissedPubSubSubscriber(),  # type: ignore[arg-type]
    )
    frames = [frame async for frame in service.stream(run_id, last_event_id=0, tenant_id="acme")]
    assert len(frames) == 3
    assert "id: 1\nevent: run.queued" in frames[0]
    assert "id: 2\nevent: node.completed" in frames[1]
    assert "id: 3\nevent: run.failed" in frames[2]


async def test_sse_keepalive_deduplicates_pubsub_and_replayed_events() -> None:
    import json
    from contextlib import asynccontextmanager

    from saddle.services.streaming import RunStreamService
    from saddle.worker.events import serialize_run_event

    run_id = uuid.uuid4()
    now = datetime.now(UTC)
    run = GovernanceRun(
        id=run_id,
        tenant_id="acme",
        namespace="support",
        input_payload={"message": "hi"},
        status="running",
        revision_count=0,
        created_at=now,
        updated_at=now,
    )
    ev1 = RunEvent(id=1, run_id=run_id, event_type="run.queued", payload={}, created_at=now)
    ev2 = RunEvent(id=2, run_id=run_id, event_type="node.started", payload={}, created_at=now)
    ev3 = RunEvent(id=3, run_id=run_id, event_type="run.completed", payload={}, created_at=now)
    stored_events = [ev1]

    class _FakeReader:
        async def get_by_id(self, _rid: uuid.UUID, **_kw: Any) -> GovernanceRun:
            return run

        async def list_events_after(self, _rid: uuid.UUID, after_id: int = 0) -> list[RunEvent]:
            return [e for e in stored_events if e.id > after_id]

    class _DupSubscriber:
        @asynccontextmanager
        async def subscribe(self, _channel: str) -> Any:
            async def _gen() -> Any:
                # ev2 persisted before keepalive, then ALSO arrives late via Pub/Sub
                stored_events.append(ev2)
                yield ""  # keepalive emits ev2 from DB
                yield json.dumps(serialize_run_event(ev2))  # duplicate Pub/Sub -> must skip
                stored_events.append(ev3)
                run.status = "completed"
                yield json.dumps(serialize_run_event(ev3))  # terminal -> emits once & closes

            yield _gen()

    service = RunStreamService(
        run_reader=_FakeReader(),  # type: ignore[arg-type]
        subscriber=_DupSubscriber(),  # type: ignore[arg-type]
    )
    frames = [frame async for frame in service.stream(run_id, last_event_id=0, tenant_id="acme")]
    event_frames = [f for f in frames if not f.startswith(": keepalive")]
    assert len(event_frames) == 3
    assert "id: 1\n" in event_frames[0]
    assert "id: 2\n" in event_frames[1]
    assert "id: 3\n" in event_frames[2]


async def test_sse_keepalive_closes_when_run_status_becomes_terminal_without_terminal_event() -> (
    None
):
    from contextlib import asynccontextmanager

    from saddle.services.streaming import RunStreamService

    run_id = uuid.uuid4()
    now = datetime.now(UTC)
    run = GovernanceRun(
        id=run_id,
        tenant_id="acme",
        namespace="support",
        input_payload={"message": "hi"},
        status="running",
        revision_count=0,
        created_at=now,
        updated_at=now,
    )

    class _FakeReader:
        async def get_by_id(self, _rid: uuid.UUID, **_kw: Any) -> GovernanceRun:
            return run

        async def list_events_after(self, _rid: uuid.UUID, after_id: int = 0) -> list[RunEvent]:
            return []

    class _StatusOnlySubscriber:
        @asynccontextmanager
        async def subscribe(self, _channel: str) -> Any:
            async def _gen() -> Any:
                run.status = "failed"
                yield ""  # keepalive re-checks fresh status and closes stream

            yield _gen()

    service = RunStreamService(
        run_reader=_FakeReader(),  # type: ignore[arg-type]
        subscriber=_StatusOnlySubscriber(),  # type: ignore[arg-type]
    )
    frames = [frame async for frame in service.stream(run_id, last_event_id=0, tenant_id="acme")]
    assert frames == []


# ---------------------------------------------------------------------------
# Stale worker exception handling / lease fencing in execute() and resume()
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["execute", "resume"])
async def test_stale_worker_exception_does_not_release_budget_or_emit_failed(
    mode: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime.now(UTC)
    run = GovernanceRun(
        id=uuid.uuid4(),
        tenant_id="acme",
        namespace="support",
        input_payload={"message": "hi"},
        status="queued",
        revision_count=0,
        execution_attempts=0,
        side_effect_in_progress=False,
        created_at=now,
        updated_at=now,
    )
    dec_id = uuid.uuid4()
    events: list[RunEvent] = []
    published: list[tuple[str, str]] = []
    budget_released = False

    class _BudgetSpy:
        async def renew_reservation(self, _rid: uuid.UUID, **_kw: Any) -> None:
            return None

        async def ensure_active_reservation(self, _rid: uuid.UUID, **_kw: Any) -> None:
            return None

        async def release_run(self, _rid: uuid.UUID) -> None:
            nonlocal budget_released
            budget_released = True

    class _RecordingBus:
        async def publish(self, channel: str, message: str) -> None:
            published.append((channel, message))

    class _LeaseLostDuringWorkStore:
        async def get_by_id_internal(self, _rid: uuid.UUID) -> GovernanceRun:
            return run

        async def claim_for_execution(self, _rid: uuid.UUID, **_kw: Any) -> GovernanceRun:
            run.status = "running"
            run.lease_owner = "stale-worker"
            run.lease_expires_at = datetime.now(UTC) + timedelta(seconds=60)
            return run

        async def claim_decision_for_resume(
            self, _rid: uuid.UUID, _did: uuid.UUID, **_kw: Any
        ) -> HumanDecision:
            run.status = "running"
            run.lease_owner = "stale-worker"
            run.lease_expires_at = datetime.now(UTC) + timedelta(seconds=60)
            return HumanDecision(
                id=dec_id,
                run_id=run.id,
                reviewer="alice",
                action="approve",
                interrupt_id="int-1",
                created_at=now,
            )

        async def renew_lease(self, _rid: uuid.UUID, **_kw: Any) -> bool:
            return True

        async def update_run(self, _rid: uuid.UUID, **kwargs: Any) -> GovernanceRun:
            expected = kwargs.get("expected_lease_owner")
            if expected is not None and run.lease_owner != expected:
                raise ConflictError("Lease now owned by winning-worker")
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

    class _FailingGraphAfterOwnershipLoss:
        async def aget_state(self, _cfg: Any) -> None:
            return None

        async def ainvoke(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            # Winning worker replaces lease before stale worker hits a non-ConflictError
            run.lease_owner = "winning-worker"
            raise RuntimeError("transient provider 502")

    monkeypatch.setattr(
        "saddle.worker.executor.build_governance_graph",
        lambda *_a, **_kw: _FailingGraphAfterOwnershipLoss(),
    )
    store = _LeaseLostDuringWorkStore()
    executor = LangGraphRunExecutor(
        run_store=store,  # type: ignore[arg-type]
        provider_store=object(),  # type: ignore[arg-type]
        publisher=RunEventPublisher(store=store, bus=_RecordingBus()),  # type: ignore[arg-type]
        settings=_settings(worker_lease_ttl_seconds=60),
        draft_model_override=object(),  # type: ignore[arg-type]
        judge_model_override=object(),  # type: ignore[arg-type]
        budget_ledger=_BudgetSpy(),  # type: ignore[arg-type]
        worker_id="stale-worker",
    )

    with pytest.raises(ConflictError):
        if mode == "execute":
            await executor.execute(run.id)
        else:
            await executor.resume(
                run.id,
                action="approve",
                reviewer="alice",
                decision_id=dec_id,
                expected_interrupt_id="int-1",
            )

    # Winning worker's state, lease, and budget MUST be completely untouched!
    assert run.status == "running"
    assert run.lease_owner == "winning-worker"
    assert budget_released is False
    assert not any(e.event_type == "run.failed" for e in events)
    assert not any('"run.failed"' in msg for _, msg in published)


async def test_active_owner_exception_still_fails_releases_budget_and_emits_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime.now(UTC)
    run = GovernanceRun(
        id=uuid.uuid4(),
        tenant_id="acme",
        namespace="support",
        input_payload={"message": "hi"},
        status="queued",
        revision_count=0,
        execution_attempts=0,
        side_effect_in_progress=False,
        created_at=now,
        updated_at=now,
    )
    events: list[RunEvent] = []
    budget_released = False

    class _BudgetSpy:
        async def renew_reservation(self, _rid: uuid.UUID, **_kw: Any) -> None:
            return None

        async def release_run(self, _rid: uuid.UUID) -> None:
            nonlocal budget_released
            budget_released = True

    class _OwnedStore:
        async def get_by_id_internal(self, _rid: uuid.UUID) -> GovernanceRun:
            return run

        async def claim_for_execution(self, _rid: uuid.UUID, **_kw: Any) -> GovernanceRun:
            run.status = "running"
            run.lease_owner = "active-worker"
            run.lease_expires_at = datetime.now(UTC) + timedelta(seconds=60)
            return run

        async def renew_lease(self, _rid: uuid.UUID, **_kw: Any) -> bool:
            return True

        async def update_run(self, _rid: uuid.UUID, **kwargs: Any) -> GovernanceRun:
            if kwargs.get("status") is not None:
                run.status = kwargs["status"]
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

    class _BoomGraph:
        async def aget_state(self, _cfg: Any) -> None:
            return None

        async def ainvoke(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            raise RuntimeError("hard crash while still owner")

    monkeypatch.setattr(
        "saddle.worker.executor.build_governance_graph", lambda *_a, **_kw: _BoomGraph()
    )
    store = _OwnedStore()
    executor = LangGraphRunExecutor(
        run_store=store,  # type: ignore[arg-type]
        provider_store=object(),  # type: ignore[arg-type]
        publisher=RunEventPublisher(store=store),  # type: ignore[arg-type]
        settings=_settings(worker_lease_ttl_seconds=60),
        draft_model_override=object(),  # type: ignore[arg-type]
        judge_model_override=object(),  # type: ignore[arg-type]
        budget_ledger=_BudgetSpy(),  # type: ignore[arg-type]
        worker_id="active-worker",
    )

    with pytest.raises(RuntimeError, match="hard crash while still owner"):
        await executor.execute(run.id)

    assert run.status == "failed"
    assert budget_released is True
    assert any(e.event_type == "run.failed" for e in events)


async def test_sse_live_pubsub_drains_missed_persisted_events_in_order_without_duplicates() -> None:
    """Missed Pub/Sub event followed by newer live (non-terminal & terminal) Pub/Sub events."""
    import json
    from contextlib import asynccontextmanager

    from saddle.services.streaming import RunStreamService
    from saddle.worker.events import serialize_run_event

    run_id = uuid.uuid4()
    now = datetime.now(UTC)
    run = GovernanceRun(
        id=run_id,
        tenant_id="acme",
        namespace="support",
        input_payload={"message": "hi"},
        status="running",
        revision_count=0,
        created_at=now,
        updated_at=now,
    )
    ev1 = RunEvent(id=1, run_id=run_id, event_type="run.queued", payload={}, created_at=now)
    ev2 = RunEvent(id=2, run_id=run_id, event_type="node.started", payload={}, created_at=now)
    ev3 = RunEvent(id=3, run_id=run_id, event_type="node.completed", payload={}, created_at=now)
    ev4 = RunEvent(id=4, run_id=run_id, event_type="node.started", payload={}, created_at=now)
    ev5 = RunEvent(id=5, run_id=run_id, event_type="run.completed", payload={}, created_at=now)
    stored_events = [ev1]

    class _FakeReader:
        async def get_by_id(self, _rid: uuid.UUID, **_kw: Any) -> GovernanceRun:
            return run

        async def list_events_after(self, _rid: uuid.UUID, after_id: int = 0) -> list[RunEvent]:
            return [e for e in stored_events if e.id > after_id]

    class _GapSubscriber:
        @asynccontextmanager
        async def subscribe(self, _channel: str) -> Any:
            async def _gen() -> Any:
                # Scenario 1: ev2 missed Pub/Sub, ev3 arrives live -> must emit 2 then 3
                stored_events.extend([ev2, ev3])
                yield json.dumps(serialize_run_event(ev3))
                # Scenario 3: ev2 arrives late via Pub/Sub -> must be deduplicated!
                yield json.dumps(serialize_run_event(ev2))
                # Scenario 2: ev4 missed Pub/Sub, terminal ev5 arrives live -> must emit 4 then 5
                stored_events.extend([ev4, ev5])
                run.status = "completed"
                yield json.dumps(serialize_run_event(ev5))

            yield _gen()

    service = RunStreamService(
        run_reader=_FakeReader(),  # type: ignore[arg-type]
        subscriber=_GapSubscriber(),  # type: ignore[arg-type]
    )
    frames = [frame async for frame in service.stream(run_id, last_event_id=0, tenant_id="acme")]
    ids = [int(f.splitlines()[0].split(": ")[1]) for f in frames]
    assert ids == [1, 2, 3, 4, 5]
    assert "event: run.completed" in frames[-1]
