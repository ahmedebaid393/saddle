import uuid
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr

from saddle.config import Settings
from saddle.db.models import GovernanceRun, RunEvent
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
