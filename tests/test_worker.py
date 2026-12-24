import json
import uuid
from datetime import UTC, datetime
from typing import Any

import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr
from pydantic_ai.models.test import TestModel

from saddle.config import Settings
from saddle.db.models import GovernanceRun, ProviderConfig, RunEvent
from saddle.schemas.runs import RunCreate
from saddle.services.runs import RunService
from saddle.worker import (
    BaselineRunExecutor,
    RunEventPublisher,
    run_events_channel,
)


class _InMemoryRunRepo:
    def __init__(self) -> None:
        self.runs: dict[uuid.UUID, GovernanceRun] = {}
        self.events: list[RunEvent] = []
        self._event_seq = 0

    async def get_by_id(
        self, run_id: uuid.UUID, *, tenant_id: str | None = None, fresh: bool = False
    ) -> GovernanceRun | None:
        del tenant_id, fresh
        return self.runs.get(run_id)

    async def get_by_idempotency_key(
        self, idempotency_key: str, *, tenant_id: str = "default"
    ) -> GovernanceRun | None:
        del tenant_id
        for run in self.runs.values():
            if run.idempotency_key == idempotency_key:
                return run
        return None

    async def create_with_event(
        self,
        run: GovernanceRun,
        *,
        event_type: str,
        event_payload: dict[str, Any],
        node_name: str | None = None,
    ) -> GovernanceRun:
        now = datetime.now(UTC)
        run.id = run.id or uuid.uuid4()
        run.revision_count = run.revision_count or 0
        run.created_at = now
        run.updated_at = now
        self.runs[run.id] = run
        await self.append_event(
            run.id, event_type=event_type, payload=event_payload, node_name=node_name
        )
        return run

    async def append_event(
        self,
        run_id: uuid.UUID,
        *,
        event_type: str,
        payload: dict[str, Any],
        node_name: str | None = None,
    ) -> RunEvent:
        self._event_seq += 1
        event = RunEvent(
            id=self._event_seq,
            run_id=run_id,
            event_type=event_type,
            node_name=node_name,
            payload=payload,
            created_at=datetime.now(UTC),
        )
        self.events.append(event)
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
        run = self.runs[run_id]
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
        run.updated_at = datetime.now(UTC)
        return run

    async def list_events(self, run_id: uuid.UUID) -> list[RunEvent]:
        return [e for e in self.events if e.run_id == run_id]


class _InMemoryProviderRepo:
    async def get_by_id(
        self, provider_id: uuid.UUID, *, tenant_id: str | None = None
    ) -> ProviderConfig | None:
        del provider_id, tenant_id
        return None

    async def get_default(self, *, tenant_id: str = "default") -> ProviderConfig | None:
        del tenant_id
        return None


class _FakeJobQueue:
    def __init__(self) -> None:
        self.enqueued_runs: list[uuid.UUID] = []
        self.enqueued_resumes: list[tuple[uuid.UUID, uuid.UUID]] = []

    async def enqueue_run(self, run_id: uuid.UUID) -> None:
        self.enqueued_runs.append(run_id)

    async def enqueue_resume(self, run_id: uuid.UUID, decision_id: uuid.UUID) -> None:
        self.enqueued_resumes.append((run_id, decision_id))

    async def close(self) -> None:
        return None


class _FakeEventBus:
    def __init__(self) -> None:
        self.published: list[tuple[str, dict[str, Any]]] = []

    async def publish(self, channel: str, message: str) -> None:
        self.published.append((channel, json.loads(message)))


def _make_settings() -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        encryption_key=SecretStr(Fernet.generate_key().decode()),
    )


async def test_run_service_enqueues_once_with_idempotency_key() -> None:
    run_repo = _InMemoryRunRepo()
    queue = _FakeJobQueue()
    service = RunService(
        run_repo=run_repo,  # type: ignore[arg-type]
        provider_repo=_InMemoryProviderRepo(),  # type: ignore[arg-type]
        job_queue=queue,
    )

    payload = RunCreate(namespace="support", input_payload={"message": "Refund order #42"})
    first = await service.create_run(payload, idempotency_key="req-123")
    second = await service.create_run(payload, idempotency_key="req-123")

    assert first.id == second.id
    assert queue.enqueued_runs == [first.id]


async def test_baseline_executor_updates_status_and_publishes_events() -> None:
    run_repo = _InMemoryRunRepo()
    bus = _FakeEventBus()
    publisher = RunEventPublisher(store=run_repo, bus=bus)

    run = GovernanceRun(
        namespace="support",
        input_payload={"message": "Check order #99"},
        status="queued",
    )
    created = await run_repo.create_with_event(
        run, event_type="run.queued", event_payload={"namespace": "support"}
    )

    draft_model = TestModel(
        custom_output_args={
            "draft_response": "Order #99 is shipped.",
            "proposed_tool_calls": [],
            "reasoning": "Read-only status inquiry.",
        }
    )
    judge_model = TestModel(
        custom_output_args={
            "verdict": "allow",
            "risk_score": 0.05,
            "grounding_score": 0.95,
            "rationale": "Read-only status inquiry.",
            "policy_violations": [],
        }
    )
    executor = BaselineRunExecutor(
        run_store=run_repo,
        provider_store=_InMemoryProviderRepo(),
        publisher=publisher,
        settings=_make_settings(),
        draft_model_override=draft_model,
        judge_model_override=judge_model,
    )

    completed = await executor.execute(created.id)

    assert completed.status == "completed"
    assert completed.verdict == "allow"
    assert completed.risk_score == pytest.approx(0.05)
    assert completed.token_usage is not None
    assert completed.token_usage["total_tokens"] > 0
    assert completed.latency_ms is not None

    event_types = [e.event_type for e in await run_repo.list_events(created.id)]
    assert event_types[0] == "run.queued"
    assert event_types[1] == "run.started"
    assert event_types[-1] == "run.completed"
    assert all(ch == run_events_channel(created.id) for ch, _ in bus.published)


async def test_baseline_executor_marks_failed_on_error() -> None:
    run_repo = _InMemoryRunRepo()
    bus = _FakeEventBus()
    publisher = RunEventPublisher(store=run_repo, bus=bus)

    created = await run_repo.create_with_event(
        GovernanceRun(
            namespace="support",
            provider_config_id=uuid.uuid4(),
            input_payload={"message": "Trigger missing provider"},
            status="queued",
        ),
        event_type="run.queued",
        event_payload={"namespace": "support"},
    )

    executor = BaselineRunExecutor(
        run_store=run_repo,
        provider_store=_InMemoryProviderRepo(),
        publisher=publisher,
        settings=_make_settings(),
    )

    with pytest.raises(Exception, match="not found"):
        await executor.execute(created.id)

    failed = await run_repo.get_by_id(created.id)
    assert failed is not None
    assert failed.status == "failed"
    assert "not found" in str(failed.final_output)
    assert [e.event_type for e in await run_repo.list_events(created.id)][-1] == "run.failed"
