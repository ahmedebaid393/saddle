import json
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

import pytest
from cryptography.fernet import Fernet
from langgraph.checkpoint.memory import MemorySaver
from pydantic import SecretStr
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from saddle.config import Settings
from saddle.db.models import GovernanceRun, ProviderConfig, RunEvent
from saddle.services.streaming import RunStreamService
from saddle.worker import LangGraphRunExecutor, RunEventPublisher


class _FakeRunStore:
    def __init__(self) -> None:
        self.runs: dict[uuid.UUID, GovernanceRun] = {}
        self.events: list[RunEvent] = []
        self._seq = 0

    async def get_by_id(
        self, run_id: uuid.UUID, *, tenant_id: str | None = None, fresh: bool = False
    ) -> GovernanceRun | None:
        del tenant_id, fresh
        return self.runs.get(run_id)

    async def append_event(
        self,
        run_id: uuid.UUID,
        *,
        event_type: str,
        payload: dict[str, Any],
        node_name: str | None = None,
    ) -> RunEvent:
        self._seq += 1
        ev = RunEvent(
            id=self._seq,
            run_id=run_id,
            event_type=event_type,
            node_name=node_name,
            payload=payload,
            created_at=datetime.now(UTC),
        )
        self.events.append(ev)
        return ev

    async def update_run(self, run_id: uuid.UUID, **kwargs: Any) -> GovernanceRun:
        run = self.runs[run_id]
        for k, v in kwargs.items():
            if v is not None:
                setattr(run, k, v)
        run.updated_at = datetime.now(UTC)
        return run

    async def list_events_after(self, run_id: uuid.UUID, after_id: int = 0) -> list[RunEvent]:
        return [e for e in self.events if e.run_id == run_id and e.id > after_id]


class _NoopProviderStore:
    async def get_by_id(self, _pid: uuid.UUID) -> ProviderConfig | None:
        return None

    async def get_default(self) -> ProviderConfig | None:
        return None


def _settings() -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        encryption_key=SecretStr(Fernet.generate_key().decode()),
    )


async def test_duplicate_job_delivery_is_idempotent_for_completed_run() -> None:
    store = _FakeRunStore()
    now = datetime.now(UTC)
    run_id = uuid.uuid4()
    store.runs[run_id] = GovernanceRun(
        id=run_id,
        tenant_id="default",
        namespace="support",
        input_payload={"message": "hello"},
        status="completed",
        verdict="allow",
        revision_count=0,
        created_at=now,
        updated_at=now,
    )
    calls = 0

    def fail_if_called(_msgs: list[Any], _info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        raise AssertionError("Duplicate ARQ delivery must not re-invoke LLM on completed run")

    executor = LangGraphRunExecutor(
        run_store=store,
        provider_store=_NoopProviderStore(),
        publisher=RunEventPublisher(store=store),
        settings=_settings(),
        checkpointer=MemorySaver(),
        draft_model_override=FunctionModel(fail_if_called),
        judge_model_override=FunctionModel(fail_if_called),
    )

    result = await executor.execute(run_id)
    assert result.status == "completed"
    assert calls == 0
    assert store.events == []


@pytest.mark.parametrize(
    ("cursor", "expected_ids"),
    [
        (0, [1, 2, 3, 4]),  # Before all events
        (2, [3, 4]),  # Mid-stream cursor
        (3, [4]),  # Right before latest persisted event
        (4, []),  # At latest persisted event
        (99, []),  # Beyond latest persisted event
    ],
)
async def test_sse_reconnect_cursor_positions(cursor: int, expected_ids: list[int]) -> None:
    run_id = uuid.uuid4()
    now = datetime.now(UTC)
    store = _FakeRunStore()
    store.runs[run_id] = GovernanceRun(
        id=run_id,
        tenant_id="default",
        namespace="support",
        input_payload={"message": "hi"},
        status="completed",
        revision_count=0,
        created_at=now,
        updated_at=now,
    )
    for eid in (1, 2, 3, 4):
        store.events.append(
            RunEvent(
                id=eid,
                run_id=run_id,
                event_type="run.completed" if eid == 4 else "node.completed",
                payload={},
                created_at=now,
            )
        )

    class _EmptySub:
        @asynccontextmanager
        async def subscribe(self, _ch: str) -> AsyncIterator[AsyncIterator[str]]:
            async def _it() -> AsyncIterator[str]:
                if False:
                    yield ""

            yield _it()

    stream = RunStreamService(run_reader=store, subscriber=_EmptySub())
    frames = [f async for f in stream.stream(run_id, last_event_id=cursor, tenant_id="default")]
    got_ids = [
        int(line.split(":", 1)[1].strip())
        for f in frames
        for line in f.splitlines()
        if line.startswith("id:")
    ]
    assert got_ids == expected_ids


async def test_sse_uses_fresh_db_read_avoiding_stale_identity_map_status() -> None:
    run_id = uuid.uuid4()
    now = datetime.now(UTC)
    fresh_flags: list[bool] = []

    class _StaleAwareReader:
        def __init__(self) -> None:
            self.calls = 0

        async def get_by_id(
            self, _rid: uuid.UUID, *, tenant_id: str | None = None, fresh: bool = False
        ) -> GovernanceRun:
            del tenant_id
            self.calls += 1
            fresh_flags.append(fresh)
            # First call sees "running"; fresh second call sees transitioned "completed"
            status = "running" if not fresh else "completed"
            return GovernanceRun(
                id=run_id,
                tenant_id="default",
                namespace="support",
                input_payload={"message": "hi"},
                status=status,
                revision_count=0,
                created_at=now,
                updated_at=now,
            )

        async def list_events_after(self, _rid: uuid.UUID, after_id: int = 0) -> list[RunEvent]:
            if after_id == 0:
                return [
                    RunEvent(
                        id=1, run_id=run_id, event_type="run.queued", payload={}, created_at=now
                    )
                ]
            return [
                RunEvent(
                    id=2, run_id=run_id, event_type="run.completed", payload={}, created_at=now
                )
            ]

    class _NeverYieldSub:
        @asynccontextmanager
        async def subscribe(self, _ch: str) -> AsyncIterator[AsyncIterator[str]]:
            async def _it() -> AsyncIterator[str]:
                raise AssertionError("Should exit cleanly after fresh terminal tail replay")
                yield ""

            yield _it()

    stream = RunStreamService(run_reader=_StaleAwareReader(), subscriber=_NeverYieldSub())
    frames = [f async for f in stream.stream(run_id, last_event_id=0, tenant_id="default")]
    assert len(frames) == 2
    assert "event: run.completed" in frames[1]
    assert fresh_flags[-1] is True


async def test_fault_injection_crash_at_risk_judge_recovers_without_rerunning_draft() -> None:
    store = _FakeRunStore()
    now = datetime.now(UTC)
    run_id = uuid.uuid4()
    store.runs[run_id] = GovernanceRun(
        id=run_id,
        tenant_id="default",
        namespace="support",
        input_payload={"message": "Check order ORD-1001"},
        status="queued",
        revision_count=0,
        created_at=now,
        updated_at=now,
    )
    checkpointer = MemorySaver()
    draft_calls = 0
    judge_calls = 0

    def draft_fn(_msgs: list[Any], info: AgentInfo) -> ModelResponse:
        nonlocal draft_calls
        draft_calls += 1
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=info.output_tools[0].name,
                    args={
                        "draft_response": "Order ORD-1001 delivered.",
                        "proposed_tool_calls": [],
                        "reasoning": "Read-only.",
                    },
                )
            ]
        )

    def judge_fn(_msgs: list[Any], info: AgentInfo) -> ModelResponse:
        nonlocal judge_calls
        judge_calls += 1
        if judge_calls == 1:
            raise RuntimeError("SIGKILL simulation in risk_judge")
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=info.output_tools[0].name,
                    args={
                        "verdict": "allow",
                        "risk_score": 0.05,
                        "grounding_score": 0.99,
                        "rationale": "Recovered cleanly.",
                        "policy_violations": [],
                    },
                )
            ]
        )

    executor = LangGraphRunExecutor(
        run_store=store,
        provider_store=_NoopProviderStore(),
        publisher=RunEventPublisher(store=store),
        settings=_settings(),
        checkpointer=checkpointer,
        draft_model_override=FunctionModel(draft_fn),
        judge_model_override=FunctionModel(judge_fn),
    )

    with pytest.raises(RuntimeError, match="SIGKILL simulation"):
        await executor.execute(run_id)
    assert draft_calls == 1

    # Re-execute after simulated crash -> resumes from checkpoint without re-running draft
    recovered = await executor.execute(run_id)
    assert recovered.status == "completed"
    assert draft_calls == 1
    assert judge_calls == 2

    # Third duplicate delivery -> no-op
    dup = await executor.execute(run_id)
    assert dup.status == "completed"
    assert draft_calls == 1
    assert judge_calls == 2


async def test_sse_live_deduplication_zero_gaps_zero_duplicates() -> None:
    run_id = uuid.uuid4()
    now = datetime.now(UTC)
    store = _FakeRunStore()
    store.runs[run_id] = GovernanceRun(
        id=run_id,
        tenant_id="default",
        namespace="support",
        input_payload={"message": "hi"},
        status="running",
        revision_count=0,
        created_at=now,
        updated_at=now,
    )
    for eid in (1, 2):
        store.events.append(
            RunEvent(id=eid, run_id=run_id, event_type="node.completed", payload={}, created_at=now)
        )

    live_msgs = [
        {"id": 1, "run_id": str(run_id), "event_type": "node.completed", "payload": {}},
        {"id": 2, "run_id": str(run_id), "event_type": "node.completed", "payload": {}},
        {"id": 3, "run_id": str(run_id), "event_type": "node.completed", "payload": {}},
        {"id": 3, "run_id": str(run_id), "event_type": "node.completed", "payload": {}},
        {"id": 4, "run_id": str(run_id), "event_type": "run.completed", "payload": {}},
    ]

    class _ReplaySub:
        @asynccontextmanager
        async def subscribe(self, _ch: str) -> AsyncIterator[AsyncIterator[str]]:
            async def _it() -> AsyncIterator[str]:
                for msg in live_msgs:
                    yield json.dumps(msg)

            yield _it()

    stream = RunStreamService(run_reader=store, subscriber=_ReplaySub())
    frames = [f async for f in stream.stream(run_id, last_event_id=0, tenant_id="default")]
    ids = [
        int(line.split(":", 1)[1].strip())
        for f in frames
        for line in f.splitlines()
        if line.startswith("id:")
    ]
    assert ids == [1, 2, 3, 4]
