import json
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime

import httpx

from saddle.api.dependencies import get_run_stream_service
from saddle.db.models import GovernanceRun, RunEvent
from saddle.main import create_app
from saddle.services.streaming import RunStreamService


class _FakeStreamRunReader:
    def __init__(self, run: GovernanceRun, events: list[RunEvent]) -> None:
        self._run = run
        self._events = events

    async def get_by_id(
        self, run_id: uuid.UUID, *, tenant_id: str = "default", fresh: bool = False
    ) -> GovernanceRun | None:
        del tenant_id, fresh
        return self._run if run_id == self._run.id else None

    async def list_events_after(self, run_id: uuid.UUID, after_id: int = 0) -> list[RunEvent]:
        if run_id != self._run.id:
            return []
        return [e for e in self._events if e.id > after_id]


class _FakeSubscriber:
    def __init__(self, messages: list[dict[str, object]]) -> None:
        self._messages = messages

    @asynccontextmanager
    async def subscribe(self, _channel: str) -> AsyncIterator[AsyncIterator[str]]:
        async def _iter() -> AsyncIterator[str]:
            for msg in self._messages:
                yield json.dumps(msg)

        yield _iter()


async def test_sse_replays_persisted_events_with_last_event_id_and_deduplicates_live() -> None:
    run_id = uuid.uuid4()
    now = datetime.now(UTC)
    run = GovernanceRun(
        id=run_id,
        namespace="support",
        input_payload={"message": "hi"},
        status="running",
        revision_count=0,
        created_at=now,
        updated_at=now,
    )
    persisted = [
        RunEvent(id=1, run_id=run_id, event_type="run.queued", payload={}, created_at=now),
        RunEvent(id=2, run_id=run_id, event_type="run.started", payload={}, created_at=now),
    ]
    live = [
        # Duplicate of id=2 published during replay window -> must be skipped
        {"id": 2, "run_id": str(run_id), "event_type": "run.started", "payload": {}},
        {"id": 3, "run_id": str(run_id), "event_type": "node.completed", "payload": {}},
        {"id": 4, "run_id": str(run_id), "event_type": "run.completed", "payload": {}},
    ]

    service = RunStreamService(
        run_reader=_FakeStreamRunReader(run, persisted),
        subscriber=_FakeSubscriber(live),
    )

    frames = [frame async for frame in service.stream(run_id, last_event_id=1, tenant_id="default")]
    assert len(frames) == 3
    assert "id: 2\nevent: run.started\n" in frames[0]
    assert "id: 3\nevent: node.completed\n" in frames[1]
    assert "id: 4\nevent: run.completed\n" in frames[2]


async def test_sse_http_endpoint_streams_terminal_replay() -> None:
    run_id = uuid.uuid4()
    now = datetime.now(UTC)
    run = GovernanceRun(
        id=run_id,
        namespace="eng-ops",
        input_payload={"message": "toggle"},
        status="waiting_approval",
        revision_count=0,
        created_at=now,
        updated_at=now,
    )
    events = [
        RunEvent(id=10, run_id=run_id, event_type="run.queued", payload={}, created_at=now),
        RunEvent(
            id=11,
            run_id=run_id,
            event_type="run.waiting_approval",
            node_name="hitl_gate",
            payload={"risk_score": 0.8},
            created_at=now,
        ),
    ]

    app = create_app()
    app.dependency_overrides[get_run_stream_service] = lambda: RunStreamService(
        run_reader=_FakeStreamRunReader(run, events),
        subscriber=_FakeSubscriber([]),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get(
            f"/runs/{run_id}/stream",
            headers={"Last-Event-ID": "10"},
        )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "id: 11" in response.text
    assert "event: run.waiting_approval" in response.text
    assert "id: 10" not in response.text
