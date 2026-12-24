import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Protocol

from redis.asyncio import Redis

from saddle.db.models import GovernanceRun, RunEvent
from saddle.exceptions import NotFoundError
from saddle.worker.events import serialize_run_event
from saddle.worker.queue import run_events_channel

TERMINAL_RUN_STATUSES: frozenset[str] = frozenset(
    {"completed", "blocked", "failed", "waiting_approval"}
)
TERMINAL_EVENT_TYPES: frozenset[str] = frozenset(
    {"run.completed", "run.blocked", "run.failed", "run.waiting_approval"}
)


class StreamRunReader(Protocol):
    async def get_by_id(self, run_id: uuid.UUID) -> GovernanceRun | None: ...

    async def list_events_after(self, run_id: uuid.UUID, after_id: int = 0) -> list[RunEvent]: ...


class EventSubscriber(Protocol):
    """Pub/Sub subscription contract for live SSE tailing (DIP)."""

    @asynccontextmanager
    def subscribe(self, channel: str) -> AsyncIterator[AsyncIterator[str]]: ...


class RedisEventSubscriber:
    def __init__(self, redis_url: str, *, poll_timeout_seconds: float = 15.0) -> None:
        self._redis_url = redis_url
        self._poll_timeout = poll_timeout_seconds

    @asynccontextmanager
    async def subscribe(self, channel: str) -> AsyncIterator[AsyncIterator[str]]:
        client = Redis.from_url(self._redis_url, decode_responses=True)
        pubsub = client.pubsub()
        await pubsub.subscribe(channel)

        async def _messages() -> AsyncIterator[str]:
            while True:
                msg = await pubsub.get_message(
                    ignore_subscribe_messages=True,
                    timeout=self._poll_timeout,
                )
                if msg is None:
                    yield ""  # Signals keepalive tick
                    continue
                if msg.get("type") == "message":
                    yield str(msg["data"])

        try:
            yield _messages()
        finally:
            await pubsub.unsubscribe(channel)
            await pubsub.aclose()
            await client.aclose()


def format_sse_frame(event_data: dict[str, Any]) -> str:
    event_id = event_data.get("id", "")
    event_type = event_data.get("event_type", "message")
    payload = json.dumps(event_data, ensure_ascii=False)
    return f"id: {event_id}\nevent: {event_type}\ndata: {payload}\n\n"


class RunStreamService:
    """Streams persisted Postgres events (`Last-Event-ID`) followed by live Redis Pub/Sub events.

    Subscribes to Redis *before* replaying Postgres rows and deduplicates by monotonic `event.id`
    so events published during the replay window are neither missed nor duplicated.
    """

    def __init__(self, run_reader: StreamRunReader, subscriber: EventSubscriber) -> None:
        self._run_reader = run_reader
        self._subscriber = subscriber

    async def ensure_run_exists(
        self,
        run_id: uuid.UUID,
        *,
        tenant_id: str,
    ) -> GovernanceRun:
        run = await self._run_reader.get_by_id(run_id, tenant_id=tenant_id)  # type: ignore[call-arg]
        if run is None:
            raise NotFoundError("Governance run not found")
        return run

    async def stream(
        self,
        run_id: uuid.UUID,
        *,
        last_event_id: int = 0,
        tenant_id: str,
    ) -> AsyncIterator[str]:
        run = await self.ensure_run_exists(run_id, tenant_id=tenant_id)
        channel = run_events_channel(run_id)

        if run.status in TERMINAL_RUN_STATUSES:
            replayed = await self._run_reader.list_events_after(run_id, after_id=last_event_id)
            for event in replayed:
                yield format_sse_frame(serialize_run_event(event))
            return

        async with self._subscriber.subscribe(channel) as live_messages:
            replayed = await self._run_reader.list_events_after(run_id, after_id=last_event_id)
            last_sent_id = last_event_id

            for event in replayed:
                serialized = serialize_run_event(event)
                last_sent_id = max(last_sent_id, int(event.id))
                yield format_sse_frame(serialized)

            # Re-check run status using a fresh DB read (bypassing SQLAlchemy identity map cache).
            # Only close if the run is currently paused/done (historical waiting_approval from
            # Pass 1 must not close a resumed Pass 2 stream).
            refreshed = await self._run_reader.get_by_id(
                run_id,
                tenant_id=tenant_id,  # type: ignore[call-arg]
                fresh=True,
            )
            if refreshed is not None and refreshed.status in TERMINAL_RUN_STATUSES:
                tail = await self._run_reader.list_events_after(run_id, after_id=last_sent_id)
                for event in tail:
                    yield format_sse_frame(serialize_run_event(event))
                return

            async for raw in live_messages:
                if not raw:
                    missed = await self._run_reader.list_events_after(run_id, after_id=last_sent_id)
                    for event in missed:
                        event_id = int(event.id)
                        if event_id <= last_sent_id:
                            continue
                        last_sent_id = event_id
                        serialized = serialize_run_event(event)
                        yield format_sse_frame(serialized)
                        if serialized.get("event_type") in TERMINAL_EVENT_TYPES:
                            return

                    refreshed = await self._run_reader.get_by_id(
                        run_id,
                        tenant_id=tenant_id,  # type: ignore[call-arg]
                        fresh=True,
                    )
                    if refreshed is not None and refreshed.status in TERMINAL_RUN_STATUSES:
                        tail = await self._run_reader.list_events_after(
                            run_id, after_id=last_sent_id
                        )
                        for event in tail:
                            event_id = int(event.id)
                            if event_id <= last_sent_id:
                                continue
                            last_sent_id = event_id
                            yield format_sse_frame(serialize_run_event(event))
                        return

                    yield ": keepalive\n\n"
                    await asyncio.sleep(0)
                    continue

                parsed = json.loads(raw)
                incoming_id = int(parsed.get("id", 0))
                if incoming_id <= last_sent_id:
                    continue

                # Drain any newly persisted DB events BEFORE emitting the live Pub/Sub
                # message so missed Pub/Sub events are emitted in ascending ID order and
                # `last_sent_id` never jumps past unemitted persisted events.
                missed = await self._run_reader.list_events_after(run_id, after_id=last_sent_id)
                for event in sorted(missed, key=lambda e: int(e.id)):
                    replayed_id = int(event.id)
                    if replayed_id <= last_sent_id:
                        continue
                    last_sent_id = replayed_id
                    serialized = serialize_run_event(event)
                    yield format_sse_frame(serialized)
                    if serialized.get("event_type") in TERMINAL_EVENT_TYPES:
                        return

                if incoming_id <= last_sent_id:
                    continue

                last_sent_id = incoming_id
                yield format_sse_frame(parsed)
                if parsed.get("event_type") in TERMINAL_EVENT_TYPES:
                    return
