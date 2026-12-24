import json
import uuid
from typing import Any, Protocol

from redis.asyncio import Redis

from saddle.db.models import RunEvent
from saddle.worker.queue import run_events_channel


class EventStore(Protocol):
    """Persistence contract for durable run events."""

    async def append_event(
        self,
        run_id: uuid.UUID,
        *,
        event_type: str,
        payload: dict[str, Any],
        node_name: str | None = None,
    ) -> RunEvent: ...


class EventBus(Protocol):
    """Live pub/sub transport contract for streaming run events (DIP)."""

    async def publish(self, channel: str, message: str) -> None: ...


class RedisEventBus:
    def __init__(self, redis_client: Redis) -> None:
        self._redis = redis_client

    async def publish(self, channel: str, message: str) -> None:
        await self._redis.publish(channel, message)


def serialize_run_event(event: RunEvent) -> dict[str, Any]:
    return {
        "id": event.id,
        "run_id": str(event.run_id),
        "event_type": event.event_type,
        "node_name": event.node_name,
        "payload": event.payload,
        "created_at": event.created_at.isoformat() if event.created_at else None,
    }


class RunEventPublisher:
    """Persists each event durably to Postgres first, then broadcasts live to Redis Pub/Sub."""

    def __init__(self, store: EventStore, bus: EventBus | None = None) -> None:
        self._store = store
        self._bus = bus

    async def publish_existing(self, event: RunEvent) -> None:
        """Broadcast an already-persisted RunEvent to the live event bus without re-inserting."""
        if self._bus is not None:
            serialized = json.dumps(serialize_run_event(event))
            await self._bus.publish(run_events_channel(event.run_id), serialized)

    async def emit(
        self,
        run_id: uuid.UUID,
        *,
        event_type: str,
        payload: dict[str, Any] | None = None,
        node_name: str | None = None,
    ) -> RunEvent:
        event = await self._store.append_event(
            run_id,
            event_type=event_type,
            payload=payload or {},
            node_name=node_name,
        )
        await self.publish_existing(event)
        return event
