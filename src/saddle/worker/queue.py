import asyncio
import uuid
from typing import Protocol

from arq import create_pool
from arq.connections import ArqRedis, RedisSettings


def run_events_channel(run_id: uuid.UUID) -> str:
    return f"saddle:run:{run_id}:events"


class JobQueue(Protocol):
    """Async job queue contract decoupling API services from ARQ/Redis (DIP)."""

    async def enqueue_run(self, run_id: uuid.UUID) -> None: ...

    async def enqueue_resume(self, run_id: uuid.UUID, decision_id: uuid.UUID) -> None: ...

    async def close(self) -> None: ...


class ArqJobQueue:
    """ARQ-backed job queue with lazy pool initialization and idempotent job IDs."""

    def __init__(self, redis_url: str) -> None:
        self._redis_settings = RedisSettings.from_dsn(redis_url)
        self._pool: ArqRedis | None = None
        self._lock = asyncio.Lock()

    async def _get_pool(self) -> ArqRedis:
        if self._pool is not None:
            return self._pool
        async with self._lock:
            if self._pool is None:
                self._pool = await create_pool(self._redis_settings)
            return self._pool

    async def enqueue_run(self, run_id: uuid.UUID) -> None:
        pool = await self._get_pool()
        await pool.enqueue_job(
            "execute_governance_run",
            str(run_id),
            _job_id=f"run:{run_id}",
        )

    async def enqueue_resume(self, run_id: uuid.UUID, decision_id: uuid.UUID) -> None:
        pool = await self._get_pool()
        await pool.enqueue_job(
            "resume_governance_run",
            str(run_id),
            str(decision_id),
            _job_id=f"resume:{run_id}:{decision_id}",
        )

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.aclose()
            self._pool = None
