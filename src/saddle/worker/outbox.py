import logging
from typing import Protocol

from saddle.db.models import OutboxJob
from saddle.worker.queue import JobQueue

logger = logging.getLogger(__name__)


class OutboxStore(Protocol):
    async def list_pending_outbox(self, *, limit: int = 50) -> list[OutboxJob]: ...

    async def mark_outbox_dispatched(self, job_id: object) -> None: ...

    async def mark_outbox_failed(self, job_id: object, error: str) -> None: ...


class OutboxDispatcher:
    """Idempotently dispatches committed transactional outbox jobs to the ARQ queue."""

    def __init__(self, store: OutboxStore, queue: JobQueue) -> None:
        self._store = store
        self._queue = queue

    async def dispatch_pending(self, *, limit: int = 50) -> tuple[int, int]:
        """Attempt to enqueue pending outbox jobs. Returns `(dispatched, failed)` counts."""
        jobs = await self._store.list_pending_outbox(limit=limit)
        dispatched = 0
        failed = 0
        for job in jobs:
            try:
                if job.job_type == "execute_run":
                    await self._queue.enqueue_run(job.run_id)
                elif job.job_type == "resume_run" and job.decision_id is not None:
                    await self._queue.enqueue_resume(job.run_id, job.decision_id)
                else:
                    raise ValueError(f"Invalid outbox job type={job.job_type!r}")
                await self._store.mark_outbox_dispatched(job.id)
                dispatched += 1
            except Exception as exc:
                logger.warning(
                    "Outbox dispatch failed for job=%s type=%s run=%s: %s",
                    job.id,
                    job.job_type,
                    job.run_id,
                    exc,
                )
                await self._store.mark_outbox_failed(job.id, str(exc))
                failed += 1
        return dispatched, failed
