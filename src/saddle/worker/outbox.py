import logging
from typing import Protocol

from prometheus_client import Counter, Gauge

from saddle.db.models import OutboxJob
from saddle.worker.queue import JobQueue

logger = logging.getLogger(__name__)

OUTBOX_EVENTS_TOTAL = Counter(
    "saddle_outbox_events_total",
    "Transactional outbox dispatch outcomes",
    ["job_type", "outcome"],
)
OUTBOX_PENDING_GAUGE = Gauge(
    "saddle_outbox_pending",
    "Number of currently pending transactional outbox jobs",
)


class OutboxStore(Protocol):
    async def list_pending_outbox(self, *, limit: int = 50) -> list[OutboxJob]: ...

    async def mark_outbox_dispatched(self, job_id: object) -> None: ...

    async def mark_outbox_failed(self, job_id: object, error: str) -> str | None: ...


class OutboxDispatcher:
    """Idempotently dispatches committed transactional outbox jobs to the ARQ queue."""

    def __init__(
        self,
        store: OutboxStore,
        queue: JobQueue,
        *,
        base_backoff_seconds: int = 5,
        max_backoff_seconds: int = 300,
    ) -> None:
        self._store = store
        self._queue = queue
        self._base_backoff_seconds = base_backoff_seconds
        self._max_backoff_seconds = max_backoff_seconds

    async def dispatch_pending(self, *, limit: int = 50) -> tuple[int, int]:
        """Attempt to enqueue due pending outbox jobs. Returns `(dispatched, failed)` counts."""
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
                OUTBOX_EVENTS_TOTAL.labels(job_type=job.job_type, outcome="dispatched").inc()
                dispatched += 1
            except Exception as exc:
                logger.warning(
                    "Outbox dispatch failed for job=%s type=%s run=%s attempt=%s: %s",
                    job.id,
                    job.job_type,
                    job.run_id,
                    int(job.attempts or 0) + 1,
                    exc,
                )
                try:
                    outcome = await self._store.mark_outbox_failed(
                        job.id,
                        str(exc),
                        base_backoff_seconds=self._base_backoff_seconds,
                        max_backoff_seconds=self._max_backoff_seconds,
                    )
                except TypeError:
                    outcome = await self._store.mark_outbox_failed(job.id, str(exc))
                metric_outcome = "failed" if outcome == "failed" else "retried"
                OUTBOX_EVENTS_TOTAL.labels(job_type=job.job_type, outcome=metric_outcome).inc()
                failed += 1

        count_fn = getattr(self._store, "count_pending_outbox", None)
        if count_fn is not None:
            try:
                OUTBOX_PENDING_GAUGE.set(await count_fn())
            except Exception:
                logger.debug("Could not update saddle_outbox_pending gauge", exc_info=True)

        return dispatched, failed
