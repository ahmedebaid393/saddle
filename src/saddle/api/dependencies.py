from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from saddle.config import Settings, get_settings
from saddle.db.session import get_db
from saddle.repositories.providers import ProviderRepository
from saddle.repositories.runs import RunRepository
from saddle.services.health import HealthService
from saddle.services.providers import ProviderService
from saddle.services.runs import RunService
from saddle.services.streaming import RedisEventSubscriber, RunStreamService
from saddle.worker.queue import ArqJobQueue, JobQueue


def get_job_queue(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
) -> JobQueue:
    queue: JobQueue | None = getattr(request.app.state, "job_queue", None)
    if queue is None:
        queue = ArqJobQueue(settings.redis_url)
        request.app.state.job_queue = queue
    return queue


def get_provider_repository(db: Annotated[AsyncSession, Depends(get_db)]) -> ProviderRepository:
    return ProviderRepository(db)


def get_run_repository(db: Annotated[AsyncSession, Depends(get_db)]) -> RunRepository:
    return RunRepository(db)


def get_health_service(
    db: Annotated[AsyncSession, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> HealthService:
    return HealthService(db=db, settings=settings)


def get_provider_service(
    repo: Annotated[ProviderRepository, Depends(get_provider_repository)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> ProviderService:
    return ProviderService(repo=repo, settings=settings)


def get_run_service(
    run_repo: Annotated[RunRepository, Depends(get_run_repository)],
    provider_repo: Annotated[ProviderRepository, Depends(get_provider_repository)],
    job_queue: Annotated[JobQueue, Depends(get_job_queue)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> RunService:
    return RunService(
        run_repo=run_repo,
        provider_repo=provider_repo,
        job_queue=job_queue,
        max_revisions=settings.max_revisions,
    )


def get_run_stream_service(
    run_repo: Annotated[RunRepository, Depends(get_run_repository)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> RunStreamService:
    return RunStreamService(
        run_reader=run_repo,
        subscriber=RedisEventSubscriber(settings.redis_url),
    )
