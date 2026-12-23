from typing import Annotated

from fastapi import Depends, Request
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession

from saddle.config import Settings, get_settings
from saddle.db.session import get_db
from saddle.infra.aws import AWSClientAdapter
from saddle.infra.ratelimit import RedisRateLimiter
from saddle.rag import EmbeddingProvider, get_default_embedder
from saddle.repositories.budgets import BudgetReservationRepository
from saddle.repositories.policies import PolicyRepository
from saddle.repositories.profiles import PolicyProfileRepository
from saddle.repositories.providers import ProviderRepository
from saddle.repositories.runs import RunRepository
from saddle.services.health import HealthService
from saddle.services.policies import PolicyService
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


def get_policy_repository(db: Annotated[AsyncSession, Depends(get_db)]) -> PolicyRepository:
    return PolicyRepository(db)


def get_embedder() -> EmbeddingProvider:
    return get_default_embedder()


def get_redis_client(request: Request) -> Redis | None:
    return getattr(request.app.state, "redis_client", None)


def get_master_encryption_key(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
) -> str:
    key: str | None = getattr(request.app.state, "encryption_key", None)
    return key or settings.encryption_key.get_secret_value()


def get_health_service(
    db: Annotated[AsyncSession, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
    redis_client: Annotated[Redis | None, Depends(get_redis_client)],
) -> HealthService:
    return HealthService(db=db, settings=settings, redis_client=redis_client)


def get_provider_service(
    repo: Annotated[ProviderRepository, Depends(get_provider_repository)],
    settings: Annotated[Settings, Depends(get_settings)],
    encryption_key: Annotated[str, Depends(get_master_encryption_key)],
) -> ProviderService:
    return ProviderService(repo=repo, settings=settings, encryption_key=encryption_key)


def get_run_service(
    run_repo: Annotated[RunRepository, Depends(get_run_repository)],
    provider_repo: Annotated[ProviderRepository, Depends(get_provider_repository)],
    job_queue: Annotated[JobQueue, Depends(get_job_queue)],
    settings: Annotated[Settings, Depends(get_settings)],
    db: Annotated[AsyncSession, Depends(get_db)],
    redis_client: Annotated[Redis | None, Depends(get_redis_client)],
) -> RunService:
    return RunService(
        run_repo=run_repo,
        provider_repo=provider_repo,
        job_queue=job_queue,
        max_revisions=settings.max_revisions,
        profile_repo=PolicyProfileRepository(db),
        rate_limiter=RedisRateLimiter(redis_client, failure_mode=settings.rate_limit_failure_mode),
        budget_ledger=BudgetReservationRepository(db),
        default_estimated_cost_usd=settings.default_estimated_run_cost_usd,
        budget_reservation_ttl_seconds=settings.budget_reservation_ttl_seconds,
        budget_abandoned_run_ttl_seconds=settings.budget_abandoned_run_ttl_seconds,
        default_llm_provider=settings.default_llm_provider,
        default_llm_model=settings.default_llm_model,
    )


def get_run_stream_service(
    run_repo: Annotated[RunRepository, Depends(get_run_repository)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> RunStreamService:
    return RunStreamService(
        run_reader=run_repo,
        subscriber=RedisEventSubscriber(settings.redis_url),
    )


def get_policy_service(
    policy_repo: Annotated[PolicyRepository, Depends(get_policy_repository)],
    provider_repo: Annotated[ProviderRepository, Depends(get_provider_repository)],
    embedder: Annotated[EmbeddingProvider, Depends(get_embedder)],
    settings: Annotated[Settings, Depends(get_settings)],
    encryption_key: Annotated[str, Depends(get_master_encryption_key)],
) -> PolicyService:
    return PolicyService(
        policy_repo=policy_repo,
        provider_store=provider_repo,
        embedder=embedder,
        settings=settings,
        aws_adapter=AWSClientAdapter(settings),
        encryption_key=encryption_key,
    )
