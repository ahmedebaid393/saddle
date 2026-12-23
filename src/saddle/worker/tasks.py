import logging
import uuid
from typing import Any

from arq.connections import RedisSettings
from redis.asyncio import Redis

from saddle.config import get_settings
from saddle.db.session import async_session_factory
from saddle.repositories.providers import ProviderRepository
from saddle.repositories.runs import RunRepository
from saddle.worker.events import RedisEventBus, RunEventPublisher
from saddle.worker.executor import BaselineRunExecutor

logger = logging.getLogger(__name__)


async def startup(ctx: dict[str, Any]) -> None:
    settings = get_settings()
    ctx["settings"] = settings
    ctx["session_factory"] = async_session_factory
    ctx["redis_pubsub"] = Redis.from_url(settings.redis_url, decode_responses=True)
    logger.info("Saddle ARQ worker started")


async def shutdown(ctx: dict[str, Any]) -> None:
    redis_client: Redis | None = ctx.get("redis_pubsub")
    if redis_client is not None:
        await redis_client.aclose()
    logger.info("Saddle ARQ worker shut down")


async def execute_governance_run(ctx: dict[str, Any], run_id: str) -> dict[str, Any]:
    parsed_run_id = uuid.UUID(run_id)
    settings = ctx["settings"]
    session_factory = ctx["session_factory"]
    redis_client: Redis | None = ctx.get("redis_pubsub")
    bus = RedisEventBus(redis_client) if redis_client is not None else None

    async with session_factory() as session:
        run_repo = RunRepository(session)
        provider_repo = ProviderRepository(session)
        publisher = RunEventPublisher(store=run_repo, bus=bus)

        executor_factory = ctx.get("executor_factory")
        if executor_factory is not None:
            executor = executor_factory(
                run_repo=run_repo,
                provider_repo=provider_repo,
                publisher=publisher,
                settings=settings,
            )
        else:
            executor = BaselineRunExecutor(
                run_store=run_repo,
                provider_store=provider_repo,
                publisher=publisher,
                settings=settings,
            )

        updated = await executor.execute(parsed_run_id)
        return {"run_id": str(updated.id), "status": updated.status, "verdict": updated.verdict}


class WorkerSettings:
    """ARQ worker entrypoint: `uv run arq saddle.worker.WorkerSettings`."""

    functions = [execute_governance_run]
    on_startup = startup
    on_shutdown = shutdown
    redis_settings = RedisSettings.from_dsn(get_settings().redis_url)
    max_jobs = 10
    job_timeout = 300
    keep_result = 3600
