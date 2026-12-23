from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from redis.asyncio import Redis

from saddle.api.exception_handlers import register_exception_handlers
from saddle.api.router import api_router
from saddle.config import get_settings
from saddle.infra.aws import AWSClientAdapter
from saddle.logging import configure_logging
from saddle.observability import register_observability
from saddle.worker.queue import ArqJobQueue


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    aws = AWSClientAdapter(settings)
    encryption_key = await aws.get_encryption_key_with_fallback(
        settings.encryption_key.get_secret_value()
    )
    redis_client = Redis.from_url(settings.redis_url, decode_responses=True)
    job_queue = ArqJobQueue(settings.redis_url)

    app.state.encryption_key = encryption_key
    app.state.redis_client = redis_client
    app.state.job_queue = job_queue
    try:
        yield
    finally:
        await job_queue.close()
        await redis_client.aclose()


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)
    app = FastAPI(title=settings.app_name, debug=settings.debug, lifespan=lifespan)

    register_exception_handlers(app)
    register_observability(app, otlp_endpoint=settings.otel_exporter_otlp_endpoint)
    app.include_router(api_router)

    return app


app = create_app()
