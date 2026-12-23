from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from saddle.api.exception_handlers import register_exception_handlers
from saddle.api.router import api_router
from saddle.config import get_settings
from saddle.logging import configure_logging
from saddle.worker.queue import ArqJobQueue


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    job_queue = ArqJobQueue(settings.redis_url)
    app.state.job_queue = job_queue
    try:
        yield
    finally:
        await job_queue.close()


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)
    app = FastAPI(title=settings.app_name, debug=settings.debug, lifespan=lifespan)

    register_exception_handlers(app)
    app.include_router(api_router)

    return app


app = create_app()
