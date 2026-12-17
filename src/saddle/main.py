from fastapi import FastAPI

from saddle.api.health import router as health_router
from saddle.api.providers import router as providers_router
from saddle.api.runs import router as runs_router
from saddle.config import get_settings


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title=settings.app_name, debug=settings.debug)

    app.include_router(health_router)
    app.include_router(providers_router)
    app.include_router(runs_router)

    return app


app = create_app()
