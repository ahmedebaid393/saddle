from fastapi import FastAPI

from saddle.api.exception_handlers import register_exception_handlers
from saddle.api.router import api_router
from saddle.config import get_settings


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title=settings.app_name, debug=settings.debug)

    register_exception_handlers(app)
    app.include_router(api_router)

    return app


app = create_app()
