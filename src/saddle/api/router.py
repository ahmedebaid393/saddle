from fastapi import APIRouter

from saddle.api.routes.auth import router as auth_router
from saddle.api.routes.connectors import router as connectors_router
from saddle.api.routes.health import router as health_router
from saddle.api.routes.policies import router as policies_router
from saddle.api.routes.profiles import router as profiles_router
from saddle.api.routes.providers import router as providers_router
from saddle.api.routes.runs import router as runs_router
from saddle.api.routes.ui import router as ui_router

api_router = APIRouter()
api_router.include_router(health_router)
api_router.include_router(ui_router)
api_router.include_router(auth_router)
api_router.include_router(providers_router)
api_router.include_router(profiles_router)
api_router.include_router(connectors_router)
api_router.include_router(policies_router)
api_router.include_router(runs_router)
