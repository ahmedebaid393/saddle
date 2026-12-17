from typing import Annotated, Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from saddle.config import Settings, get_settings

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    status: Literal["ok"]
    app_name: str
    environment: str


@router.get("/health", response_model=HealthResponse)
async def health_check(settings: Annotated[Settings, Depends(get_settings)]) -> HealthResponse:
    return HealthResponse(status="ok", app_name=settings.app_name, environment=settings.environment)
