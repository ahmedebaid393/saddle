from typing import Annotated

from fastapi import APIRouter, Depends, Response, status

from saddle.api.dependencies import get_health_service
from saddle.schemas.health import HealthResponse
from saddle.services.health import HealthService

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health_check(
    response: Response,
    service: Annotated[HealthService, Depends(get_health_service)],
) -> HealthResponse:
    result = await service.check_health()
    if result.status == "degraded":
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return result
