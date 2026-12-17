from typing import Annotated, Literal

import redis.asyncio as redis
from fastapi import APIRouter, Depends, Response, status
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from saddle.config import Settings, get_settings
from saddle.db.session import get_db

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    app_name: str
    environment: str

    database: Literal["ok", "error"]
    redis: Literal["ok", "error"]


async def _check_db(db: AsyncSession) -> Literal["ok", "error"]:
    db_status = "ok"
    try:
        await db.execute(text("Select 1"))
    except Exception:
        db_status = "error"
    return db_status


async def _check_redis(redis_url: str) -> Literal["ok", "error"]:
    redis_status = "ok"
    redis_client = None

    try:
        redis_client = redis.from_url(redis_url)
        await redis_client.ping()
    except Exception:
        redis_status = "error"
    finally:
        if redis_client is not None:
            await redis_client.aclose()

    return redis_status


@router.get("/health", response_model=HealthResponse)
async def health_check(
    db: Annotated[AsyncSession, Depends(get_db)],
    response: Response,
    settings: Annotated[Settings, Depends(get_settings)],
) -> HealthResponse:
    db_status = await _check_db(db)
    redis_status = await _check_redis(settings.redis_url)
    overall_status = "ok"

    if db_status == "error" or redis_status == "error":
        overall_status = "degraded"
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return HealthResponse(
        status=overall_status,
        database=db_status,
        redis=redis_status,
        app_name=settings.app_name,
        environment=settings.environment,
    )
