import redis.asyncio as redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from saddle.config import Settings
from saddle.schemas.health import DependencyStatus, HealthResponse, OverallHealthStatus


class HealthService:
    def __init__(
        self,
        db: AsyncSession,
        settings: Settings,
        *,
        redis_client: redis.Redis | None = None,
    ) -> None:
        self._db = db
        self._settings = settings
        self._redis_client = redis_client

    async def check_db(self) -> DependencyStatus:
        try:
            await self._db.execute(text("SELECT 1"))
            return "ok"
        except Exception:
            return "error"

    async def check_redis(self) -> DependencyStatus:
        if self._redis_client is not None:
            try:
                await self._redis_client.ping()
                return "ok"
            except Exception:
                return "error"

        ephemeral: redis.Redis | None = None
        try:
            ephemeral = redis.from_url(self._settings.redis_url)
            await ephemeral.ping()
            return "ok"
        except Exception:
            return "error"
        finally:
            if ephemeral is not None:
                await ephemeral.aclose()

    async def check_health(self) -> HealthResponse:
        db_status = await self.check_db()
        redis_status = await self.check_redis()
        overall_status: OverallHealthStatus = (
            "degraded" if db_status == "error" or redis_status == "error" else "ok"
        )
        return HealthResponse(
            status=overall_status,
            app_name=self._settings.app_name,
            environment=self._settings.environment,
            database=db_status,
            redis=redis_status,
        )
