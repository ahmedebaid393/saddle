import logging
import time
from typing import Protocol

from redis.asyncio import Redis

from saddle.exceptions import RateLimitExceededError

logger = logging.getLogger(__name__)


class RateLimiter(Protocol):
    async def check_rate_limit(self, *, tenant_id: str, namespace: str, limit_rpm: int) -> None: ...


class RedisRateLimiter:
    """Fixed-minute Redis counter rate limiter (fails open if Redis is temporarily unavailable)."""

    def __init__(self, redis_client: Redis | None) -> None:
        self._redis = redis_client

    async def check_rate_limit(self, *, tenant_id: str, namespace: str, limit_rpm: int) -> None:
        if self._redis is None or limit_rpm <= 0:
            return
        bucket = int(time.time() // 60)
        key = f"saddle:rl:{tenant_id}:{namespace}:{bucket}"
        try:
            count = await self._redis.incr(key)
            if count == 1:
                await self._redis.expire(key, 65)
        except Exception as exc:
            logger.warning("Rate limiter skipped due to Redis error: %s", exc)
            return

        if count > limit_rpm:
            raise RateLimitExceededError(
                f"Rate limit exceeded for tenant '{tenant_id}' namespace '{namespace}' "
                f"({limit_rpm} req/min)"
            )
