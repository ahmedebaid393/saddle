import logging
import time
from typing import Literal, Protocol

from prometheus_client import Counter
from redis.asyncio import Redis

from saddle.exceptions import RateLimitExceededError

logger = logging.getLogger(__name__)

RateLimitFailureMode = Literal["fail_open", "fail_closed", "local_fallback"]

RATE_LIMIT_ERRORS_TOTAL = Counter(
    "saddle_rate_limit_errors_total",
    "Redis errors encountered by the rate limiter",
    ["failure_mode"],
)


class RateLimiter(Protocol):
    async def check_rate_limit(self, *, tenant_id: str, namespace: str, limit_rpm: int) -> None: ...


class RedisRateLimiter:
    """Fixed-minute Redis rate limiter with explicit configurable Redis-outage policy.

    Supported `failure_mode` values:
      - `local_fallback` (default): enforces bounded in-memory per-minute limits during outage.
      - `fail_closed`: rejects requests (HTTP 429) when Redis is unavailable.
      - `fail_open`: logs & counts the error and allows requests through.
    """

    def __init__(
        self,
        redis_client: Redis | None,
        *,
        failure_mode: RateLimitFailureMode = "local_fallback",
        max_local_keys: int = 4096,
    ) -> None:
        self._redis = redis_client
        self._failure_mode = failure_mode
        self._max_local_keys = max_local_keys
        self._local_buckets: dict[str, int] = {}
        self._last_local_bucket: int = -1

    def _check_local_fallback(self, *, key: str, bucket: int, limit_rpm: int) -> None:
        if bucket != self._last_local_bucket:
            # Drop stale minute buckets to keep memory strictly bounded
            suffix = f":{bucket}"
            self._local_buckets = {
                k: v for k, v in self._local_buckets.items() if k.endswith(suffix)
            }
            self._last_local_bucket = bucket
        if len(self._local_buckets) >= self._max_local_keys and key not in self._local_buckets:
            raise RateLimitExceededError("Rate limiter fallback capacity reached")
        count = self._local_buckets.get(key, 0) + 1
        self._local_buckets[key] = count
        if count > limit_rpm:
            raise RateLimitExceededError(
                f"Rate limit exceeded (local fallback active, limit={limit_rpm} req/min)"
            )

    async def check_rate_limit(self, *, tenant_id: str, namespace: str, limit_rpm: int) -> None:
        if limit_rpm <= 0:
            return
        bucket = int(time.time() // 60)
        key = f"saddle:rl:{tenant_id}:{namespace}:{bucket}"

        if self._redis is None:
            if self._failure_mode == "fail_open":
                return
            self._check_local_fallback(key=key, bucket=bucket, limit_rpm=limit_rpm)
            return

        try:
            count = await self._redis.incr(key)
            if count == 1:
                await self._redis.expire(key, 65)
        except Exception as exc:
            RATE_LIMIT_ERRORS_TOTAL.labels(failure_mode=self._failure_mode).inc()
            logger.warning(
                "Rate limiter Redis error (mode=%s, tenant=%s, namespace=%s): %s",
                self._failure_mode,
                tenant_id,
                namespace,
                exc,
            )
            if self._failure_mode == "fail_open":
                return
            if self._failure_mode == "fail_closed":
                raise RateLimitExceededError(
                    "Rate limiter unavailable; failing closed per policy"
                ) from exc
            self._check_local_fallback(key=key, bucket=bucket, limit_rpm=limit_rpm)
            return

        if count > limit_rpm:
            raise RateLimitExceededError(
                f"Rate limit exceeded for tenant '{tenant_id}' namespace '{namespace}' "
                f"({limit_rpm} req/min)"
            )
