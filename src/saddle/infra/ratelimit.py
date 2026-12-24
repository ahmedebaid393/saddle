import logging
import time
from typing import Literal, Protocol

from prometheus_client import Counter
from redis.asyncio import Redis
from redis.exceptions import (
    AuthenticationError,
    AuthorizationError,
    RedisError,
)
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError

from saddle.exceptions import RateLimitExceededError

logger = logging.getLogger(__name__)

RateLimitFailureMode = Literal["fail_open", "fail_closed", "local_fallback"]
RateLimitErrorKind = Literal["transient", "configuration"]

RATE_LIMIT_ERRORS_TOTAL = Counter(
    "saddle_rate_limit_errors_total",
    "Redis errors encountered by the rate limiter",
    ["failure_mode", "error_kind"],
)


def _classify_redis_error(exc: Exception) -> RateLimitErrorKind:
    if isinstance(exc, (AuthenticationError, AuthorizationError, ValueError, TypeError)):
        return "configuration"
    if isinstance(exc, (RedisConnectionError, RedisTimeoutError, ConnectionError, TimeoutError)):
        return "transient"
    if isinstance(exc, OSError):
        return "transient"
    if isinstance(exc, RedisError):
        return "configuration"
    return "transient"


class RateLimiter(Protocol):
    async def check_rate_limit(self, *, tenant_id: str, namespace: str, limit_rpm: int) -> None: ...


# Atomic INCR + EXPIRE Lua script so keys can never persist without a TTL.
_ATOMIC_INCR_WITH_TTL_LUA = """
local current = redis.call('INCR', KEYS[1])
if current == 1 then
    redis.call('EXPIRE', KEYS[1], tonumber(ARGV[1]))
else
    local ttl = redis.call('TTL', KEYS[1])
    if ttl < 0 then
        redis.call('EXPIRE', KEYS[1], tonumber(ARGV[1]))
    end
end
return current
"""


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
            RATE_LIMIT_ERRORS_TOTAL.labels(
                failure_mode=self._failure_mode, error_kind="configuration"
            ).inc()
            logger.error(
                "Rate limiter Redis client is unconfigured (mode=%s, tenant=%s, namespace=%s)",
                self._failure_mode,
                tenant_id,
                namespace,
            )
            if self._failure_mode == "fail_open":
                return
            if self._failure_mode == "fail_closed":
                raise RateLimitExceededError("Rate limiter unconfigured; failing closed per policy")
            self._check_local_fallback(key=key, bucket=bucket, limit_rpm=limit_rpm)
            return

        try:
            eval_fn = getattr(self._redis, "eval", None)
            if eval_fn is not None:
                count = int(await eval_fn(_ATOMIC_INCR_WITH_TTL_LUA, 1, key, 65))
            else:
                count = await self._redis.incr(key)
                if count == 1:
                    await self._redis.expire(key, 65)
        except Exception as exc:
            error_kind = _classify_redis_error(exc)
            RATE_LIMIT_ERRORS_TOTAL.labels(
                failure_mode=self._failure_mode, error_kind=error_kind
            ).inc()
            log_fn = logger.error if error_kind == "configuration" else logger.warning
            log_fn(
                "Rate limiter Redis error (kind=%s, mode=%s, tenant=%s, namespace=%s): %s",
                error_kind,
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
