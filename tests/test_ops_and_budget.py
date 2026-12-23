import uuid
from datetime import UTC, datetime

import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr

from saddle.config import Settings
from saddle.db.models import PolicyProfile
from saddle.exceptions import RateLimitExceededError
from saddle.infra.ratelimit import RedisRateLimiter
from saddle.schemas.runs import RunCreate
from saddle.services.health import HealthService
from saddle.services.runs import RunService


def _settings() -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        encryption_key=SecretStr(Fernet.generate_key().decode()),
    )


async def test_monthly_budget_cap_blocks_new_runs_with_rate_limit_error() -> None:
    class _ProfileRepo:
        async def get_by_namespace(
            self, namespace: str, *, tenant_id: str = "default"
        ) -> PolicyProfile:
            now = datetime.now(UTC)
            return PolicyProfile(
                id=uuid.uuid4(),
                tenant_id=tenant_id,
                namespace=namespace,
                description="",
                max_revisions=3,
                risk_review_threshold=0.5,
                grounding_min_score=0.6,
                rules=[],
                rate_limit_rpm=60,
                monthly_budget_usd=10.0,
                created_at=now,
                updated_at=now,
            )

    class _OverBudgetRunRepo:
        async def get_by_idempotency_key(self, _k: str, *, tenant_id: str = "default") -> None:
            return None

        async def get_monthly_spend_usd(self, *, tenant_id: str, namespace: str) -> float:
            del tenant_id, namespace
            return 10.25

    class _ProvRepo:
        async def get_by_id(self, _pid: uuid.UUID, *, tenant_id: str | None = None) -> None:
            return None

    service = RunService(
        run_repo=_OverBudgetRunRepo(),  # type: ignore[arg-type]
        provider_repo=_ProvRepo(),  # type: ignore[arg-type]
        profile_repo=_ProfileRepo(),  # type: ignore[arg-type]
    )

    with pytest.raises(RateLimitExceededError, match="Monthly budget"):
        await service.create_run(
            RunCreate(namespace="support", input_payload={"message": "hi"}),
            tenant_id="acme",
        )


async def test_health_service_reports_degraded_on_dependency_outage() -> None:
    class _BrokenDB:
        async def execute(self, _stmt: object) -> None:
            raise ConnectionError("Postgres unreachable")

    class _BrokenRedis:
        async def ping(self) -> None:
            raise ConnectionError("Redis unreachable")

    service = HealthService(
        db=_BrokenDB(),  # type: ignore[arg-type]
        settings=_settings(),
        redis_client=_BrokenRedis(),  # type: ignore[arg-type]
    )
    result = await service.check_health()
    assert result.status == "degraded"
    assert result.database == "error"
    assert result.redis == "error"


async def test_redis_rate_limiter_failure_modes(caplog: pytest.LogCaptureFixture) -> None:
    from redis.exceptions import AuthenticationError

    from saddle.infra.ratelimit import RATE_LIMIT_ERRORS_TOTAL

    class _BrokenRedis:
        def __init__(self, exc: Exception) -> None:
            self._exc = exc

        async def incr(self, _key: str) -> int:
            raise self._exc

        async def expire(self, _key: str, _ttl: int) -> None:
            return None

    transient_before = RATE_LIMIT_ERRORS_TOTAL.labels(
        failure_mode="fail_open", error_kind="transient"
    )._value.get()
    config_before = RATE_LIMIT_ERRORS_TOTAL.labels(
        failure_mode="fail_closed", error_kind="configuration"
    )._value.get()

    # 1. Explicit fail_open allows requests and tracks transient error metric
    open_limiter = RedisRateLimiter(
        _BrokenRedis(ConnectionError("Redis down")),  # type: ignore[arg-type]
        failure_mode="fail_open",
    )
    await open_limiter.check_rate_limit(tenant_id="acme", namespace="support", limit_rpm=1)
    await open_limiter.check_rate_limit(tenant_id="acme", namespace="support", limit_rpm=1)
    assert (
        RATE_LIMIT_ERRORS_TOTAL.labels(
            failure_mode="fail_open", error_kind="transient"
        )._value.get()
        == transient_before + 2
    )

    # 2. Explicit fail_closed blocks on Redis error and logs permanent config errors at ERROR
    with caplog.at_level("ERROR"):
        closed_limiter = RedisRateLimiter(
            _BrokenRedis(AuthenticationError("invalid password")),  # type: ignore[arg-type]
            failure_mode="fail_closed",
        )
        with pytest.raises(RateLimitExceededError, match="failing closed"):
            await closed_limiter.check_rate_limit(
                tenant_id="acme", namespace="support", limit_rpm=10
            )
    assert (
        RATE_LIMIT_ERRORS_TOTAL.labels(
            failure_mode="fail_closed", error_kind="configuration"
        )._value.get()
        == config_before + 1
    )
    assert any("kind=configuration" in rec.getMessage() for rec in caplog.records)

    # 3. Unconfigured Redis client (None) with fail_closed also fails closed
    none_closed = RedisRateLimiter(None, failure_mode="fail_closed")
    with pytest.raises(RateLimitExceededError, match="unconfigured; failing closed"):
        await none_closed.check_rate_limit(tenant_id="acme", namespace="support", limit_rpm=10)

    # 4. Default local_fallback enforces bounded in-memory cap
    fb_limiter = RedisRateLimiter(
        _BrokenRedis(ConnectionError("Redis down")),  # type: ignore[arg-type]
        failure_mode="local_fallback",
    )
    await fb_limiter.check_rate_limit(tenant_id="acme", namespace="support", limit_rpm=1)
    with pytest.raises(RateLimitExceededError, match="local fallback"):
        await fb_limiter.check_rate_limit(tenant_id="acme", namespace="support", limit_rpm=1)
