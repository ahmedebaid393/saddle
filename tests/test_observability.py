import httpx
import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr

from saddle.api.auth import get_auth_context
from saddle.config import Settings
from saddle.main import create_app
from saddle.observability import record_run_metrics


async def test_prometheus_metrics_endpoint_and_counters() -> None:
    record_run_metrics(
        namespace="support",
        status="completed",
        verdict="allow",
        input_tokens=120,
        output_tokens=45,
        cost_usd=0.0005,
    )

    app = create_app()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        # Trigger one HTTP request to populate HTTP metrics
        await client.get("/does-not-exist")
        metrics_resp = await client.get("/metrics")

    assert metrics_resp.status_code == 200
    assert "text/plain" in metrics_resp.headers["content-type"]
    assert "saddle_http_requests_total" in metrics_resp.text
    assert "saddle_governance_runs_total" in metrics_resp.text
    assert "saddle_llm_tokens_total" in metrics_resp.text


async def test_metrics_requires_admin_when_auth_enabled() -> None:
    from saddle.api.auth import AuthContext

    app = create_app()
    app.dependency_overrides[get_auth_context] = lambda: AuthContext(
        tenant_id="acme",
        principal="acme:runner",
        role="runner",
        auth_enabled=True,
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.get("/metrics")
    assert resp.status_code == 403


def test_settings_fail_closed_in_production(monkeypatch: pytest.MonkeyPatch) -> None:
    # Ensure ambient CI/local env vars do not mask Settings class defaults
    monkeypatch.delenv("AUTH_ENABLED", raising=False)
    monkeypatch.delenv("DEBUG", raising=False)
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    key = SecretStr(Fernet.generate_key().decode())
    strong_db = "postgresql+asyncpg://app_user:s3cr3t-str0ng-pw@db.internal:5432/saddle"

    # Default auth_enabled must be True (fail closed)
    local = Settings(_env_file=None, encryption_key=key)  # type: ignore[call-arg]
    assert local.auth_enabled is True

    # Production with auth_enabled=False must fail
    with pytest.raises(ValueError, match="AUTH_ENABLED must be true"):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            environment="production",
            auth_enabled=False,
            database_url=strong_db,
            encryption_key=key,
        )

    # Production with debug=True must fail
    with pytest.raises(ValueError, match="DEBUG must be false"):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            environment="production",
            debug=True,
            database_url=strong_db,
            encryption_key=key,
        )

    # Production with default DB credentials must fail
    with pytest.raises(ValueError, match="Default database credentials"):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            environment="production",
            database_url="postgresql+asyncpg://saddle:saddle@postgres:5432/saddle",
            encryption_key=key,
        )

    # Production with weak bootstrap key must fail
    with pytest.raises(ValueError, match="ADMIN_BOOTSTRAP_KEY"):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            environment="production",
            database_url=strong_db,
            admin_bootstrap_key=SecretStr("short"),
            encryption_key=key,
        )

    # Valid hardened production config succeeds
    prod = Settings(
        _env_file=None,  # type: ignore[call-arg]
        environment="production",
        database_url=strong_db,
        admin_bootstrap_key=SecretStr("a" * 32),
        encryption_key=key,
    )
    assert prod.auth_enabled is True
