import json
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr

from saddle.api.dependencies import get_provider_service
from saddle.config import Settings
from saddle.db.models import GovernanceRun, ProviderConfig, RunEvent
from saddle.exceptions import ConfigurationError
from saddle.main import create_app
from saddle.schemas.runs import RunCreate
from saddle.security import (
    decrypt_secret,
    encrypt_secret,
    sanitize_payload_pii,
    validate_outbound_url,
)
from saddle.services.providers import ProviderService
from saddle.services.runs import RunService
from saddle.services.streaming import RunStreamService


def test_multifernet_key_rotation_decrypts_old_and_new_ciphertexts() -> None:
    old_key = Fernet.generate_key().decode()
    new_key = Fernet.generate_key().decode()
    rotated = f"{new_key},{old_key}"

    old_cipher = encrypt_secret("sk-old-secret", old_key)
    new_cipher = encrypt_secret("sk-new-secret", rotated)

    assert decrypt_secret(old_cipher, rotated) == "sk-old-secret"
    assert decrypt_secret(new_cipher, rotated) == "sk-new-secret"
    assert decrypt_secret(new_cipher, new_key) == "sk-new-secret"


def test_ssrf_outbound_url_validation() -> None:
    assert validate_outbound_url("https://api.openai.com/v1") == "https://api.openai.com/v1"
    assert (
        validate_outbound_url("http://localhost:11434", allow_private=True)
        == "http://localhost:11434"
    )

    for bad_url in (
        "http://169.254.169.254/latest/meta-data/",
        "https://169.254.169.254/latest/meta-data/",
        "https://metadata.google.internal/computeMetadata/v1/",
        "https://127.0.0.1:8000",
        "https://10.0.0.5/v1",
        "http://api.openai.com/v1",
        "file:///etc/passwd",
    ):
        with pytest.raises(ConfigurationError):
            validate_outbound_url(bad_url, allow_private=False)


def test_sanitize_payload_pii_redacts_nested_secrets() -> None:
    raw = {
        "message": "My SSN is 123-45-6789",
        "meta": {"key": "AKIA1234567890ABCDEF", "ok": "hello"},
    }
    sanitized, flags = sanitize_payload_pii(raw)
    assert "123-45-6789" not in json.dumps(sanitized)
    assert "AKIA1234567890ABCDEF" not in json.dumps(sanitized)
    assert "pii_ssn" in flags
    assert "pii_aws_access_key" in flags


async def test_run_service_redacts_pii_before_persisting() -> None:
    saved_runs: list[GovernanceRun] = []

    class _RunRepo:
        async def get_by_idempotency_key(self, _k: str) -> None:
            return None

        async def create_with_event(self, run: GovernanceRun, **_kw: Any) -> GovernanceRun:
            now = datetime.now(UTC)
            run.id = uuid.uuid4()
            run.revision_count = 0
            run.created_at = now
            run.updated_at = now
            saved_runs.append(run)
            return run

    class _ProvRepo:
        async def get_by_id(self, _pid: uuid.UUID) -> None:
            return None

    service = RunService(run_repo=_RunRepo(), provider_repo=_ProvRepo())  # type: ignore[arg-type]
    resp = await service.create_run(
        RunCreate(
            namespace="support",
            input_payload={"message": "SSN 123-45-6789 refund ORD-1001"},
        )
    )
    assert "123-45-6789" not in json.dumps(saved_runs[0].input_payload)
    assert saved_runs[0].input_payload["_ingress_pii_flags"] == ["pii_ssn"]
    assert resp.id == saved_runs[0].id


async def test_sse_reconnect_does_not_stop_on_historical_waiting_approval() -> None:
    run_id = uuid.uuid4()
    now = datetime.now(UTC)
    run = GovernanceRun(
        id=run_id,
        namespace="support",
        input_payload={"message": "refund"},
        status="running",  # Resumed Pass 2!
        revision_count=1,
        created_at=now,
        updated_at=now,
    )
    persisted = [
        RunEvent(id=1, run_id=run_id, event_type="run.queued", payload={}, created_at=now),
        RunEvent(
            id=2, run_id=run_id, event_type="run.waiting_approval", payload={}, created_at=now
        ),
        RunEvent(
            id=3,
            run_id=run_id,
            event_type="human.decision_submitted",
            payload={},
            created_at=now,
        ),
    ]
    live = [{"id": 4, "run_id": str(run_id), "event_type": "run.completed", "payload": {}}]

    class _Reader:
        async def get_by_id(
            self, _rid: uuid.UUID, *, tenant_id: str = "default", fresh: bool = False
        ) -> GovernanceRun:
            del tenant_id, fresh
            return run

        async def list_events_after(self, _rid: uuid.UUID, after_id: int = 0) -> list[RunEvent]:
            return [e for e in persisted if e.id > after_id]

    class _Sub:
        @asynccontextmanager
        async def subscribe(self, _ch: str) -> AsyncIterator[AsyncIterator[str]]:
            async def _it() -> AsyncIterator[str]:
                for m in live:
                    yield json.dumps(m)

            yield _it()

    stream_service = RunStreamService(run_reader=_Reader(), subscriber=_Sub())
    frames = [f async for f in stream_service.stream(run_id, last_event_id=0, tenant_id="default")]
    assert len(frames) == 4
    assert "event: run.completed" in frames[-1]


async def test_configuration_error_returns_http_400_on_ssrf_base_url() -> None:
    prod_settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        environment="production",
        auth_enabled=True,
        database_url="postgresql+asyncpg://prod_user:str0ng-p4ss@db.internal:5432/saddle",
        encryption_key=SecretStr(Fernet.generate_key().decode()),
    )

    class _Repo:
        async def clear_defaults(self) -> None:
            return None

        async def create(self, p: ProviderConfig) -> ProviderConfig:
            return p

    app = create_app()
    app.dependency_overrides[get_provider_service] = lambda: ProviderService(
        repo=_Repo(),  # type: ignore[arg-type]
        settings=prod_settings,
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.post(
            "/providers",
            json={
                "name": "evil-ssrf",
                "provider": "openai",
                "model": "gpt-4o-mini",
                "api_key": "sk-test-1234",
                "base_url": "http://169.254.169.254/latest/meta-data/",
            },
        )
    assert resp.status_code == 400
    assert "SSRF" in resp.json()["detail"] or "scheme" in resp.json()["detail"]
