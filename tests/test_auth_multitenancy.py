import uuid
from datetime import UTC, datetime

import httpx
import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr

from saddle.api.auth import AuthContext, get_auth_context
from saddle.api.dependencies import get_provider_service, get_run_service
from saddle.config import Settings
from saddle.db.models import ApiKey, GovernanceRun, HumanDecision, ProviderConfig, RunEvent
from saddle.main import create_app
from saddle.schemas.auth import ApiKeyCreate
from saddle.services.auth import AuthService, hash_api_key
from saddle.services.providers import ProviderService
from saddle.services.runs import RunService


class _InMemoryKeyRepo:
    def __init__(self) -> None:
        self.keys: dict[uuid.UUID, ApiKey] = {}

    async def create(self, key: ApiKey) -> ApiKey:
        key.id = key.id or uuid.uuid4()
        key.created_at = datetime.now(UTC)
        self.keys[key.id] = key
        return key

    async def get_active_by_hash(self, key_hash: str) -> ApiKey | None:
        for k in self.keys.values():
            if k.key_hash == key_hash and k.is_active:
                return k
        return None

    async def list_by_tenant(self, tenant_id: str) -> list[ApiKey]:
        return [k for k in self.keys.values() if k.tenant_id == tenant_id]

    async def get_by_id(self, key_id: uuid.UUID, *, tenant_id: str | None = None) -> ApiKey | None:
        k = self.keys.get(key_id)
        if k is None or (tenant_id is not None and k.tenant_id != tenant_id):
            return None
        return k

    async def revoke(self, key: ApiKey) -> None:
        key.is_active = False


class _ScopedProviderRepo:
    def __init__(self) -> None:
        self.rows: dict[uuid.UUID, ProviderConfig] = {}

    async def clear_defaults(self, *, tenant_id: str = "default") -> None:
        for r in self.rows.values():
            if r.tenant_id == tenant_id:
                r.is_default = False

    async def create(self, provider: ProviderConfig) -> ProviderConfig:
        now = datetime.now(UTC)
        provider.id = provider.id or uuid.uuid4()
        provider.created_at = now
        provider.updated_at = now
        self.rows[provider.id] = provider
        return provider

    async def list_all(self, *, tenant_id: str = "default") -> list[ProviderConfig]:
        return [r for r in self.rows.values() if r.tenant_id == tenant_id]

    async def get_by_id(
        self, provider_id: uuid.UUID, *, tenant_id: str | None = None
    ) -> ProviderConfig | None:
        r = self.rows.get(provider_id)
        if r is None or (tenant_id is not None and r.tenant_id != tenant_id):
            return None
        return r

    async def delete(self, provider: ProviderConfig) -> None:
        self.rows.pop(provider.id, None)


class _ScopedRunRepo:
    def __init__(self) -> None:
        self.runs: dict[uuid.UUID, GovernanceRun] = {}
        self.decisions: list[HumanDecision] = []

    async def get_by_id(
        self, run_id: uuid.UUID, *, tenant_id: str | None = None
    ) -> GovernanceRun | None:
        r = self.runs.get(run_id)
        if r is None or (tenant_id is not None and r.tenant_id != tenant_id):
            return None
        return r

    async def get_by_id_for_update(
        self, run_id: uuid.UUID, *, tenant_id: str | None = None
    ) -> GovernanceRun | None:
        return await self.get_by_id(run_id, tenant_id=tenant_id)

    async def create_decision_with_event(
        self, decision: HumanDecision, *, event_payload: dict[str, object]
    ) -> HumanDecision:
        del event_payload
        decision.id = uuid.uuid4()
        decision.created_at = datetime.now(UTC)
        self.decisions.append(decision)
        return decision

    async def list_events(self, _run_id: uuid.UUID) -> list[RunEvent]:
        return []

    async def list_decisions(self, _run_id: uuid.UUID) -> list[HumanDecision]:
        return []


async def test_api_key_generation_hashing_and_revocation() -> None:
    repo = _InMemoryKeyRepo()
    service = AuthService(repo=repo)  # type: ignore[arg-type]

    created = await service.create_key(
        ApiKeyCreate(tenant_id="acme", name="ci-runner", role="runner")
    )
    assert created.api_key.startswith("sdl_")
    stored = repo.keys[created.id]
    assert stored.key_hash == hash_api_key(created.api_key)
    assert created.api_key != stored.key_hash

    await service.revoke_key(created.id, tenant_id="acme")
    assert await repo.get_active_by_hash(stored.key_hash) is None


async def test_rbac_blocks_runner_from_admin_and_decision_and_stamps_reviewer() -> None:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        encryption_key=SecretStr(Fernet.generate_key().decode()),
        auth_enabled=True,
    )
    prov_repo = _ScopedProviderRepo()
    run_repo = _ScopedRunRepo()

    now = datetime.now(UTC)
    run_id = uuid.uuid4()
    run_repo.runs[run_id] = GovernanceRun(
        id=run_id,
        tenant_id="tenant-a",
        namespace="support",
        input_payload={"message": "refund"},
        status="waiting_approval",
        revision_count=0,
        created_at=now,
        updated_at=now,
    )

    current_auth = AuthContext(
        tenant_id="tenant-a",
        principal="tenant-a:bot",
        role="runner",
        auth_enabled=True,
    )

    app = create_app()
    app.dependency_overrides[get_auth_context] = lambda: current_auth
    app.dependency_overrides[get_provider_service] = lambda: ProviderService(
        repo=prov_repo,  # type: ignore[arg-type]
        settings=settings,
    )
    app.dependency_overrides[get_run_service] = lambda: RunService(
        run_repo=run_repo,  # type: ignore[arg-type]
        provider_repo=prov_repo,  # type: ignore[arg-type]
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        # 1. Runner cannot create provider (403) or approve HITL decision (403)
        r_prov = await client.post(
            "/providers",
            json={"name": "p1", "provider": "ollama", "model": "qwen2.5:7b"},
        )
        assert r_prov.status_code == 403

        r_dec = await client.post(
            f"/runs/{run_id}/decision",
            json={"reviewer": "spoofed@evil.com", "action": "approve"},
        )
        assert r_dec.status_code == 403

        # 2. Reviewer from tenant-b cannot see or approve tenant-a's run (404)
        current_auth = AuthContext(
            tenant_id="tenant-b",
            principal="tenant-b:alice",
            role="reviewer",
            auth_enabled=True,
        )
        r_cross = await client.post(
            f"/runs/{run_id}/decision",
            json={"reviewer": "spoofed@evil.com", "action": "approve"},
        )
        assert r_cross.status_code == 404

        # 3. Reviewer from tenant-a succeeds AND reviewer is forced to auth.principal!
        current_auth = AuthContext(
            tenant_id="tenant-a",
            principal="tenant-a:alice",
            role="reviewer",
            auth_enabled=True,
        )
        r_ok = await client.post(
            f"/runs/{run_id}/decision",
            json={"reviewer": "spoofed@evil.com", "action": "approve"},
        )
        assert r_ok.status_code == 202
        assert r_ok.json()["reviewer"] == "tenant-a:alice"


async def test_one_time_bootstrap_key_disabled_after_admin_key_exists(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import saddle.api.auth as auth_mod
    from saddle.exceptions import UnauthorizedError

    bootstrap = "b" * 32
    has_admin = False

    class _FakeRepo:
        def __init__(self, _db: object) -> None:
            return None

        async def has_active_admin_key(self) -> bool:
            return has_admin

        async def get_active_by_hash(self, _h: str) -> None:
            return None

    monkeypatch.setattr(auth_mod, "ApiKeyRepository", _FakeRepo)
    one_time_settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        environment="production",
        auth_enabled=True,
        database_url="postgresql+asyncpg://prod:str0ng-p4ss@db.internal:5432/saddle",
        encryption_key=SecretStr(Fernet.generate_key().decode()),
        admin_bootstrap_key=SecretStr(bootstrap),
        admin_bootstrap_mode="one_time",
    )

    # First call (no active admin key yet) -> allowed
    ctx = await auth_mod.get_auth_context(
        settings=one_time_settings,
        db=object(),  # type: ignore[arg-type]
        x_api_key=bootstrap,
        authorization=None,
        x_tenant_id="acme",
    )
    assert ctx.principal == "bootstrap-admin"
    assert ctx.role == "admin"

    # Once an active DB admin key exists -> one-time bootstrap key is REJECTED
    has_admin = True
    with (
        caplog.at_level("WARNING"),
        pytest.raises(UnauthorizedError, match="One-time bootstrap key is disabled"),
    ):
        await auth_mod.get_auth_context(
            settings=one_time_settings,
            db=object(),  # type: ignore[arg-type]
            x_api_key=bootstrap,
            authorization=None,
            x_tenant_id="acme",
        )
    assert any("Rejected one-time ADMIN_BOOTSTRAP_KEY" in r.getMessage() for r in caplog.records)

    # Explicit break_glass mode remains usable AND emits warning audit log
    caplog.clear()
    break_glass_settings = one_time_settings.model_copy(
        update={"admin_bootstrap_mode": "break_glass"}
    )
    with caplog.at_level("WARNING"):
        bg_ctx = await auth_mod.get_auth_context(
            settings=break_glass_settings,
            db=object(),  # type: ignore[arg-type]
            x_api_key=bootstrap,
            authorization=None,
            x_tenant_id="acme",
        )
    assert bg_ctx.principal == "bootstrap-admin"
    assert any(
        "ADMIN_BOOTSTRAP_KEY used (mode=break_glass" in r.getMessage() for r in caplog.records
    )
