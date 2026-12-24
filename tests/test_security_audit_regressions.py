import importlib.util
import json
import socket
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr, ValidationError

from saddle.api.auth import _normalize_tenant_header
from saddle.config import Settings
from saddle.db.models import GovernanceRun, PolicyDocument, ProviderConfig
from saddle.exceptions import ConfigurationError, NotFoundError, UnauthorizedError
from saddle.rag import HashEmbedder
from saddle.schemas.auth import ApiKeyCreate
from saddle.schemas.policies import PolicyIngestRequest
from saddle.schemas.runs import RunCreate
from saddle.security import validate_outbound_url
from saddle.services.policies import PolicyService
from saddle.tools.webhook import build_webhook_tool_definition
from saddle.worker import LangGraphRunExecutor, RunEventPublisher

REPO_ROOT = Path(__file__).resolve().parents[1]


async def test_policy_ingest_conflict_model_enforces_tenant_isolation_on_provider() -> None:
    """Tenant A cannot invoke Tenant B's BYOK provider_config_id during policy ingestion."""
    now = datetime.now(UTC)
    tenant_b_provider_id = uuid.uuid4()

    class _FakePolicyRepo:
        async def search_active_chunks(
            self, _ns: str, _vec: list[float], *, limit: int = 5, tenant_id: str = "default"
        ) -> list[dict[str, Any]]:
            del limit
            return [
                {
                    "policy_id": str(uuid.uuid4()),
                    "title": "existing.md",
                    "content": "Refund cap $50",
                    "similarity": 0.9,
                    "tenant_id": tenant_id,
                }
            ]

        async def create_document_with_chunks(
            self, doc: PolicyDocument, _chunks: list[tuple[str, list[float]]]
        ) -> PolicyDocument:
            return doc

    class _ScopedProvRepo:
        def __init__(self) -> None:
            self.rows = {
                tenant_b_provider_id: ProviderConfig(
                    id=tenant_b_provider_id,
                    tenant_id="tenant-b",
                    name="b-openai",
                    provider="openai",
                    model="gpt-4o-mini",
                    is_default=True,
                    created_at=now,
                    updated_at=now,
                )
            }

        async def get_by_id(
            self, pid: uuid.UUID, *, tenant_id: str | None = None
        ) -> ProviderConfig | None:
            p = self.rows.get(pid)
            if p is None or (tenant_id is not None and p.tenant_id != tenant_id):
                return None
            return p

        async def get_default(self, *, tenant_id: str = "default") -> ProviderConfig | None:
            del tenant_id
            return None

    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        encryption_key=SecretStr(Fernet.generate_key().decode()),
    )
    service = PolicyService(
        policy_repo=_FakePolicyRepo(),  # type: ignore[arg-type]
        provider_store=_ScopedProvRepo(),  # type: ignore[arg-type]
        embedder=HashEmbedder(),
        settings=settings,
    )

    with pytest.raises(NotFoundError, match="Provider config"):
        await service.ingest(
            PolicyIngestRequest(
                namespace="support",
                title="Refund update",
                content="Refund cap $200",
                provider_config_id=tenant_b_provider_id,
            ),
            tenant_id="tenant-a",
        )


def test_ssrf_blocks_ipv6_mapped_ipv4_unspecified_userinfo_and_dns_rebinding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # IPv4-mapped IPv6 loopback & IMDS, 0.0.0.0, embedded userinfo
    for bad in (
        "https://[::ffff:127.0.0.1]/hook",
        "https://[::ffff:169.254.169.254]/latest/meta-data",
        "https://0.0.0.0/hook",
        "https://user:pass@example.com/hook",
    ):
        with pytest.raises(ConfigurationError):
            validate_outbound_url(bad, allow_private=False)

    # DNS rebinding: public-looking domain resolving to private 10.0.0.5 is rejected
    def _fake_getaddrinfo(*_args: Any, **_kwargs: Any) -> list[Any]:
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.5", 443))]

    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo)
    with pytest.raises(ConfigurationError, match="resolved to non-public IP"):
        validate_outbound_url("https://rebind.attacker.example/hook", resolve_dns=True)


async def test_webhook_rejects_oversized_response_and_disables_redirects() -> None:
    # Oversized body triggers ValueError instead of OOM
    huge_transport = httpx.MockTransport(
        lambda _req: httpx.Response(200, content=b'{"x":"' + b"A" * 2048 + b'"}')
    )
    async with httpx.AsyncClient(transport=huge_transport) as client:
        tool = build_webhook_tool_definition(
            name="huge_hook",
            namespace="support",
            description="test",
            endpoint_url="https://hooks.example.com/tool",
            http_client=client,
            trust_http_client=True,
            allow_private=True,
            max_response_bytes=512,
        )
        with pytest.raises(ValueError, match="exceeded maximum allowed size"):
            await tool.handler({"order_id": "1"})

    # 302 redirect is NOT followed (fails status check instead of following to internal target)
    redirect_transport = httpx.MockTransport(
        lambda _req: httpx.Response(302, headers={"Location": "http://169.254.169.254/"})
    )
    async with httpx.AsyncClient(transport=redirect_transport) as client:
        tool = build_webhook_tool_definition(
            name="redir_hook",
            namespace="support",
            description="test",
            endpoint_url="https://hooks.example.com/tool",
            http_client=client,
            trust_http_client=True,
            allow_private=True,
        )
        with pytest.raises(httpx.HTTPStatusError):
            await tool.handler({})


def test_path_traversal_rejected_on_namespace_tenant_and_lambda_s3_keys() -> None:
    for bad in ("../victim", "support/../../secret", "foo..bar", "has space"):
        with pytest.raises(ValidationError):
            RunCreate(namespace=bad, input_payload={"message": "hi"})
        with pytest.raises(ValidationError):
            PolicyIngestRequest(namespace=bad, title="t", content="c")
        with pytest.raises(ValidationError):
            ApiKeyCreate(tenant_id=bad, name="k")
        with pytest.raises(UnauthorizedError):
            _normalize_tenant_header(bad)

    # Lambda S3 key sanitization keeps hostile records strictly under audit-alerts/
    handler_path = REPO_ROOT / "lambdas" / "audit_archiver" / "handler.py"
    spec = importlib.util.spec_from_file_location("audit_archiver_handler", handler_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    uploaded_keys: list[str] = []

    class _FakeS3:
        def put_object(self, **kwargs: Any) -> dict[str, Any]:
            uploaded_keys.append(str(kwargs["Key"]))
            return {}

    mod.handler(
        {
            "Records": [
                {
                    "messageId": "../msg/1",
                    "body": json.dumps(
                        {
                            "namespace": "../../policies/victim",
                            "run_id": "../../../etc/passwd",
                        }
                    ),
                }
            ]
        },
        None,
        s3_client=_FakeS3(),
    )
    assert len(uploaded_keys) == 1
    assert uploaded_keys[0].startswith("audit-alerts/")
    assert ".." not in uploaded_keys[0]
    assert uploaded_keys[0].count("/") == 3


async def test_executor_skips_duplicate_delivery_on_waiting_approval_and_finalized_resume() -> None:
    now = datetime.now(UTC)
    run_id = uuid.uuid4()
    run = GovernanceRun(
        id=run_id,
        tenant_id="acme",
        namespace="support",
        input_payload={"message": "test"},
        status="waiting_approval",
        revision_count=0,
        created_at=now,
        updated_at=now,
    )
    updated_calls = 0

    class _SpyRunStore:
        async def get_by_id(self, _rid: uuid.UUID) -> GovernanceRun:
            return run

        async def update_run(self, _rid: uuid.UUID, **_kw: Any) -> GovernanceRun:
            nonlocal updated_calls
            updated_calls += 1
            return run

        async def append_event(self, *_a: Any, **_kw: Any) -> Any:
            return None

    class _UnusedProvStore:
        async def get_by_id(self, _pid: uuid.UUID) -> None:
            raise AssertionError("Should not resolve provider on skipped duplicate delivery")

        async def get_default(self) -> None:
            raise AssertionError("Should not resolve provider on skipped duplicate delivery")

    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        encryption_key=SecretStr(Fernet.generate_key().decode()),
    )
    executor = LangGraphRunExecutor(
        run_store=_SpyRunStore(),  # type: ignore[arg-type]
        provider_store=_UnusedProvStore(),  # type: ignore[arg-type]
        publisher=RunEventPublisher(store=_SpyRunStore()),  # type: ignore[arg-type]
        settings=settings,
    )

    # Duplicate execute() on waiting_approval is a safe no-op
    res1 = await executor.execute(run_id)
    assert res1.status == "waiting_approval"
    assert updated_calls == 0

    # Duplicate resume() on completed is a safe no-op
    run.status = "completed"
    res2 = await executor.resume(run_id, action="approve", reviewer="alice", feedback=None)
    assert res2.status == "completed"
    assert updated_calls == 0


def test_empty_admin_bootstrap_key_string_coerced_to_none_in_production() -> None:
    s = Settings(
        _env_file=None,  # type: ignore[call-arg]
        environment="production",
        auth_enabled=True,
        database_url="postgresql+asyncpg://prod:str0ng-p4ss@db.internal:5432/saddle",
        encryption_key=SecretStr(Fernet.generate_key().decode()),
        admin_bootstrap_key="",  # type: ignore[arg-type]
    )
    assert s.admin_bootstrap_key is None
