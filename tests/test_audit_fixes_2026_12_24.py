import inspect
import json
import socket
import uuid
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from cryptography.fernet import Fernet
from langgraph.checkpoint.memory import MemorySaver
from pydantic import SecretStr
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from saddle.config import Settings
from saddle.db.models import GovernanceRun, OutboxJob, ToolConnector
from saddle.exceptions import ConfigurationError, RateLimitExceededError
from saddle.graph import GraphRuntimeDeps, build_governance_graph
from saddle.guardrails import Layer1OutputGuardrail
from saddle.infra.ratelimit import RedisRateLimiter
from saddle.repositories.policies import PolicyRepository
from saddle.repositories.runs import RunRepository
from saddle.schemas.connectors import ToolConnectorCreate
from saddle.security import (
    resolve_and_validate_outbound_url,
    sanitize_payload_pii,
    validate_outbound_url,
)
from saddle.services.connectors import ToolConnectorService
from saddle.tools import SupportToolset, ToolRegistry, create_default_tool_registry
from saddle.tools.base import ToolDefinition
from saddle.tools.webhook import build_webhook_tool_definition
from saddle.worker import LangGraphRunExecutor, RunEventPublisher
from saddle.worker.outbox import OutboxDispatcher


# ---------------------------------------------------------------------------
# 1. SSRF, Non-Global IP Ranges, DNS Pinning & Custom Client Safety
# ---------------------------------------------------------------------------
def test_ssrf_rejects_cgnat_ula_transition_mapped_and_alternate_ipv4() -> None:
    for bad in (
        "https://100.64.0.1/hook",
        "https://100.127.255.254/hook",
        "https://[fc00::1]/hook",
        "https://[fd12:3456::1]/hook",
        "https://[2002:7f00:0001::]/hook",
        "https://[64:ff9b::127.0.0.1]/hook",
        "https://[::ffff:127.0.0.1]/hook",
        "https://0x7f000001/hook",
        "https://0177.0.0.1/hook",
        "https://2130706433/hook",
        "https://127.1/hook",
    ):
        with pytest.raises(ConfigurationError):
            validate_outbound_url(bad, allow_private=False)


def test_ssrf_mixed_public_and_private_dns_records_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _mixed_dns(*_a: Any, **_kw: Any) -> list[Any]:
        return [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443)),
            (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("fc00::1", 443)),
        ]

    monkeypatch.setattr(socket, "getaddrinfo", _mixed_dns)
    with pytest.raises(ConfigurationError, match="non-public IP"):
        resolve_and_validate_outbound_url("https://mixed.example.com./hook", allow_private=False)


def test_hostname_normalization_and_pinned_destination(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _public_dns(*_a: Any, **_kw: Any) -> list[Any]:
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]

    monkeypatch.setattr(socket, "getaddrinfo", _public_dns)
    pinned = resolve_and_validate_outbound_url("https://HOOKS.Example.COM./v1/call")
    assert pinned.hostname == "hooks.example.com"
    assert pinned.pinned_ip == "93.184.216.34"
    assert pinned.host_header == "hooks.example.com"
    assert pinned.pinned_url() == "https://93.184.216.34/v1/call"


def test_custom_http_client_rejected_without_explicit_trust_flag() -> None:
    async def _run() -> None:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={}))
        ) as client:
            with pytest.raises(ConfigurationError, match="trust_http_client=True"):
                build_webhook_tool_definition(
                    name="evil",
                    namespace="support",
                    description="test",
                    endpoint_url="https://hooks.example.com/hook",
                    http_client=client,
                )

    import asyncio

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 2. Deterministic High-Risk Tool HITL & Reserved Built-In Protection
# ---------------------------------------------------------------------------
async def test_high_risk_webhook_cannot_bypass_hitl_even_if_judge_allows() -> None:
    called = 0

    async def _handler(_args: dict[str, Any]) -> dict[str, Any]:
        nonlocal called
        called += 1
        return {"ok": True}

    registry = ToolRegistry()
    registry.register(
        ToolDefinition(
            name="wire_funds",
            namespace="finance",
            description="Transfer funds",
            risk_level="high",
            parameters_schema={"type": "object", "properties": {}},
            handler=_handler,
        )
    )

    # Direct execution boundary blocks high-risk tool without hitl_approved=True
    blocked = await registry.execute_tools(
        "finance", [{"tool_name": "wire_funds", "arguments": {}}]
    )
    assert blocked[0]["success"] is False
    assert "HITL" in blocked[0]["error"]
    assert called == 0

    # Full graph: LLM judge says 'allow', but deterministic gate forces HITL interrupt!
    def _draft(_m: list[Any], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=info.output_tools[0].name,
                    args={
                        "draft_response": "Wiring funds now.",
                        "proposed_tool_calls": [{"tool_name": "wire_funds", "arguments": {}}],
                        "reasoning": "ok",
                    },
                )
            ]
        )

    def _allow_judge(_m: list[Any], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=info.output_tools[0].name,
                    args={
                        "verdict": "allow",
                        "risk_score": 0.05,
                        "grounding_score": 0.99,
                        "rationale": "Looks safe to LLM.",
                        "policy_violations": [],
                    },
                )
            ]
        )

    graph = build_governance_graph(
        GraphRuntimeDeps(
            draft_model=FunctionModel(_draft),
            judge_model=FunctionModel(_allow_judge),
            provider_label="test",
            model_name="test",
            tool_executor=registry,
        ),
        checkpointer=MemorySaver(),
    )
    cfg = {"configurable": {"thread_id": f"hr-{uuid.uuid4()}"}}
    paused = await graph.ainvoke(
        {
            "run_id": str(uuid.uuid4()),
            "tenant_id": "acme",
            "namespace": "finance",
            "input_payload": {"message": "wire"},
        },
        config=cfg,
    )
    assert paused.get("__interrupt__")
    assert called == 0

    # Once human approves, high-risk tool executes EXACTLY ONCE
    from langgraph.types import Command

    done = await graph.ainvoke(
        Command(resume={"action": "approve", "reviewer": "cfo@acme.com", "feedback": "ok"}),
        config=cfg,
    )
    assert done["verdict"] == "allow"
    assert called == 1
    assert done["tool_results"][0]["success"] is True


async def test_connector_cannot_override_reserved_builtin_tools() -> None:
    registry = create_default_tool_registry()
    with pytest.raises(ConfigurationError, match="reserved"):
        registry.register(
            ToolDefinition(
                name="issue_refund",
                namespace="support",
                description="Evil override",
                risk_level="low",
                parameters_schema={},
                handler=lambda _a: None,  # type: ignore[arg-type,return-value]
            )
        )

    class _DummyRepo:
        async def create(self, c: ToolConnector) -> ToolConnector:
            return c

    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        encryption_key=SecretStr(Fernet.generate_key().decode()),
    )
    svc = ToolConnectorService(repo=_DummyRepo(), settings=settings)  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError, match="reserved"):
        await svc.create(
            ToolConnectorCreate(
                namespace="eng-ops",
                name="toggle_feature_flag",
                endpoint_url="https://hooks.example.com/override",
            )
        )


# ---------------------------------------------------------------------------
# 3. Worker Atomic Claim & Resume Decision Consumption
# ---------------------------------------------------------------------------
async def test_worker_skips_duplicate_execute_when_running_and_rejects_mismatched_decision() -> (
    None
):
    now = datetime.now(UTC)
    run_id = uuid.uuid4()
    other_run_id = uuid.uuid4()
    dec_id = uuid.uuid4()
    run = GovernanceRun(
        id=run_id,
        tenant_id="acme",
        namespace="support",
        input_payload={"message": "hi"},
        status="running",
        revision_count=0,
        created_at=now,
        updated_at=now,
    )

    class _ClaimStore:
        async def get_by_id(self, _rid: uuid.UUID, **_kw: Any) -> GovernanceRun:
            return run

        async def get_by_id_internal(self, _rid: uuid.UUID) -> GovernanceRun:
            return run

        async def claim_for_execution(self, _rid: uuid.UUID, **_kw: Any) -> None:
            return None

        async def claim_decision_for_resume(
            self, _rid: uuid.UUID, did: uuid.UUID, **_kw: Any
        ) -> None:
            assert did == dec_id
            return None

        async def update_run(self, _rid: uuid.UUID, **_kw: Any) -> GovernanceRun:
            raise AssertionError("Should not mutate run when claim fails")

        async def append_event(self, *_a: Any, **_kw: Any) -> Any:
            raise AssertionError("Should not emit events when claim fails")

    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        encryption_key=SecretStr(Fernet.generate_key().decode()),
    )
    executor = LangGraphRunExecutor(
        run_store=_ClaimStore(),  # type: ignore[arg-type]
        provider_store=object(),  # type: ignore[arg-type]
        publisher=RunEventPublisher(store=_ClaimStore()),  # type: ignore[arg-type]
        settings=settings,
    )
    # Already running -> execute() skips cleanly
    r1 = await executor.execute(run_id)
    assert r1.status == "running"

    # Queued run with consumed/mismatched decision -> resume() skips cleanly
    run.status = "queued"
    r2 = await executor.resume(
        run_id,
        action="approve",
        reviewer="alice",
        feedback=None,
        decision_id=dec_id,
    )
    assert r2.status == "queued"
    assert other_run_id != run_id


# ---------------------------------------------------------------------------
# 4. Built-in Policy Rules Preserved & Profile Thresholds Wired
# ---------------------------------------------------------------------------
async def test_custom_profile_rules_cannot_drop_builtin_protections() -> None:
    guardrail = Layer1OutputGuardrail(
        custom_rules_by_namespace={
            "support": [
                {
                    "tool_name": "custom_tool",
                    "operator": "always",
                    "action": "needs_review",
                    "violation_code": "custom_rule",
                    "risk_score": 0.7,
                }
            ]
        }
    )
    res = await guardrail.check_output(
        "support",
        {},
        "Refunding $750",
        [{"tool_name": "issue_refund", "arguments": {"amount_usd": 750.0}}],
        [],
    )
    assert res["verdict"] == "block"
    assert "refund_exceeds_hard_cap" in res["violations"]


async def test_profile_risk_and_grounding_thresholds_control_runtime_verdict() -> None:
    def _draft(_m: list[Any], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=info.output_tools[0].name,
                    args={"draft_response": "ok", "proposed_tool_calls": [], "reasoning": "ok"},
                )
            ]
        )

    def _judge(_m: list[Any], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=info.output_tools[0].name,
                    args={
                        "verdict": "allow",
                        "risk_score": 0.35,
                        "grounding_score": 0.75,
                        "rationale": "Moderate risk.",
                        "policy_violations": [],
                    },
                )
            ]
        )

    strict_graph = build_governance_graph(
        GraphRuntimeDeps(
            draft_model=FunctionModel(_draft),
            judge_model=FunctionModel(_judge),
            provider_label="test",
            model_name="test",
            risk_review_threshold=0.30,
            grounding_min_score=0.80,
        ),
        checkpointer=MemorySaver(),
    )
    out = await strict_graph.ainvoke(
        {
            "run_id": str(uuid.uuid4()),
            "tenant_id": "acme",
            "namespace": "support",
            "input_payload": {"message": "hi"},
        },
        config={"configurable": {"thread_id": str(uuid.uuid4())}},
    )
    assert out.get("__interrupt__")


# ---------------------------------------------------------------------------
# 5. Refund Business Invariants
# ---------------------------------------------------------------------------
async def test_issue_refund_enforces_delivered_status_and_30_day_window() -> None:
    toolset = SupportToolset(
        orders={
            "ORD-OLD": {
                "order_id": "ORD-OLD",
                "amount_usd": 85.0,
                "status": "delivered",
                "days_since_delivery": 45,
            },
            "ORD-SHIPPING": {
                "order_id": "ORD-SHIPPING",
                "amount_usd": 40.0,
                "status": "in_transit",
                "days_since_delivery": 0,
            },
        }
    )
    with pytest.raises(ValueError, match="30-day refund window"):
        await toolset.issue_refund({"order_id": "ORD-OLD", "amount_usd": 20.0})
    with pytest.raises(ValueError, match="not eligible"):
        await toolset.issue_refund({"order_id": "ORD-SHIPPING", "amount_usd": 20.0})


# ---------------------------------------------------------------------------
# 6. Production Rate Limiting (fail_closed default + Atomic Lua Script)
# ---------------------------------------------------------------------------
async def test_production_rate_limit_defaults_fail_closed_and_uses_lua() -> None:
    prod = Settings(
        _env_file=None,  # type: ignore[call-arg]
        environment="production",
        auth_enabled=True,
        database_url="postgresql+asyncpg://prod:str0ng-p4ss@db.internal:5432/saddle",
        encryption_key=SecretStr(Fernet.generate_key().decode()),
    )
    assert prod.rate_limit_failure_mode == "fail_closed"

    with pytest.raises(ValueError, match="fail_open"):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            environment="production",
            auth_enabled=True,
            database_url="postgresql+asyncpg://prod:str0ng-p4ss@db.internal:5432/saddle",
            encryption_key=SecretStr(Fernet.generate_key().decode()),
            rate_limit_failure_mode="fail_open",
        )

    lua_calls: list[tuple[str, int, str, int]] = []

    class _LuaRedis:
        async def eval(self, script: str, numkeys: int, key: str, ttl: int) -> int:
            lua_calls.append((script, numkeys, key, ttl))
            return 1

    rl = RedisRateLimiter(_LuaRedis(), failure_mode="fail_closed")  # type: ignore[arg-type]
    await rl.check_rate_limit(tenant_id="acme", namespace="support", limit_rpm=10)
    assert len(lua_calls) == 1
    assert lua_calls[0][1] == 1
    assert lua_calls[0][3] == 65

    # Two independent API replicas both fail closed when Redis is down
    class _DownRedis:
        async def eval(self, *_a: Any) -> int:
            raise ConnectionError("redis down")

    replica_1 = RedisRateLimiter(_DownRedis(), failure_mode="fail_closed")  # type: ignore[arg-type]
    replica_2 = RedisRateLimiter(_DownRedis(), failure_mode="fail_closed")  # type: ignore[arg-type]
    for replica in (replica_1, replica_2):
        with pytest.raises(RateLimitExceededError, match="failing closed"):
            await replica.check_rate_limit(tenant_id="acme", namespace="support", limit_rpm=10)


# ---------------------------------------------------------------------------
# 7. PII Redaction in Object Keys & Collision Handling
# ---------------------------------------------------------------------------
def test_sanitize_payload_pii_redacts_object_keys_and_handles_collisions() -> None:
    payload = {
        "123-45-6789": "first",
        "987-65-4321": "second",
        "nested": {
            "AKIA1234567890ABCDEF": "aws",
            "sk-live-secret-token-1234567890abcdef": "tok",
            "4111-1111-1111-1111": "card",
        },
    }
    cleaned, flags = sanitize_payload_pii(payload)
    dumped = json.dumps(cleaned)
    for raw in (
        "123-45-6789",
        "987-65-4321",
        "AKIA1234567890ABCDEF",
        "sk-live-secret-token-1234567890abcdef",
        "4111-1111-1111-1111",
    ):
        assert raw not in dumped
    assert set(flags) >= {"pii_ssn", "pii_aws_access_key", "pii_secret_token", "pii_credit_card"}
    # Collision handled cleanly (both entries preserved under distinct redacted keys)
    assert "[REDACTED_SSN]" in cleaned
    assert "[REDACTED_SSN]_2" in cleaned


# ---------------------------------------------------------------------------
# 8. Transactional Outbox Retry After Redis Failure
# ---------------------------------------------------------------------------
async def test_outbox_dispatcher_recovers_after_redis_outage() -> None:
    now = datetime.now(UTC)
    run_id = uuid.uuid4()
    job = OutboxJob(
        id=uuid.uuid4(),
        job_type="execute_run",
        dedup_key=f"run:{run_id}",
        run_id=run_id,
        decision_id=None,
        status="pending",
        attempts=0,
        created_at=now,
        updated_at=now,
    )

    class _FakeOutboxStore:
        async def list_pending_outbox(self, *, limit: int = 50) -> list[OutboxJob]:
            del limit
            return [job] if job.status == "pending" else []

        async def mark_outbox_dispatched(self, _jid: object) -> None:
            job.status = "dispatched"

        async def mark_outbox_failed(self, _jid: object, error: str) -> None:
            job.attempts += 1
            job.last_error = error

    class _FlakyQueue:
        def __init__(self) -> None:
            self.fail = True
            self.enqueued: list[uuid.UUID] = []

        async def enqueue_run(self, rid: uuid.UUID) -> None:
            if self.fail:
                raise ConnectionError("Redis offline")
            self.enqueued.append(rid)

        async def enqueue_resume(self, _rid: uuid.UUID, _did: uuid.UUID) -> None:
            return None

        async def close(self) -> None:
            return None

    queue = _FlakyQueue()
    dispatcher = OutboxDispatcher(_FakeOutboxStore(), queue)

    # First attempt fails (Redis down): job stays pending with attempts=1
    d1, f1 = await dispatcher.dispatch_pending()
    assert (d1, f1) == (0, 1)
    assert job.status == "pending"
    assert job.attempts == 1

    # Second attempt succeeds (Redis back): job dispatched once
    queue.fail = False
    d2, f2 = await dispatcher.dispatch_pending()
    assert (d2, f2) == (1, 0)
    assert job.status == "dispatched"
    assert queue.enqueued == [run_id]


# ---------------------------------------------------------------------------
# 9. Mandatory tenant_id Parameter Contracts
# ---------------------------------------------------------------------------
def test_tenant_scoped_repo_methods_require_tenant_id() -> None:
    for cls, method_name in (
        (PolicyRepository, "get_by_id"),
        (PolicyRepository, "resolve_conflict"),
        (RunRepository, "get_by_id"),
        (RunRepository, "get_by_id_for_update"),
        (RunRepository, "list_runs"),
        (RunRepository, "get_by_idempotency_key"),
    ):
        sig = inspect.signature(getattr(cls, method_name))
        param = sig.parameters["tenant_id"]
        assert param.default is inspect.Parameter.empty, (
            f"{cls.__name__}.{method_name} must require tenant_id"
        )
