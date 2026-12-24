import uuid
from datetime import UTC, datetime

import httpx
from cryptography.fernet import Fernet
from langgraph.checkpoint.memory import MemorySaver
from pydantic import SecretStr
from pydantic_ai.models.test import TestModel

from saddle.api.routes.connectors import get_connector_service
from saddle.config import Settings
from saddle.db.models import ToolConnector
from saddle.graph import GovernanceState, GraphRuntimeDeps, build_governance_graph
from saddle.main import create_app
from saddle.services.connectors import ToolConnectorService
from saddle.tools.base import ToolRegistry
from saddle.tools.webhook import (
    build_webhook_tool_definition,
    sign_webhook_payload,
    verify_webhook_signature,
)


class _InMemoryConnectorRepo:
    def __init__(self) -> None:
        self.rows: dict[uuid.UUID, ToolConnector] = {}

    async def create(self, connector: ToolConnector) -> ToolConnector:
        now = datetime.now(UTC)
        connector.id = connector.id or uuid.uuid4()
        connector.created_at = now
        connector.updated_at = now
        self.rows[connector.id] = connector
        return connector

    async def list_all(
        self, *, tenant_id: str = "default", namespace: str | None = None
    ) -> list[ToolConnector]:
        items = [r for r in self.rows.values() if r.tenant_id == tenant_id]
        if namespace is not None:
            items = [r for r in items if r.namespace == namespace]
        return items

    async def get_by_id(
        self, connector_id: uuid.UUID, *, tenant_id: str | None = None
    ) -> ToolConnector | None:
        row = self.rows.get(connector_id)
        if row is None or (tenant_id is not None and row.tenant_id != tenant_id):
            return None
        return row

    async def delete(self, connector: ToolConnector) -> None:
        self.rows.pop(connector.id, None)


async def test_signed_webhook_connector_sends_verifiable_hmac_signature() -> None:
    secret = "whsec_super_secret_123"
    verified_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal verified_calls
        sig = request.headers["X-Saddle-Signature"]
        ts = request.headers["X-Saddle-Timestamp"]
        assert verify_webhook_signature(secret, ts, request.content, sig) is True
        assert request.headers["X-Saddle-Tool"] == "create_jira_ticket"
        verified_calls += 1
        return httpx.Response(200, json={"ticket_id": "OPS-404", "status": "created"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        registry = ToolRegistry()
        registry.register(
            build_webhook_tool_definition(
                name="create_jira_ticket",
                namespace="eng-ops",
                description="Create a Jira ticket in customer workspace",
                endpoint_url="https://hooks.customer.example/tools/jira",
                signing_secret=secret,
                http_client=client,
                trust_http_client=True,
                allow_private=True,
            )
        )
        results = await registry.execute_tools(
            "eng-ops",
            [{"tool_name": "create_jira_ticket", "arguments": {"title": "Prod alert"}}],
            hitl_approved=True,
        )

    assert verified_calls == 1
    assert results[0]["success"] is True
    assert results[0]["result"]["ticket_id"] == "OPS-404"
    assert sign_webhook_payload(secret, "100", b"{}").startswith("sha256=")


async def test_advisory_mode_returns_approved_tool_calls_without_executing() -> None:
    executed = False

    class _SpyToolExecutor:
        def describe_tools(self, _ns: str) -> list[dict[str, object]]:
            return []

        async def execute_tools(
            self, _ns: str, _calls: list[dict[str, object]]
        ) -> list[dict[str, object]]:
            nonlocal executed
            executed = True
            return []

    graph = build_governance_graph(
        GraphRuntimeDeps(
            draft_model=TestModel(
                custom_output_args={
                    "draft_response": "Safe to refund $25.",
                    "proposed_tool_calls": [
                        {"tool_name": "issue_refund", "arguments": {"amount_usd": 25.0}}
                    ],
                    "reasoning": "Under $50 threshold.",
                }
            ),
            judge_model=TestModel(
                custom_output_args={
                    "verdict": "allow",
                    "risk_score": 0.1,
                    "grounding_score": 0.95,
                    "rationale": "Policy compliant.",
                    "policy_violations": [],
                }
            ),
            provider_label="test",
            model_name="test",
            tool_executor=_SpyToolExecutor(),
        ),
        checkpointer=MemorySaver(),
    )

    result: GovernanceState = await graph.ainvoke(
        {
            "run_id": str(uuid.uuid4()),
            "namespace": "support",
            "input_payload": {"message": "Refund $25", "_execution_mode": "advisory"},
        },
        config={"configurable": {"thread_id": str(uuid.uuid4())}},
    )

    assert executed is False
    assert result["final_output"]["execution_mode"] == "advisory"
    assert len(result["final_output"]["approved_tool_calls"]) == 1
    assert result["final_output"]["tool_results"] == []


async def test_connectors_api_masks_signing_secret() -> None:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        encryption_key=SecretStr(Fernet.generate_key().decode()),
        environment="production",
        auth_enabled=True,
        database_url="postgresql+asyncpg://prod_user:str0ng-p4ss@db.internal:5432/saddle",
    )
    repo = _InMemoryConnectorRepo()
    app = create_app()
    app.dependency_overrides[get_connector_service] = lambda: ToolConnectorService(
        repo=repo,  # type: ignore[arg-type]
        settings=settings,
    )

    secret = "whsec_never_expose_me_999"
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        r_create = await client.post(
            "/tools/connectors",
            json={
                "namespace": "eng-ops",
                "name": "pagerduty_page",
                "description": "Page on-call engineer",
                "endpoint_url": "https://hooks.customer.example/pagerduty",
                "signing_secret": secret,
                "risk_level": "high",
            },
        )
        assert r_create.status_code == 201
        assert secret not in r_create.text
        assert r_create.json()["has_signing_secret"] is True

        r_del = await client.delete(f"/tools/connectors/{r_create.json()['id']}")
        assert r_del.status_code == 204
