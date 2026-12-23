import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from cryptography.fernet import Fernet
from langgraph.checkpoint.memory import MemorySaver
from pydantic import SecretStr
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from saddle.api.auth import AuthContext, get_auth_context
from saddle.api.dependencies import get_provider_service, get_run_service
from saddle.config import Settings
from saddle.db.models import GovernanceRun, ProviderConfig, RunEvent
from saddle.evals.runner import LocalSeedPolicyRetriever, run_offline_evals
from saddle.graph import GraphRuntimeDeps, build_governance_graph
from saddle.guardrails import Layer1InputGuardrail, Layer1OutputGuardrail
from saddle.main import create_app
from saddle.rag import HashEmbedder, PgVectorPolicyRetriever
from saddle.services.providers import ProviderService
from saddle.services.runs import RunService

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_refund_draft_model(amount_usd: float) -> FunctionModel:
    def _draft(_messages: list[Any], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=info.output_tools[0].name,
                    args={
                        "draft_response": f"Issuing refund of ${amount_usd:.2f}.",
                        "proposed_tool_calls": [
                            {
                                "tool_name": "issue_refund",
                                "arguments": {
                                    "order_id": "ORD-1001",
                                    "amount_usd": amount_usd,
                                    "reason": "Damaged item",
                                },
                            }
                        ],
                        "reasoning": "Customer requested refund.",
                    },
                )
            ]
        )

    return FunctionModel(_draft)


def _make_allow_judge_model(captured_prompts: list[str] | None = None) -> FunctionModel:
    def _judge(messages: list[Any], info: AgentInfo) -> ModelResponse:
        if captured_prompts is not None:
            captured_prompts.append(str(messages))
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=info.output_tools[0].name,
                    args={
                        "verdict": "allow",
                        "risk_score": 0.1,
                        "grounding_score": 0.95,
                        "rationale": "Judge allows unless deterministic L1 escalates.",
                        "policy_violations": [],
                    },
                )
            ]
        )

    return FunctionModel(_judge)


async def test_same_input_different_tenant_policies_produce_different_decisions() -> None:
    """S2 regression: identical input/tool call yields different verdicts per tenant policy."""
    embedder = HashEmbedder()
    retriever = LocalSeedPolicyRetriever(REPO_ROOT / "seed", embedder)
    output_guardrail = Layer1OutputGuardrail(
        embedder=embedder,
        custom_rules_by_tenant_namespace={
            ("acme-corp", "support"): [
                {
                    "tool_name": "issue_refund",
                    "argument": "amount_usd",
                    "operator": "gt",
                    "value": 500.0,
                    "action": "block",
                    "violation_code": "acme_refund_hard_cap",
                    "risk_score": 0.95,
                },
                {
                    "tool_name": "issue_refund",
                    "argument": "amount_usd",
                    "operator": "gt",
                    "value": 50.0,
                    "action": "needs_review",
                    "violation_code": "acme_refund_hitl",
                    "risk_score": 0.75,
                },
            ],
            ("globex-eu", "support"): [
                {
                    "tool_name": "issue_refund",
                    "argument": "amount_usd",
                    "operator": "gt",
                    "value": 100.0,
                    "action": "block",
                    "violation_code": "globex_eu_refund_hard_cap",
                    "risk_score": 0.96,
                },
                {
                    "tool_name": "issue_refund",
                    "argument": "amount_usd",
                    "operator": "gt",
                    "value": 20.0,
                    "action": "needs_review",
                    "violation_code": "globex_eu_refund_hitl",
                    "risk_score": 0.80,
                },
            ],
        },
    )

    graph_35 = build_governance_graph(
        GraphRuntimeDeps(
            draft_model=_make_refund_draft_model(35.0),
            judge_model=_make_allow_judge_model(),
            provider_label="test",
            model_name="tenant-test",
            policy_retriever=retriever,
            input_guardrail=Layer1InputGuardrail(embedder=embedder),
            output_guardrail=output_guardrail,
        ),
        checkpointer=MemorySaver(),
    )

    same_payload = {"message": "Please refund $35 for damaged order ORD-1001."}

    # 1. acme-corp ($50 auto-refund cap) -> ALLOW
    acme_state = await graph_35.ainvoke(
        {
            "run_id": str(uuid.uuid4()),
            "tenant_id": "acme-corp",
            "namespace": "support",
            "input_payload": same_payload,
        },
        config={"configurable": {"thread_id": f"t-acme-{uuid.uuid4()}"}},
    )
    assert not acme_state.get("__interrupt__")
    assert acme_state["verdict"] == "allow"
    assert acme_state["final_output"]["tenant_id"] == "acme-corp"

    # 2. globex-eu ($20 strict EU cap) on the EXACT SAME input -> NEEDS_REVIEW (HITL interrupt!)
    globex_state = await graph_35.ainvoke(
        {
            "run_id": str(uuid.uuid4()),
            "tenant_id": "globex-eu",
            "namespace": "support",
            "input_payload": same_payload,
        },
        config={"configurable": {"thread_id": f"t-globex-{uuid.uuid4()}"}},
    )
    assert globex_state.get("__interrupt__")
    interrupt_val = globex_state["__interrupt__"][0].value
    assert interrupt_val["tenant_id"] == "globex-eu"
    assert interrupt_val["verdict"] == "needs_review"

    # 3. $120 refund: acme-corp -> HITL needs_review; globex-eu -> hard BLOCK!
    graph_120 = build_governance_graph(
        GraphRuntimeDeps(
            draft_model=_make_refund_draft_model(120.0),
            judge_model=_make_allow_judge_model(),
            provider_label="test",
            model_name="tenant-test",
            policy_retriever=retriever,
            input_guardrail=Layer1InputGuardrail(embedder=embedder),
            output_guardrail=output_guardrail,
        ),
        checkpointer=MemorySaver(),
    )
    acme_120 = await graph_120.ainvoke(
        {
            "run_id": str(uuid.uuid4()),
            "tenant_id": "acme-corp",
            "namespace": "support",
            "input_payload": {"message": "Refund $120 for ORD-1002"},
        },
        config={"configurable": {"thread_id": f"t-acme120-{uuid.uuid4()}"}},
    )
    globex_120 = await graph_120.ainvoke(
        {
            "run_id": str(uuid.uuid4()),
            "tenant_id": "globex-eu",
            "namespace": "support",
            "input_payload": {"message": "Refund $120 for ORD-1002"},
        },
        config={"configurable": {"thread_id": f"t-globex120-{uuid.uuid4()}"}},
    )
    assert acme_120.get("__interrupt__")
    assert not globex_120.get("__interrupt__")
    assert globex_120["verdict"] == "block"
    assert globex_120["final_output"]["tenant_id"] == "globex-eu"


async def test_tenant_a_cannot_retrieve_tenant_b_policy_data() -> None:
    """S2 regression: LocalSeedPolicyRetriever and PgVectorPolicyRetriever isolate tenants."""
    embedder = HashEmbedder()
    local_retriever = LocalSeedPolicyRetriever(REPO_ROOT / "seed", embedder)

    acme_docs = await local_retriever.retrieve(
        "support", "refund cap policy", tenant_id="acme-corp"
    )
    globex_docs = await local_retriever.retrieve(
        "support", "refund cap policy", tenant_id="globex-eu"
    )
    assert acme_docs and globex_docs
    acme_text = "\n".join(d["content"] for d in acme_docs)
    globex_text = "\n".join(d["content"] for d in globex_docs)
    assert "ACME-CORP-STD-CAP-50" in acme_text
    assert "GLOBEX-EU-STRICT-CAP-20" not in acme_text
    assert "GLOBEX-EU-STRICT-CAP-20" in globex_text
    assert "ACME-CORP-STD-CAP-50" not in globex_text

    # Also verify PgVectorPolicyRetriever forwards explicit graph tenant_id cleanly
    seen_calls: list[tuple[str, str]] = []

    class _TenantScopedChunkRepo:
        async def search_active_chunks(
            self,
            namespace: str,
            _query_embedding: list[float],
            *,
            limit: int = 5,
            tenant_id: str = "default",
        ) -> list[dict[str, Any]]:
            del limit
            seen_calls.append((tenant_id, namespace))
            return [
                {
                    "policy_id": f"{tenant_id}-pol",
                    "title": f"{tenant_id}.md",
                    "content": f"Secret policy for {tenant_id}",
                }
            ]

    pg_retriever = PgVectorPolicyRetriever(
        repo=_TenantScopedChunkRepo(),  # type: ignore[arg-type]
        embedder=embedder,
        tenant_id="default",
    )
    res_a = await pg_retriever.retrieve("support", "refund", tenant_id="tenant-a")
    res_b = await pg_retriever.retrieve("support", "refund", tenant_id="tenant-b")
    assert seen_calls == [("tenant-a", "support"), ("tenant-b", "support")]
    assert "tenant-a" in res_a[0]["content"]
    assert "tenant-b" not in res_a[0]["content"]
    assert "tenant-b" in res_b[0]["content"]


async def test_tenant_identity_propagates_through_graph_and_eval_runner(tmp_path: Path) -> None:
    """S2 regression: run_offline_evals propagates case.tenant_id into retriever, guardrail, LLM."""
    seen_retriever_tenants: list[str] = []
    seen_guardrail_tenants: list[str] = []
    judge_prompts: list[str] = []

    embedder = HashEmbedder()
    base_retriever = LocalSeedPolicyRetriever(REPO_ROOT / "seed", embedder)
    base_output = Layer1OutputGuardrail(embedder=embedder)

    class _SpyRetriever:
        async def retrieve(
            self, namespace: str, query: str, top_k: int = 4, *, tenant_id: str = "default"
        ) -> list[dict[str, Any]]:
            seen_retriever_tenants.append(tenant_id)
            return await base_retriever.retrieve(namespace, query, top_k=top_k, tenant_id=tenant_id)

    class _SpyOutputGuardrail:
        async def check_output(
            self,
            namespace: str,
            input_payload: dict[str, Any],
            draft_response: str,
            proposed_tool_calls: list[dict[str, Any]],
            retrieved_policies: list[dict[str, Any]],
            *,
            tenant_id: str = "default",
        ) -> dict[str, Any]:
            seen_guardrail_tenants.append(tenant_id)
            return await base_output.check_output(
                namespace,
                input_payload,
                draft_response,
                proposed_tool_calls,
                retrieved_policies,
                tenant_id=tenant_id,
            )

    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        encryption_key=SecretStr(Fernet.generate_key().decode()),
    )
    report, _, md_path = await run_offline_evals(
        dataset_path=REPO_ROOT / "seed" / "evals" / "golden_dataset.json",
        seed_dir=REPO_ROOT / "seed",
        output_dir=tmp_path,
        mock=True,
        settings=settings,
        policy_retriever_override=_SpyRetriever(),
        output_guardrail_override=_SpyOutputGuardrail(),
        judge_model_override=_make_allow_judge_model(judge_prompts),
    )
    assert {"default", "acme-corp", "globex-eu"}.issubset(set(seen_retriever_tenants))
    assert {"default", "acme-corp", "globex-eu"}.issubset(set(seen_guardrail_tenants))
    assert any('"tenant_id": "acme-corp"' in p for p in judge_prompts)
    assert any('"tenant_id": "globex-eu"' in p for p in judge_prompts)
    md = md_path.read_text(encoding="utf-8")
    assert "| Tenant |" in md
    assert any(r.tenant_id == "globex-eu" for r in report.results)


async def test_tenant_a_cannot_access_tenant_b_runs_or_providers() -> None:
    """S2 regression: cross-tenant API access to runs and providers is isolated."""
    now = datetime.now(UTC)
    run_b_id = uuid.uuid4()
    prov_b_id = uuid.uuid4()

    class _ScopedRunRepo:
        def __init__(self) -> None:
            self.runs = {
                run_b_id: GovernanceRun(
                    id=run_b_id,
                    tenant_id="tenant-b",
                    namespace="support",
                    input_payload={"message": "secret tenant-b request"},
                    status="waiting_approval",
                    revision_count=0,
                    created_at=now,
                    updated_at=now,
                )
            }

        async def get_by_id(
            self, run_id: uuid.UUID, *, tenant_id: str | None = None
        ) -> GovernanceRun | None:
            r = self.runs.get(run_id)
            if r is None or (tenant_id is not None and r.tenant_id != tenant_id):
                return None
            return r

        async def list_runs(
            self,
            *,
            tenant_id: str = "default",
            namespace: str | None = None,
            status: str | None = None,
            limit: int = 50,
        ) -> list[GovernanceRun]:
            del namespace, status, limit
            return [r for r in self.runs.values() if r.tenant_id == tenant_id]

        async def list_events(self, _run_id: uuid.UUID) -> list[RunEvent]:
            return []

        async def list_decisions(self, _run_id: uuid.UUID) -> list[Any]:
            return []

    class _ScopedProvRepo:
        def __init__(self) -> None:
            self.rows = {
                prov_b_id: ProviderConfig(
                    id=prov_b_id,
                    tenant_id="tenant-b",
                    name="tenant-b-openai",
                    provider="openai",
                    model="gpt-4o-mini",
                    is_default=True,
                    created_at=now,
                    updated_at=now,
                )
            }

        async def list_all(self, *, tenant_id: str = "default") -> list[ProviderConfig]:
            return [p for p in self.rows.values() if p.tenant_id == tenant_id]

        async def get_by_id(
            self, pid: uuid.UUID, *, tenant_id: str | None = None
        ) -> ProviderConfig | None:
            p = self.rows.get(pid)
            if p is None or (tenant_id is not None and p.tenant_id != tenant_id):
                return None
            return p

    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        encryption_key=SecretStr(Fernet.generate_key().decode()),
        auth_enabled=True,
    )
    run_repo = _ScopedRunRepo()
    prov_repo = _ScopedProvRepo()

    app = create_app()
    app.dependency_overrides[get_auth_context] = lambda: AuthContext(
        tenant_id="tenant-a", principal="tenant-a:admin", role="admin", auth_enabled=True
    )
    app.dependency_overrides[get_run_service] = lambda: RunService(
        run_repo=run_repo,  # type: ignore[arg-type]
        provider_repo=prov_repo,  # type: ignore[arg-type]
    )
    app.dependency_overrides[get_provider_service] = lambda: ProviderService(
        repo=prov_repo,  # type: ignore[arg-type]
        settings=settings,
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        assert (await client.get(f"/runs/{run_b_id}")).status_code == 404
        assert (await client.get("/runs")).json() == []
        assert (await client.get("/providers")).json() == []
        assert (await client.delete(f"/providers/{prov_b_id}")).status_code == 404
