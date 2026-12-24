import json
import uuid
from types import SimpleNamespace
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from saddle.graph import GraphRuntimeDeps, build_governance_graph
from saddle.llm.metrics import (
    ESTIMATION_SAFETY_MARGIN,
    MAX_POLICY_CONTEXT_CHARS,
    MAX_TOOL_RESULT_CHARS,
    PROVIDER_MAX_OUTPUT_TOKENS,
    estimate_max_run_cost_usd,
    resolve_max_output_tokens,
    run_agent_tracked,
)
from saddle.schemas.runs import MAX_INPUT_PAYLOAD_BYTES


async def test_large_policy_documents_and_long_tool_outputs_are_bounded_at_runtime() -> None:
    """S3 regression: huge retrieved policies & tool results are truncated to estimator bounds."""
    captured_draft_prompts: list[str] = []
    captured_judge_prompts: list[str] = []

    class _HugePolicyRetriever:
        async def retrieve(
            self, _namespace: str, _query: str, top_k: int = 5, *, tenant_id: str = "default"
        ) -> list[dict[str, Any]]:
            del top_k, tenant_id
            return [
                {"policy_id": "p1", "title": "huge_policy.md", "content": "A" * 50_000},
                {"policy_id": "p2", "title": "huge_policy2.md", "content": "B" * 50_000},
            ]

    class _HugeToolExecutor:
        def describe_tools(self, _namespace: str) -> list[dict[str, Any]]:
            return [{"name": "lookup_order", "description": "D" * 10_000}]

        async def execute_tools(
            self,
            _namespace: str,
            _calls: list[dict[str, Any]],
            *,
            hitl_approved: bool = False,
        ) -> list[dict[str, Any]]:
            del hitl_approved
            return [{"tool_name": "lookup_order", "status": "ok", "output": "X" * 50_000}]

    def _draft(messages: list[Any], info: AgentInfo) -> ModelResponse:
        captured_draft_prompts.append(str(messages))
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=info.output_tools[0].name,
                    args={
                        "draft_response": "R" * 20_000,
                        "proposed_tool_calls": [
                            {"tool_name": "lookup_order", "arguments": {"order_id": "ORD-1"}}
                        ],
                        "reasoning": "ok",
                    },
                )
            ]
        )

    def _judge(messages: list[Any], info: AgentInfo) -> ModelResponse:
        captured_judge_prompts.append(str(messages))
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=info.output_tools[0].name,
                    args={
                        "verdict": "allow",
                        "risk_score": 0.1,
                        "grounding_score": 0.9,
                        "rationale": "Safe",
                        "policy_violations": [],
                    },
                )
            ]
        )

    graph = build_governance_graph(
        GraphRuntimeDeps(
            draft_model=FunctionModel(_draft),
            judge_model=FunctionModel(_judge),
            provider_label="test",
            model_name="bounds-test",
            policy_retriever=_HugePolicyRetriever(),
            tool_executor=_HugeToolExecutor(),
        ),
        checkpointer=MemorySaver(),
    )

    state = await graph.ainvoke(
        {
            "run_id": str(uuid.uuid4()),
            "tenant_id": "acme",
            "namespace": "support",
            "input_payload": {"message": "Check order ORD-1"},
        },
        config={"configurable": {"thread_id": f"bounds-{uuid.uuid4()}"}},
    )
    assert state["verdict"] == "allow"
    # 100 KB of policy docs were bounded tightly inside both draft & judge prompts
    assert len(captured_draft_prompts[0]) < MAX_POLICY_CONTEXT_CHARS + 8_000
    assert len(captured_judge_prompts[0]) < MAX_POLICY_CONTEXT_CHARS + 24_000
    # 50 KB tool output was bounded cleanly in final_output
    tool_json = json.dumps(state["tool_results"], ensure_ascii=False)
    assert len(tool_json) <= MAX_TOOL_RESULT_CHARS + 64
    assert "[truncated]" in tool_json


def test_cost_estimator_scales_with_payload_policies_revisions_and_safety_margin() -> None:
    """S3 regression: large payloads, large policy budgets, max_revisions, & safety margin."""
    small = estimate_max_run_cost_usd(
        provider="openai",
        model="gpt-4o",
        max_revisions=0,
        input_payload_bytes=100,
        policy_context_chars=1_000,
        safety_margin=1.0,
    )
    with_margin = estimate_max_run_cost_usd(
        provider="openai",
        model="gpt-4o",
        max_revisions=0,
        input_payload_bytes=100,
        policy_context_chars=1_000,
        safety_margin=ESTIMATION_SAFETY_MARGIN,
    )
    large_payload = estimate_max_run_cost_usd(
        provider="openai",
        model="gpt-4o",
        max_revisions=0,
        input_payload_bytes=MAX_INPUT_PAYLOAD_BYTES,
        policy_context_chars=1_000,
    )
    large_policies = estimate_max_run_cost_usd(
        provider="openai",
        model="gpt-4o",
        max_revisions=0,
        input_payload_bytes=100,
        policy_context_chars=MAX_POLICY_CONTEXT_CHARS,
    )
    max_rev = estimate_max_run_cost_usd(
        provider="openai",
        model="gpt-4o",
        max_revisions=5,
        input_payload_bytes=100,
        policy_context_chars=MAX_POLICY_CONTEXT_CHARS,
    )

    assert with_margin > small
    assert large_payload > with_margin
    assert large_policies > with_margin
    assert max_rev > large_policies


async def test_provider_specific_output_token_limits_enforced_in_run_agent_tracked() -> None:
    """S3 regression: run_agent_tracked enforces provider-clamped ModelSettings(max_tokens=...)."""
    assert resolve_max_output_tokens("ollama", 10_000) == PROVIDER_MAX_OUTPUT_TOKENS["ollama"]
    assert resolve_max_output_tokens("openai", 10_000) == PROVIDER_MAX_OUTPUT_TOKENS["openai"]
    assert resolve_max_output_tokens("anthropic", 10_000) == PROVIDER_MAX_OUTPUT_TOKENS["anthropic"]
    assert resolve_max_output_tokens("gemini", 20_000) == PROVIDER_MAX_OUTPUT_TOKENS["gemini"]

    captured_settings: list[Any] = []

    class _SpyAgent:
        async def run(self, _prompt: str, **kwargs: Any) -> Any:
            captured_settings.append(kwargs.get("model_settings"))
            usage = SimpleNamespace(
                input_tokens=100, output_tokens=50, total_tokens=150, requests=1, cost=None
            )
            return SimpleNamespace(output="ok", usage=usage)

    await run_agent_tracked(
        _SpyAgent(),  # type: ignore[arg-type]
        "hello",
        provider="anthropic",
        model_name="claude-sonnet-4",
        max_output_tokens=99_999,
    )
    assert captured_settings[0] is not None
    assert captured_settings[0]["max_tokens"] == PROVIDER_MAX_OUTPUT_TOKENS["anthropic"]

    await run_agent_tracked(
        _SpyAgent(),  # type: ignore[arg-type]
        "hello",
        provider="ollama",
        model_name="qwen2.5-coder:14b",
        max_output_tokens=99_999,
    )
    assert captured_settings[1]["max_tokens"] == PROVIDER_MAX_OUTPUT_TOKENS["ollama"]
