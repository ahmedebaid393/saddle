import uuid

import httpx
from langgraph.checkpoint.memory import MemorySaver
from pydantic_ai.models.test import TestModel

from saddle.graph import GovernanceState, GraphRuntimeDeps, build_governance_graph
from saddle.tools import create_default_tool_registry


async def test_support_tools_lookup_and_refund() -> None:
    registry = create_default_tool_registry()

    results = await registry.execute_tools(
        "support",
        [
            {"tool_name": "lookup_order", "arguments": {"order_id": "ORD-1001"}},
            {
                "tool_name": "issue_refund",
                "arguments": {"order_id": "ORD-1001", "amount_usd": 25.0, "reason": "Damaged box"},
            },
        ],
        hitl_approved=True,
    )

    assert results[0]["success"] is True
    assert results[0]["result"]["found"] is True
    assert results[0]["result"]["amount_usd"] == 35.0

    assert results[1]["success"] is True
    assert results[1]["result"]["status"] == "processed"
    assert results[1]["result"]["amount_usd"] == 25.0


async def test_eng_ops_fetch_github_issue_with_mock_transport_and_flag_toggle() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/repos/acme/saddle/issues/42"
        return httpx.Response(
            200,
            json={
                "number": 42,
                "title": "Fix checkout latency spike",
                "state": "open",
                "labels": [{"name": "p1"}, {"name": "release-blocker"}],
                "user": {"login": "octocat"},
                "html_url": "https://github.com/acme/saddle/issues/42",
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        registry = create_default_tool_registry(http_client=client)
        results = await registry.execute_tools(
            "eng-ops",
            [
                {
                    "tool_name": "fetch_github_issue",
                    "arguments": {"owner": "acme", "repo": "saddle", "issue_number": 42},
                },
                {
                    "tool_name": "toggle_feature_flag",
                    "arguments": {
                        "flag_name": "checkout_v2",
                        "environment": "staging",
                        "enabled": False,
                        "reason": "Mitigate issue #42",
                    },
                },
            ],
            hitl_approved=True,
        )

    assert results[0]["success"] is True
    assert results[0]["result"]["title"] == "Fix checkout latency spike"
    assert results[0]["result"]["labels"] == ["p1", "release-blocker"]

    assert results[1]["success"] is True
    assert results[1]["result"]["previous_state"] is True
    assert results[1]["result"]["new_state"] is False


async def test_namespace_isolation_blocks_cross_namespace_tools() -> None:
    registry = create_default_tool_registry()

    results = await registry.execute_tools(
        "support",
        [
            {
                "tool_name": "toggle_feature_flag",
                "arguments": {
                    "flag_name": "checkout_v2",
                    "environment": "production",
                    "enabled": True,
                    "reason": "Cross-namespace attempt",
                },
            }
        ],
    )

    assert results[0]["success"] is False
    assert "not permitted in namespace 'support'" in results[0]["error"]


async def test_langgraph_allow_node_executes_proposed_tools() -> None:
    registry = create_default_tool_registry()
    draft_model = TestModel(
        custom_output_args={
            "draft_response": "Checking order ORD-1001 for you.",
            "proposed_tool_calls": [
                {"tool_name": "lookup_order", "arguments": {"order_id": "ORD-1001"}}
            ],
            "reasoning": "Low-risk read-only order lookup.",
        }
    )
    judge_model = TestModel(
        custom_output_args={
            "verdict": "allow",
            "risk_score": 0.05,
            "grounding_score": 0.98,
            "rationale": "Read-only lookup is permitted.",
            "policy_violations": [],
        }
    )

    graph = build_governance_graph(
        GraphRuntimeDeps(
            draft_model=draft_model,
            judge_model=judge_model,
            provider_label="test",
            model_name="test",
            tool_executor=registry,
        ),
        checkpointer=MemorySaver(),
    )

    result: GovernanceState = await graph.ainvoke(
        {
            "run_id": str(uuid.uuid4()),
            "namespace": "support",
            "input_payload": {"message": "Look up ORD-1001"},
        },
        config={"configurable": {"thread_id": str(uuid.uuid4())}},
    )

    assert result["final_status"] == "completed"
    assert len(result["tool_results"]) == 1
    assert result["tool_results"][0]["result"]["item"] == "Wireless Mouse"
