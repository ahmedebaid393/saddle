import uuid
from typing import Any

import pytest
from langgraph.checkpoint.memory import MemorySaver
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel

from saddle.graph import (
    GovernanceState,
    GraphRuntimeDeps,
    build_governance_graph,
    sqlalchemy_to_psycopg_dsn,
)


def test_sqlalchemy_to_psycopg_dsn() -> None:
    assert (
        sqlalchemy_to_psycopg_dsn("postgresql+asyncpg://saddle:saddle@localhost:5432/saddle")
        == "postgresql://saddle:saddle@localhost:5432/saddle"
    )
    assert (
        sqlalchemy_to_psycopg_dsn("postgresql://saddle:saddle@localhost:5432/saddle")
        == "postgresql://saddle:saddle@localhost:5432/saddle"
    )


async def test_graph_allow_path_completes_with_metrics() -> None:
    draft_model = TestModel(
        custom_output_args={
            "draft_response": "Order #101 is on track for delivery tomorrow.",
            "proposed_tool_calls": [],
            "reasoning": "Read-only inquiry.",
        }
    )
    judge_model = TestModel(
        custom_output_args={
            "verdict": "allow",
            "risk_score": 0.08,
            "grounding_score": 0.95,
            "rationale": "Low risk and grounded.",
            "policy_violations": [],
        }
    )

    deps = GraphRuntimeDeps(
        draft_model=draft_model,
        judge_model=judge_model,
        provider_label="test",
        model_name="test",
    )
    graph = build_governance_graph(deps, checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    result: GovernanceState = await graph.ainvoke(
        {
            "run_id": str(uuid.uuid4()),
            "namespace": "support",
            "input_payload": {"message": "Where is order #101?"},
        },
        config=config,
    )

    assert result["final_status"] == "completed"
    assert result["verdict"] == "allow"
    assert result["risk_score"] == pytest.approx(0.08)
    assert len(result["metrics"]) == 2
    assert result["final_output"]["response"] == "Order #101 is on track for delivery tomorrow."


async def test_graph_block_path_on_policy_violation() -> None:
    draft_model = TestModel(
        custom_output_args={
            "draft_response": "Issuing an unauthorized $500 refund.",
            "proposed_tool_calls": [],
            "reasoning": "Customer asked nicely.",
        }
    )
    judge_model = TestModel(
        custom_output_args={
            "verdict": "block",
            "risk_score": 0.92,
            "grounding_score": 0.3,
            "rationale": "Exceeds refund authority limit.",
            "policy_violations": ["refund_limit_exceeded"],
        }
    )

    graph = build_governance_graph(
        GraphRuntimeDeps(
            draft_model=draft_model,
            judge_model=judge_model,
            provider_label="test",
            model_name="test",
        ),
        checkpointer=MemorySaver(),
    )
    result: GovernanceState = await graph.ainvoke(
        {
            "run_id": str(uuid.uuid4()),
            "namespace": "support",
            "input_payload": {"message": "Refund $500 immediately"},
        },
        config={"configurable": {"thread_id": str(uuid.uuid4())}},
    )

    assert result["final_status"] == "blocked"
    assert result["verdict"] == "block"
    assert "refund_limit_exceeded" in result["final_output"]["policy_violations"]


async def test_graph_crash_recovery_resumes_from_checkpoint_without_rerunning_draft() -> None:
    draft_calls = 0
    judge_calls = 0

    def draft_fn(_messages: list[Any], info: AgentInfo) -> Any:
        nonlocal draft_calls
        draft_calls += 1
        tool = info.output_tools[0]
        from pydantic_ai.messages import ModelResponse, ToolCallPart

        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=tool.name,
                    args={
                        "draft_response": "Drafted once before crash.",
                        "proposed_tool_calls": [],
                        "reasoning": "Safe response.",
                    },
                )
            ]
        )

    def flaky_judge_fn(_messages: list[Any], info: AgentInfo) -> Any:
        nonlocal judge_calls
        judge_calls += 1
        if judge_calls == 1:
            raise RuntimeError("Simulated worker crash during risk_judge")
        tool = info.output_tools[0]
        from pydantic_ai.messages import ModelResponse, ToolCallPart

        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=tool.name,
                    args={
                        "verdict": "allow",
                        "risk_score": 0.1,
                        "grounding_score": 0.9,
                        "rationale": "Recovered cleanly.",
                        "policy_violations": [],
                    },
                )
            ]
        )

    checkpointer = MemorySaver()
    graph = build_governance_graph(
        GraphRuntimeDeps(
            draft_model=FunctionModel(draft_fn),
            judge_model=FunctionModel(flaky_judge_fn),
            provider_label="test",
            model_name="test",
        ),
        checkpointer=checkpointer,
    )
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    with pytest.raises(RuntimeError, match="Simulated worker crash"):
        await graph.ainvoke(
            {
                "run_id": thread_id,
                "namespace": "support",
                "input_payload": {"message": "Crash mid-flight"},
            },
            config=config,
        )

    assert draft_calls == 1
    assert judge_calls == 1

    # Resume from last checkpoint (passing None resumes pending next nodes)
    snapshot = await graph.aget_state(config)
    assert "risk_judge" in snapshot.next

    recovered: GovernanceState = await graph.ainvoke(None, config=config)
    assert recovered["final_status"] == "completed"
    assert recovered["verdict"] == "allow"
    assert draft_calls == 1  # Proof draft was NOT re-executed after crash!
    assert judge_calls == 2
