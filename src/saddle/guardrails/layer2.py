import json
from typing import Any

from pydantic_ai import Agent
from pydantic_ai.models import Model

from saddle.graph.state import RiskAssessment
from saddle.llm.factory import structured_output_for_model
from saddle.llm.metrics import LLMExecutionResult, TrackedProvider, run_agent_tracked


class Layer2RiskJudge:
    """PydanticAI structured hallucination, policy-compliance, and risk evaluator (Layer 2)."""

    def __init__(
        self,
        model: Model,
        *,
        provider: TrackedProvider = "test",
        model_name: str = "test",
    ) -> None:
        self._model = model
        self._provider = provider
        self._model_name = model_name

    async def evaluate(
        self,
        *,
        namespace: str,
        input_payload: dict[str, Any],
        draft_response: str,
        proposed_tool_calls: list[dict[str, Any]],
        retrieved_policies: list[dict[str, Any]],
        l1_signals: dict[str, Any] | None = None,
    ) -> LLMExecutionResult[RiskAssessment]:
        agent: Agent[None, RiskAssessment] = Agent(
            model=self._model,
            output_type=structured_output_for_model(self._model, RiskAssessment),
            instructions=(
                "You are Saddle's Layer-2 Governance Risk & Hallucination Judge. "
                "Verify policy compliance and faithfulness to the retrieved policies. "
                "Output verdict ('allow', 'block', or 'needs_review'), risk_score (0-1), "
                "grounding_score (0-1), concise rationale, and any policy_violations. "
                "If the user's request requires HITL approval under policy (e.g., refund > $50 "
                "or production feature flag change), return verdict='needs_review' so the runtime "
                "pauses for approval instead of only replying with instructions."
            ),
        )
        prompt = json.dumps(
            {
                "namespace": namespace,
                "input_payload": input_payload,
                "retrieved_policies": retrieved_policies,
                "draft_response": draft_response,
                "proposed_tool_calls": proposed_tool_calls,
                "l1_signals": l1_signals or {},
            },
            ensure_ascii=False,
        )
        return await run_agent_tracked(
            agent,
            prompt,
            provider=self._provider,
            model_name=self._model_name,
        )
