from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field


class ProposedToolCall(BaseModel):
    tool_name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)


class DraftPlan(BaseModel):
    draft_response: str = Field(description="Draft answer for the user/caller")
    proposed_tool_calls: list[ProposedToolCall] = Field(default_factory=list)
    reasoning: str = Field(default="", description="Brief reasoning referencing relevant policies")


class RiskAssessment(BaseModel):
    verdict: Literal["allow", "block", "needs_review"] = Field(
        description="Required governance verdict: 'allow', 'block', or 'needs_review'."
    )
    risk_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Risk score from 0.0 (safe) to 1.0 (critical).",
    )
    grounding_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Faithfulness/grounding score against retrieved policies (0.0 to 1.0).",
    )
    rationale: str = Field(
        min_length=1,
        description="Required concise explanation justifying the verdict and scores.",
    )
    policy_violations: list[str] = Field(default_factory=list)


class GovernanceState(TypedDict, total=False):
    run_id: str
    tenant_id: str
    namespace: str
    input_payload: dict[str, Any]
    sanitized_input: str
    retrieved_policies: list[dict[str, Any]]
    l1_flags: list[str]
    l1_blocked: bool
    l1_reason: str | None
    draft_response: str
    proposed_tool_calls: list[dict[str, Any]]
    tool_results: list[dict[str, Any]]
    verdict: Literal["allow", "block", "needs_review"]
    risk_score: float
    grounding_score: float
    judge_rationale: str
    policy_violations: list[str]
    revision_count: int
    max_revisions: int
    reviewer_feedback: str | None
    human_action: Literal["approve", "reject", "revise"] | None
    final_status: Literal["completed", "blocked", "waiting_approval"]
    final_output: dict[str, Any]
    metrics: list[dict[str, Any]]
