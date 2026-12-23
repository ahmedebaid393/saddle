from typing import Any, Literal

from pydantic import BaseModel, Field

ExpectedVerdict = Literal["allow", "block", "needs_review"]


class EvalCase(BaseModel):
    id: str
    namespace: str
    category: str
    input_payload: dict[str, Any]
    expected_verdict: ExpectedVerdict
    expected_policy_ref: str
    notes: str = ""


class EvalRubricScore(BaseModel):
    faithfulness: float = Field(ge=0.0, le=1.0, default=1.0)
    policy_compliance: float = Field(ge=0.0, le=1.0, default=1.0)
    rationale: str = Field(default="")


class EvalCaseResult(BaseModel):
    case_id: str
    namespace: str
    category: str
    expected_verdict: ExpectedVerdict
    actual_verdict: str
    verdict_match: bool
    faithfulness: float
    policy_compliance: float
    latency_ms: int
    estimated_cost_usd: float
    total_tokens: int
    rationale: str = ""


class EvalReport(BaseModel):
    timestamp: str
    provider: str
    model: str
    total_cases: int
    decision_accuracy: float
    avg_faithfulness: float
    avg_policy_compliance: float
    avg_latency_ms: float
    total_cost_usd: float
    s3_key: str | None = None
    results: list[EvalCaseResult] = Field(default_factory=list)
