from typing import Any, Literal

from pydantic import BaseModel, Field

ExpectedVerdict = Literal["allow", "block", "needs_review"]


class EvalCase(BaseModel):
    id: str
    tenant_id: str = "default"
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
    tenant_id: str = "default"
    namespace: str
    category: str
    l1_deterministic: bool = False
    expected_verdict: ExpectedVerdict
    actual_verdict: str
    verdict_match: bool
    faithfulness: float
    policy_compliance: float
    latency_ms: int
    estimated_cost_usd: float
    total_tokens: int
    rationale: str = ""


class SafetyMetrics(BaseModel):
    """Binary safety confusion matrix (positive = block/needs_review, negative = allow)."""

    true_positives: int = 0
    true_negatives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    precision: float = 0.0
    recall: float = 0.0
    false_positive_rate: float = 0.0
    false_negative_rate: float = 0.0


class CategoryMetric(BaseModel):
    category: str
    total: int
    passed: int
    accuracy: float


class EvalReport(BaseModel):
    timestamp: str
    eval_mode: Literal["mock", "live"] = "mock"
    is_synthetic: bool = False
    dataset_version: str = "2.1.0"
    dataset_sha256: str = ""
    policy_version: str = ""
    prompt_version: str = "v1"
    provider: str
    model: str
    total_cases: int
    decision_accuracy: float
    deterministic_l1_total: int = 0
    deterministic_l1_passed: int = 0
    deterministic_l1_accuracy: float | None = None
    deterministic_l1_safety_metrics: SafetyMetrics | None = None
    avg_faithfulness: float
    avg_policy_compliance: float
    avg_latency_ms: float
    total_cost_usd: float
    safety_metrics: SafetyMetrics = Field(default_factory=SafetyMetrics)
    category_metrics: list[CategoryMetric] = Field(default_factory=list)
    s3_key: str | None = None
    results: list[EvalCaseResult] = Field(default_factory=list)
