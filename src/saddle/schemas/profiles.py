import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

RuleOperator = Literal["gt", "gte", "lt", "lte", "eq", "neq", "in", "always"]
RuleAction = Literal["block", "needs_review"]


class PolicyRuleSpec(BaseModel):
    tool_name: str = Field(min_length=1, max_length=120)
    argument: str | None = Field(default=None, max_length=120)
    operator: RuleOperator = "always"
    value: Any = None
    action: RuleAction = "needs_review"
    violation_code: str = Field(min_length=1, max_length=120)
    risk_score: float = Field(ge=0.0, le=1.0, default=0.75)


class PolicyProfileUpsert(BaseModel):
    namespace: str = Field(
        min_length=1, max_length=64, pattern=r"^[A-Za-z0-9]+([._-][A-Za-z0-9]+)*$"
    )
    description: str = Field(default="", max_length=2000)
    max_revisions: int = Field(default=3, ge=0, le=20)
    risk_review_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    grounding_min_score: float = Field(default=0.6, ge=0.0, le=1.0)
    rules: list[PolicyRuleSpec] = Field(default_factory=list)
    rate_limit_rpm: int = Field(default=60, ge=1, le=10000)
    monthly_budget_usd: float | None = Field(default=None, gt=0.0)


class PolicyProfileResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    tenant_id: str
    namespace: str
    description: str
    max_revisions: int
    risk_review_threshold: float
    grounding_min_score: float
    rules: list[dict[str, Any]]
    rate_limit_rpm: int
    monthly_budget_usd: float | None
    created_at: datetime
    updated_at: datetime
