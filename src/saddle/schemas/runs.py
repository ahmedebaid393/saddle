import uuid
from datetime import datetime
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

DecisionAction = Literal["approve", "reject", "revise"]


class RunCreate(BaseModel):
    namespace: str = Field(min_length=1, max_length=64)
    input_payload: dict[str, Any]
    provider_config_id: uuid.UUID | None = None


class HumanDecisionCreate(BaseModel):
    reviewer: str = Field(min_length=1, max_length=120)
    action: DecisionAction
    feedback: str | None = Field(default=None, max_length=4000)

    @model_validator(mode="after")
    def validate_revise_feedback(self) -> Self:
        if self.action == "revise" and (self.feedback is None or not self.feedback.strip()):
            raise ValueError("feedback is required when action is 'revise'")
        return self


class HumanDecisionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    run_id: uuid.UUID
    reviewer: str
    action: DecisionAction
    feedback: str | None
    created_at: datetime


class RunEventResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    event_type: str
    node_name: str | None
    payload: dict[str, Any]
    created_at: datetime


class RunResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    idempotency_key: str | None
    namespace: str
    provider_config_id: uuid.UUID | None
    input_payload: dict[str, Any]
    status: str
    verdict: str | None
    risk_score: float | None
    revision_count: int
    final_output: dict[str, Any] | None
    token_usage: dict[str, Any] | None
    estimated_cost_usd: float | None
    latency_ms: int | None
    created_at: datetime
    updated_at: datetime


class RunDetailResponse(RunResponse):
    events: list[RunEventResponse] = Field(default_factory=list)
    decisions: list[HumanDecisionResponse] = Field(default_factory=list)
