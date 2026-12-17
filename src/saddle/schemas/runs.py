import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class RunCreate(BaseModel):
    namespace: str = Field(min_length=1, max_length=64)
    input_payload: dict[str, Any]
    provider_config_id: uuid.UUID | None = None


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
