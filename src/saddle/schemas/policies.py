import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

PolicyStatus = Literal["active", "conflict_pending", "superseded", "rejected"]
PolicyResolveAction = Literal["replace", "ignore", "keep_both"]


class PolicyIngestRequest(BaseModel):
    namespace: str = Field(
        min_length=1, max_length=64, pattern=r"^[A-Za-z0-9]+([._-][A-Za-z0-9]+)*$"
    )
    title: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=200_000)
    metadata: dict[str, Any] = Field(default_factory=dict)
    provider_config_id: uuid.UUID | None = None


class PolicyResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    namespace: str
    title: str
    content: str
    doc_metadata: dict[str, Any] = Field(serialization_alias="metadata")
    status: PolicyStatus
    superseded_by_id: uuid.UUID | None
    conflict_report: dict[str, Any] | None
    s3_key: str | None
    created_at: datetime
    updated_at: datetime


class PolicyConflictResponse(BaseModel):
    detail: str
    policy_id: uuid.UUID
    status: PolicyStatus = "conflict_pending"
    conflict_report: dict[str, Any]


class PolicyResolveRequest(BaseModel):
    action: PolicyResolveAction
    target_policy_ids: list[uuid.UUID] | None = None
