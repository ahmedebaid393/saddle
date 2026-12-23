import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr

ToolRiskLevel = Literal["low", "medium", "high"]


class ToolConnectorCreate(BaseModel):
    namespace: str = Field(
        min_length=1, max_length=64, pattern=r"^[A-Za-z0-9]+([._-][A-Za-z0-9]+)*$"
    )
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=2000)
    endpoint_url: str = Field(min_length=1, max_length=512)
    signing_secret: SecretStr | None = None
    risk_level: ToolRiskLevel = "high"
    parameters_schema: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )
    timeout_seconds: float = Field(default=10.0, ge=1.0, le=60.0)


class ToolConnectorResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    tenant_id: str
    namespace: str
    name: str
    description: str
    endpoint_url: str
    has_signing_secret: bool
    risk_level: ToolRiskLevel
    parameters_schema: dict[str, Any]
    timeout_seconds: float
    is_active: bool
    created_at: datetime
    updated_at: datetime
