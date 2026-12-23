import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

RoleType = Literal["admin", "reviewer", "runner"]


class ApiKeyCreate(BaseModel):
    tenant_id: str = Field(
        default="default",
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9]+([._-][A-Za-z0-9]+)*$",
    )
    name: str = Field(min_length=1, max_length=120)
    role: RoleType = "runner"


class ApiKeyResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    tenant_id: str
    name: str
    key_prefix: str
    role: RoleType
    is_active: bool
    created_at: datetime
    last_used_at: datetime | None


class ApiKeyCreatedResponse(ApiKeyResponse):
    """Returned ONCE on creation; plaintext API key is never stored or retrievable again."""

    api_key: str
