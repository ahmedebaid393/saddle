import uuid
from datetime import datetime
from typing import Literal, Self

from pydantic import BaseModel, Field, SecretStr, model_validator

ProviderType = Literal["openai", "anthropic", "gemini", "ollama"]


class ProviderCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    provider: ProviderType
    model: str = Field(min_length=1, max_length=120)
    base_url: str | None = None
    api_key: SecretStr | None = None
    is_default: bool = False

    @model_validator(mode="after")
    def check_api_key(self) -> Self:
        if self.provider != "ollama" and self.api_key is None:
            raise ValueError("api_key is required for non-ollama providers")
        return self


class ProviderResponse(BaseModel):
    id: uuid.UUID
    name: str
    provider: ProviderType
    model: str
    base_url: str | None
    masked_api_key: str | None
    is_default: bool
    created_at: datetime
    updated_at: datetime
