import uuid
from datetime import datetime
from typing import Annotated, Literal, Self

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field, SecretStr, model_validator
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from saddle.config import Settings, get_settings
from saddle.db.models import ProviderConfig
from saddle.db.session import get_db
from saddle.security import decrypt_secret, encrypt_secret, mask_secret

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


def _to_response(row: ProviderConfig, encryption_key: str) -> ProviderResponse:
    masked_key = (
        mask_secret(decrypt_secret(row.encrypted_api_key, encryption_key))
        if row.encrypted_api_key is not None
        else None
    )
    return ProviderResponse(
        id=row.id,
        name=row.name,
        provider=row.provider,  # type: ignore[arg-type]
        model=row.model,
        base_url=row.base_url,
        masked_api_key=masked_key,
        is_default=row.is_default,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


router = APIRouter(prefix="/providers", tags=["providers"])


@router.post("", status_code=status.HTTP_201_CREATED, response_model=ProviderResponse)
async def create_provider(
    payload: ProviderCreate,
    db: Annotated[AsyncSession, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> ProviderResponse:
    enc_key = settings.encryption_key.get_secret_value()

    if payload.is_default:
        await db.execute(
            update(ProviderConfig)
            .where(ProviderConfig.is_default.is_(True))
            .values(is_default=False)
        )

    encrypted_key = (
        encrypt_secret(payload.api_key.get_secret_value(), enc_key)
        if payload.api_key is not None
        else None
    )
    row = ProviderConfig(
        name=payload.name,
        provider=payload.provider,
        model=payload.model,
        base_url=payload.base_url,
        encrypted_api_key=encrypted_key,
        is_default=payload.is_default,
    )
    db.add(row)
    try:
        await db.commit()
    except IntegrityError as exc:
        await db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Provider with this name already exists",
        ) from exc

    await db.refresh(row)
    return _to_response(row, enc_key)


@router.get("", response_model=list[ProviderResponse])
async def list_providers(
    db: Annotated[AsyncSession, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> list[ProviderResponse]:
    enc_key = settings.encryption_key.get_secret_value()
    stmt = select(ProviderConfig).order_by(ProviderConfig.created_at.desc())
    rows = (await db.scalars(stmt)).all()
    return [_to_response(row, enc_key) for row in rows]


@router.delete("/{provider_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_provider(
    provider_id: uuid.UUID,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> None:
    row = await db.get(ProviderConfig, provider_id)
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Provider not found",
        )
    await db.delete(row)
    await db.commit()
