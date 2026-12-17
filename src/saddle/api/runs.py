import uuid
from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from saddle.db.models import GovernanceRun, ProviderConfig, RunEvent
from saddle.db.session import get_db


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


router = APIRouter(prefix="/runs", tags=["runs"])


@router.post("", status_code=status.HTTP_202_ACCEPTED, response_model=RunResponse)
async def create_run(
    payload: RunCreate,
    db: Annotated[AsyncSession, Depends(get_db)],
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key", max_length=128)] = None,
) -> RunResponse:
    if idempotency_key is not None:
        existing = await db.scalar(
            select(GovernanceRun).where(GovernanceRun.idempotency_key == idempotency_key)
        )
        if existing is not None:
            return RunResponse.model_validate(existing)

    if payload.provider_config_id is not None:
        provider = await db.get(ProviderConfig, payload.provider_config_id)
        if provider is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Provider config not found",
            )

    run = GovernanceRun(
        idempotency_key=idempotency_key,
        namespace=payload.namespace,
        provider_config_id=payload.provider_config_id,
        input_payload=payload.input_payload,
        status="queued",
    )
    db.add(run)
    await db.flush()

    db.add(
        RunEvent(
            run_id=run.id,
            event_type="run.queued",
            payload={"namespace": payload.namespace},
        )
    )

    try:
        await db.commit()
    except IntegrityError as exc:
        await db.rollback()
        if idempotency_key is not None:
            existing = await db.scalar(
                select(GovernanceRun).where(GovernanceRun.idempotency_key == idempotency_key)
            )
            if existing is not None:
                return RunResponse.model_validate(existing)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Could not create run due to a conflict",
        ) from exc

    await db.refresh(run)
    return RunResponse.model_validate(run)


@router.get("/{run_id}", response_model=RunDetailResponse)
async def get_run(
    run_id: uuid.UUID,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> RunDetailResponse:
    run = await db.get(GovernanceRun, run_id)
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Governance run not found",
        )

    events_stmt = select(RunEvent).where(RunEvent.run_id == run_id).order_by(RunEvent.id.asc())
    events = (await db.scalars(events_stmt)).all()

    return RunDetailResponse(
        **RunResponse.model_validate(run).model_dump(),
        events=[RunEventResponse.model_validate(event) for event in events],
    )
