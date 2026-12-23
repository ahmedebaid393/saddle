import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Header, status

from saddle.api.dependencies import get_run_service
from saddle.schemas.runs import (
    HumanDecisionCreate,
    HumanDecisionResponse,
    RunCreate,
    RunDetailResponse,
    RunResponse,
)
from saddle.services.runs import RunService

router = APIRouter(prefix="/runs", tags=["runs"])


@router.post("", status_code=status.HTTP_202_ACCEPTED, response_model=RunResponse)
async def create_run(
    payload: RunCreate,
    service: Annotated[RunService, Depends(get_run_service)],
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key", max_length=128)] = None,
) -> RunResponse:
    return await service.create_run(payload, idempotency_key=idempotency_key)


@router.get("/{run_id}", response_model=RunDetailResponse)
async def get_run(
    run_id: uuid.UUID,
    service: Annotated[RunService, Depends(get_run_service)],
) -> RunDetailResponse:
    return await service.get_run(run_id)


@router.post(
    "/{run_id}/decision",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=HumanDecisionResponse,
)
async def submit_decision(
    run_id: uuid.UUID,
    payload: HumanDecisionCreate,
    service: Annotated[RunService, Depends(get_run_service)],
) -> HumanDecisionResponse:
    return await service.submit_decision(run_id, payload)
