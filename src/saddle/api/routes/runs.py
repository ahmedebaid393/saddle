import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Header, Query, status
from fastapi.responses import StreamingResponse

from saddle.api.auth import AuthContext, require_roles
from saddle.api.dependencies import get_run_service, get_run_stream_service
from saddle.schemas.runs import (
    HumanDecisionCreate,
    HumanDecisionResponse,
    RunCreate,
    RunDetailResponse,
    RunResponse,
)
from saddle.services.runs import RunService
from saddle.services.streaming import RunStreamService

router = APIRouter(prefix="/runs", tags=["runs"])


@router.post("", status_code=status.HTTP_202_ACCEPTED, response_model=RunResponse)
async def create_run(
    payload: RunCreate,
    auth: Annotated[AuthContext, Depends(require_roles("admin", "reviewer", "runner"))],
    service: Annotated[RunService, Depends(get_run_service)],
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key", max_length=128)] = None,
) -> RunResponse:
    return await service.create_run(
        payload,
        idempotency_key=idempotency_key,
        tenant_id=auth.tenant_id,
    )


@router.get("", response_model=list[RunResponse])
async def list_runs(
    auth: Annotated[AuthContext, Depends(require_roles("admin", "reviewer", "runner"))],
    service: Annotated[RunService, Depends(get_run_service)],
    namespace: Annotated[str | None, Query()] = None,
    run_status: Annotated[str | None, Query(alias="status")] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> list[RunResponse]:
    return await service.list_runs(
        tenant_id=auth.tenant_id,
        namespace=namespace,
        status=run_status,
        limit=limit,
    )


@router.get("/{run_id}", response_model=RunDetailResponse)
async def get_run(
    run_id: uuid.UUID,
    auth: Annotated[AuthContext, Depends(require_roles("admin", "reviewer", "runner"))],
    service: Annotated[RunService, Depends(get_run_service)],
) -> RunDetailResponse:
    return await service.get_run(run_id, tenant_id=auth.tenant_id)


@router.get("/{run_id}/stream")
async def stream_run(
    run_id: uuid.UUID,
    auth: Annotated[AuthContext, Depends(require_roles("admin", "reviewer", "runner"))],
    stream_service: Annotated[RunStreamService, Depends(get_run_stream_service)],
    last_event_id: Annotated[str | None, Header(alias="Last-Event-ID")] = None,
) -> StreamingResponse:
    await stream_service.ensure_run_exists(run_id, tenant_id=auth.tenant_id)
    parsed_last_id = int(last_event_id) if last_event_id and last_event_id.isdigit() else 0
    return StreamingResponse(
        stream_service.stream(run_id, last_event_id=parsed_last_id, tenant_id=auth.tenant_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post(
    "/{run_id}/decision",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=HumanDecisionResponse,
)
async def submit_decision(
    run_id: uuid.UUID,
    payload: HumanDecisionCreate,
    auth: Annotated[AuthContext, Depends(require_roles("admin", "reviewer"))],
    service: Annotated[RunService, Depends(get_run_service)],
) -> HumanDecisionResponse:
    reviewer_override = auth.principal if auth.auth_enabled else None
    return await service.submit_decision(
        run_id,
        payload,
        tenant_id=auth.tenant_id,
        reviewer_override=reviewer_override,
    )
