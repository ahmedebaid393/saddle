import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query, status
from fastapi.responses import JSONResponse

from saddle.api.auth import AuthContext, require_roles
from saddle.api.dependencies import get_policy_service
from saddle.schemas.policies import (
    PolicyConflictResponse,
    PolicyIngestRequest,
    PolicyResolveRequest,
    PolicyResponse,
)
from saddle.services.policies import PolicyService

router = APIRouter(prefix="/policies", tags=["policies"])


@router.post(
    "/ingest",
    status_code=status.HTTP_201_CREATED,
    response_model=PolicyResponse,
    responses={409: {"model": PolicyConflictResponse}},
)
async def ingest_policy(
    payload: PolicyIngestRequest,
    auth: Annotated[AuthContext, Depends(require_roles("admin"))],
    service: Annotated[PolicyService, Depends(get_policy_service)],
) -> PolicyResponse | JSONResponse:
    policy, is_conflict = await service.ingest(payload, tenant_id=auth.tenant_id)
    if is_conflict:
        conflict_body = PolicyConflictResponse(
            detail="Policy conflict detected; resolve via POST /policies/{id}/resolve",
            policy_id=policy.id,
            status="conflict_pending",
            conflict_report=policy.conflict_report or {},
        )
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content=conflict_body.model_dump(mode="json"),
        )
    return policy


@router.get("", response_model=list[PolicyResponse])
async def list_policies(
    auth: Annotated[AuthContext, Depends(require_roles("admin", "reviewer", "runner"))],
    service: Annotated[PolicyService, Depends(get_policy_service)],
    namespace: Annotated[str | None, Query()] = None,
    policy_status: Annotated[str | None, Query(alias="status")] = None,
) -> list[PolicyResponse]:
    return await service.list_policies(
        tenant_id=auth.tenant_id,
        namespace=namespace,
        status=policy_status,
    )


@router.post("/{policy_id}/resolve", response_model=PolicyResponse)
async def resolve_policy_conflict(
    policy_id: uuid.UUID,
    payload: PolicyResolveRequest,
    auth: Annotated[AuthContext, Depends(require_roles("admin", "reviewer"))],
    service: Annotated[PolicyService, Depends(get_policy_service)],
) -> PolicyResponse:
    return await service.resolve(policy_id, payload, tenant_id=auth.tenant_id)
