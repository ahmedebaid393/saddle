import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, status
from sqlalchemy.ext.asyncio import AsyncSession

from saddle.api.auth import AuthContext, require_roles
from saddle.db.session import get_db
from saddle.repositories.auth import ApiKeyRepository
from saddle.schemas.auth import ApiKeyCreate, ApiKeyCreatedResponse, ApiKeyResponse
from saddle.services.auth import AuthService

router = APIRouter(prefix="/auth", tags=["auth"])


def _get_auth_service(db: Annotated[AsyncSession, Depends(get_db)]) -> AuthService:
    return AuthService(ApiKeyRepository(db))


@router.post("/keys", status_code=status.HTTP_201_CREATED, response_model=ApiKeyCreatedResponse)
async def create_api_key(
    payload: ApiKeyCreate,
    auth: Annotated[AuthContext, Depends(require_roles("admin"))],
    service: Annotated[AuthService, Depends(_get_auth_service)],
) -> ApiKeyCreatedResponse:
    # Non-bootstrap tenant admins can only mint keys within their own tenant
    effective_tenant = (
        payload.tenant_id
        if auth.principal in ("bootstrap-admin", "local-admin")
        else auth.tenant_id
    )
    scoped_payload = payload.model_copy(update={"tenant_id": effective_tenant})
    return await service.create_key(scoped_payload)


@router.get("/keys", response_model=list[ApiKeyResponse])
async def list_api_keys(
    auth: Annotated[AuthContext, Depends(require_roles("admin"))],
    service: Annotated[AuthService, Depends(_get_auth_service)],
) -> list[ApiKeyResponse]:
    return await service.list_keys(auth.tenant_id)


@router.delete("/keys/{key_id}", status_code=status.HTTP_204_NO_CONTENT)
async def revoke_api_key(
    key_id: uuid.UUID,
    auth: Annotated[AuthContext, Depends(require_roles("admin"))],
    service: Annotated[AuthService, Depends(_get_auth_service)],
) -> None:
    await service.revoke_key(key_id, tenant_id=auth.tenant_id)
