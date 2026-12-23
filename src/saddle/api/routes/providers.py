import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, status

from saddle.api.auth import AuthContext, require_roles
from saddle.api.dependencies import get_provider_service
from saddle.schemas.providers import ProviderCreate, ProviderResponse
from saddle.services.providers import ProviderService

router = APIRouter(prefix="/providers", tags=["providers"])


@router.post("", status_code=status.HTTP_201_CREATED, response_model=ProviderResponse)
async def create_provider(
    payload: ProviderCreate,
    auth: Annotated[AuthContext, Depends(require_roles("admin"))],
    service: Annotated[ProviderService, Depends(get_provider_service)],
) -> ProviderResponse:
    return await service.create(payload, tenant_id=auth.tenant_id)


@router.get("", response_model=list[ProviderResponse])
async def list_providers(
    auth: Annotated[AuthContext, Depends(require_roles("admin", "reviewer", "runner"))],
    service: Annotated[ProviderService, Depends(get_provider_service)],
) -> list[ProviderResponse]:
    return await service.list_all(tenant_id=auth.tenant_id)


@router.delete("/{provider_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_provider(
    provider_id: uuid.UUID,
    auth: Annotated[AuthContext, Depends(require_roles("admin"))],
    service: Annotated[ProviderService, Depends(get_provider_service)],
) -> None:
    await service.delete(provider_id, tenant_id=auth.tenant_id)
