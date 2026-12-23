from typing import Annotated

from fastapi import APIRouter, Depends, status
from sqlalchemy.ext.asyncio import AsyncSession

from saddle.api.auth import AuthContext, require_roles
from saddle.db.session import get_db
from saddle.repositories.profiles import PolicyProfileRepository
from saddle.schemas.profiles import PolicyProfileResponse, PolicyProfileUpsert
from saddle.services.profiles import PolicyProfileService

router = APIRouter(prefix="/profiles", tags=["profiles"])


def get_profile_service(db: Annotated[AsyncSession, Depends(get_db)]) -> PolicyProfileService:
    return PolicyProfileService(PolicyProfileRepository(db))


@router.post("", status_code=status.HTTP_200_OK, response_model=PolicyProfileResponse)
async def upsert_profile(
    payload: PolicyProfileUpsert,
    auth: Annotated[AuthContext, Depends(require_roles("admin"))],
    service: Annotated[PolicyProfileService, Depends(get_profile_service)],
) -> PolicyProfileResponse:
    return await service.upsert(payload, tenant_id=auth.tenant_id)


@router.get("", response_model=list[PolicyProfileResponse])
async def list_profiles(
    auth: Annotated[AuthContext, Depends(require_roles("admin", "reviewer", "runner"))],
    service: Annotated[PolicyProfileService, Depends(get_profile_service)],
) -> list[PolicyProfileResponse]:
    return await service.list_all(tenant_id=auth.tenant_id)


@router.delete("/{namespace}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_profile(
    namespace: str,
    auth: Annotated[AuthContext, Depends(require_roles("admin"))],
    service: Annotated[PolicyProfileService, Depends(get_profile_service)],
) -> None:
    await service.delete(namespace, tenant_id=auth.tenant_id)
