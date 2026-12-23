import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from saddle.api.auth import AuthContext, require_roles
from saddle.api.dependencies import get_master_encryption_key
from saddle.config import Settings, get_settings
from saddle.db.session import get_db
from saddle.repositories.connectors import ToolConnectorRepository
from saddle.schemas.connectors import ToolConnectorCreate, ToolConnectorResponse
from saddle.services.connectors import ToolConnectorService

router = APIRouter(prefix="/tools/connectors", tags=["tools"])


def get_connector_service(
    db: Annotated[AsyncSession, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
    encryption_key: Annotated[str, Depends(get_master_encryption_key)],
) -> ToolConnectorService:
    return ToolConnectorService(
        repo=ToolConnectorRepository(db),
        settings=settings,
        encryption_key=encryption_key,
    )


@router.post("", status_code=status.HTTP_201_CREATED, response_model=ToolConnectorResponse)
async def create_connector(
    payload: ToolConnectorCreate,
    auth: Annotated[AuthContext, Depends(require_roles("admin"))],
    service: Annotated[ToolConnectorService, Depends(get_connector_service)],
) -> ToolConnectorResponse:
    return await service.create(payload, tenant_id=auth.tenant_id)


@router.get("", response_model=list[ToolConnectorResponse])
async def list_connectors(
    auth: Annotated[AuthContext, Depends(require_roles("admin", "reviewer", "runner"))],
    service: Annotated[ToolConnectorService, Depends(get_connector_service)],
    namespace: Annotated[str | None, Query()] = None,
) -> list[ToolConnectorResponse]:
    return await service.list_all(tenant_id=auth.tenant_id, namespace=namespace)


@router.delete("/{connector_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_connector(
    connector_id: uuid.UUID,
    auth: Annotated[AuthContext, Depends(require_roles("admin"))],
    service: Annotated[ToolConnectorService, Depends(get_connector_service)],
) -> None:
    await service.delete(connector_id, tenant_id=auth.tenant_id)
