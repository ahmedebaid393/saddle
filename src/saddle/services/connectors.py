import uuid

from saddle.config import Settings
from saddle.db.models import ToolConnector
from saddle.exceptions import ConfigurationError, NotFoundError
from saddle.repositories.connectors import ToolConnectorRepository
from saddle.schemas.connectors import ToolConnectorCreate, ToolConnectorResponse
from saddle.security import encrypt_secret, validate_outbound_url
from saddle.tools.base import RESERVED_BUILTIN_TOOLS


class ToolConnectorService:
    def __init__(
        self,
        repo: ToolConnectorRepository,
        settings: Settings,
        *,
        encryption_key: str | None = None,
    ) -> None:
        self._repo = repo
        self._settings = settings
        self._encryption_key = encryption_key or settings.encryption_key.get_secret_value()

    @staticmethod
    def _to_response(row: ToolConnector) -> ToolConnectorResponse:
        return ToolConnectorResponse(
            id=row.id,
            tenant_id=row.tenant_id,
            namespace=row.namespace,
            name=row.name,
            description=row.description,
            endpoint_url=row.endpoint_url,
            has_signing_secret=row.encrypted_signing_secret is not None,
            risk_level=row.risk_level,  # type: ignore[arg-type]
            parameters_schema=row.parameters_schema,
            timeout_seconds=row.timeout_seconds,
            is_active=row.is_active,
            created_at=row.created_at,
            updated_at=row.updated_at,
        )

    async def create(
        self,
        payload: ToolConnectorCreate,
        *,
        tenant_id: str = "default",
    ) -> ToolConnectorResponse:
        reserved = RESERVED_BUILTIN_TOOLS.get(payload.namespace, frozenset())
        if payload.name in reserved:
            raise ConfigurationError(
                f"Connector name '{payload.name}' is reserved for a built-in tool "
                f"in namespace '{payload.namespace}'"
            )
        validated_url = validate_outbound_url(
            payload.endpoint_url,
            allow_private=self._settings.environment == "local",
        )
        encrypted_secret = (
            encrypt_secret(payload.signing_secret.get_secret_value(), self._encryption_key)
            if payload.signing_secret is not None
            else None
        )
        row = ToolConnector(
            tenant_id=tenant_id,
            namespace=payload.namespace,
            name=payload.name,
            description=payload.description,
            endpoint_url=validated_url,
            encrypted_signing_secret=encrypted_secret,
            risk_level=payload.risk_level,
            parameters_schema=payload.parameters_schema,
            timeout_seconds=payload.timeout_seconds,
            is_active=True,
        )
        created = await self._repo.create(row)
        return self._to_response(created)

    async def list_all(
        self,
        *,
        tenant_id: str = "default",
        namespace: str | None = None,
    ) -> list[ToolConnectorResponse]:
        rows = await self._repo.list_all(tenant_id=tenant_id, namespace=namespace)
        return [self._to_response(r) for r in rows]

    async def delete(self, connector_id: uuid.UUID, *, tenant_id: str = "default") -> None:
        row = await self._repo.get_by_id(connector_id, tenant_id=tenant_id)
        if row is None:
            raise NotFoundError("Tool connector not found")
        await self._repo.delete(row)
