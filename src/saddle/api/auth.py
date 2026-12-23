import hmac
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, Header
from sqlalchemy.ext.asyncio import AsyncSession

from saddle.config import Settings, get_settings
from saddle.db.session import get_db
from saddle.exceptions import ForbiddenError, UnauthorizedError
from saddle.repositories.auth import ApiKeyRepository
from saddle.schemas.auth import RoleType
from saddle.services.auth import hash_api_key

logger = logging.getLogger(__name__)
_TENANT_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def _normalize_tenant_header(x_tenant_id: str | None) -> str:
    if not x_tenant_id or not x_tenant_id.strip():
        return "default"
    candidate = x_tenant_id.strip()
    if not _TENANT_SLUG_RE.match(candidate) or ".." in candidate:
        raise UnauthorizedError("Invalid X-Tenant-ID header format")
    return candidate


@dataclass(frozen=True, slots=True)
class AuthContext:
    tenant_id: str
    principal: str
    role: RoleType
    auth_enabled: bool = False


def _extract_raw_key(x_api_key: str | None, authorization: str | None) -> str | None:
    if x_api_key and x_api_key.strip():
        return x_api_key.strip()
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
        if token:
            return token
    return None


async def get_auth_context(
    settings: Annotated[Settings, Depends(get_settings)],
    db: Annotated[AsyncSession, Depends(get_db)],
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    authorization: Annotated[str | None, Header(alias="Authorization")] = None,
    x_tenant_id: Annotated[str | None, Header(alias="X-Tenant-ID", max_length=64)] = None,
) -> AuthContext:
    if not settings.auth_enabled:
        if settings.environment not in ("local", "development"):
            raise UnauthorizedError(
                f"Unauthenticated access is forbidden when ENVIRONMENT='{settings.environment}'"
            )
        tenant = _normalize_tenant_header(x_tenant_id)
        return AuthContext(
            tenant_id=tenant,
            principal="local-admin",
            role="admin",
            auth_enabled=False,
        )

    raw_key = _extract_raw_key(x_api_key, authorization)
    if raw_key is None:
        raise UnauthorizedError("Missing API key (provide X-API-Key or Authorization: Bearer)")

    repo = ApiKeyRepository(db)
    if settings.admin_bootstrap_key is not None:
        bootstrap = settings.admin_bootstrap_key.get_secret_value()
        if bootstrap and hmac.compare_digest(raw_key, bootstrap):
            if settings.admin_bootstrap_mode == "one_time" and await repo.has_active_admin_key():
                logger.warning(
                    "Rejected one-time ADMIN_BOOTSTRAP_KEY because an active DB admin key exists"
                )
                raise UnauthorizedError(
                    "One-time bootstrap key is disabled after an admin API key exists; "
                    "use your issued admin API key"
                )
            tenant = _normalize_tenant_header(x_tenant_id)
            logger.warning(
                "ADMIN_BOOTSTRAP_KEY used (mode=%s, tenant_id=%s)",
                settings.admin_bootstrap_mode,
                tenant,
            )
            return AuthContext(
                tenant_id=tenant,
                principal="bootstrap-admin",
                role="admin",
                auth_enabled=True,
            )

    key_row = await repo.get_active_by_hash(hash_api_key(raw_key))
    if key_row is None:
        raise UnauthorizedError("Invalid or revoked API key")

    await repo.touch_last_used(key_row)
    return AuthContext(
        tenant_id=key_row.tenant_id,
        principal=f"{key_row.tenant_id}:{key_row.name}",
        role=key_row.role,  # type: ignore[arg-type]
        auth_enabled=True,
    )


def require_roles(*allowed_roles: RoleType) -> Callable[..., AuthContext]:
    allowed = frozenset(allowed_roles)

    def _checker(auth: Annotated[AuthContext, Depends(get_auth_context)]) -> AuthContext:
        if auth.role not in allowed:
            raise ForbiddenError(
                f"Role '{auth.role}' is not permitted for this operation "
                f"(required: {', '.join(sorted(allowed))})"
            )
        return auth

    return _checker
