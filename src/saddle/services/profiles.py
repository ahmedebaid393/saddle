from saddle.db.models import PolicyProfile
from saddle.exceptions import NotFoundError
from saddle.repositories.profiles import PolicyProfileRepository
from saddle.schemas.profiles import PolicyProfileResponse, PolicyProfileUpsert


class PolicyProfileService:
    def __init__(self, repo: PolicyProfileRepository) -> None:
        self._repo = repo

    async def upsert(
        self,
        payload: PolicyProfileUpsert,
        *,
        tenant_id: str = "default",
    ) -> PolicyProfileResponse:
        row = PolicyProfile(
            tenant_id=tenant_id,
            namespace=payload.namespace,
            description=payload.description,
            max_revisions=payload.max_revisions,
            risk_review_threshold=payload.risk_review_threshold,
            grounding_min_score=payload.grounding_min_score,
            rules=[rule.model_dump() for rule in payload.rules],
            rate_limit_rpm=payload.rate_limit_rpm,
            monthly_budget_usd=payload.monthly_budget_usd,
        )
        saved = await self._repo.upsert(row)
        return PolicyProfileResponse.model_validate(saved)

    async def list_all(self, *, tenant_id: str = "default") -> list[PolicyProfileResponse]:
        rows = await self._repo.list_all(tenant_id=tenant_id)
        return [PolicyProfileResponse.model_validate(r) for r in rows]

    async def delete(self, namespace: str, *, tenant_id: str = "default") -> None:
        existing = await self._repo.get_by_namespace(namespace, tenant_id=tenant_id)
        if existing is None:
            raise NotFoundError(f"Policy profile for namespace '{namespace}' not found")
        await self._repo.delete(existing)
