from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from saddle.db.models import PolicyProfile


class PolicyProfileRepository:
    def __init__(self, db: AsyncSession) -> None:
        self._db = db

    async def get_by_namespace(
        self, namespace: str, *, tenant_id: str = "default", for_update: bool = False
    ) -> PolicyProfile | None:
        stmt = select(PolicyProfile).where(
            PolicyProfile.tenant_id == tenant_id,
            PolicyProfile.namespace == namespace,
        )
        if for_update:
            stmt = stmt.with_for_update()
        return await self._db.scalar(stmt)

    async def list_all(self, *, tenant_id: str = "default") -> list[PolicyProfile]:
        stmt = (
            select(PolicyProfile)
            .where(PolicyProfile.tenant_id == tenant_id)
            .order_by(PolicyProfile.namespace.asc())
        )
        return list((await self._db.scalars(stmt)).all())

    async def upsert(self, profile: PolicyProfile) -> PolicyProfile:
        existing = await self.get_by_namespace(
            profile.namespace, tenant_id=profile.tenant_id, for_update=True
        )
        if existing is None:
            self._db.add(profile)
            try:
                await self._db.commit()
                await self._db.refresh(profile)
                return profile
            except IntegrityError:
                # Concurrent insert race on (tenant_id, namespace): rollback and update in place.
                await self._db.rollback()
                existing = await self.get_by_namespace(
                    profile.namespace, tenant_id=profile.tenant_id, for_update=True
                )
                if existing is None:
                    raise

        existing.description = profile.description
        existing.max_revisions = profile.max_revisions
        existing.risk_review_threshold = profile.risk_review_threshold
        existing.grounding_min_score = profile.grounding_min_score
        existing.rules = profile.rules
        existing.rate_limit_rpm = profile.rate_limit_rpm
        existing.monthly_budget_usd = profile.monthly_budget_usd
        await self._db.commit()
        await self._db.refresh(existing)
        return existing

    async def delete(self, profile: PolicyProfile) -> None:
        await self._db.delete(profile)
        await self._db.commit()
