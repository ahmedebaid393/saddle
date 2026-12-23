import uuid
from datetime import UTC, datetime, timedelta
from typing import Protocol

from sqlalchemy import case, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from saddle.db.models import BudgetReservation, PolicyProfile
from saddle.exceptions import RateLimitExceededError


def current_billing_period(now: datetime | None = None) -> str:
    ts = now or datetime.now(UTC)
    return f"{ts.year:04d}-{ts.month:02d}"


class BudgetLedger(Protocol):
    async def reserve_for_run(
        self,
        *,
        tenant_id: str,
        namespace: str,
        run_id: uuid.UUID,
        estimated_usd: float,
        monthly_budget_usd: float,
        ttl_seconds: int = 900,
    ) -> BudgetReservation: ...

    async def reconcile_run(
        self,
        run_id: uuid.UUID,
        *,
        actual_usd: float,
    ) -> BudgetReservation | None: ...

    async def release_run(self, run_id: uuid.UUID) -> BudgetReservation | None: ...


class BudgetReservationRepository:
    """Atomic, row-locked monthly budget reservation & reconciliation ledger."""

    def __init__(self, db: AsyncSession) -> None:
        self._db = db

    async def expire_stale(self, *, now: datetime | None = None) -> int:
        ts = now or datetime.now(UTC)
        stmt = (
            update(BudgetReservation)
            .where(
                BudgetReservation.status == "reserved",
                BudgetReservation.expires_at <= ts,
            )
            .values(status="released", actual_usd=0.0, updated_at=ts)
        )
        result = await self._db.execute(stmt)
        return int(getattr(result, "rowcount", 0) or 0)

    async def reserve_for_run(
        self,
        *,
        tenant_id: str,
        namespace: str,
        run_id: uuid.UUID,
        estimated_usd: float,
        monthly_budget_usd: float,
        ttl_seconds: int = 900,
    ) -> BudgetReservation:
        now = datetime.now(UTC)
        period = current_billing_period(now)

        # Serialize concurrent budget checks for the same tenant+namespace via SELECT FOR UPDATE
        profile_stmt = (
            select(PolicyProfile)
            .where(
                PolicyProfile.tenant_id == tenant_id,
                PolicyProfile.namespace == namespace,
            )
            .with_for_update()
        )
        await self._db.scalar(profile_stmt)

        # Idempotent check: never reserve twice for the same run_id
        existing = await self._db.scalar(
            select(BudgetReservation).where(BudgetReservation.run_id == run_id)
        )
        if existing is not None:
            return existing

        await self.expire_stale(now=now)

        committed_expr = case(
            (
                BudgetReservation.status == "reconciled",
                func.coalesce(BudgetReservation.actual_usd, 0.0),
            ),
            (
                (BudgetReservation.status == "reserved") & (BudgetReservation.expires_at > now),
                BudgetReservation.reserved_usd,
            ),
            else_=0.0,
        )
        spend_stmt = select(func.coalesce(func.sum(committed_expr), 0.0)).where(
            BudgetReservation.tenant_id == tenant_id,
            BudgetReservation.namespace == namespace,
            BudgetReservation.billing_period == period,
        )
        committed = float((await self._db.scalar(spend_stmt)) or 0.0)
        projected = round(committed + estimated_usd, 6)

        if projected > monthly_budget_usd + 1e-9:
            await self._db.rollback()
            raise RateLimitExceededError(
                f"Monthly budget (${monthly_budget_usd:.2f}) would be exceeded for "
                f"tenant '{tenant_id}' namespace '{namespace}' "
                f"(committed=${committed:.4f}, estimated=${estimated_usd:.4f}, "
                f"projected=${projected:.4f})"
            )

        reservation = BudgetReservation(
            tenant_id=tenant_id,
            namespace=namespace,
            billing_period=period,
            run_id=run_id,
            reserved_usd=round(estimated_usd, 6),
            actual_usd=None,
            status="reserved",
            expires_at=now + timedelta(seconds=ttl_seconds),
        )
        self._db.add(reservation)
        await self._db.commit()
        await self._db.refresh(reservation)
        return reservation

    async def reconcile_run(
        self,
        run_id: uuid.UUID,
        *,
        actual_usd: float,
    ) -> BudgetReservation | None:
        reservation = await self._db.scalar(
            select(BudgetReservation).where(BudgetReservation.run_id == run_id).with_for_update()
        )
        if reservation is None:
            return None
        reservation.actual_usd = round(max(0.0, actual_usd), 6)
        reservation.status = "reconciled"
        reservation.updated_at = datetime.now(UTC)
        await self._db.commit()
        await self._db.refresh(reservation)
        return reservation

    async def release_run(self, run_id: uuid.UUID) -> BudgetReservation | None:
        reservation = await self._db.scalar(
            select(BudgetReservation).where(BudgetReservation.run_id == run_id).with_for_update()
        )
        if reservation is None or reservation.status == "reconciled":
            return reservation
        reservation.status = "released"
        reservation.actual_usd = 0.0
        reservation.updated_at = datetime.now(UTC)
        await self._db.commit()
        await self._db.refresh(reservation)
        return reservation
