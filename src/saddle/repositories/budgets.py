import uuid
from datetime import UTC, datetime, timedelta
from typing import Protocol

from sqlalchemy import and_, case, exists, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from saddle.db.models import BudgetReservation, GovernanceRun, PolicyProfile
from saddle.exceptions import RateLimitExceededError

ACTIVE_RUN_STATUSES = ("queued", "running", "waiting_approval")
RELEASABLE_TERMINAL_RUN_STATUSES = ("failed", "cancelled")
DEFAULT_ABANDONED_RUN_TTL_SECONDS = 86_400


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
        abandoned_after_seconds: int = DEFAULT_ABANDONED_RUN_TTL_SECONDS,
    ) -> BudgetReservation: ...

    async def renew_reservation(
        self,
        run_id: uuid.UUID,
        *,
        ttl_seconds: int = 900,
    ) -> BudgetReservation | None: ...

    async def ensure_active_reservation(
        self,
        run_id: uuid.UUID,
        *,
        require_present: bool = False,
        ttl_seconds: int = 900,
    ) -> BudgetReservation | None: ...

    async def reconcile_run(
        self,
        run_id: uuid.UUID,
        *,
        actual_usd: float,
        unknown_pricing: bool = False,
    ) -> BudgetReservation | None: ...

    async def release_run(self, run_id: uuid.UUID) -> BudgetReservation | None: ...


class BudgetReservationRepository:
    """Atomic, row-locked monthly budget reservation & reconciliation ledger."""

    def __init__(self, db: AsyncSession) -> None:
        self._db = db

    async def expire_stale(
        self,
        *,
        now: datetime | None = None,
        abandoned_after_seconds: int = DEFAULT_ABANDONED_RUN_TTL_SECONDS,
    ) -> int:
        """Release reservations only when safe with respect to GovernanceRun lifecycle.

        - Runs in `failed` or `cancelled` status release immediately.
        - Orphaned reservations (no matching GovernanceRun row) release immediately.
        - Active runs (`queued`, `running`, `waiting_approval`) NEVER release solely because
          their short heartbeat TTL (`expires_at`) elapsed. They are only recovered if BOTH
          the reservation and the run have had zero heartbeats/updates past
          `abandoned_after_seconds` (truly abandoned).
        """
        ts = now or datetime.now(UTC)
        abandoned_cutoff = ts - timedelta(seconds=abandoned_after_seconds)

        run_exists = exists(select(1).where(GovernanceRun.id == BudgetReservation.run_id))
        run_is_failed_or_cancelled = exists(
            select(1).where(
                GovernanceRun.id == BudgetReservation.run_id,
                GovernanceRun.status.in_(RELEASABLE_TERMINAL_RUN_STATUSES),
            )
        )
        run_is_abandoned = and_(
            BudgetReservation.expires_at <= ts,
            BudgetReservation.updated_at <= abandoned_cutoff,
            exists(
                select(1).where(
                    GovernanceRun.id == BudgetReservation.run_id,
                    GovernanceRun.status.in_(ACTIVE_RUN_STATUSES),
                    GovernanceRun.updated_at <= abandoned_cutoff,
                )
            ),
        )

        stmt = (
            update(BudgetReservation)
            .where(
                BudgetReservation.status == "reserved",
                or_(
                    run_is_failed_or_cancelled,
                    ~run_exists,
                    run_is_abandoned,
                ),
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
        abandoned_after_seconds: int = DEFAULT_ABANDONED_RUN_TTL_SECONDS,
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

        await self.expire_stale(now=now, abandoned_after_seconds=abandoned_after_seconds)

        # Count ALL active `reserved` rows (active runs retain their reservation even past
        # expires_at unless expire_stale explicitly released them as failed/cancelled/abandoned).
        committed_expr = case(
            (
                BudgetReservation.status == "reconciled",
                func.coalesce(BudgetReservation.actual_usd, 0.0),
            ),
            (
                BudgetReservation.status == "reserved",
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

    async def renew_reservation(
        self,
        run_id: uuid.UUID,
        *,
        ttl_seconds: int = 900,
    ) -> BudgetReservation | None:
        reservation = await self._db.scalar(
            select(BudgetReservation).where(BudgetReservation.run_id == run_id).with_for_update()
        )
        if reservation is None or reservation.status != "reserved":
            return reservation
        now = datetime.now(UTC)
        reservation.expires_at = now + timedelta(seconds=ttl_seconds)
        reservation.updated_at = now
        await self._db.commit()
        await self._db.refresh(reservation)
        return reservation

    async def ensure_active_reservation(
        self,
        run_id: uuid.UUID,
        *,
        require_present: bool = False,
        ttl_seconds: int = 900,
    ) -> BudgetReservation | None:
        reservation = await self._db.scalar(
            select(BudgetReservation).where(BudgetReservation.run_id == run_id).with_for_update()
        )
        if reservation is None:
            if require_present:
                raise RateLimitExceededError(
                    f"No active budget reservation found for run '{run_id}'; cannot resume"
                )
            return None
        if reservation.status != "reserved":
            raise RateLimitExceededError(
                f"Budget reservation for run '{run_id}' is '{reservation.status}' and no longer "
                "active; cannot resume"
            )
        now = datetime.now(UTC)
        reservation.expires_at = now + timedelta(seconds=ttl_seconds)
        reservation.updated_at = now
        await self._db.commit()
        await self._db.refresh(reservation)
        return reservation

    async def reconcile_run(
        self,
        run_id: uuid.UUID,
        *,
        actual_usd: float,
        unknown_pricing: bool = False,
    ) -> BudgetReservation | None:
        reservation = await self._db.scalar(
            select(BudgetReservation).where(BudgetReservation.run_id == run_id).with_for_update()
        )
        if reservation is None:
            return None
        normalized = round(max(0.0, actual_usd), 6)
        if unknown_pricing and normalized <= 0.0 and reservation.reserved_usd > 0.0:
            # Never silently erase a nonzero reservation when cloud cost is unavailable.
            reservation.actual_usd = reservation.reserved_usd
        else:
            reservation.actual_usd = normalized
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
