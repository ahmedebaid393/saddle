import asyncio
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from cryptography.fernet import Fernet
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from pydantic import SecretStr
from pydantic_ai.models.test import TestModel
from redis.asyncio import Redis
from sqlalchemy import delete, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from saddle.config import Settings, get_settings
from saddle.db.models import BudgetReservation, GovernanceRun, PolicyProfile
from saddle.exceptions import RateLimitExceededError
from saddle.graph.checkpointer import sqlalchemy_to_psycopg_dsn
from saddle.repositories.budgets import BudgetReservationRepository
from saddle.repositories.providers import ProviderRepository
from saddle.repositories.runs import RunRepository
from saddle.schemas.runs import HumanDecisionCreate, RunCreate
from saddle.services.runs import RunService
from saddle.worker import LangGraphRunExecutor, RedisEventBus, RunEventPublisher


@pytest.mark.integration
async def test_live_postgres_checkpointer_idempotency_and_redis_pubsub() -> None:
    settings = get_settings()
    dsn = sqlalchemy_to_psycopg_dsn(settings.database_url)
    idem_key = f"it-{uuid.uuid4().hex}"
    redis_client = Redis.from_url(settings.redis_url, decode_responses=True)
    local_engine = create_async_engine(settings.database_url, pool_size=4, max_overflow=2)
    local_session_factory = async_sessionmaker(
        local_engine, class_=AsyncSession, expire_on_commit=False
    )

    try:
        # IMPORTANT: Run checkpointer.setup() BEFORE opening any SQLAlchemy session!
        # On a fresh Postgres DB, setup() executes CREATE INDEX CONCURRENTLY, which
        # would block indefinitely if another connection in this coroutine held an
        # idle-in-transaction SQLAlchemy session open.
        async with AsyncPostgresSaver.from_conn_string(dsn) as checkpointer:
            await checkpointer.setup()

            async with local_session_factory() as session:
                run_repo = RunRepository(session)
                prov_repo = ProviderRepository(session)
                service = RunService(run_repo=run_repo, provider_repo=prov_repo)

                # 1. Verify real UNIQUE idempotency on Postgres
                r1 = await service.create_run(
                    RunCreate(namespace="support", input_payload={"message": "integration check"}),
                    idempotency_key=idem_key,
                )
                r2 = await service.create_run(
                    RunCreate(namespace="support", input_payload={"message": "integration check"}),
                    idempotency_key=idem_key,
                )
                assert r1.id == r2.id

                # 2. Run full graph through real AsyncPostgresSaver + Redis Pub/Sub
                publisher = RunEventPublisher(store=run_repo, bus=RedisEventBus(redis_client))
                local_settings = Settings(
                    _env_file=None,  # type: ignore[call-arg]
                    database_url=settings.database_url,
                    redis_url=settings.redis_url,
                    encryption_key=SecretStr(Fernet.generate_key().decode()),
                )
                executor = LangGraphRunExecutor(
                    run_store=run_repo,
                    provider_store=prov_repo,
                    publisher=publisher,
                    settings=local_settings,
                    checkpointer=checkpointer,
                    draft_model_override=TestModel(
                        custom_output_args={
                            "draft_response": "Integration test HITL draft.",
                            "proposed_tool_calls": [],
                            "reasoning": "Trigger HITL.",
                        }
                    ),
                    judge_model_override=TestModel(
                        custom_output_args={
                            "verdict": "needs_review",
                            "risk_score": 0.8,
                            "grounding_score": 0.9,
                            "rationale": "Needs approval.",
                            "policy_violations": [],
                        }
                    ),
                )
                paused = await executor.execute(r1.id)
                assert paused.status == "waiting_approval"

                # 3. Real SELECT ... FOR UPDATE decision submit + resume from Postgres checkpoint
                decision = await service.submit_decision(
                    r1.id,
                    HumanDecisionCreate(reviewer="it-reviewer", action="approve"),
                )
                assert decision.action == "approve"
                refreshed = await run_repo.get_by_id(r1.id, tenant_id="default", fresh=True)
                assert isinstance(refreshed, GovernanceRun)
                assert refreshed.status == "queued"

                done = await executor.resume(
                    r1.id,
                    action="approve",
                    reviewer="it-reviewer",
                    feedback=None,
                    decision_id=decision.id,
                )
                assert done.status == "completed"

                # Cleanup synthetic row (events + decisions cascade)
                await session.delete(done)
                await session.commit()
    finally:
        await redis_client.aclose()
        await local_engine.dispose()


@pytest.mark.integration
async def test_live_postgres_budget_reservation_concurrency_and_reconciliation() -> None:
    settings = get_settings()
    local_engine = create_async_engine(settings.database_url, pool_size=8, max_overflow=4)
    local_session_factory = async_sessionmaker(
        local_engine, class_=AsyncSession, expire_on_commit=False
    )

    tenant_id = f"it-budget-{uuid.uuid4().hex[:8]}"
    namespace = f"ns-{uuid.uuid4().hex[:8]}"
    run_ids = [uuid.uuid4() for _ in range(7)]
    profile_id: uuid.UUID | None = None

    try:
        async with local_session_factory() as session:
            profile = PolicyProfile(
                tenant_id=tenant_id,
                namespace=namespace,
                description="Live budget concurrency test",
                max_revisions=3,
                risk_review_threshold=0.5,
                grounding_min_score=0.6,
                rules=[],
                rate_limit_rpm=60,
                monthly_budget_usd=100.0,
            )
            session.add(profile)
            for rid in run_ids:
                session.add(
                    GovernanceRun(
                        id=rid,
                        tenant_id=tenant_id,
                        namespace=namespace,
                        input_payload={"message": "budget test"},
                        status="queued",
                    )
                )
            await session.commit()
            profile_id = profile.id

        # 1. Five concurrent $40 reservations competing for $100 -> strictly 2 succeed, 3 fail
        async def _try_reserve(rid: uuid.UUID) -> bool:
            async with local_session_factory() as s:
                ledger = BudgetReservationRepository(s)
                try:
                    await ledger.reserve_for_run(
                        tenant_id=tenant_id,
                        namespace=namespace,
                        run_id=rid,
                        estimated_usd=40.0,
                        monthly_budget_usd=100.0,
                        ttl_seconds=900,
                    )
                    return True
                except RateLimitExceededError:
                    return False

        outcomes = await asyncio.gather(*(_try_reserve(rid) for rid in run_ids[:5]))
        assert outcomes.count(True) == 2
        assert outcomes.count(False) == 3

        winners = [rid for rid, ok in zip(run_ids[:5], outcomes, strict=True) if ok]
        winner_id, second_id = winners[0], winners[1]

        # 2. Idempotent repeat reservation for same run_id does not double-charge
        async with local_session_factory() as s:
            ledger = BudgetReservationRepository(s)
            again = await ledger.reserve_for_run(
                tenant_id=tenant_id,
                namespace=namespace,
                run_id=winner_id,
                estimated_usd=40.0,
                monthly_budget_usd=100.0,
            )
            assert again.run_id == winner_id
            assert again.reserved_usd == 40.0

        # 3. Active runs (waiting_approval, running, queued) older than 900s RETAIN reservations
        two_hours_ago = datetime.now(UTC) - timedelta(hours=2)
        async with local_session_factory() as s:
            await s.execute(
                update(GovernanceRun)
                .where(GovernanceRun.id == winner_id)
                .values(status="waiting_approval", updated_at=two_hours_ago)
            )
            await s.execute(
                update(GovernanceRun)
                .where(GovernanceRun.id == second_id)
                .values(status="running", updated_at=two_hours_ago)
            )
            await s.execute(
                update(BudgetReservation)
                .where(BudgetReservation.run_id.in_([winner_id, second_id]))
                .values(expires_at=two_hours_ago, updated_at=two_hours_ago)
            )
            await s.commit()

        # Concurrent challenger requesting $30 MUST fail ($80 still committed to active runs!)
        challengers = await asyncio.gather(*(_try_reserve(rid) for rid in (run_ids[5], run_ids[6])))
        assert challengers == [False, False]

        # Heartbeat renewal extends expires_at cleanly
        async with local_session_factory() as s:
            ledger = BudgetReservationRepository(s)
            renewed = await ledger.renew_reservation(second_id, ttl_seconds=900)
            assert renewed is not None
            assert renewed.expires_at > datetime.now(UTC)

        # 4. Actual cost overage recorded during reconciliation blocks further spend
        async with local_session_factory() as s:
            ledger = BudgetReservationRepository(s)
            rec = await ledger.reconcile_run(winner_id, actual_usd=75.0)
            assert rec is not None
            assert rec.status == "reconciled"
            assert rec.actual_usd == 75.0

            with pytest.raises(RateLimitExceededError, match="Monthly budget"):
                await ledger.reserve_for_run(
                    tenant_id=tenant_id,
                    namespace=namespace,
                    run_id=run_ids[5],
                    estimated_usd=1.0,
                    monthly_budget_usd=100.0,
                )

        # 5. Failed run releases immediately; truly abandoned run (> 24h) recovers too
        async with local_session_factory() as s:
            await s.execute(
                update(GovernanceRun).where(GovernanceRun.id == second_id).values(status="failed")
            )
            await s.commit()

        async with local_session_factory() as s:
            ledger = BudgetReservationRepository(s)
            released = await ledger.expire_stale()
            assert released >= 1
            await s.commit()

            # Released reservation CANNOT be resumed via ensure_active_reservation
            with pytest.raises(RateLimitExceededError, match="no longer active"):
                await ledger.ensure_active_reservation(second_id, require_present=True)

            # Budget ($25 remaining after $75 reconciled) is now available
            ok_after_fail = await ledger.reserve_for_run(
                tenant_id=tenant_id,
                namespace=namespace,
                run_id=run_ids[5],
                estimated_usd=25.0,
                monthly_budget_usd=100.0,
            )
            assert ok_after_fail.reserved_usd == 25.0

        # 6. Truly abandoned active run (> 24h untouched) IS eventually recovered
        stale_25h = datetime.now(UTC) - timedelta(hours=25)
        async with local_session_factory() as s:
            await s.execute(
                update(GovernanceRun)
                .where(GovernanceRun.id == run_ids[5])
                .values(status="waiting_approval", updated_at=stale_25h)
            )
            await s.execute(
                update(BudgetReservation)
                .where(BudgetReservation.run_id == run_ids[5])
                .values(expires_at=stale_25h, updated_at=stale_25h)
            )
            await s.commit()

        async with local_session_factory() as s:
            ledger = BudgetReservationRepository(s)
            abandoned_released = await ledger.expire_stale()
            assert abandoned_released >= 1
            await s.commit()
    finally:
        async with local_session_factory() as s:
            await s.execute(
                delete(BudgetReservation).where(
                    BudgetReservation.tenant_id == tenant_id,
                    BudgetReservation.namespace == namespace,
                )
            )
            await s.execute(
                delete(GovernanceRun).where(
                    GovernanceRun.tenant_id == tenant_id,
                    GovernanceRun.namespace == namespace,
                )
            )
            if profile_id is not None:
                await s.execute(delete(PolicyProfile).where(PolicyProfile.id == profile_id))
            await s.commit()
        await local_engine.dispose()


@pytest.mark.integration
async def test_live_postgres_worker_lease_recovery_and_outbox_skip_locked() -> None:
    from saddle.db.models import HumanDecision, OutboxJob

    settings = get_settings()
    local_engine = create_async_engine(settings.database_url, pool_size=8, max_overflow=4)
    local_session_factory = async_sessionmaker(
        local_engine, class_=AsyncSession, expire_on_commit=False
    )

    tenant_id = f"it-lease-{uuid.uuid4().hex[:8]}"
    run_id = uuid.uuid4()
    side_effect_run_id = uuid.uuid4()
    decision_id = uuid.uuid4()

    try:
        async with local_session_factory() as s:
            repo = RunRepository(s)
            await repo.create_with_event(
                GovernanceRun(
                    id=run_id,
                    tenant_id=tenant_id,
                    namespace="support",
                    input_payload={"message": "lease test"},
                    status="queued",
                ),
                event_type="run.queued",
                event_payload={"namespace": "support"},
            )
            await repo.create_with_event(
                GovernanceRun(
                    id=side_effect_run_id,
                    tenant_id=tenant_id,
                    namespace="support",
                    input_payload={"message": "side effect test"},
                    status="running",
                    lease_owner="dead-worker",
                    lease_expires_at=datetime.now(UTC) - timedelta(seconds=60),
                    execution_attempts=1,
                    side_effect_in_progress=True,
                ),
                event_type="run.queued",
                event_payload={"namespace": "support"},
                enqueue_outbox=False,
            )

        # 1. Two workers race to claim the same queued run -> strictly ONE wins!
        async def _try_claim(wid: str) -> bool:
            async with local_session_factory() as s:
                r = RunRepository(s)
                claimed = await r.claim_for_execution(
                    run_id, tenant_id=tenant_id, worker_id=wid, lease_ttl_seconds=180
                )
                return claimed is not None

        outcomes = await asyncio.gather(_try_claim("worker-1"), _try_claim("worker-2"))
        assert outcomes.count(True) == 1
        assert outcomes.count(False) == 1

        # 2. Expired lease with NO side effects is requeued + outbox retry job created;
        #    Expired lease WITH side_effect_in_progress=True transitions to FAILED (no replay!)
        async with local_session_factory() as s:
            await s.execute(
                update(GovernanceRun)
                .where(GovernanceRun.id == run_id)
                .values(lease_expires_at=datetime.now(UTC) - timedelta(seconds=30))
            )
            await s.commit()

        async with local_session_factory() as s:
            repo = RunRepository(s)
            requeued, failed = await repo.reap_expired_leases(max_attempts=3)
            assert requeued >= 1
            assert failed >= 1

            r_requeued = await repo.get_by_id(run_id, tenant_id=tenant_id, fresh=True)
            assert r_requeued is not None and r_requeued.status == "queued"

            r_failed = await repo.get_by_id(side_effect_run_id, tenant_id=tenant_id, fresh=True)
            assert r_failed is not None and r_failed.status == "failed"

        # 3. Consumed HITL decision CANNOT be claimed twice
        async with local_session_factory() as s:
            await s.execute(
                update(GovernanceRun)
                .where(GovernanceRun.id == run_id)
                .values(current_interrupt_id="it-int-1")
            )
            await s.commit()
        async with local_session_factory() as s:
            repo = RunRepository(s)
            await repo.create_decision_with_event(
                HumanDecision(
                    id=decision_id,
                    run_id=run_id,
                    reviewer="alice",
                    action="approve",
                    feedback="ok",
                    interrupt_id="it-int-1",
                ),
                event_payload={"action": "approve"},
            )

        async with local_session_factory() as s:
            repo = RunRepository(s)
            d1 = await repo.claim_decision_for_resume(
                run_id, decision_id, tenant_id=tenant_id, worker_id="w-hitl-1"
            )
            assert d1 is not None
            assert d1.consumed_at is not None

            # Legitimate HITL resume does NOT consume worker crash/recovery retry budget
            r_hitl = await repo.get_by_id(run_id, tenant_id=tenant_id, fresh=True)
            assert r_hitl is not None
            assert r_hitl.pending_decision_id == decision_id
            attempts_before_crash = int(r_hitl.execution_attempts or 0)

            # Second attempt while lease is live is rejected
            d2 = await repo.claim_decision_for_resume(
                run_id, decision_id, tenant_id=tenant_id, worker_id="w-hitl-2"
            )
            assert d2 is None

            # Cross-tenant decision claim is rejected
            d_cross = await repo.claim_decision_for_resume(
                run_id, decision_id, tenant_id="other-tenant", worker_id="w-hitl-3"
            )
            assert d_cross is None

        # 4. Issue 2: Crash after decision consumption -> reaper requeues `resume_run`
        #    (NOT `execute_run`) carrying the EXACT original pending_decision_id!
        async with local_session_factory() as s:
            await s.execute(
                update(GovernanceRun)
                .where(GovernanceRun.id == run_id)
                .values(lease_expires_at=datetime.now(UTC) - timedelta(seconds=30))
            )
            await s.commit()

        async with local_session_factory() as s:
            repo = RunRepository(s)
            requeued, _ = await repo.reap_expired_leases(max_attempts=3)
            assert requeued >= 1
            r_after = await repo.get_by_id(run_id, tenant_id=tenant_id, fresh=True)
            assert r_after is not None
            assert r_after.status == "queued"
            assert r_after.pending_decision_id == decision_id
            assert r_after.execution_attempts == attempts_before_crash + 1

            # Recovery resumes using the EXACT original decision_id
            d_rec = await repo.claim_decision_for_resume(
                run_id, decision_id, tenant_id=tenant_id, worker_id="w-hitl-recovery"
            )
            assert d_rec is not None and d_rec.id == decision_id

        # 5. Issue 3: Legacy NULL lease_expires_at runs (recent untouched, stale recovered)
        legacy_recent_id = uuid.uuid4()
        legacy_stale_id = uuid.uuid4()
        now = datetime.now(UTC)
        async with local_session_factory() as s:
            s.add(
                GovernanceRun(
                    id=legacy_recent_id,
                    tenant_id=tenant_id,
                    namespace="support",
                    input_payload={"message": "legacy recent"},
                    status="running",
                    lease_owner=None,
                    lease_expires_at=None,
                    updated_at=now - timedelta(seconds=20),
                )
            )
            s.add(
                GovernanceRun(
                    id=legacy_stale_id,
                    tenant_id=tenant_id,
                    namespace="support",
                    input_payload={"message": "legacy stale"},
                    status="running",
                    lease_owner=None,
                    lease_expires_at=None,
                    updated_at=now - timedelta(seconds=600),
                )
            )
            await s.commit()

        async with local_session_factory() as s:
            repo = RunRepository(s)
            await repo.reap_expired_leases(max_attempts=3, legacy_cutoff_seconds=180)
            r_recent = await repo.get_by_id(legacy_recent_id, tenant_id=tenant_id, fresh=True)
            r_stale = await repo.get_by_id(legacy_stale_id, tenant_id=tenant_id, fresh=True)
            assert r_recent is not None and r_recent.status == "running"
            assert r_stale is not None and r_stale.status == "queued"

        # 6. Issue 4: Unknown cloud pricing reconciliation preserves nonzero reservation
        async with local_session_factory() as s:
            from saddle.db.models import BudgetReservation
            from saddle.repositories.budgets import BudgetReservationRepository

            b_repo = BudgetReservationRepository(s)
            await b_repo.reserve_for_run(
                tenant_id=tenant_id,
                namespace="support",
                run_id=legacy_stale_id,
                estimated_usd=1.25,
                monthly_budget_usd=100.0,
            )
            rec = await b_repo.reconcile_run(legacy_stale_id, actual_usd=0.0, unknown_pricing=True)
            assert rec is not None
            assert rec.status == "reconciled"
            assert rec.actual_usd == 1.25
            await s.execute(
                delete(BudgetReservation).where(BudgetReservation.run_id == legacy_stale_id)
            )
            await s.commit()
    finally:
        async with local_session_factory() as s:
            await s.execute(
                delete(OutboxJob).where(OutboxJob.run_id.in_([run_id, side_effect_run_id]))
            )
            await s.execute(delete(GovernanceRun).where(GovernanceRun.tenant_id == tenant_id))
            await s.commit()
        await local_engine.dispose()


@pytest.mark.integration
async def test_live_postgres_update_run_enforces_lease_expiry_and_interrupt_binding() -> None:
    """Real Postgres tests for update_run lease-expiry fencing and HITL interrupt_id binding."""
    settings = get_settings()
    tenant_id = f"it-fencing-{uuid.uuid4().hex[:8]}"
    local_engine = create_async_engine(settings.database_url, pool_size=6, max_overflow=2)
    local_session_factory = async_sessionmaker(
        local_engine, class_=AsyncSession, expire_on_commit=False
    )

    from saddle.db.models import HumanDecision
    from saddle.exceptions import ConflictError

    valid_run_id = uuid.uuid4()
    expired_run_id = uuid.uuid4()
    race_run_id = uuid.uuid4()
    interrupt_run_id = uuid.uuid4()

    try:
        async with local_session_factory() as s:
            repo = RunRepository(s)
            for rid in (valid_run_id, expired_run_id, race_run_id, interrupt_run_id):
                await repo.create_with_event(
                    GovernanceRun(
                        id=rid,
                        tenant_id=tenant_id,
                        namespace="support",
                        input_payload={"message": "fencing test"},
                        status="queued",
                    ),
                    event_type="run.queued",
                    event_payload={},
                    enqueue_outbox=False,
                )

        # 1. Valid active worker CAN persist while lease is unexpired
        async with local_session_factory() as s:
            repo = RunRepository(s)
            claimed = await repo.claim_for_execution(
                valid_run_id, tenant_id=tenant_id, worker_id="worker-valid", lease_ttl_seconds=60
            )
            assert claimed is not None
            updated = await repo.update_run(
                valid_run_id,
                status="completed",
                verdict="allow",
                clear_lease=True,
                expected_lease_owner="worker-valid",
            )
            assert updated.status == "completed"
            assert updated.lease_owner is None

            # Cannot persist again once status != running (even with same owner string)
            with pytest.raises(ConflictError):
                await repo.update_run(
                    valid_run_id,
                    status="failed",
                    expected_lease_owner="worker-valid",
                )

        # 2. Same worker CANNOT persist after lease expiration even if lease_owner is unchanged
        async with local_session_factory() as s:
            repo = RunRepository(s)
            claimed = await repo.claim_for_execution(
                expired_run_id,
                tenant_id=tenant_id,
                worker_id="worker-expired",
                lease_ttl_seconds=60,
            )
            assert claimed is not None
            await s.execute(
                update(GovernanceRun)
                .where(GovernanceRun.id == expired_run_id)
                .values(lease_expires_at=datetime.now(UTC) - timedelta(seconds=5))
            )
            await s.commit()

            with pytest.raises(ConflictError):
                await repo.update_run(
                    expired_run_id,
                    status="completed",
                    verdict="allow",
                    clear_lease=True,
                    expected_lease_owner="worker-expired",
                )

            # Different worker claiming after expiry prevents old owner from persisting
            reclaimed = await repo.claim_for_execution(
                expired_run_id,
                tenant_id=tenant_id,
                worker_id="worker-new",
                lease_ttl_seconds=60,
            )
            assert reclaimed is not None and reclaimed.lease_owner == "worker-new"
            with pytest.raises(ConflictError):
                await repo.update_run(
                    expired_run_id,
                    status="completed",
                    clear_lease=True,
                    expected_lease_owner="worker-expired",
                )

        # 3. Concurrent expiry (reaper) + finalization race cannot let expired worker win
        async with local_session_factory() as s:
            repo = RunRepository(s)
            await repo.claim_for_execution(
                race_run_id, tenant_id=tenant_id, worker_id="worker-race", lease_ttl_seconds=60
            )
            await s.execute(
                update(GovernanceRun)
                .where(GovernanceRun.id == race_run_id)
                .values(lease_expires_at=datetime.now(UTC) - timedelta(seconds=1))
            )
            await s.commit()

        async def _reap_task() -> tuple[int, int]:
            async with local_session_factory() as s:
                return await RunRepository(s).reap_expired_leases(max_attempts=3)

        async def _stale_finalize_task() -> str:
            async with local_session_factory() as s:
                try:
                    await RunRepository(s).update_run(
                        race_run_id,
                        status="completed",
                        verdict="allow",
                        clear_lease=True,
                        expected_lease_owner="worker-race",
                    )
                    return "succeeded"
                except ConflictError:
                    return "rejected"

        reap_res, finalize_res = await asyncio.gather(_reap_task(), _stale_finalize_task())
        assert finalize_res == "rejected"
        assert reap_res[0] >= 1

        # 4. Postgres HITL interrupt_id binding rejects mismatched decisions
        async with local_session_factory() as s:
            repo = RunRepository(s)
            await repo.claim_for_execution(
                interrupt_run_id, tenant_id=tenant_id, worker_id="w-int", lease_ttl_seconds=60
            )
            await repo.update_run(
                interrupt_run_id,
                status="waiting_approval",
                verdict="needs_review",
                current_interrupt_id="interrupt-v2",
                clear_lease=True,
                expected_lease_owner="w-int",
            )
            stale_dec_id = uuid.uuid4()
            await repo.create_decision_with_event(
                HumanDecision(
                    id=stale_dec_id,
                    run_id=interrupt_run_id,
                    reviewer="alice",
                    action="approve",
                    feedback="for older interrupt",
                    interrupt_id="interrupt-v1",
                ),
                event_payload={"action": "approve"},
                enqueue_outbox=False,
            )
            rejected = await repo.claim_decision_for_resume(
                interrupt_run_id,
                stale_dec_id,
                tenant_id=tenant_id,
                worker_id="w-int-2",
            )
            assert rejected is None
    finally:
        async with local_session_factory() as s:
            await s.execute(delete(GovernanceRun).where(GovernanceRun.tenant_id == tenant_id))
            await s.commit()
        await local_engine.dispose()


@pytest.mark.integration
async def test_live_postgres_legacy_migration_and_configurable_ttl_recovery() -> None:
    """Real Alembic migration test: legacy NULL-lease running rows respect runtime TTL."""
    settings = get_settings()
    tenant_id = f"it-mig-{uuid.uuid4().hex[:8]}"
    legacy_run_id = uuid.uuid4()
    local_engine = create_async_engine(settings.database_url, pool_size=4, max_overflow=2)
    local_session_factory = async_sessionmaker(
        local_engine, class_=AsyncSession, expire_on_commit=False
    )

    async def _run_alembic(*args: str) -> None:
        proc = await asyncio.create_subprocess_exec(
            "uv",
            "run",
            "--no-sync",
            "alembic",
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()
        assert proc.returncode == 0, (
            f"alembic {' '.join(args)} failed ({proc.returncode}): "
            f"{stdout.decode()} {stderr.decode()}"
        )

    try:
        # 1. Downgrade to c3d5e7f9a177 (pre-d4e6f8a0b288)
        await _run_alembic("downgrade", "c3d5e7f9a177")

        # 2. Insert a legacy `running` row with NULL lease_expires_at updated 240s ago
        from sqlalchemy import text

        async with local_session_factory() as s:
            await s.execute(
                text(
                    """
                    INSERT INTO governance_runs (
                        id, tenant_id, namespace, input_payload, status,
                        revision_count, execution_attempts, side_effect_in_progress,
                        lease_owner, lease_expires_at, created_at, updated_at
                    ) VALUES (
                        :id, :tenant_id, 'support', '{"message":"legacy"}'::jsonb, 'running',
                        0, 0, false,
                        NULL, NULL, NOW() - INTERVAL '240 seconds', NOW() - INTERVAL '240 seconds'
                    )
                    """
                ),
                {"id": str(legacy_run_id), "tenant_id": tenant_id},
            )
            await s.commit()

        # 3. Upgrade to head (applies d4e6f8a0b288 + e5f7a9b1c399)
        await _run_alembic("upgrade", "head")

        # 4. Verify lease_expires_at remained NULL (not stamped with a fixed 180s backfill)
        async with local_session_factory() as s:
            repo = RunRepository(s)
            migrated = await repo.get_by_id(legacy_run_id, tenant_id=tenant_id, fresh=True)
            assert migrated is not None
            assert migrated.status == "running"
            assert migrated.lease_expires_at is None

            # With configured 600s TTL, a 240s-old active legacy worker MUST NOT be reclaimed
            await repo.reap_expired_leases(max_attempts=3, legacy_cutoff_seconds=600)
            still_running = await repo.get_by_id(legacy_run_id, tenant_id=tenant_id, fresh=True)
            assert still_running is not None
            assert still_running.status == "running"

            # With configured 180s TTL, the 240s-old legacy worker IS safely recovered
            requeued, _ = await repo.reap_expired_leases(max_attempts=3, legacy_cutoff_seconds=180)
            assert requeued >= 1
            recovered = await repo.get_by_id(legacy_run_id, tenant_id=tenant_id, fresh=True)
            assert recovered is not None
            assert recovered.status == "queued"
    finally:
        await _run_alembic("upgrade", "head")
        async with local_session_factory() as s:
            await s.execute(delete(GovernanceRun).where(GovernanceRun.tenant_id == tenant_id))
            await s.commit()
        await local_engine.dispose()


@pytest.mark.integration
async def test_live_postgres_legacy_null_interrupt_migration_and_fail_closed_recovery() -> None:
    """Real Alembic + Postgres + LangGraph test for legacy NULL interrupt IDs."""
    from langgraph.checkpoint.memory import MemorySaver
    from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
    from pydantic_ai.models.function import AgentInfo, FunctionModel
    from sqlalchemy import text

    from saddle.db.models import HumanDecision
    from saddle.worker import LangGraphRunExecutor, RunEventPublisher

    settings = get_settings()
    tenant_id = f"it-legacy-int-{uuid.uuid4().hex[:8]}"
    other_tenant_id = f"it-other-int-{uuid.uuid4().hex[:8]}"
    legacy_wait_run_id = uuid.uuid4()
    legacy_wait_dec_id = uuid.uuid4()
    legacy_consumed_run_id = uuid.uuid4()
    legacy_consumed_dec_id = uuid.uuid4()
    normal_run_id = uuid.uuid4()
    normal_dec_id = uuid.uuid4()
    other_run_id = uuid.uuid4()
    local_engine = create_async_engine(settings.database_url, pool_size=4, max_overflow=2)
    local_session_factory = async_sessionmaker(
        local_engine, class_=AsyncSession, expire_on_commit=False
    )

    async def _run_alembic(*args: str) -> None:
        proc = await asyncio.create_subprocess_exec(
            "uv",
            "run",
            "--no-sync",
            "alembic",
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()
        assert proc.returncode == 0, (
            f"alembic {' '.join(args)} failed ({proc.returncode}): "
            f"{stdout.decode()} {stderr.decode()}"
        )

    def _draft_fn(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args={
                        "draft_response": "Draft refund response",
                        "proposed_tool_calls": [],
                        "reasoning": "Needs approval",
                    },
                )
            ]
        )

    def _judge_fn(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args={
                        "verdict": "needs_review",
                        "risk_score": 0.75,
                        "grounding_score": 0.9,
                        "policy_violations": ["refund_over_50"],
                        "rationale": "Requires supervisor approval",
                    },
                )
            ]
        )

    checkpointer = MemorySaver()

    try:
        # 1. Downgrade to d4e6f8a0b288 (pre-e5f7a9b1c399, no interrupt_id columns)
        await _run_alembic("downgrade", "d4e6f8a0b288")

        # Insert a legacy waiting_approval run and a legacy running run with consumed decision
        async with local_session_factory() as s:
            await s.execute(
                text(
                    """
                    INSERT INTO governance_runs (
                        id, tenant_id, namespace, input_payload, status,
                        revision_count, execution_attempts, side_effect_in_progress,
                        created_at, updated_at
                    ) VALUES
                    (
                        :wait_id, :tenant_id, 'support',
                        '{"message":"Refund $100"}'::jsonb, 'waiting_approval',
                        0, 0, false, NOW(), NOW()
                    ),
                    (
                        :cons_id, :tenant_id, 'support',
                        '{"message":"Refund $200"}'::jsonb, 'running',
                        0, 0, false, NOW() - INTERVAL '10 minutes', NOW() - INTERVAL '10 minutes'
                    ),
                    (
                        :other_id, :other_tenant, 'support',
                        '{"message":"Other tenant"}'::jsonb, 'queued',
                        0, 0, false, NOW(), NOW()
                    )
                    """
                ),
                {
                    "wait_id": str(legacy_wait_run_id),
                    "cons_id": str(legacy_consumed_run_id),
                    "other_id": str(other_run_id),
                    "tenant_id": tenant_id,
                    "other_tenant": other_tenant_id,
                },
            )
            await s.execute(
                text(
                    """
                    INSERT INTO human_decisions (
                        id, run_id, reviewer, action, feedback, consumed_at, created_at
                    ) VALUES (
                        :dec_id, :run_id, 'alice', 'revise', 'Old legacy feedback',
                        NOW() - INTERVAL '10 minutes', NOW() - INTERVAL '10 minutes'
                    )
                    """
                ),
                {"dec_id": str(legacy_consumed_dec_id), "run_id": str(legacy_consumed_run_id)},
            )
            await s.execute(
                text(
                    """
                    UPDATE governance_runs
                    SET pending_decision_id = :dec_id,
                        lease_owner = 'dead-worker',
                        lease_expires_at = NOW() - INTERVAL '5 minutes'
                    WHERE id = :run_id
                    """
                ),
                {"dec_id": str(legacy_consumed_dec_id), "run_id": str(legacy_consumed_run_id)},
            )
            await s.commit()

        # 2. Upgrade to head (adds nullable current_interrupt_id & interrupt_id)
        await _run_alembic("upgrade", "head")

        # 3. Legacy waiting_approval run with NULL interrupt_id: create checkpoint pause
        #    and submit a fresh decision -> safely binds to active checkpoint interrupt!
        async with local_session_factory() as s:
            repo = RunRepository(s)
            pre_wait = await repo.get_by_id(legacy_wait_run_id, tenant_id=tenant_id, fresh=True)
            assert pre_wait is not None
            assert pre_wait.current_interrupt_id is None

            # Seed the LangGraph checkpoint at an interrupt for legacy_wait_run_id
            executor = LangGraphRunExecutor(
                run_store=repo,  # type: ignore[arg-type]
                provider_store=object(),  # type: ignore[arg-type]
                publisher=RunEventPublisher(store=repo),  # type: ignore[arg-type]
                settings=settings,
                checkpointer=checkpointer,
                draft_model_override=FunctionModel(_draft_fn),
                judge_model_override=FunctionModel(_judge_fn),
                worker_id="w-legacy-bind",
            )
            graph = executor._build_graph(
                run_id=legacy_wait_run_id,
                draft_model=FunctionModel(_draft_fn),
                judge_model=FunctionModel(_judge_fn),
                provider_label="test",
                model_name="test",
            )
            cfg = {"configurable": {"thread_id": str(legacy_wait_run_id)}}
            paused = await graph.ainvoke(
                {
                    "run_id": str(legacy_wait_run_id),
                    "tenant_id": tenant_id,
                    "namespace": "support",
                    "input_payload": {"message": "Refund $100"},
                    "revision_count": 0,
                },
                config=cfg,
            )
            expected_int_id = str(paused["__interrupt__"][0].id)

            # Submit fresh decision with NULL interrupt_id (as on legacy waiting run)
            await repo.create_decision_with_event(
                HumanDecision(
                    id=legacy_wait_dec_id,
                    run_id=legacy_wait_run_id,
                    reviewer="bob",
                    action="approve",
                    feedback="Looks good",
                    interrupt_id=None,
                ),
                event_payload={"action": "approve"},
                enqueue_outbox=False,
            )

        # Concurrent workers race to atomically bind+consume the fresh legacy decision
        async def _try_atomic_claim(wid: str) -> bool:
            async with local_session_factory() as s:
                r = RunRepository(s)
                d = await r.claim_decision_for_resume(
                    legacy_wait_run_id,
                    legacy_wait_dec_id,
                    tenant_id=tenant_id,
                    worker_id=wid,
                    lease_ttl_seconds=60,
                    expected_interrupt_id=expected_int_id,
                )
                return d is not None

        claim_results = await asyncio.gather(
            _try_atomic_claim("w-race-1"), _try_atomic_claim("w-race-2")
        )
        assert claim_results.count(True) == 1
        assert claim_results.count(False) == 1

        # Verify ALL fields were committed atomically in the single claim transaction
        async with local_session_factory() as s:
            repo = RunRepository(s)
            mid_run = await repo.get_by_id(legacy_wait_run_id, tenant_id=tenant_id, fresh=True)
            mid_dec = await repo.get_decision(legacy_wait_dec_id)
            assert mid_run is not None and mid_dec is not None
            assert mid_run.status == "running"
            assert mid_run.current_interrupt_id == expected_int_id
            assert mid_run.pending_decision_id == legacy_wait_dec_id
            assert mid_run.lease_owner in ("w-race-1", "w-race-2")
            assert mid_run.lease_expires_at is not None
            assert mid_dec.interrupt_id == expected_int_id
            assert mid_dec.consumed_at is not None

            # Simulate worker crash immediately after atomic claim, BEFORE graph resume
            await s.execute(
                update(GovernanceRun)
                .where(GovernanceRun.id == legacy_wait_run_id)
                .values(lease_expires_at=datetime.now(UTC) - timedelta(seconds=10))
            )
            await s.commit()

            # Recovery worker succeeds using the exact original decision & interrupt
            executor_rec = LangGraphRunExecutor(
                run_store=repo,  # type: ignore[arg-type]
                provider_store=object(),  # type: ignore[arg-type]
                publisher=RunEventPublisher(store=repo),  # type: ignore[arg-type]
                settings=settings,
                checkpointer=checkpointer,
                draft_model_override=FunctionModel(_draft_fn),
                judge_model_override=FunctionModel(_judge_fn),
                worker_id="w-legacy-bind-recovery",
            )
            out = await executor_rec.resume(
                legacy_wait_run_id,
                action="approve",
                reviewer="bob",
                feedback="Looks good",
                decision_id=legacy_wait_dec_id,
                expected_interrupt_id=None,
            )
            assert out.status == "completed"
            bound_dec = await repo.get_decision(legacy_wait_dec_id)
            assert bound_dec is not None
            assert bound_dec.interrupt_id == expected_int_id

        # 4 & 5. Legacy running run with already-consumed decision & NULL interrupt_id:
        #        fails closed explicitly instead of replaying onto a newer interrupt!
        async with local_session_factory() as s:
            repo = RunRepository(s)
            executor = LangGraphRunExecutor(
                run_store=repo,  # type: ignore[arg-type]
                provider_store=object(),  # type: ignore[arg-type]
                publisher=RunEventPublisher(store=repo),  # type: ignore[arg-type]
                settings=settings,
                checkpointer=checkpointer,
                draft_model_override=FunctionModel(_draft_fn),
                judge_model_override=FunctionModel(_judge_fn),
                worker_id="w-legacy-failclosed",
            )
            # Even if checkpoint has an active (different) interrupt, it must NOT be resumed.
            graph = executor._build_graph(
                run_id=legacy_consumed_run_id,
                draft_model=FunctionModel(_draft_fn),
                judge_model=FunctionModel(_judge_fn),
                provider_label="test",
                model_name="test",
            )
            await graph.ainvoke(
                {
                    "run_id": str(legacy_consumed_run_id),
                    "tenant_id": tenant_id,
                    "namespace": "support",
                    "input_payload": {"message": "Refund $200"},
                    "revision_count": 1,
                },
                config={"configurable": {"thread_id": str(legacy_consumed_run_id)}},
            )
            res = await executor.resume(
                legacy_consumed_run_id,
                action="revise",
                reviewer="alice",
                feedback="Old legacy feedback",
                decision_id=legacy_consumed_dec_id,
                expected_interrupt_id=None,
            )
            assert res.status == "failed"
            assert res.pending_decision_id is None
            events = await repo.list_events(legacy_consumed_run_id)
            assert any(
                e.event_type == "run.failed"
                and e.payload.get("reason_code") == "legacy_decision_missing_interrupt_id"
                for e in events
            )

        # 6. Normal recovery still works for decisions with valid matching interrupt_id
        async with local_session_factory() as s:
            repo = RunRepository(s)
            await repo.create_with_event(
                GovernanceRun(
                    id=normal_run_id,
                    tenant_id=tenant_id,
                    namespace="support",
                    input_payload={"message": "Refund $150"},
                    status="queued",
                ),
                event_type="run.queued",
                event_payload={},
                enqueue_outbox=False,
            )
            executor = LangGraphRunExecutor(
                run_store=repo,  # type: ignore[arg-type]
                provider_store=object(),  # type: ignore[arg-type]
                publisher=RunEventPublisher(store=repo),  # type: ignore[arg-type]
                settings=settings,
                checkpointer=checkpointer,
                draft_model_override=FunctionModel(_draft_fn),
                judge_model_override=FunctionModel(_judge_fn),
                worker_id="w-normal-1",
            )
            paused_run = await executor.execute(normal_run_id)
            assert paused_run.status == "waiting_approval"
            assert paused_run.current_interrupt_id is not None

            await repo.create_decision_with_event(
                HumanDecision(
                    id=normal_dec_id,
                    run_id=normal_run_id,
                    reviewer="carol",
                    action="approve",
                    feedback="Valid match",
                    interrupt_id=paused_run.current_interrupt_id,
                ),
                event_payload={"action": "approve"},
                enqueue_outbox=False,
            )
            # 7. Cross-run and cross-tenant claims remain rejected
            cross_run = await repo.claim_decision_for_resume(
                other_run_id, normal_dec_id, tenant_id=other_tenant_id, worker_id="w-bad"
            )
            assert cross_run is None
            cross_tenant = await repo.claim_decision_for_resume(
                normal_run_id, normal_dec_id, tenant_id=other_tenant_id, worker_id="w-bad"
            )
            assert cross_tenant is None

            # Simulate initial claim & crash before graph resume, then recover normally
            first_claim = await repo.claim_decision_for_resume(
                normal_run_id, normal_dec_id, tenant_id=tenant_id, worker_id="w-normal-dead"
            )
            assert first_claim is not None
            await s.execute(
                update(GovernanceRun)
                .where(GovernanceRun.id == normal_run_id)
                .values(lease_expires_at=datetime.now(UTC) - timedelta(seconds=10))
            )
            await s.commit()

            recovered_out = await executor.resume(
                normal_run_id,
                action="approve",
                reviewer="carol",
                feedback="Valid match",
                decision_id=normal_dec_id,
                expected_interrupt_id=paused_run.current_interrupt_id,
            )
            assert recovered_out.status == "completed"
    finally:
        await _run_alembic("upgrade", "head")
        async with local_session_factory() as s:
            await s.execute(
                delete(GovernanceRun).where(
                    GovernanceRun.tenant_id.in_([tenant_id, other_tenant_id])
                )
            )
            await s.commit()
        await local_engine.dispose()


@pytest.mark.integration
async def test_live_postgres_pre_claim_no_interrupt_cas_race() -> None:
    """Two-worker race: stale worker hitting pre-claim no-interrupt branch cannot clobber state."""
    import json

    from langgraph.checkpoint.memory import MemorySaver
    from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
    from pydantic_ai.models.function import AgentInfo, FunctionModel

    from saddle.db.models import HumanDecision
    from saddle.worker import LangGraphRunExecutor, RunEventPublisher

    settings = get_settings()
    tenant_id = f"it-cas-race-{uuid.uuid4().hex[:8]}"
    race_run_id = uuid.uuid4()
    race_dec_id = uuid.uuid4()
    unclaimed_run_id = uuid.uuid4()
    unclaimed_dec_id = uuid.uuid4()
    local_engine = create_async_engine(settings.database_url, pool_size=6, max_overflow=2)
    local_session_factory = async_sessionmaker(
        local_engine, class_=AsyncSession, expire_on_commit=False
    )

    def _draft_fn(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args={
                        "draft_response": "Draft",
                        "proposed_tool_calls": [],
                        "reasoning": "ok",
                    },
                )
            ]
        )

    def _judge_fn(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args={
                        "verdict": "needs_review",
                        "risk_score": 0.7,
                        "grounding_score": 0.9,
                        "policy_violations": ["refund_over_50"],
                        "rationale": "needs review",
                    },
                )
            ]
        )

    try:
        async with local_session_factory() as s:
            repo = RunRepository(s)
            for rid, did in ((race_run_id, race_dec_id), (unclaimed_run_id, unclaimed_dec_id)):
                await repo.create_with_event(
                    GovernanceRun(
                        id=rid,
                        tenant_id=tenant_id,
                        namespace="support",
                        input_payload={"message": "legacy refund"},
                        status="waiting_approval",
                        current_interrupt_id=None,
                    ),
                    event_type="run.waiting_approval",
                    event_payload={},
                    enqueue_outbox=False,
                )
                await repo.create_decision_with_event(
                    HumanDecision(
                        id=did,
                        run_id=rid,
                        reviewer="alice",
                        action="approve",
                        feedback="ok",
                        interrupt_id=None,
                    ),
                    event_payload={"action": "approve"},
                    enqueue_outbox=False,
                )

        # Coordinate stale Worker 2 pausing right after reading the queued run, while
        # winning Worker 1 claims the decision and advances the run to `running`.
        stale_read_done = asyncio.Event()
        winner_claimed = asyncio.Event()
        empty_checkpointer = MemorySaver()
        stale_published: list[tuple[str, str]] = []
        unclaimed_published: list[tuple[str, str]] = []

        class _RecordingBus:
            def __init__(self, target: list[tuple[str, str]]) -> None:
                self._target = target

            async def publish(self, channel: str, message: str) -> None:
                self._target.append((channel, message))

        async def _stale_worker() -> GovernanceRun:
            async with local_session_factory() as s:
                repo = RunRepository(s)
                orig_load = repo.get_by_id_internal

                async def _delayed_load(rid: uuid.UUID, **kw: object) -> GovernanceRun | None:
                    r = await orig_load(rid, **kw)  # type: ignore[arg-type]
                    stale_read_done.set()
                    await winner_claimed.wait()
                    return r

                repo.get_by_id_internal = _delayed_load  # type: ignore[method-assign]
                executor = LangGraphRunExecutor(
                    run_store=repo,  # type: ignore[arg-type]
                    provider_store=object(),  # type: ignore[arg-type]
                    publisher=RunEventPublisher(store=repo, bus=_RecordingBus(stale_published)),  # type: ignore[arg-type]
                    settings=settings,
                    checkpointer=empty_checkpointer,
                    draft_model_override=FunctionModel(_draft_fn),
                    judge_model_override=FunctionModel(_judge_fn),
                    worker_id="w-stale-2",
                )
                return await executor.resume(
                    race_run_id,
                    action="approve",
                    reviewer="alice",
                    feedback="ok",
                    decision_id=race_dec_id,
                    expected_interrupt_id=None,
                )

        async def _winning_worker() -> None:
            await stale_read_done.wait()
            async with local_session_factory() as s:
                repo = RunRepository(s)
                claimed = await repo.claim_decision_for_resume(
                    race_run_id,
                    race_dec_id,
                    tenant_id=tenant_id,
                    worker_id="w-winner-1",
                    lease_ttl_seconds=180,
                    expected_interrupt_id="int-winner-1",
                )
                assert claimed is not None
            winner_claimed.set()

        stale_out, _ = await asyncio.gather(_stale_worker(), _winning_worker())

        # Winner's running state, lease, and pending_decision_id MUST be intact,
        # and stale worker MUST NOT have broadcast any live event!
        assert stale_out.status == "running"
        assert stale_out.lease_owner == "w-winner-1"
        assert stale_out.pending_decision_id == race_dec_id
        assert stale_published == []

        async with local_session_factory() as s:
            repo = RunRepository(s)
            events = await repo.list_events(race_run_id)
            assert not any(e.event_type == "run.failed" for e in events)

            # Even if winner completes the run, CAS still refuses to overwrite
            await repo.update_run(
                race_run_id,
                status="completed",
                verdict="allow",
                clear_lease=True,
                expected_lease_owner="w-winner-1",
            )
            actual, did_fail, failed_ev = await repo.fail_queued_run_if_unclaimed(
                race_run_id,
                tenant_id=tenant_id,
                reason="stale check",
                decision_id=race_dec_id,
            )
            assert did_fail is False
            assert failed_ev is None
            assert actual is not None and actual.status == "completed"

        # Truly queued, unclaimed, unleased run with no active interrupt DOES fail atomically
        # and broadcasts the exact single persisted `run.failed` event to the live bus.
        async with local_session_factory() as s:
            repo = RunRepository(s)
            executor = LangGraphRunExecutor(
                run_store=repo,  # type: ignore[arg-type]
                provider_store=object(),  # type: ignore[arg-type]
                publisher=RunEventPublisher(store=repo, bus=_RecordingBus(unclaimed_published)),  # type: ignore[arg-type]
                settings=settings,
                checkpointer=empty_checkpointer,
                draft_model_override=FunctionModel(_draft_fn),
                judge_model_override=FunctionModel(_judge_fn),
                worker_id="w-unclaimed",
            )
            out = await executor.resume(
                unclaimed_run_id,
                action="approve",
                reviewer="alice",
                feedback="ok",
                decision_id=unclaimed_dec_id,
                expected_interrupt_id=None,
            )
            assert out.status == "failed"
            assert out.lease_owner is None
            events = await repo.list_events(unclaimed_run_id)
            failed_rows = [
                e
                for e in events
                if e.event_type == "run.failed"
                and e.payload.get("reason_code") == "legacy_decision_missing_interrupt_id"
            ]
            assert len(failed_rows) == 1
            assert len(unclaimed_published) == 1
            channel, raw_msg = unclaimed_published[0]
            assert str(unclaimed_run_id) in channel
            published_payload = json.loads(raw_msg)
            assert published_payload["id"] == failed_rows[0].id
            assert published_payload["event_type"] == "run.failed"
            assert (
                published_payload["payload"]["reason_code"]
                == "legacy_decision_missing_interrupt_id"
            )
    finally:
        async with local_session_factory() as s:
            await s.execute(delete(GovernanceRun).where(GovernanceRun.tenant_id == tenant_id))
            await s.commit()
        await local_engine.dispose()


@pytest.mark.integration
async def test_live_postgres_reaper_and_legacy_claim_broadcast_and_stale_exception_fencing() -> (
    None
):
    """Real Postgres + Redis tests for committed event broadcasts and stale exception fencing."""
    import json

    from sqlalchemy import select

    from saddle.db.models import BudgetReservation, HumanDecision
    from saddle.exceptions import ConflictError
    from saddle.repositories.budgets import BudgetReservationRepository
    from saddle.worker import LangGraphRunExecutor, RunEventPublisher
    from saddle.worker.tasks import recover_expired_leases

    settings = get_settings()
    tenant_id = f"it-bcast-{uuid.uuid4().hex[:8]}"
    requeue_run_id = uuid.uuid4()
    side_effect_run_id = uuid.uuid4()
    legacy_run_id = uuid.uuid4()
    legacy_dec_id = uuid.uuid4()
    stale_run_id = uuid.uuid4()
    local_engine = create_async_engine(settings.database_url, pool_size=6, max_overflow=2)
    local_session_factory = async_sessionmaker(
        local_engine, class_=AsyncSession, expire_on_commit=False
    )

    published: list[tuple[str, str]] = []

    class _RecordingBus:
        async def publish(self, channel: str, message: str) -> None:
            published.append((channel, message))

    try:
        now = datetime.now(UTC)
        async with local_session_factory() as s:
            repo = RunRepository(s)
            # 1. Expired lease for requeue + expired side-effect lease for fail
            await repo.create_with_event(
                GovernanceRun(
                    id=requeue_run_id,
                    tenant_id=tenant_id,
                    namespace="support",
                    input_payload={"message": "requeue me"},
                    status="running",
                    lease_owner="dead-1",
                    lease_expires_at=now - timedelta(seconds=30),
                    execution_attempts=0,
                    side_effect_in_progress=False,
                ),
                event_type="run.started",
                event_payload={},
                enqueue_outbox=False,
            )
            await repo.create_with_event(
                GovernanceRun(
                    id=side_effect_run_id,
                    tenant_id=tenant_id,
                    namespace="support",
                    input_payload={"message": "side effect"},
                    status="running",
                    lease_owner="dead-2",
                    lease_expires_at=now - timedelta(seconds=30),
                    execution_attempts=0,
                    side_effect_in_progress=True,
                ),
                event_type="run.started",
                event_payload={},
                enqueue_outbox=False,
            )
            # 2. Legacy already-consumed decision with NULL interrupt_id
            await repo.create_with_event(
                GovernanceRun(
                    id=legacy_run_id,
                    tenant_id=tenant_id,
                    namespace="support",
                    input_payload={"message": "legacy"},
                    status="running",
                    lease_owner="dead-3",
                    lease_expires_at=now - timedelta(seconds=30),
                ),
                event_type="run.started",
                event_payload={},
                enqueue_outbox=False,
            )
            s.add(
                HumanDecision(
                    id=legacy_dec_id,
                    run_id=legacy_run_id,
                    reviewer="alice",
                    action="approve",
                    interrupt_id=None,
                    consumed_at=now - timedelta(seconds=60),
                )
            )
            await s.flush()
            await s.execute(
                update(GovernanceRun)
                .where(GovernanceRun.id == legacy_run_id)
                .values(pending_decision_id=legacy_dec_id)
            )
            await s.commit()

        # Run recover_expired_leases -> broadcasts BOTH requeue & fail committed events!
        res = await recover_expired_leases(
            {
                "settings": settings,
                "session_factory": local_session_factory,
                "event_bus": _RecordingBus(),
            }
        )
        assert res["requeued"] >= 1
        assert res["failed"] >= 1

        requeue_msgs = [
            json.loads(m)
            for ch, m in published
            if str(requeue_run_id) in ch and json.loads(m)["event_type"] == "run.lease_requeued"
        ]
        fail_msgs = [
            json.loads(m)
            for ch, m in published
            if str(side_effect_run_id) in ch and json.loads(m)["event_type"] == "run.failed"
        ]
        assert len(requeue_msgs) == 1
        assert len(fail_msgs) == 1

        # Verify no duplicate DB events and exact ID match
        async with local_session_factory() as s:
            repo = RunRepository(s)
            rq_evs = [
                e
                for e in await repo.list_events(requeue_run_id)
                if e.event_type == "run.lease_requeued"
            ]
            fl_evs = [
                e
                for e in await repo.list_events(side_effect_run_id)
                if e.event_type == "run.failed"
            ]
            assert len(rq_evs) == 1 and rq_evs[0].id == requeue_msgs[0]["id"]
            assert len(fl_evs) == 1 and fl_evs[0].id == fail_msgs[0]["id"]

        # Legacy claim_decision_for_resume fail-closed branch broadcasts exact committed event
        published.clear()
        async with local_session_factory() as s:
            repo = RunRepository(s)
            executor = LangGraphRunExecutor(
                run_store=repo,  # type: ignore[arg-type]
                provider_store=object(),  # type: ignore[arg-type]
                publisher=RunEventPublisher(store=repo, bus=_RecordingBus()),  # type: ignore[arg-type]
                settings=settings,
                worker_id="w-legacy-check",
            )
            out = await executor.resume(
                legacy_run_id,
                action="approve",
                reviewer="alice",
                decision_id=legacy_dec_id,
                expected_interrupt_id=None,
            )
            assert out.status == "failed"
            leg_evs = [
                e for e in await repo.list_events(legacy_run_id) if e.event_type == "run.failed"
            ]
            assert len(leg_evs) == 1
            leg_msgs = [json.loads(m) for ch, m in published if str(legacy_run_id) in ch]
            assert len(leg_msgs) == 1
            assert leg_msgs[0]["id"] == leg_evs[0].id
            assert leg_msgs[0]["payload"]["reason_code"] == "legacy_decision_missing_interrupt_id"

        # Live Postgres stale worker execute() exception keeps winner's state + budget intact!
        published.clear()
        async with local_session_factory() as s:
            repo = RunRepository(s)
            b_repo = BudgetReservationRepository(s)
            await repo.create_with_event(
                GovernanceRun(
                    id=stale_run_id,
                    tenant_id=tenant_id,
                    namespace="support",
                    input_payload={"message": "stale fence test"},
                    status="queued",
                ),
                event_type="run.queued",
                event_payload={},
                enqueue_outbox=False,
            )
            await b_repo.reserve_for_run(
                tenant_id=tenant_id,
                namespace="support",
                run_id=stale_run_id,
                estimated_usd=2.50,
                monthly_budget_usd=100.0,
            )

        async with local_session_factory() as s:
            repo = RunRepository(s)
            b_repo = BudgetReservationRepository(s)

            class _GraphThatLosesLeaseThenCrashes:
                async def aget_state(self, _cfg: object) -> None:
                    return None

                async def ainvoke(self, *_a: object, **_kw: object) -> dict[str, object]:
                    async with local_session_factory() as s2:
                        await s2.execute(
                            update(GovernanceRun)
                            .where(GovernanceRun.id == stale_run_id)
                            .values(
                                lease_owner="winning-worker",
                                lease_expires_at=datetime.now(UTC) + timedelta(seconds=180),
                            )
                        )
                        await s2.commit()
                    raise RuntimeError("downstream error after lease loss")

            executor = LangGraphRunExecutor(
                run_store=repo,  # type: ignore[arg-type]
                provider_store=object(),  # type: ignore[arg-type]
                publisher=RunEventPublisher(store=repo, bus=_RecordingBus()),  # type: ignore[arg-type]
                settings=settings,
                draft_model_override=object(),  # type: ignore[arg-type]
                judge_model_override=object(),  # type: ignore[arg-type]
                budget_ledger=b_repo,
                worker_id="stale-worker",
            )
            executor._build_graph = lambda **_kw: _GraphThatLosesLeaseThenCrashes()  # type: ignore[method-assign]
            with pytest.raises(ConflictError):
                await executor.execute(stale_run_id)

        async with local_session_factory() as s:
            repo = RunRepository(s)
            final_run = await repo.get_by_id(stale_run_id, tenant_id=tenant_id, fresh=True)
            assert final_run is not None
            assert final_run.status == "running"
            assert final_run.lease_owner == "winning-worker"
            res_row = await s.scalar(
                select(BudgetReservation).where(BudgetReservation.run_id == stale_run_id)
            )
            assert res_row is not None and res_row.status == "reserved"
            evs = await repo.list_events(stale_run_id)
            assert not any(e.event_type == "run.failed" for e in evs)
            assert not any(
                str(stale_run_id) in ch and json.loads(m)["event_type"] == "run.failed"
                for ch, m in published
            )
    finally:
        async with local_session_factory() as s:
            await s.execute(
                delete(BudgetReservation).where(BudgetReservation.run_id == stale_run_id)
            )
            await s.execute(delete(GovernanceRun).where(GovernanceRun.tenant_id == tenant_id))
            await s.commit()
        await local_engine.dispose()


@pytest.mark.integration
async def test_live_postgres_atomic_state_and_event_commit_rollback_sse_catchup() -> None:
    """Real Postgres + SSE tests for atomic update_run_with_event commit, rollback, and fencing."""
    import json
    from contextlib import asynccontextmanager

    from saddle.exceptions import ConflictError
    from saddle.services.streaming import RunStreamService
    from saddle.worker import RunEventPublisher

    settings = get_settings()
    tenant_id = f"it-atomic-ev-{uuid.uuid4().hex[:8]}"
    ok_run_id = uuid.uuid4()
    rollback_run_id = uuid.uuid4()
    sse_run_id = uuid.uuid4()
    stale_run_id = uuid.uuid4()
    local_engine = create_async_engine(settings.database_url, pool_size=6, max_overflow=2)
    local_session_factory = async_sessionmaker(
        local_engine, class_=AsyncSession, expire_on_commit=False
    )

    published: list[tuple[str, str]] = []

    class _RecordingBus:
        async def publish(self, channel: str, message: str) -> None:
            published.append((channel, message))

    try:
        async with local_session_factory() as s:
            repo = RunRepository(s)
            for rid in (ok_run_id, rollback_run_id, sse_run_id, stale_run_id):
                await repo.create_with_event(
                    GovernanceRun(
                        id=rid,
                        tenant_id=tenant_id,
                        namespace="support",
                        input_payload={"message": "atomic event test"},
                        status="queued",
                    ),
                    event_type="run.queued",
                    event_payload={},
                    enqueue_outbox=False,
                )
                claimed = await repo.claim_for_execution(
                    rid, tenant_id=tenant_id, worker_id="worker-1", lease_ttl_seconds=120
                )
                assert claimed is not None

        # 1 & 4. Atomic state + terminal event commit and single broadcast (no duplicate)
        async with local_session_factory() as s:
            repo = RunRepository(s)
            publisher = RunEventPublisher(store=repo, bus=_RecordingBus())
            updated, ev = await repo.update_run_with_event(
                ok_run_id,
                event_type="run.completed",
                node_name="graph",
                event_payload={"verdict": "allow"},
                status="completed",
                verdict="allow",
                clear_lease=True,
                expected_lease_owner="worker-1",
            )
            assert updated.status == "completed"
            await publisher.publish_existing(ev)

            rows = [e for e in await repo.list_events(ok_run_id) if e.event_type == "run.completed"]
            assert len(rows) == 1
            assert rows[0].id == ev.id
            assert len(published) == 1
            assert json.loads(published[0][1])["id"] == ev.id

        # 2. Simulated failure before commit leaves NEITHER status NOR event persisted
        async with local_session_factory() as s:
            repo = RunRepository(s)

            async def _boom_commit() -> None:
                raise RuntimeError("simulated DB commit failure")

            s.commit = _boom_commit  # type: ignore[method-assign]
            with pytest.raises(RuntimeError, match="simulated DB commit failure"):
                await repo.update_run_with_event(
                    rollback_run_id,
                    event_type="run.completed",
                    node_name="graph",
                    event_payload={"verdict": "allow"},
                    status="completed",
                    verdict="allow",
                    clear_lease=True,
                    expected_lease_owner="worker-1",
                )

        async with local_session_factory() as s:
            repo = RunRepository(s)
            after_rb = await repo.get_by_id(rollback_run_id, tenant_id=tenant_id, fresh=True)
            assert after_rb is not None
            assert after_rb.status == "running"
            assert after_rb.lease_owner == "worker-1"
            rb_evs = await repo.list_events(rollback_run_id)
            assert not any(e.event_type == "run.completed" for e in rb_evs)

        # 3. Crash after commit before Redis publish is recovered via SSE DB catch-up
        class _KeepaliveOnlySubscriber:
            @asynccontextmanager
            async def subscribe(self, _channel: str) -> object:
                async def _gen() -> object:
                    # Commit waiting_approval + event in DB WITHOUT publishing to Redis
                    async with local_session_factory() as s2:
                        r2 = RunRepository(s2)
                        await r2.update_run_with_event(
                            sse_run_id,
                            event_type="run.waiting_approval",
                            node_name="hitl_gate",
                            event_payload={"risk_score": 0.8},
                            status="waiting_approval",
                            verdict="needs_review",
                            clear_lease=True,
                            expected_lease_owner="worker-1",
                        )
                    yield ""  # keepalive tick triggers DB catch-up & terminal closure

                yield _gen()

        async with local_session_factory() as s:
            repo = RunRepository(s)
            stream_svc = RunStreamService(
                run_reader=repo,  # type: ignore[arg-type]
                subscriber=_KeepaliveOnlySubscriber(),  # type: ignore[arg-type]
            )
            frames = [
                f async for f in stream_svc.stream(sse_run_id, last_event_id=0, tenant_id=tenant_id)
            ]
            assert any("event: run.waiting_approval" in f for f in frames)

        # 5. Stale worker cannot commit failure state or event
        async with local_session_factory() as s:
            repo = RunRepository(s)
            with pytest.raises(ConflictError):
                await repo.update_run_with_event(
                    stale_run_id,
                    event_type="run.failed",
                    node_name="worker",
                    event_payload={"error": "stale"},
                    status="failed",
                    final_output={"error": "stale"},
                    clear_lease=True,
                    expected_lease_owner="stale-worker",
                )
            still_ok = await repo.get_by_id(stale_run_id, tenant_id=tenant_id, fresh=True)
            assert still_ok is not None
            assert still_ok.status == "running"
            assert still_ok.lease_owner == "worker-1"
            stale_evs = await repo.list_events(stale_run_id)
            assert not any(e.event_type == "run.failed" for e in stale_evs)
    finally:
        async with local_session_factory() as s:
            await s.execute(delete(GovernanceRun).where(GovernanceRun.tenant_id == tenant_id))
            await s.commit()
        await local_engine.dispose()
