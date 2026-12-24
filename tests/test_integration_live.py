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
            repo = RunRepository(s)
            await repo.create_decision_with_event(
                HumanDecision(
                    id=decision_id,
                    run_id=run_id,
                    reviewer="alice",
                    action="approve",
                    feedback="ok",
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
