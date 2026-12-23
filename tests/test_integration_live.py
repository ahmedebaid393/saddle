import asyncio
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from cryptography.fernet import Fernet
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from pydantic import SecretStr
from pydantic_ai.models.test import TestModel
from redis.asyncio import Redis
from sqlalchemy import delete

from saddle.config import Settings, get_settings
from saddle.db.models import BudgetReservation, GovernanceRun, PolicyProfile
from saddle.db.session import async_session_factory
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

    try:
        async with async_session_factory() as session:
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
            async with AsyncPostgresSaver.from_conn_string(dsn) as checkpointer:
                await checkpointer.setup()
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
                refreshed = await run_repo.get_by_id(r1.id, fresh=True)
                assert isinstance(refreshed, GovernanceRun)
                assert refreshed.status == "queued"

                done = await executor.resume(
                    r1.id,
                    action="approve",
                    reviewer="it-reviewer",
                    feedback=None,
                )
                assert done.status == "completed"

                # Cleanup synthetic row (events + decisions cascade)
                await session.delete(done)
                await session.commit()
    finally:
        await redis_client.aclose()


@pytest.mark.integration
async def test_live_postgres_budget_reservation_concurrency_and_reconciliation() -> None:
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

    settings = get_settings()
    local_engine = create_async_engine(settings.database_url, pool_size=8, max_overflow=4)
    local_session_factory = async_sessionmaker(
        local_engine, class_=AsyncSession, expire_on_commit=False
    )

    tenant_id = f"it-budget-{uuid.uuid4().hex[:8]}"
    namespace = f"ns-{uuid.uuid4().hex[:8]}"
    run_ids = [uuid.uuid4() for _ in range(6)]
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

        # 3. Actual cost overage recorded during reconciliation blocks further spend
        async with local_session_factory() as s:
            ledger = BudgetReservationRepository(s)
            rec = await ledger.reconcile_run(winner_id, actual_usd=75.0)
            assert rec is not None
            assert rec.status == "reconciled"
            assert rec.actual_usd == 75.0

            # Remaining budget is $100 - ($75 actual + $40 reserved) = -$15 -> reject $1
            with pytest.raises(RateLimitExceededError, match="Monthly budget"):
                await ledger.reserve_for_run(
                    tenant_id=tenant_id,
                    namespace=namespace,
                    run_id=run_ids[5],
                    estimated_usd=1.0,
                    monthly_budget_usd=100.0,
                )

        # 4. Expiring stale reservation frees its committed amount
        async with local_session_factory() as s:
            row = await s.get(BudgetReservation, again.id)
            assert row is not None
            ledger = BudgetReservationRepository(s)
            released = await ledger.expire_stale(now=datetime.now(UTC) + timedelta(seconds=1000))
            assert released >= 1
            await s.commit()

        async with local_session_factory() as s:
            ledger = BudgetReservationRepository(s)
            # Reconciled winner ($75) remains committed; expired second_id ($40) is released
            ok_after_expiry = await ledger.reserve_for_run(
                tenant_id=tenant_id,
                namespace=namespace,
                run_id=run_ids[5],
                estimated_usd=25.0,
                monthly_budget_usd=100.0,
            )
            assert ok_after_expiry.reserved_usd == 25.0
            assert second_id != ok_after_expiry.run_id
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
