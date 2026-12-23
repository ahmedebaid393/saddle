import uuid

import pytest
from cryptography.fernet import Fernet
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from pydantic import SecretStr
from pydantic_ai.models.test import TestModel
from redis.asyncio import Redis

from saddle.config import Settings, get_settings
from saddle.db.models import GovernanceRun
from saddle.db.session import async_session_factory
from saddle.graph.checkpointer import sqlalchemy_to_psycopg_dsn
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
