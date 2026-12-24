import asyncio
import logging
import uuid
from contextlib import AsyncExitStack
from typing import Any

from arq import cron
from arq.connections import RedisSettings
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession

from saddle.config import get_settings
from saddle.db.session import async_session_factory
from saddle.graph.checkpointer import postgres_checkpointer
from saddle.guardrails import Layer1InputGuardrail, Layer1OutputGuardrail
from saddle.infra.aws import AWSClientAdapter
from saddle.logging import configure_logging
from saddle.rag import PgVectorPolicyRetriever, get_default_embedder
from saddle.repositories.budgets import BudgetReservationRepository
from saddle.repositories.connectors import ToolConnectorRepository
from saddle.repositories.policies import PolicyRepository
from saddle.repositories.profiles import PolicyProfileRepository
from saddle.repositories.providers import ProviderRepository
from saddle.repositories.runs import RunRepository
from saddle.security import decrypt_secret
from saddle.tools import create_default_tool_registry
from saddle.tools.webhook import build_webhook_tool_definition
from saddle.worker.events import RedisEventBus, RunEventPublisher
from saddle.worker.executor import LangGraphRunExecutor
from saddle.worker.outbox import OutboxDispatcher
from saddle.worker.queue import ArqJobQueue

logger = logging.getLogger(__name__)


async def startup(ctx: dict[str, Any]) -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    exit_stack = AsyncExitStack()
    checkpointer = await exit_stack.enter_async_context(
        postgres_checkpointer(settings.database_url)
    )
    redis_client = Redis.from_url(settings.redis_url, decode_responses=True)
    aws = AWSClientAdapter(settings)
    encryption_key = await aws.get_encryption_key_with_fallback(
        settings.encryption_key.get_secret_value()
    )

    embedder = get_default_embedder()
    input_guardrail = Layer1InputGuardrail(embedder=embedder)
    output_guardrail = Layer1OutputGuardrail(embedder=embedder)
    # Pre-warm embedder & prompt-injection exemplar vectors once off the event loop
    await asyncio.to_thread(input_guardrail.warmup)

    ctx["settings"] = settings
    ctx["encryption_key"] = encryption_key
    ctx["session_factory"] = async_session_factory
    ctx["redis_pubsub"] = redis_client
    ctx["checkpointer"] = checkpointer
    ctx["embedder"] = embedder
    ctx["input_guardrail"] = input_guardrail
    ctx["output_guardrail"] = output_guardrail
    ctx["exit_stack"] = exit_stack
    logger.info("Saddle ARQ worker started with pre-warmed guardrails & Postgres checkpointer")


async def shutdown(ctx: dict[str, Any]) -> None:
    redis_client: Redis | None = ctx.get("redis_pubsub")
    if redis_client is not None:
        await redis_client.aclose()
    exit_stack: AsyncExitStack | None = ctx.get("exit_stack")
    if exit_stack is not None:
        await exit_stack.aclose()
    logger.info("Saddle ARQ worker shut down")


async def _build_executor_for_run(
    ctx: dict[str, Any],
    session: AsyncSession,
    run_id: uuid.UUID,
) -> LangGraphRunExecutor:
    settings = ctx["settings"]
    encryption_key: str = ctx.get("encryption_key") or settings.encryption_key.get_secret_value()
    redis_client: Redis | None = ctx.get("redis_pubsub")
    checkpointer = ctx.get("checkpointer")
    bus = RedisEventBus(redis_client) if redis_client is not None else None

    run_repo = RunRepository(session)
    provider_repo = ProviderRepository(session)
    policy_repo = PolicyRepository(session)
    publisher = RunEventPublisher(store=run_repo, bus=bus)

    executor_factory = ctx.get("executor_factory")
    if executor_factory is not None:
        return executor_factory(
            run_repo=run_repo,
            provider_repo=provider_repo,
            publisher=publisher,
            settings=settings,
            checkpointer=checkpointer,
        )

    run = await run_repo.get_by_id_internal(run_id)
    tenant_id = run.tenant_id if run is not None else "default"
    namespace = run.namespace if run is not None else "support"

    embedder = ctx.get("embedder") or get_default_embedder()
    retriever = PgVectorPolicyRetriever(repo=policy_repo, embedder=embedder, tenant_id=tenant_id)
    input_guardrail = ctx.get("input_guardrail") or Layer1InputGuardrail(embedder=embedder)

    # Load tenant/namespace declarative PolicyProfile if configured
    profile_repo = PolicyProfileRepository(session)
    profile = await profile_repo.get_by_namespace(namespace, tenant_id=tenant_id)
    max_revisions_override = profile.max_revisions if profile is not None else None
    risk_review_threshold_override = profile.risk_review_threshold if profile is not None else None
    grounding_min_score_override = profile.grounding_min_score if profile is not None else None
    if profile is not None and profile.rules:
        output_guardrail = Layer1OutputGuardrail(
            embedder=embedder,
            custom_rules_by_namespace={namespace: list(profile.rules)},
        )
    else:
        output_guardrail = ctx.get("output_guardrail") or Layer1OutputGuardrail(embedder=embedder)

    # Build namespace tool registry + customer-registered signed webhook connectors
    github_token = (
        settings.github_token.get_secret_value() if settings.github_token is not None else None
    )
    tool_registry = create_default_tool_registry(github_token=github_token)
    connector_repo = ToolConnectorRepository(session)
    connectors = await connector_repo.list_all(tenant_id=tenant_id, namespace=namespace)
    for conn in connectors:
        secret = (
            decrypt_secret(conn.encrypted_signing_secret, encryption_key)
            if conn.encrypted_signing_secret is not None
            else None
        )
        tool_registry.register(
            build_webhook_tool_definition(
                name=conn.name,
                namespace=conn.namespace,
                description=conn.description,
                endpoint_url=conn.endpoint_url,
                risk_level=conn.risk_level,  # type: ignore[arg-type]
                parameters_schema=conn.parameters_schema,
                signing_secret=secret,
                timeout_seconds=conn.timeout_seconds,
                allow_private=(settings.environment == "local"),
            )
        )

    return LangGraphRunExecutor(
        run_store=run_repo,
        provider_store=provider_repo,
        publisher=publisher,
        settings=settings,
        checkpointer=checkpointer,
        policy_retriever=retriever,
        input_guardrail=input_guardrail,
        output_guardrail=output_guardrail,
        tool_executor=tool_registry,
        encryption_key=encryption_key,
        max_revisions_override=max_revisions_override,
        risk_review_threshold_override=risk_review_threshold_override,
        grounding_min_score_override=grounding_min_score_override,
        budget_ledger=BudgetReservationRepository(session),
    )


async def execute_governance_run(ctx: dict[str, Any], run_id: str) -> dict[str, Any]:
    parsed_run_id = uuid.UUID(run_id)
    session_factory = ctx["session_factory"]

    async with session_factory() as session:
        executor = await _build_executor_for_run(ctx, session, parsed_run_id)
        updated = await executor.execute(parsed_run_id)
        return {"run_id": str(updated.id), "status": updated.status, "verdict": updated.verdict}


async def resume_governance_run(
    ctx: dict[str, Any],
    run_id: str,
    decision_id: str,
) -> dict[str, Any]:
    parsed_run_id = uuid.UUID(run_id)
    parsed_decision_id = uuid.UUID(decision_id)
    session_factory = ctx["session_factory"]

    async with session_factory() as session:
        run_repo = RunRepository(session)
        decision = await run_repo.get_decision(parsed_decision_id)
        if decision is None:
            raise ValueError(f"HumanDecision {parsed_decision_id} not found")
        if decision.run_id != parsed_run_id:
            raise ValueError(
                f"HumanDecision {parsed_decision_id} belongs to run {decision.run_id}, "
                f"not {parsed_run_id}"
            )

        executor = await _build_executor_for_run(ctx, session, parsed_run_id)
        updated = await executor.resume(
            parsed_run_id,
            action=decision.action,  # type: ignore[arg-type]
            reviewer=decision.reviewer,
            feedback=decision.feedback,
            decision_id=parsed_decision_id,
            expected_interrupt_id=decision.interrupt_id,
        )
        return {"run_id": str(updated.id), "status": updated.status, "verdict": updated.verdict}


async def dispatch_pending_outbox(ctx: dict[str, Any]) -> dict[str, int]:
    """Retry any pending transactional outbox jobs that failed immediate Redis enqueue."""
    settings = ctx["settings"]
    session_factory = ctx["session_factory"]
    queue = ArqJobQueue(settings.redis_url)
    try:
        async with session_factory() as session:
            dispatcher = OutboxDispatcher(
                RunRepository(session),
                queue,
                base_backoff_seconds=settings.outbox_base_backoff_seconds,
                max_backoff_seconds=settings.outbox_max_backoff_seconds,
            )
            dispatched, failed = await dispatcher.dispatch_pending()
            if dispatched or failed:
                logger.info(
                    "Outbox dispatcher cycle complete: dispatched=%d failed=%d",
                    dispatched,
                    failed,
                )
            return {"dispatched": dispatched, "failed": failed}
    finally:
        await queue.close()


async def recover_expired_leases(ctx: dict[str, Any]) -> dict[str, int]:
    """Reap expired `running` worker leases safely without duplicating side effects."""
    settings = ctx["settings"]
    session_factory = ctx["session_factory"]
    bus = ctx.get("event_bus")
    if bus is None:
        redis_client: Redis | None = ctx.get("redis_pubsub")
        if redis_client is not None:
            bus = RedisEventBus(redis_client)

    async with session_factory() as session:
        repo = RunRepository(session)
        requeued, failed = await repo.reap_expired_leases(
            max_attempts=settings.worker_max_execution_attempts,
            legacy_cutoff_seconds=settings.worker_lease_ttl_seconds,
        )
        committed_events = repo.pop_committed_events()
        if committed_events and bus is not None:
            publisher = RunEventPublisher(store=repo, bus=bus)
            for ev in committed_events:
                try:
                    await publisher.publish_existing(ev)
                except Exception:
                    logger.warning(
                        "Failed to broadcast lease reaper event id=%s for run=%s",
                        ev.id,
                        ev.run_id,
                        exc_info=True,
                    )
        if requeued or failed:
            logger.warning(
                "Lease reaper cycle complete: requeued=%d failed=%d",
                requeued,
                failed,
            )
        return {"requeued": requeued, "failed": failed}


class WorkerSettings:
    """ARQ worker entrypoint: `uv run arq saddle.worker.WorkerSettings`."""

    functions = [
        execute_governance_run,
        resume_governance_run,
        dispatch_pending_outbox,
        recover_expired_leases,
    ]
    cron_jobs = [
        cron(
            dispatch_pending_outbox,
            second={0, 15, 30, 45},
            run_at_startup=True,
            unique=True,
        ),
        cron(
            recover_expired_leases,
            second={10, 40},
            run_at_startup=True,
            unique=True,
        ),
    ]
    on_startup = startup
    on_shutdown = shutdown
    redis_settings = RedisSettings.from_dsn(get_settings().redis_url)
    max_jobs = 10
    job_timeout = 300
    keep_result = 3600
