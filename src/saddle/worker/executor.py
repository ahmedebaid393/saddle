import asyncio
import contextlib
import logging
import uuid
from collections.abc import Awaitable
from typing import Any, Literal, Protocol

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import Command
from pydantic import BaseModel, Field
from pydantic_ai.models import Model

from saddle.config import Settings
from saddle.db.models import GovernanceRun
from saddle.graph import (
    AlertNotifierHook,
    GovernanceState,
    GraphRuntimeDeps,
    InputGuardrailHook,
    OutputGuardrailHook,
    PolicyRetrieverHook,
    ToolExecutorHook,
    build_governance_graph,
)
from saddle.infra.aws import AWSClientAdapter
from saddle.llm import (
    LLMCallMetrics,
    RunMetricsAccumulator,
    build_model,
    resolve_provider_config,
)
from saddle.llm.metrics import TrackedProvider
from saddle.llm.resolver import ProviderConfigStore
from saddle.logging import bind_run_id
from saddle.observability import record_run_metrics
from saddle.repositories.budgets import BudgetLedger
from saddle.tools import create_default_tool_registry
from saddle.worker.events import RunEventPublisher

logger = logging.getLogger(__name__)


class RunStore(Protocol):
    async def get_by_id(self, run_id: uuid.UUID) -> GovernanceRun | None: ...

    async def update_run(
        self,
        run_id: uuid.UUID,
        *,
        status: str | None = None,
        verdict: str | None = None,
        risk_score: float | None = None,
        revision_count: int | None = None,
        final_output: dict[str, Any] | None = None,
        token_usage: dict[str, Any] | None = None,
        estimated_cost_usd: float | None = None,
        latency_ms: int | None = None,
    ) -> GovernanceRun: ...


class RunExecutor(Protocol):
    """Strategy contract for executing a queued governance run (OCP)."""

    async def execute(self, run_id: uuid.UUID) -> GovernanceRun: ...


class DraftEvaluation(BaseModel):
    response: str = Field(description="Concise, policy-compliant answer for the request")
    verdict: Literal["allow", "block", "needs_review"] = "allow"
    risk_score: float = Field(ge=0.0, le=1.0, default=0.1)
    rationale: str = Field(description="Brief justification for the verdict and risk score")


def _aggregate_metrics(raw_metrics: list[dict[str, Any]]) -> RunMetricsAccumulator:
    accumulator = RunMetricsAccumulator()
    for item in raw_metrics:
        accumulator.record(LLMCallMetrics(**item))
    return accumulator


class LangGraphRunExecutor:
    """Executes governance runs through the checkpointed LangGraph state machine."""

    def __init__(
        self,
        *,
        run_store: RunStore,
        provider_store: ProviderConfigStore,
        publisher: RunEventPublisher,
        settings: Settings,
        checkpointer: BaseCheckpointSaver[Any] | None = None,
        draft_model_override: Model | None = None,
        judge_model_override: Model | None = None,
        policy_retriever: PolicyRetrieverHook | None = None,
        input_guardrail: InputGuardrailHook | None = None,
        output_guardrail: OutputGuardrailHook | None = None,
        tool_executor: ToolExecutorHook | None = None,
        alert_notifier: AlertNotifierHook | None = None,
        encryption_key: str | None = None,
        max_revisions_override: int | None = None,
        risk_review_threshold_override: float | None = None,
        grounding_min_score_override: float | None = None,
        budget_ledger: BudgetLedger | None = None,
    ) -> None:
        self._run_store = run_store
        self._provider_store = provider_store
        self._publisher = publisher
        self._settings = settings
        self._encryption_key = encryption_key
        self._budget_ledger = budget_ledger
        self._max_revisions = (
            max_revisions_override if max_revisions_override is not None else settings.max_revisions
        )
        self._risk_review_threshold = (
            risk_review_threshold_override if risk_review_threshold_override is not None else 0.5
        )
        self._grounding_min_score = (
            grounding_min_score_override if grounding_min_score_override is not None else 0.6
        )
        self._checkpointer = checkpointer
        self._draft_model_override = draft_model_override
        self._judge_model_override = judge_model_override
        self._policy_retriever = policy_retriever
        self._input_guardrail = input_guardrail
        self._output_guardrail = output_guardrail
        github_token = (
            settings.github_token.get_secret_value() if settings.github_token is not None else None
        )
        self._tool_executor = tool_executor or create_default_tool_registry(
            github_token=github_token
        )
        self._alert_notifier = alert_notifier or AWSClientAdapter(settings)

    async def _run_with_heartbeat(
        self,
        run_id: uuid.UUID,
        coro: Awaitable[dict[str, Any]],
    ) -> dict[str, Any]:
        """Periodically renew the run's budget reservation while graph execution is in flight."""
        renew_fn = (
            getattr(self._budget_ledger, "renew_reservation", None)
            if self._budget_ledger is not None
            else None
        )
        if renew_fn is None:
            return await coro

        ttl = max(3, int(self._settings.budget_reservation_ttl_seconds))
        interval = max(1.0, ttl / 3.0)

        async def _heartbeat() -> None:
            while True:
                await asyncio.sleep(interval)
                try:
                    await renew_fn(run_id, ttl_seconds=ttl)
                except Exception:
                    logger.warning("Failed to renew budget reservation heartbeat", exc_info=True)

        hb_task = asyncio.create_task(_heartbeat())
        try:
            return await coro
        finally:
            hb_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await hb_task

    async def _resolve_models(
        self, run: GovernanceRun
    ) -> tuple[Model, Model, TrackedProvider, str]:
        if self._draft_model_override is not None:
            draft_model = self._draft_model_override
            judge_model = self._judge_model_override or self._draft_model_override
            return draft_model, judge_model, "test", getattr(draft_model, "model_name", "test")

        resolved = await resolve_provider_config(
            self._provider_store,
            self._settings,
            provider_config_id=run.provider_config_id,
            tenant_id=getattr(run, "tenant_id", "default"),
            encryption_key=self._encryption_key,
        )
        model = build_model(resolved)
        return model, model, resolved.provider, resolved.model

    def _build_graph(
        self,
        *,
        draft_model: Model,
        judge_model: Model,
        provider_label: TrackedProvider,
        model_name: str,
    ) -> Any:
        deps = GraphRuntimeDeps(
            draft_model=draft_model,
            judge_model=judge_model,
            provider_label=provider_label,
            model_name=model_name,
            publisher=self._publisher,
            max_revisions=self._max_revisions,
            risk_review_threshold=self._risk_review_threshold,
            grounding_min_score=self._grounding_min_score,
            policy_retriever=self._policy_retriever,
            input_guardrail=self._input_guardrail,
            output_guardrail=self._output_guardrail,
            tool_executor=self._tool_executor,
            alert_notifier=self._alert_notifier,
        )
        return build_governance_graph(deps, checkpointer=self._checkpointer)

    async def _persist_graph_outcome(
        self,
        run_id: uuid.UUID,
        namespace: str,
        result_state: dict[str, Any],
    ) -> GovernanceRun:
        accumulator = _aggregate_metrics(result_state.get("metrics", []))
        interrupts = result_state.get("__interrupt__")

        if interrupts:
            first_interrupt = interrupts[0]
            interrupt_data = getattr(first_interrupt, "value", first_interrupt)
            if not isinstance(interrupt_data, dict):
                interrupt_data = {"details": interrupt_data}

            risk_score = interrupt_data.get("risk_score", result_state.get("risk_score"))
            revision_count = int(
                interrupt_data.get("revision_count", result_state.get("revision_count", 0))
            )
            updated = await self._run_store.update_run(
                run_id,
                status="waiting_approval",
                verdict="needs_review",
                risk_score=risk_score,
                revision_count=revision_count,
                final_output=interrupt_data,
                token_usage=accumulator.to_token_usage_dict(),
                estimated_cost_usd=accumulator.estimated_cost_usd,
                latency_ms=accumulator.latency_ms,
            )
            record_run_metrics(
                namespace=namespace,
                status="waiting_approval",
                verdict="needs_review",
                input_tokens=accumulator.input_tokens,
                output_tokens=accumulator.output_tokens,
                cost_usd=accumulator.estimated_cost_usd,
            )
            if self._budget_ledger is not None:
                renew_fn = getattr(self._budget_ledger, "renew_reservation", None)
                if renew_fn is not None:
                    await renew_fn(
                        run_id, ttl_seconds=self._settings.budget_reservation_ttl_seconds
                    )
            await self._publisher.emit(
                run_id,
                event_type="run.waiting_approval",
                node_name="hitl_gate",
                payload={
                    "risk_score": risk_score,
                    "rationale": interrupt_data.get("rationale", ""),
                    "proposed_tool_calls": interrupt_data.get("proposed_tool_calls", []),
                    "revision_count": revision_count,
                },
            )
            if self._alert_notifier is not None:
                await self._alert_notifier.notify(
                    run_id=str(run_id),
                    namespace=namespace,
                    status="waiting_approval",
                    verdict="needs_review",
                    risk_score=risk_score,
                    summary=str(interrupt_data.get("rationale", "Run requires human approval")),
                )
            return updated

        final_status = result_state.get("final_status", "completed")
        verdict = result_state.get("verdict")
        risk_score = result_state.get("risk_score")
        revision_count = result_state.get("revision_count", 0)
        final_output = result_state.get("final_output")

        updated = await self._run_store.update_run(
            run_id,
            status=final_status,
            verdict=verdict,
            risk_score=risk_score,
            revision_count=revision_count,
            final_output=final_output,
            token_usage=accumulator.to_token_usage_dict(),
            estimated_cost_usd=accumulator.estimated_cost_usd,
            latency_ms=accumulator.latency_ms,
        )
        record_run_metrics(
            namespace=namespace,
            status=final_status,
            verdict=verdict,
            input_tokens=accumulator.input_tokens,
            output_tokens=accumulator.output_tokens,
            cost_usd=accumulator.estimated_cost_usd,
        )
        if final_status in ("completed", "blocked"):
            if self._budget_ledger is not None:
                await self._budget_ledger.reconcile_run(
                    run_id, actual_usd=accumulator.estimated_cost_usd
                )
            await self._publisher.emit(
                run_id,
                event_type=f"run.{final_status}",
                node_name="graph",
                payload={
                    "verdict": verdict,
                    "risk_score": risk_score,
                    "latency_ms": accumulator.latency_ms,
                },
            )
        return updated

    async def _load_run_internal(self, run_id: uuid.UUID) -> GovernanceRun | None:
        internal_getter = getattr(self._run_store, "get_by_id_internal", None)
        if internal_getter is not None:
            return await internal_getter(run_id)
        return await self._run_store.get_by_id(run_id)

    async def execute(self, run_id: uuid.UUID) -> GovernanceRun:
        with bind_run_id(str(run_id)):
            run = await self._load_run_internal(run_id)
            if run is None:
                raise ValueError(f"Governance run {run_id} not found")

            # Idempotent duplicate-delivery guard: never re-run live/paused/finalized runs.
            if run.status in ("completed", "blocked", "waiting_approval", "running"):
                logger.info("Skipping duplicate execution for run status=%s", run.status)
                return run

            claim_fn = getattr(self._run_store, "claim_for_execution", None)
            if claim_fn is not None:
                claimed = await claim_fn(run_id, tenant_id=getattr(run, "tenant_id", "default"))
                if claimed is None:
                    refreshed = await self._load_run_internal(run_id)
                    logger.info(
                        "Skipping execute: run=%s already claimed (status=%s)",
                        run_id,
                        refreshed.status if refreshed is not None else "missing",
                    )
                    return refreshed or run
                run = claimed
            else:
                await self._run_store.update_run(run_id, status="running")

            logger.info("Executing governance run in namespace=%s", run.namespace)
            if self._budget_ledger is not None:
                renew_fn = getattr(self._budget_ledger, "renew_reservation", None)
                if renew_fn is not None:
                    await renew_fn(
                        run_id, ttl_seconds=self._settings.budget_reservation_ttl_seconds
                    )
            await self._publisher.emit(
                run_id,
                event_type="run.started",
                node_name="worker",
                payload={"namespace": run.namespace},
            )

            try:
                draft_model, judge_model, provider_label, model_name = await self._resolve_models(
                    run
                )
                graph = self._build_graph(
                    draft_model=draft_model,
                    judge_model=judge_model,
                    provider_label=provider_label,
                    model_name=model_name,
                )

                config = {"configurable": {"thread_id": str(run_id)}}
                existing_snapshot = (
                    await graph.aget_state(config) if self._checkpointer is not None else None
                )
                graph_input: GovernanceState | None
                if existing_snapshot is not None and existing_snapshot.next:
                    logger.info("Resuming run from checkpoint next=%s", existing_snapshot.next)
                    graph_input = None
                else:
                    graph_input = GovernanceState(
                        run_id=str(run_id),
                        tenant_id=getattr(run, "tenant_id", "default"),
                        namespace=run.namespace,
                        input_payload=run.input_payload,
                        revision_count=run.revision_count,
                    )

                result_state = await self._run_with_heartbeat(
                    run_id, graph.ainvoke(graph_input, config=config)
                )
                return await self._persist_graph_outcome(run_id, run.namespace, result_state)
            except Exception as exc:
                logger.exception("Governance run failed: %s", exc)
                await self._run_store.update_run(
                    run_id,
                    status="failed",
                    final_output={"error": str(exc)},
                )
                if self._budget_ledger is not None:
                    with contextlib.suppress(Exception):
                        await self._budget_ledger.release_run(run_id)
                await self._publisher.emit(
                    run_id,
                    event_type="run.failed",
                    node_name="worker",
                    payload={"error": str(exc)},
                )
                raise

    async def resume(
        self,
        run_id: uuid.UUID,
        *,
        action: Literal["approve", "reject", "revise"],
        reviewer: str,
        feedback: str | None = None,
        decision_id: uuid.UUID | None = None,
    ) -> GovernanceRun:
        with bind_run_id(str(run_id)):
            run = await self._load_run_internal(run_id)
            if run is None:
                raise ValueError(f"Governance run {run_id} not found")

            # Resume requires expected `queued` state after a human decision commit.
            if run.status != "queued":
                logger.info(
                    "Skipping resume for run=%s in unexpected status=%s (expected 'queued')",
                    run_id,
                    run.status,
                )
                return run

            if decision_id is not None:
                claim_dec = getattr(self._run_store, "claim_decision_for_resume", None)
                if claim_dec is not None:
                    claimed_dec = await claim_dec(
                        run_id,
                        decision_id,
                        tenant_id=getattr(run, "tenant_id", "default"),
                    )
                    if claimed_dec is None:
                        logger.warning(
                            "Skipping duplicate/stale/mismatched resume decision=%s for run=%s",
                            decision_id,
                            run_id,
                        )
                        return run

            logger.info("Resuming governance run with action=%s reviewer=%s", action, reviewer)
            try:
                if self._budget_ledger is not None and action in ("approve", "revise"):
                    ensure_fn = getattr(self._budget_ledger, "ensure_active_reservation", None)
                    if ensure_fn is not None:
                        await ensure_fn(
                            run_id,
                            require_present=False,
                            ttl_seconds=self._settings.budget_reservation_ttl_seconds,
                        )
                if (
                    decision_id is None
                    or getattr(self._run_store, "claim_decision_for_resume", None) is None
                ):
                    await self._run_store.update_run(run_id, status="running")
                await self._publisher.emit(
                    run_id,
                    event_type="run.resumed",
                    node_name="worker",
                    payload={"action": action, "reviewer": reviewer},
                )

                draft_model, judge_model, provider_label, model_name = await self._resolve_models(
                    run
                )
                graph = self._build_graph(
                    draft_model=draft_model,
                    judge_model=judge_model,
                    provider_label=provider_label,
                    model_name=model_name,
                )
                config = {"configurable": {"thread_id": str(run_id)}}
                resume_cmd = Command(
                    resume={"action": action, "reviewer": reviewer, "feedback": feedback}
                )
                result_state = await self._run_with_heartbeat(
                    run_id, graph.ainvoke(resume_cmd, config=config)
                )
                return await self._persist_graph_outcome(run_id, run.namespace, result_state)
            except Exception as exc:
                logger.exception("Governance run resume failed: %s", exc)
                await self._run_store.update_run(
                    run_id,
                    status="failed",
                    final_output={"error": str(exc)},
                )
                if self._budget_ledger is not None:
                    with contextlib.suppress(Exception):
                        await self._budget_ledger.release_run(run_id)
                await self._publisher.emit(
                    run_id,
                    event_type="run.failed",
                    node_name="worker",
                    payload={"error": str(exc)},
                )
                raise


# Backwards-compatible alias for earlier references
BaselineRunExecutor = LangGraphRunExecutor
