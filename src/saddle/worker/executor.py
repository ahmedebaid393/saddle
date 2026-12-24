import asyncio
import contextlib
import logging
import os
import socket
import time
import uuid
from collections.abc import Awaitable
from datetime import UTC, datetime
from typing import Any, Literal, Protocol

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import Command
from pydantic import BaseModel, Field
from pydantic_ai.models import Model

from saddle.config import Settings
from saddle.db.models import GovernanceRun
from saddle.exceptions import ConflictError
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


def _extract_interrupt_id(interrupts: Any) -> str | None:
    if not interrupts:
        return None
    first = interrupts[0]
    raw_id = getattr(first, "id", None) or getattr(first, "interrupt_id", None)
    if raw_id is not None:
        return str(raw_id)
    if isinstance(first, dict) and first.get("interrupt_id") is not None:
        return str(first["interrupt_id"])
    return None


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
        worker_id: str | None = None,
    ) -> None:
        self._run_store = run_store
        self._provider_store = provider_store
        self._publisher = publisher
        self._settings = settings
        self._encryption_key = encryption_key
        self._budget_ledger = budget_ledger
        self._worker_id = (
            worker_id or f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:12]}"
        )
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

    async def _verify_lease_before_graph(
        self,
        run_id: uuid.UUID,
        *,
        lease_lost_event: asyncio.Event,
    ) -> None:
        """Confirm lease ownership with a bounded timeout before starting graph execution."""
        renew_lease_fn = getattr(self._run_store, "renew_lease", None)
        if renew_lease_fn is None:
            return
        lease_ttl = max(0.2, float(getattr(self._settings, "worker_lease_ttl_seconds", 180)))
        verify_timeout = min(5.0, max(0.05, lease_ttl / 2.0))
        try:
            still_owned = await asyncio.wait_for(
                renew_lease_fn(run_id, worker_id=self._worker_id, lease_ttl_seconds=lease_ttl),
                timeout=verify_timeout,
            )
        except TimeoutError as exc:
            lease_lost_event.set()
            raise ConflictError(
                f"Run {run_id} pre-execution lease verification timed out after "
                f"{verify_timeout:.2f}s; aborting before graph start"
            ) from exc
        except Exception as exc:
            lease_lost_event.set()
            raise ConflictError(
                f"Run {run_id} pre-execution lease verification failed; aborting before graph start"
            ) from exc
        if not still_owned:
            lease_lost_event.set()
            raise ConflictError(
                f"Run {run_id} lease expired or was replaced before graph start; aborting"
            )

    async def _run_with_heartbeat(
        self,
        run_id: uuid.UUID,
        coro: Awaitable[dict[str, Any]],
        *,
        lease_lost_event: asyncio.Event | None = None,
    ) -> dict[str, Any]:
        """Periodically renew the worker lease (fail-closed, timeout-bounded) and budget."""
        renew_budget_fn = (
            getattr(self._budget_ledger, "renew_reservation", None)
            if self._budget_ledger is not None
            else None
        )
        renew_lease_fn = getattr(self._run_store, "renew_lease", None)
        if renew_budget_fn is None and renew_lease_fn is None:
            return await coro

        budget_ttl = max(0.2, float(self._settings.budget_reservation_ttl_seconds))
        lease_ttl = max(0.2, float(getattr(self._settings, "worker_lease_ttl_seconds", 180)))
        interval = max(0.05, min(budget_ttl, lease_ttl) / 3.0)
        safe_window = max(interval, lease_ttl - interval)
        max_consecutive_failures = 2
        last_confirmed_at = time.monotonic()
        consecutive_failures = 0
        lease_lost = lease_lost_event if lease_lost_event is not None else asyncio.Event()
        lease_loss_reason = "lease was replaced by another worker"
        work_task: asyncio.Task[dict[str, Any]] = asyncio.create_task(coro)  # type: ignore[arg-type]

        async def _heartbeat() -> None:
            nonlocal last_confirmed_at, consecutive_failures, lease_loss_reason
            while True:
                remaining_safe = (last_confirmed_at + safe_window) - time.monotonic()
                if remaining_safe <= 0.0:
                    lease_loss_reason = "heartbeat renewal exceeded safe lease window"
                    logger.error(
                        "Worker '%s' aborting run=%s: %s",
                        self._worker_id,
                        run_id,
                        lease_loss_reason,
                    )
                    lease_lost.set()
                    work_task.cancel()
                    return

                if consecutive_failures > 0:
                    sleep_for = min(interval / 2.0, max(0.05, remaining_safe / 2.0))
                else:
                    sleep_for = min(interval, remaining_safe)
                await asyncio.sleep(sleep_for)

                if renew_lease_fn is not None:
                    remaining_for_call = (last_confirmed_at + safe_window) - time.monotonic()
                    if remaining_for_call <= 0.0:
                        lease_loss_reason = "heartbeat renewal exceeded safe lease window"
                        logger.error(
                            "Worker '%s' aborting run=%s: %s",
                            self._worker_id,
                            run_id,
                            lease_loss_reason,
                        )
                        lease_lost.set()
                        work_task.cancel()
                        return

                    call_timeout = min(interval, remaining_for_call)
                    try:
                        still_owned = await asyncio.wait_for(
                            renew_lease_fn(
                                run_id,
                                worker_id=self._worker_id,
                                lease_ttl_seconds=lease_ttl,
                            ),
                            timeout=call_timeout,
                        )
                    except TimeoutError:
                        consecutive_failures += 1
                        elapsed = time.monotonic() - last_confirmed_at
                        logger.warning(
                            "Worker lease heartbeat timed out for run=%s "
                            "(attempt %d/%d, timeout=%.2fs, elapsed=%.2fs/%.2fs)",
                            run_id,
                            consecutive_failures,
                            max_consecutive_failures,
                            call_timeout,
                            elapsed,
                            safe_window,
                        )
                        if consecutive_failures >= max_consecutive_failures or (
                            elapsed >= safe_window - 0.01
                        ):
                            lease_loss_reason = (
                                "heartbeat renewal timed out within safe lease window "
                                f"after {consecutive_failures} attempt(s)"
                            )
                            logger.error(
                                "Worker '%s' aborting run=%s: %s",
                                self._worker_id,
                                run_id,
                                lease_loss_reason,
                            )
                            lease_lost.set()
                            work_task.cancel()
                            return
                        continue
                    except Exception:
                        consecutive_failures += 1
                        elapsed = time.monotonic() - last_confirmed_at
                        logger.warning(
                            "Failed to renew worker lease heartbeat for run=%s "
                            "(attempt %d/%d, elapsed=%.2fs/%.2fs)",
                            run_id,
                            consecutive_failures,
                            max_consecutive_failures,
                            elapsed,
                            safe_window,
                            exc_info=True,
                        )
                        if consecutive_failures >= max_consecutive_failures or (
                            elapsed >= safe_window - 0.01
                        ):
                            lease_loss_reason = (
                                "heartbeat renewal failed closed after "
                                f"{consecutive_failures} consecutive errors"
                            )
                            logger.error(
                                "Worker '%s' aborting run=%s: %s",
                                self._worker_id,
                                run_id,
                                lease_loss_reason,
                            )
                            lease_lost.set()
                            work_task.cancel()
                            return
                        # Never treat an exception as confirmed ownership; retry within window.
                        continue
                    if not still_owned:
                        lease_loss_reason = "lease was replaced by another worker"
                        logger.warning(
                            "Worker '%s' lost lease for run=%s; cancelling stale execution",
                            self._worker_id,
                            run_id,
                        )
                        lease_lost.set()
                        work_task.cancel()
                        return
                    last_confirmed_at = time.monotonic()
                    consecutive_failures = 0
                if renew_budget_fn is not None:
                    try:
                        await asyncio.wait_for(
                            renew_budget_fn(run_id, ttl_seconds=int(budget_ttl)),
                            timeout=min(5.0, interval),
                        )
                    except Exception:
                        logger.warning(
                            "Failed to renew budget reservation heartbeat", exc_info=True
                        )

        hb_task = asyncio.create_task(_heartbeat())
        try:
            return await work_task
        except asyncio.CancelledError:
            if lease_lost.is_set():
                raise ConflictError(
                    f"Run {run_id} {lease_loss_reason}; aborting stale execution"
                ) from None
            raise
        finally:
            hb_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await hb_task
            if not work_task.done():
                work_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await work_task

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
        run_id: uuid.UUID,
        draft_model: Model,
        judge_model: Model,
        provider_label: TrackedProvider,
        model_name: str,
        lease_lost_event: asyncio.Event | None = None,
    ) -> Any:
        mark_side_effect_fn = getattr(self._run_store, "mark_side_effect_in_progress", None)

        async def _on_side_effect_start() -> None:
            if lease_lost_event is not None and lease_lost_event.is_set():
                raise ConflictError(
                    f"Run {run_id} lease ownership lost for worker '{self._worker_id}'; "
                    "refusing external tool execution"
                )
            if mark_side_effect_fn is None:
                return
            owned = await mark_side_effect_fn(run_id, worker_id=self._worker_id)
            if not owned:
                if lease_lost_event is not None:
                    lease_lost_event.set()
                raise ConflictError(
                    f"Run {run_id} lease is no longer owned by worker '{self._worker_id}'; "
                    "refusing external tool execution"
                )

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
            on_side_effect_start=_on_side_effect_start,
        )
        return build_governance_graph(deps, checkpointer=self._checkpointer)

    async def _update_run_owned(self, run_id: uuid.UUID, **kwargs: Any) -> GovernanceRun:
        if hasattr(self._run_store, "claim_for_execution"):
            return await self._run_store.update_run(
                run_id,
                clear_lease=True,
                expected_lease_owner=self._worker_id,
                **kwargs,
            )
        kwargs.pop("current_interrupt_id", None)
        return await self._run_store.update_run(run_id, **kwargs)

    async def _update_run_owned_with_event(
        self,
        run_id: uuid.UUID,
        *,
        event_type: str,
        event_payload: dict[str, Any],
        node_name: str | None = None,
        **kwargs: Any,
    ) -> tuple[GovernanceRun, Any]:
        """Atomically persist state + durable event under lease fencing when supported."""
        atomic_fn = getattr(self._run_store, "update_run_with_event", None)
        if atomic_fn is not None:
            expected_owner = (
                self._worker_id if hasattr(self._run_store, "claim_for_execution") else None
            )
            updated, committed_event = await atomic_fn(
                run_id,
                event_type=event_type,
                event_payload=event_payload,
                node_name=node_name,
                clear_lease=True,
                expected_lease_owner=expected_owner,
                **kwargs,
            )
            return updated, committed_event
        updated = await self._update_run_owned(run_id, **kwargs)
        event = await self._publisher.emit(
            run_id,
            event_type=event_type,
            node_name=node_name,
            payload=event_payload,
        )
        return updated, None if event is not None else None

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
            interrupt_id = _extract_interrupt_id(interrupts)
            interrupt_data = getattr(first_interrupt, "value", first_interrupt)
            if not isinstance(interrupt_data, dict):
                interrupt_data = {"details": interrupt_data}
            else:
                interrupt_data = dict(interrupt_data)
            if interrupt_id is not None:
                interrupt_data["interrupt_id"] = interrupt_id

            risk_score = interrupt_data.get("risk_score", result_state.get("risk_score"))
            revision_count = int(
                interrupt_data.get("revision_count", result_state.get("revision_count", 0))
            )
            updated, committed_event = await self._update_run_owned_with_event(
                run_id,
                event_type="run.waiting_approval",
                node_name="hitl_gate",
                event_payload={
                    "risk_score": risk_score,
                    "rationale": interrupt_data.get("rationale", ""),
                    "proposed_tool_calls": interrupt_data.get("proposed_tool_calls", []),
                    "revision_count": revision_count,
                },
                status="waiting_approval",
                verdict="needs_review",
                risk_score=risk_score,
                revision_count=revision_count,
                final_output=interrupt_data,
                token_usage=accumulator.to_token_usage_dict(),
                estimated_cost_usd=accumulator.estimated_cost_usd,
                latency_ms=accumulator.latency_ms,
                current_interrupt_id=interrupt_id,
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
            if committed_event is not None:
                await self._publisher.publish_existing(committed_event)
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

        committed_event = None
        if final_status in ("completed", "blocked"):
            updated, committed_event = await self._update_run_owned_with_event(
                run_id,
                event_type=f"run.{final_status}",
                node_name="graph",
                event_payload={
                    "verdict": verdict,
                    "risk_score": risk_score,
                    "latency_ms": accumulator.latency_ms,
                },
                status=final_status,
                verdict=verdict,
                risk_score=risk_score,
                revision_count=revision_count,
                final_output=final_output,
                token_usage=accumulator.to_token_usage_dict(),
                estimated_cost_usd=accumulator.estimated_cost_usd,
                latency_ms=accumulator.latency_ms,
                current_interrupt_id=None,
            )
        else:
            updated = await self._update_run_owned(
                run_id,
                status=final_status,
                verdict=verdict,
                risk_score=risk_score,
                revision_count=revision_count,
                final_output=final_output,
                token_usage=accumulator.to_token_usage_dict(),
                estimated_cost_usd=accumulator.estimated_cost_usd,
                latency_ms=accumulator.latency_ms,
                current_interrupt_id=None,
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
                is_cloud = any(
                    m.get("provider") in ("openai", "anthropic", "gemini")
                    for m in result_state.get("metrics", [])
                    if isinstance(m, dict)
                )
                try:
                    await self._budget_ledger.reconcile_run(
                        run_id,
                        actual_usd=accumulator.estimated_cost_usd,
                        unknown_pricing=(is_cloud and accumulator.estimated_cost_usd <= 0.0),
                    )
                except TypeError:
                    await self._budget_ledger.reconcile_run(
                        run_id, actual_usd=accumulator.estimated_cost_usd
                    )
            if committed_event is not None:
                await self._publisher.publish_existing(committed_event)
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

            # Duplicate-delivery guard: skip finalized/paused or unexpired running leases.
            if run.status in ("completed", "blocked", "waiting_approval"):
                logger.info("Skipping duplicate execution for run status=%s", run.status)
                return run
            if (
                run.status == "running"
                and run.lease_expires_at is not None
                and run.lease_expires_at > datetime.now(UTC)
            ):
                logger.info(
                    "Skipping execute: run=%s has active lease owned by %s until %s",
                    run_id,
                    run.lease_owner,
                    run.lease_expires_at,
                )
                return run

            claim_fn = getattr(self._run_store, "claim_for_execution", None)
            if claim_fn is not None:
                try:
                    claimed = await claim_fn(
                        run_id,
                        tenant_id=getattr(run, "tenant_id", "default"),
                        worker_id=self._worker_id,
                        lease_ttl_seconds=getattr(self._settings, "worker_lease_ttl_seconds", 180),
                        max_attempts=getattr(self._settings, "worker_max_execution_attempts", 3),
                    )
                except TypeError:
                    claimed = await claim_fn(run_id, tenant_id=getattr(run, "tenant_id", "default"))
                if claimed is None:
                    refreshed = await self._load_run_internal(run_id)
                    max_attempts = getattr(self._settings, "worker_max_execution_attempts", 3)
                    if (
                        refreshed is not None
                        and refreshed.status == "queued"
                        and int(refreshed.execution_attempts or 0) >= max_attempts
                    ):
                        reason = (
                            f"Maximum worker recovery attempts ({max_attempts}) exceeded; "
                            "marking queued run as failed"
                        )
                        logger.error("Run %s exhausted recovery budget: %s", run_id, reason)
                        fail_cas_fn = getattr(self._run_store, "fail_queued_run_if_unclaimed", None)
                        if fail_cas_fn is not None:
                            actual_run, did_fail, failed_event = await fail_cas_fn(
                                run_id,
                                tenant_id=getattr(refreshed, "tenant_id", "default"),
                                reason=reason,
                                reason_code="max_recovery_attempts_exceeded",
                                node_name="worker",
                            )
                            if did_fail and failed_event is not None:
                                await self._publisher.publish_existing(failed_event)
                            return actual_run or refreshed
                        await self._run_store.update_run(
                            run_id,
                            status="failed",
                            final_output={"error": reason},
                        )
                        await self._publisher.emit(
                            run_id,
                            event_type="run.failed",
                            node_name="worker",
                            payload={"error": reason, "attempts": refreshed.execution_attempts},
                        )
                        return await self._load_run_internal(run_id) or refreshed
                    logger.info(
                        "Skipping execute: run=%s already claimed/non-recoverable (status=%s)",
                        run_id,
                        refreshed.status if refreshed is not None else "missing",
                    )
                    return refreshed or run
                run = claimed
            else:
                if run.status == "running":
                    logger.info("Skipping duplicate execution for run status=running")
                    return run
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
                lease_lost_event = asyncio.Event()
                draft_model, judge_model, provider_label, model_name = await self._resolve_models(
                    run
                )
                graph = self._build_graph(
                    run_id=run_id,
                    draft_model=draft_model,
                    judge_model=judge_model,
                    provider_label=provider_label,
                    model_name=model_name,
                    lease_lost_event=lease_lost_event,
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

                await self._verify_lease_before_graph(run_id, lease_lost_event=lease_lost_event)

                result_state = await self._run_with_heartbeat(
                    run_id,
                    graph.ainvoke(graph_input, config=config),
                    lease_lost_event=lease_lost_event,
                )
                return await self._persist_graph_outcome(run_id, run.namespace, result_state)
            except ConflictError as exc:
                logger.warning("Aborting stale execution without clobbering state: %s", exc)
                raise
            except Exception as exc:
                logger.exception("Governance run failed: %s", exc)
                try:
                    _, committed_event = await self._update_run_owned_with_event(
                        run_id,
                        event_type="run.failed",
                        node_name="worker",
                        event_payload={"error": str(exc)},
                        status="failed",
                        final_output={"error": str(exc)},
                    )
                except ConflictError as fence_exc:
                    logger.warning(
                        "Worker '%s' lost lease before persisting failure for run=%s; "
                        "skipping budget release and run.failed event: %s",
                        self._worker_id,
                        run_id,
                        fence_exc,
                    )
                    raise
                if self._budget_ledger is not None:
                    with contextlib.suppress(Exception):
                        await self._budget_ledger.release_run(run_id)
                if committed_event is not None:
                    await self._publisher.publish_existing(committed_event)
                raise

    async def resume(
        self,
        run_id: uuid.UUID,
        *,
        action: Literal["approve", "reject", "revise"],
        reviewer: str,
        feedback: str | None = None,
        decision_id: uuid.UUID | None = None,
        expected_interrupt_id: str | None = None,
    ) -> GovernanceRun:
        with bind_run_id(str(run_id)):
            run = await self._load_run_internal(run_id)
            if run is None:
                raise ValueError(f"Governance run {run_id} not found")

            # Resume requires `queued` state OR an expired `running` lease holding the exact
            # same `pending_decision_id` after a worker crash before persistence.
            lease_ttl = int(getattr(self._settings, "worker_lease_ttl_seconds", 180))
            now = datetime.now(UTC)
            is_expired_same_decision = (
                run.status == "running"
                and decision_id is not None
                and run.pending_decision_id == decision_id
                and (
                    (run.lease_expires_at is not None and run.lease_expires_at <= now)
                    or (
                        run.lease_expires_at is None
                        and (now - run.updated_at).total_seconds() >= lease_ttl
                    )
                )
            )
            if run.status != "queued" and not is_expired_same_decision:
                logger.info(
                    "Skipping resume for run=%s in unexpected status=%s (expected 'queued')",
                    run_id,
                    run.status,
                )
                return run

            is_recovery_resume = decision_id is not None and run.pending_decision_id == decision_id
            bound_interrupt_id = expected_interrupt_id or getattr(run, "current_interrupt_id", None)
            lease_lost_event = asyncio.Event()
            prebuilt_graph: Any = None
            config = {"configurable": {"thread_id": str(run_id)}}

            # For a fresh legacy decision with no recorded interrupt_id, read and validate
            # the active LangGraph checkpoint BEFORE claiming/consuming the decision so that
            # interrupt binding, consumption, pending_decision_id, and lease ownership commit
            # together in ONE atomic database transaction.
            if (
                not is_recovery_resume
                and bound_interrupt_id is None
                and self._checkpointer is not None
            ):
                draft_model, judge_model, provider_label, model_name = await self._resolve_models(
                    run
                )
                prebuilt_graph = self._build_graph(
                    run_id=run_id,
                    draft_model=draft_model,
                    judge_model=judge_model,
                    provider_label=provider_label,
                    model_name=model_name,
                    lease_lost_event=lease_lost_event,
                )
                pre_snapshot = await prebuilt_graph.aget_state(config)
                pre_interrupts = getattr(pre_snapshot, "interrupts", None) or ()
                pre_interrupt_id = _extract_interrupt_id(pre_interrupts)
                if pre_interrupt_id is None:
                    reason = (
                        "Unrecoverable legacy HITL resume: checkpoint has no active "
                        "interrupt_id; refusing to consume decision"
                    )
                    logger.error(
                        "Run %s failed closed before claiming decision=%s: %s",
                        run_id,
                        decision_id,
                        reason,
                    )
                    fail_cas_fn = getattr(self._run_store, "fail_queued_run_if_unclaimed", None)
                    if fail_cas_fn is not None:
                        actual_run, did_fail, failed_event = await fail_cas_fn(
                            run_id,
                            tenant_id=getattr(run, "tenant_id", "default"),
                            reason=reason,
                            decision_id=decision_id,
                            reason_code="legacy_decision_missing_interrupt_id",
                            node_name="hitl_gate",
                        )
                        if did_fail and failed_event is not None:
                            await self._publisher.publish_existing(failed_event)
                        else:
                            logger.info(
                                "Skipping pre-claim fail-closed for run=%s; state already "
                                "advanced to status=%s",
                                run_id,
                                actual_run.status if actual_run is not None else "missing",
                            )
                        return actual_run or run
                    return await self._load_run_internal(run_id) or run
                bound_interrupt_id = pre_interrupt_id

            if decision_id is not None:
                claim_dec = getattr(self._run_store, "claim_decision_for_resume", None)
                if claim_dec is not None:
                    try:
                        claimed_dec = await claim_dec(
                            run_id,
                            decision_id,
                            tenant_id=getattr(run, "tenant_id", "default"),
                            worker_id=self._worker_id,
                            lease_ttl_seconds=lease_ttl,
                            max_attempts=getattr(
                                self._settings, "worker_max_execution_attempts", 3
                            ),
                            expected_interrupt_id=bound_interrupt_id,
                        )
                    except TypeError:
                        claimed_dec = await claim_dec(
                            run_id,
                            decision_id,
                            tenant_id=getattr(run, "tenant_id", "default"),
                        )
                    if claimed_dec is None:
                        pop_events = getattr(self._run_store, "pop_committed_events", None)
                        if pop_events is not None:
                            for committed_ev in pop_events():
                                await self._publisher.publish_existing(committed_ev)
                        logger.warning(
                            "Skipping duplicate/stale/mismatched resume decision=%s for run=%s",
                            decision_id,
                            run_id,
                        )
                        return await self._load_run_internal(run_id) or run
                    if bound_interrupt_id is None:
                        bound_interrupt_id = getattr(claimed_dec, "interrupt_id", None)
            if bound_interrupt_id is None:
                bound_interrupt_id = getattr(run, "current_interrupt_id", None)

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

                if prebuilt_graph is not None:
                    graph = prebuilt_graph
                else:
                    (
                        draft_model,
                        judge_model,
                        provider_label,
                        model_name,
                    ) = await self._resolve_models(run)
                    graph = self._build_graph(
                        run_id=run_id,
                        draft_model=draft_model,
                        judge_model=judge_model,
                        provider_label=provider_label,
                        model_name=model_name,
                        lease_lost_event=lease_lost_event,
                    )
                if self._checkpointer is not None:
                    snapshot = await graph.aget_state(config)
                    active_interrupts = getattr(snapshot, "interrupts", None) or ()
                    if active_interrupts:
                        active_interrupt_id = _extract_interrupt_id(active_interrupts)
                        if bound_interrupt_id is None or active_interrupt_id is None:
                            reason = (
                                "Unrecoverable legacy HITL resume: original interrupt_id "
                                "is missing; refusing to apply decision to active checkpoint"
                            )
                            logger.error(
                                "Run %s failed closed on resume decision=%s: %s",
                                run_id,
                                decision_id,
                                reason,
                            )
                            failed, committed_event = await self._update_run_owned_with_event(
                                run_id,
                                event_type="run.failed",
                                node_name="hitl_gate",
                                event_payload={
                                    "error": reason,
                                    "decision_id": str(decision_id) if decision_id else None,
                                    "reason_code": "legacy_decision_missing_interrupt_id",
                                },
                                status="failed",
                                final_output={"error": reason},
                            )
                            if committed_event is not None:
                                await self._publisher.publish_existing(committed_event)
                            return failed
                        if active_interrupt_id != bound_interrupt_id:
                            logger.warning(
                                "Checkpoint for run=%s already advanced past interrupt=%s to "
                                "interrupt=%s; reconciling waiting_approval without re-applying "
                                "decision=%s",
                                run_id,
                                bound_interrupt_id,
                                active_interrupt_id,
                                decision_id,
                            )
                            reconciled_state = {
                                **dict(snapshot.values),
                                "__interrupt__": list(active_interrupts),
                            }
                            return await self._persist_graph_outcome(
                                run_id, run.namespace, reconciled_state
                            )
                    elif snapshot is not None and not snapshot.next and snapshot.values:
                        logger.warning(
                            "Checkpoint for run=%s already reached terminal state; reconciling "
                            "without re-applying decision=%s",
                            run_id,
                            decision_id,
                        )
                        return await self._persist_graph_outcome(
                            run_id, run.namespace, dict(snapshot.values)
                        )

                await self._verify_lease_before_graph(run_id, lease_lost_event=lease_lost_event)

                resume_cmd = Command(
                    resume={"action": action, "reviewer": reviewer, "feedback": feedback}
                )
                result_state = await self._run_with_heartbeat(
                    run_id,
                    graph.ainvoke(resume_cmd, config=config),
                    lease_lost_event=lease_lost_event,
                )
                return await self._persist_graph_outcome(run_id, run.namespace, result_state)
            except ConflictError as exc:
                logger.warning("Aborting stale resume without clobbering state: %s", exc)
                raise
            except Exception as exc:
                logger.exception("Governance run resume failed: %s", exc)
                try:
                    _, committed_event = await self._update_run_owned_with_event(
                        run_id,
                        event_type="run.failed",
                        node_name="worker",
                        event_payload={"error": str(exc)},
                        status="failed",
                        final_output={"error": str(exc)},
                    )
                except ConflictError as fence_exc:
                    logger.warning(
                        "Worker '%s' lost lease before persisting resume failure for run=%s; "
                        "skipping budget release and run.failed event: %s",
                        self._worker_id,
                        run_id,
                        fence_exc,
                    )
                    raise
                if self._budget_ledger is not None:
                    with contextlib.suppress(Exception):
                        await self._budget_ledger.release_run(run_id)
                if committed_event is not None:
                    await self._publisher.publish_existing(committed_event)
                raise


# Backwards-compatible alias for earlier references
BaselineRunExecutor = LangGraphRunExecutor
