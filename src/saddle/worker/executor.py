import json
import uuid
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.models import Model

from saddle.config import Settings
from saddle.db.models import GovernanceRun
from saddle.llm import (
    RunMetricsAccumulator,
    build_model,
    resolve_provider_config,
    run_agent_tracked,
)
from saddle.llm.resolver import ProviderConfigStore
from saddle.worker.events import RunEventPublisher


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


class BaselineRunExecutor:
    """Initial worker executor before the full LangGraph workflow replaces it in Step 7."""

    def __init__(
        self,
        *,
        run_store: RunStore,
        provider_store: ProviderConfigStore,
        publisher: RunEventPublisher,
        settings: Settings,
        model_override: Model | None = None,
    ) -> None:
        self._run_store = run_store
        self._provider_store = provider_store
        self._publisher = publisher
        self._settings = settings
        self._model_override = model_override

    async def execute(self, run_id: uuid.UUID) -> GovernanceRun:
        run = await self._run_store.get_by_id(run_id)
        if run is None:
            raise ValueError(f"Governance run {run_id} not found")

        await self._run_store.update_run(run_id, status="running")
        await self._publisher.emit(
            run_id,
            event_type="run.started",
            node_name="worker",
            payload={"namespace": run.namespace},
        )

        try:
            if self._model_override is not None:
                model = self._model_override
                provider_label: Literal["openai", "anthropic", "gemini", "ollama", "test"] = "test"
                model_name = getattr(model, "model_name", "test")
            else:
                resolved = await resolve_provider_config(
                    self._provider_store,
                    self._settings,
                    provider_config_id=run.provider_config_id,
                )
                model = build_model(resolved)
                provider_label = resolved.provider
                model_name = resolved.model

            agent: Agent[None, DraftEvaluation] = Agent(
                model=model,
                output_type=DraftEvaluation,
                instructions=(
                    f"You are Saddle's governance runtime for namespace '{run.namespace}'. "
                    "Evaluate the request safely and return a structured response, verdict, "
                    "risk_score (0.0-1.0), and brief rationale."
                ),
            )
            prompt = json.dumps(run.input_payload, ensure_ascii=False)
            execution = await run_agent_tracked(
                agent,
                prompt,
                provider=provider_label,
                model_name=model_name,
            )

            accumulator = RunMetricsAccumulator()
            accumulator.record(execution.metrics)

            final_status = "blocked" if execution.output.verdict == "block" else "completed"
            updated = await self._run_store.update_run(
                run_id,
                status=final_status,
                verdict=execution.output.verdict,
                risk_score=execution.output.risk_score,
                final_output=execution.output.model_dump(),
                token_usage=accumulator.to_token_usage_dict(),
                estimated_cost_usd=accumulator.estimated_cost_usd,
                latency_ms=accumulator.latency_ms,
            )
            await self._publisher.emit(
                run_id,
                event_type=f"run.{final_status}",
                node_name="worker",
                payload={
                    "verdict": execution.output.verdict,
                    "risk_score": execution.output.risk_score,
                    "latency_ms": accumulator.latency_ms,
                },
            )
            return updated
        except Exception as exc:
            await self._run_store.update_run(
                run_id,
                status="failed",
                final_output={"error": str(exc)},
            )
            await self._publisher.emit(
                run_id,
                event_type="run.failed",
                node_name="worker",
                payload={"error": str(exc)},
            )
            raise
