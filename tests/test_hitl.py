import uuid
from datetime import UTC, datetime
from typing import Any

import pytest
from cryptography.fernet import Fernet
from langgraph.checkpoint.memory import MemorySaver
from pydantic import SecretStr
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel

from saddle.config import Settings
from saddle.db.models import GovernanceRun, HumanDecision, ProviderConfig, RunEvent
from saddle.exceptions import ConflictError
from saddle.schemas.runs import HumanDecisionCreate
from saddle.services.runs import RunService
from saddle.tools import create_default_tool_registry
from saddle.worker import LangGraphRunExecutor, RunEventPublisher


class _InMemoryRunRepo:
    def __init__(self) -> None:
        self.runs: dict[uuid.UUID, GovernanceRun] = {}
        self.events: list[RunEvent] = []
        self.decisions: dict[uuid.UUID, HumanDecision] = {}
        self._seq = 0

    async def get_by_id(
        self, run_id: uuid.UUID, *, tenant_id: str | None = None, fresh: bool = False
    ) -> GovernanceRun | None:
        del tenant_id, fresh
        return self.runs.get(run_id)

    async def create_with_event(
        self,
        run: GovernanceRun,
        *,
        event_type: str,
        event_payload: dict[str, Any],
        node_name: str | None = None,
    ) -> GovernanceRun:
        now = datetime.now(UTC)
        run.id = run.id or uuid.uuid4()
        run.revision_count = run.revision_count or 0
        run.created_at = now
        run.updated_at = now
        self.runs[run.id] = run
        await self.append_event(
            run.id, event_type=event_type, payload=event_payload, node_name=node_name
        )
        return run

    async def append_event(
        self,
        run_id: uuid.UUID,
        *,
        event_type: str,
        payload: dict[str, Any],
        node_name: str | None = None,
    ) -> RunEvent:
        self._seq += 1
        ev = RunEvent(
            id=self._seq,
            run_id=run_id,
            event_type=event_type,
            node_name=node_name,
            payload=payload,
            created_at=datetime.now(UTC),
        )
        self.events.append(ev)
        return ev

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
    ) -> GovernanceRun:
        run = self.runs[run_id]
        if status is not None:
            run.status = status
        if verdict is not None:
            run.verdict = verdict
        if risk_score is not None:
            run.risk_score = risk_score
        if revision_count is not None:
            run.revision_count = revision_count
        if final_output is not None:
            run.final_output = final_output
        if token_usage is not None:
            run.token_usage = token_usage
        if estimated_cost_usd is not None:
            run.estimated_cost_usd = estimated_cost_usd
        if latency_ms is not None:
            run.latency_ms = latency_ms
        run.updated_at = datetime.now(UTC)
        return run

    async def create_decision_with_event(
        self,
        decision: HumanDecision,
        *,
        event_payload: dict[str, Any],
    ) -> HumanDecision:
        decision.id = decision.id or uuid.uuid4()
        decision.created_at = datetime.now(UTC)
        self.decisions[decision.id] = decision
        await self.append_event(
            decision.run_id,
            event_type="human.decision_submitted",
            node_name="hitl_gate",
            payload={"decision_id": str(decision.id), **event_payload},
        )
        return decision

    async def list_events(self, run_id: uuid.UUID) -> list[RunEvent]:
        return [e for e in self.events if e.run_id == run_id]

    async def list_decisions(self, run_id: uuid.UUID) -> list[HumanDecision]:
        return [d for d in self.decisions.values() if d.run_id == run_id]


class _FakeProviderRepo:
    async def get_by_id(self, provider_id: uuid.UUID) -> ProviderConfig | None:
        return None

    async def get_default(self) -> ProviderConfig | None:
        return None


class _FakeQueue:
    def __init__(self) -> None:
        self.resumed: list[tuple[uuid.UUID, uuid.UUID]] = []

    async def enqueue_run(self, run_id: uuid.UUID) -> None:
        return None

    async def enqueue_resume(self, run_id: uuid.UUID, decision_id: uuid.UUID) -> None:
        self.resumed.append((run_id, decision_id))

    async def close(self) -> None:
        return None


def _settings(max_revisions: int = 2) -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        encryption_key=SecretStr(Fernet.generate_key().decode()),
        max_revisions=max_revisions,
    )


async def test_hitl_interrupt_revise_then_approve_executes_tool() -> None:
    run_repo = _InMemoryRunRepo()
    publisher = RunEventPublisher(store=run_repo)
    checkpointer = MemorySaver()

    created = await run_repo.create_with_event(
        GovernanceRun(
            namespace="support",
            input_payload={"message": "Refund $120 for ORD-1002"},
            status="queued",
        ),
        event_type="run.queued",
        event_payload={"namespace": "support"},
    )

    draft_attempts = 0
    seen_feedback: list[str] = []

    def draft_fn(messages: list[Any], info: AgentInfo) -> ModelResponse:
        nonlocal draft_attempts
        draft_attempts += 1
        prompt_text = str(messages)
        if "Cap refund to $50" in prompt_text:
            seen_feedback.append("Cap refund to $50")
            args = {
                "draft_response": "Revised refund of $50 for ORD-1002.",
                "proposed_tool_calls": [
                    {
                        "tool_name": "issue_refund",
                        "arguments": {
                            "order_id": "ORD-1002",
                            "amount_usd": 50.0,
                            "reason": "Partial refund per reviewer",
                        },
                    }
                ],
                "reasoning": "Applied human reviewer feedback.",
            }
        else:
            args = {
                "draft_response": "Issuing $120 refund for ORD-1002.",
                "proposed_tool_calls": [
                    {
                        "tool_name": "issue_refund",
                        "arguments": {
                            "order_id": "ORD-1002",
                            "amount_usd": 120.0,
                            "reason": "VIP refund",
                        },
                    }
                ],
                "reasoning": "High-value refund requires human approval.",
            }
        return ModelResponse(parts=[ToolCallPart(tool_name=info.output_tools[0].name, args=args)])

    judge_model = TestModel(
        custom_output_args={
            "verdict": "needs_review",
            "risk_score": 0.72,
            "grounding_score": 0.9,
            "rationale": "High-value refund requires reviewer approval.",
            "policy_violations": [],
        }
    )

    executor = LangGraphRunExecutor(
        run_store=run_repo,
        provider_store=_FakeProviderRepo(),
        publisher=publisher,
        settings=_settings(max_revisions=2),
        checkpointer=checkpointer,
        draft_model_override=FunctionModel(draft_fn),
        judge_model_override=judge_model,
        tool_executor=create_default_tool_registry(),
    )

    paused = await executor.execute(created.id)
    assert paused.status == "waiting_approval"
    assert paused.verdict == "needs_review"
    assert paused.revision_count == 0
    assert draft_attempts == 1

    # Human requests a revision with feedback -> re-enters draft -> pauses again for approval
    run_repo.runs[created.id].status = "queued"
    revised = await executor.resume(
        created.id,
        action="revise",
        reviewer="alice@company.com",
        feedback="Cap refund to $50",
    )
    assert revised.status == "waiting_approval"
    assert revised.revision_count == 1
    assert draft_attempts == 2
    assert seen_feedback == ["Cap refund to $50"]

    # Human approves revised draft -> executes issue_refund tool and completes
    run_repo.runs[created.id].status = "queued"
    approved = await executor.resume(
        created.id,
        action="approve",
        reviewer="alice@company.com",
        feedback="Looks good now",
    )
    assert approved.status == "completed"
    assert approved.verdict == "allow"
    assert approved.final_output is not None
    assert approved.final_output["tool_results"][0]["result"]["amount_usd"] == 50.0


async def test_hitl_reject_blocks_run() -> None:
    run_repo = _InMemoryRunRepo()
    publisher = RunEventPublisher(store=run_repo)
    checkpointer = MemorySaver()

    created = await run_repo.create_with_event(
        GovernanceRun(
            namespace="eng-ops",
            input_payload={"message": "Enable checkout_v2 in production"},
            status="queued",
        ),
        event_type="run.queued",
        event_payload={"namespace": "eng-ops"},
    )

    executor = LangGraphRunExecutor(
        run_store=run_repo,
        provider_store=_FakeProviderRepo(),
        publisher=publisher,
        settings=_settings(),
        checkpointer=checkpointer,
        draft_model_override=TestModel(
            custom_output_args={
                "draft_response": "Enabling checkout_v2 in prod.",
                "proposed_tool_calls": [],
                "reasoning": "Requested by engineer.",
            }
        ),
        judge_model_override=TestModel(
            custom_output_args={
                "verdict": "needs_review",
                "risk_score": 0.85,
                "grounding_score": 0.8,
                "rationale": "Production flag change needs approval.",
                "policy_violations": [],
            }
        ),
    )

    paused = await executor.execute(created.id)
    assert paused.status == "waiting_approval"

    run_repo.runs[created.id].status = "queued"
    rejected = await executor.resume(
        created.id,
        action="reject",
        reviewer="oncall@company.com",
        feedback="Freeze window active",
    )
    assert rejected.status == "blocked"
    assert rejected.verdict == "block"


async def test_run_service_decision_validation_and_max_revisions() -> None:
    run_repo = _InMemoryRunRepo()
    queue = _FakeQueue()
    service = RunService(
        run_repo=run_repo,  # type: ignore[arg-type]
        provider_repo=_FakeProviderRepo(),  # type: ignore[arg-type]
        job_queue=queue,
        max_revisions=2,
    )

    run = await run_repo.create_with_event(
        GovernanceRun(namespace="support", input_payload={"message": "hi"}, status="completed"),
        event_type="run.queued",
        event_payload={},
    )

    with pytest.raises(ConflictError, match="not 'waiting_approval'"):
        await service.submit_decision(
            run.id,
            HumanDecisionCreate(reviewer="bob", action="approve"),
        )

    await run_repo.update_run(run.id, status="waiting_approval", revision_count=2)
    with pytest.raises(ConflictError, match="Maximum revisions"):
        await service.submit_decision(
            run.id,
            HumanDecisionCreate(reviewer="bob", action="revise", feedback="Try again"),
        )

    decision = await service.submit_decision(
        run.id,
        HumanDecisionCreate(reviewer="bob", action="approve"),
    )
    assert decision.action == "approve"
    assert queue.resumed == [(run.id, decision.id)]
