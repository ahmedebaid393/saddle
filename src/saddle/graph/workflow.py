import json
import uuid
from dataclasses import asdict, dataclass
from typing import Any, Literal, Protocol

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt
from pydantic_ai import Agent
from pydantic_ai.models import Model

from saddle.graph.state import DraftPlan, GovernanceState, RiskAssessment
from saddle.llm.factory import structured_output_for_model
from saddle.llm.metrics import (
    DEFAULT_MAX_OUTPUT_TOKENS_PER_CALL,
    MAX_DRAFT_CHARS_FOR_JUDGE,
    MAX_POLICY_CONTEXT_CHARS,
    MAX_REVIEWER_FEEDBACK_CHARS,
    MAX_TOOL_DESCRIPTIONS_CHARS,
    MAX_TOOL_RESULT_CHARS,
    TrackedProvider,
    run_agent_tracked,
    truncate_json_items,
    truncate_text,
)


class EventEmitterHook(Protocol):
    async def emit(
        self,
        run_id: uuid.UUID,
        *,
        event_type: str,
        payload: dict[str, Any] | None = None,
        node_name: str | None = None,
    ) -> Any: ...


class PolicyRetrieverHook(Protocol):
    async def retrieve(
        self,
        namespace: str,
        query: str,
        top_k: int = 5,
        *,
        tenant_id: str = "default",
    ) -> list[dict[str, Any]]: ...


class InputGuardrailHook(Protocol):
    async def check_input(
        self, namespace: str, text: str
    ) -> tuple[bool, list[str], str | None]: ...


class OutputGuardrailHook(Protocol):
    async def check_output(
        self,
        namespace: str,
        input_payload: dict[str, Any],
        draft_response: str,
        proposed_tool_calls: list[dict[str, Any]],
        retrieved_policies: list[dict[str, Any]],
        *,
        tenant_id: str = "default",
    ) -> dict[str, Any]: ...


class ToolExecutorHook(Protocol):
    async def execute_tools(
        self,
        namespace: str,
        tool_calls: list[dict[str, Any]],
    ) -> list[dict[str, Any]]: ...

    def describe_tools(self, namespace: str) -> list[dict[str, Any]]: ...


class AlertNotifierHook(Protocol):
    async def notify(
        self,
        *,
        run_id: str,
        namespace: str,
        status: str,
        verdict: str | None,
        risk_score: float | None,
        summary: str,
    ) -> None: ...


@dataclass(slots=True)
class GraphRuntimeDeps:
    """Injectable runtime dependencies for LangGraph nodes (DIP + OCP)."""

    draft_model: Model
    judge_model: Model
    provider_label: TrackedProvider
    model_name: str
    publisher: EventEmitterHook | None = None
    max_revisions: int = 3
    risk_review_threshold: float = 0.5
    grounding_min_score: float = 0.6
    policy_retriever: PolicyRetrieverHook | None = None
    input_guardrail: InputGuardrailHook | None = None
    output_guardrail: OutputGuardrailHook | None = None
    tool_executor: ToolExecutorHook | None = None
    alert_notifier: AlertNotifierHook | None = None
    on_side_effect_start: Any | None = None


async def _emit(
    publisher: EventEmitterHook | None,
    state: GovernanceState,
    *,
    event_type: str,
    node_name: str,
    payload: dict[str, Any] | None = None,
) -> None:
    if publisher is None:
        return
    run_id = state.get("run_id")
    if not run_id:
        return
    await publisher.emit(
        uuid.UUID(run_id),
        event_type=event_type,
        node_name=node_name,
        payload=payload or {},
    )


def _extract_input_text(payload: dict[str, Any]) -> str:
    for key in ("message", "prompt", "query", "text", "request"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def build_governance_graph(
    deps: GraphRuntimeDeps,
    *,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Construct Saddle's LangGraph governance workflow with checkpoint-safe nodes."""

    async def intake_node(state: GovernanceState) -> GovernanceState:
        await _emit(deps.publisher, state, event_type="node.started", node_name="intake")
        sanitized = _extract_input_text(state.get("input_payload", {}))

        l1_blocked = False
        l1_flags: list[str] = list(state.get("input_payload", {}).get("_ingress_pii_flags", []))
        l1_reason: str | None = None

        if l1_flags:
            l1_blocked = True
            l1_reason = (
                f"Sensitive PII/secrets detected and redacted at ingress ({', '.join(l1_flags)})"
            )
        elif deps.input_guardrail is not None:
            l1_blocked, l1_flags, l1_reason = await deps.input_guardrail.check_input(
                state["namespace"], sanitized
            )

        await _emit(
            deps.publisher,
            state,
            event_type="node.completed",
            node_name="intake",
            payload={"l1_blocked": l1_blocked, "flags": l1_flags},
        )
        return {
            "sanitized_input": sanitized,
            "l1_blocked": l1_blocked,
            "l1_flags": l1_flags,
            "l1_reason": l1_reason,
            "revision_count": state.get("revision_count", 0),
            "max_revisions": state.get("max_revisions", deps.max_revisions),
            "metrics": list(state.get("metrics", [])),
        }

    def route_after_intake(state: GovernanceState) -> Literal["block", "rag_retrieve"]:
        return "block" if state.get("l1_blocked") else "rag_retrieve"

    async def rag_retrieve_node(state: GovernanceState) -> GovernanceState:
        await _emit(deps.publisher, state, event_type="node.started", node_name="rag_retrieve")
        policies: list[dict[str, Any]] = []
        tenant_id = state.get("tenant_id", "default")
        if deps.policy_retriever is not None:
            try:
                policies = await deps.policy_retriever.retrieve(
                    state["namespace"],
                    state.get("sanitized_input", ""),
                    tenant_id=tenant_id,
                )
            except TypeError:
                policies = await deps.policy_retriever.retrieve(
                    state["namespace"],
                    state.get("sanitized_input", ""),
                )
        await _emit(
            deps.publisher,
            state,
            event_type="node.completed",
            node_name="rag_retrieve",
            payload={"policy_count": len(policies), "tenant_id": tenant_id},
        )
        return {"retrieved_policies": policies}

    async def draft_node(state: GovernanceState) -> GovernanceState:
        await _emit(
            deps.publisher,
            state,
            event_type="node.started",
            node_name="draft",
            payload={"revision_count": state.get("revision_count", 0)},
        )
        tool_descriptions = (
            truncate_json_items(
                deps.tool_executor.describe_tools(state["namespace"]),
                MAX_TOOL_DESCRIPTIONS_CHARS,
            )
            if deps.tool_executor is not None
            else []
        )
        policies = truncate_json_items(
            state.get("retrieved_policies", []), MAX_POLICY_CONTEXT_CHARS
        )
        feedback = state.get("reviewer_feedback")

        prompt_parts = [
            f"Tenant: {state.get('tenant_id', 'default')}",
            f"Namespace: {state['namespace']}",
            f"Request payload: {json.dumps(state.get('input_payload', {}), ensure_ascii=False)}",
        ]
        if policies:
            prompt_parts.append(f"Applicable policies: {json.dumps(policies, ensure_ascii=False)}")
        if tool_descriptions:
            prompt_parts.append(
                f"Available tools: {json.dumps(tool_descriptions, ensure_ascii=False)}"
            )
        if feedback:
            prompt_parts.append(
                "Human reviewer revision feedback: "
                f"{truncate_text(feedback, MAX_REVIEWER_FEEDBACK_CHARS)}"
            )

        draft_agent: Agent[None, DraftPlan] = Agent(
            model=deps.draft_model,
            output_type=structured_output_for_model(deps.draft_model, DraftPlan),
            instructions=(
                "You are Saddle's policy-aware drafting agent. Produce a concise, helpful response "
                "grounded strictly in the provided policies and input. Propose tools only from "
                "the available tools list when action is required."
            ),
        )
        execution = await run_agent_tracked(
            draft_agent,
            "\n\n".join(prompt_parts),
            provider=deps.provider_label,
            model_name=deps.model_name,
            max_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS_PER_CALL,
        )

        metrics = list(state.get("metrics", []))
        metrics.append(asdict(execution.metrics))
        proposed_calls = [call.model_dump() for call in execution.output.proposed_tool_calls]

        await _emit(
            deps.publisher,
            state,
            event_type="node.completed",
            node_name="draft",
            payload={"proposed_tools": [c["tool_name"] for c in proposed_calls]},
        )
        return {
            "draft_response": execution.output.draft_response,
            "proposed_tool_calls": proposed_calls,
            "metrics": metrics,
        }

    async def risk_judge_node(state: GovernanceState) -> GovernanceState:
        await _emit(deps.publisher, state, event_type="node.started", node_name="risk_judge")

        l1_eval: dict[str, Any] = {}
        tenant_id = state.get("tenant_id", "default")
        if deps.output_guardrail is not None:
            try:
                l1_eval = await deps.output_guardrail.check_output(
                    state["namespace"],
                    state.get("input_payload", {}),
                    state.get("draft_response", ""),
                    state.get("proposed_tool_calls", []),
                    state.get("retrieved_policies", []),
                    tenant_id=tenant_id,
                )
            except TypeError:
                l1_eval = await deps.output_guardrail.check_output(
                    state["namespace"],
                    state.get("input_payload", {}),
                    state.get("draft_response", ""),
                    state.get("proposed_tool_calls", []),
                    state.get("retrieved_policies", []),
                )

        bounded_policies = truncate_json_items(
            state.get("retrieved_policies", []), MAX_POLICY_CONTEXT_CHARS
        )
        bounded_draft = truncate_text(state.get("draft_response", ""), MAX_DRAFT_CHARS_FOR_JUDGE)
        proposed_calls = state.get("proposed_tool_calls", [])
        tool_descriptors = (
            deps.tool_executor.describe_tools(state["namespace"])
            if deps.tool_executor is not None
            else []
        )
        descriptor_by_name = {
            str(d.get("name", "")): d for d in tool_descriptors if isinstance(d, dict)
        }
        matched_tool_metadata = [
            descriptor_by_name[str(call.get("tool_name", ""))]
            for call in proposed_calls
            if str(call.get("tool_name", "")) in descriptor_by_name
        ]
        high_risk_tools = [
            str(d["name"]) for d in matched_tool_metadata if d.get("risk_level") == "high"
        ]

        judge_prompt = json.dumps(
            {
                "tenant_id": tenant_id,
                "namespace": state["namespace"],
                "input_payload": state.get("input_payload", {}),
                "retrieved_policies": bounded_policies,
                "draft_response": bounded_draft,
                "proposed_tool_calls": proposed_calls,
                "proposed_tool_metadata": matched_tool_metadata,
                "l1_output_signals": l1_eval,
            },
            ensure_ascii=False,
        )

        judge_agent: Agent[None, RiskAssessment] = Agent(
            model=deps.judge_model,
            output_type=structured_output_for_model(deps.judge_model, RiskAssessment),
            instructions=(
                "You are Saddle's Layer-2 Governance Risk & Grounding Judge. "
                "Evaluate whether the draft and proposed tool calls comply with policies, "
                "are grounded in the retrieved facts, and assess risk_score (0.0-1.0) and "
                "grounding_score (0.0-1.0). Return verdict='block' for policy violations, "
                "'needs_review' for medium/high risk or low grounding, or 'allow' when safe. "
                "If the user's request requires HITL approval under policy (e.g., refund > $50 "
                "or production feature flag change), return verdict='needs_review' so the runtime "
                "pauses for approval instead of only replying with instructions."
            ),
        )
        execution = await run_agent_tracked(
            judge_agent,
            judge_prompt,
            provider=deps.provider_label,
            model_name=deps.model_name,
            max_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS_PER_CALL,
        )

        assessment = execution.output
        verdict = assessment.verdict
        risk_score = assessment.risk_score
        grounding_score = assessment.grounding_score
        violations = list(assessment.policy_violations)
        rationale = assessment.rationale

        # Merge deterministic L1 output guardrail escalations (never downgrade L1 blocks/reviews)
        l1_verdict = l1_eval.get("verdict")
        if l1_eval.get("violations"):
            violations.extend(v for v in l1_eval["violations"] if v not in violations)
        if l1_verdict == "block":
            verdict = "block"
            risk_score = max(risk_score, float(l1_eval.get("risk_score", 0.95)))
        elif l1_verdict == "needs_review" and verdict == "allow":
            verdict = "needs_review"
            risk_score = max(risk_score, float(l1_eval.get("risk_score", 0.65)))

        # Deterministic high-risk tool HITL gate: LLM judge 'allow' can NEVER bypass it.
        if high_risk_tools and verdict == "allow":
            verdict = "needs_review"
            risk_score = max(risk_score, 0.8)
            for tool_name in high_risk_tools:
                code = f"high_risk_tool_requires_hitl:{tool_name}"
                if code not in violations:
                    violations.append(code)

        # Profile-configured risk/grounding thresholds
        if verdict == "allow" and (
            risk_score >= deps.risk_review_threshold or grounding_score < deps.grounding_min_score
        ):
            verdict = "needs_review"

        metrics = list(state.get("metrics", []))
        metrics.append(asdict(execution.metrics))

        await _emit(
            deps.publisher,
            state,
            event_type="node.completed",
            node_name="risk_judge",
            payload={
                "verdict": verdict,
                "risk_score": risk_score,
                "grounding_score": grounding_score,
                "violations": violations,
            },
        )
        return {
            "verdict": verdict,
            "risk_score": risk_score,
            "grounding_score": grounding_score,
            "judge_rationale": rationale,
            "policy_violations": violations,
            "metrics": metrics,
        }

    def route_after_judge(state: GovernanceState) -> Literal["allow", "block", "hitl_gate"]:
        verdict = state.get("verdict", "needs_review")
        if verdict == "block":
            return "block"
        if verdict == "allow":
            return "allow"
        return "hitl_gate"

    async def hitl_gate_node(state: GovernanceState) -> GovernanceState:
        """Pause execution via LangGraph interrupt() until a human submits a decision.

        Note: Because LangGraph re-executes this node from the top upon Command(resume=...),
        side effects like emitting `run.waiting_approval` or SNS alerts are handled once by
        the executor when it observes `__interrupt__` in the invocation result.
        """
        interrupt_payload = {
            "run_id": state.get("run_id"),
            "tenant_id": state.get("tenant_id", "default"),
            "namespace": state.get("namespace"),
            "draft_response": state.get("draft_response", ""),
            "proposed_tool_calls": state.get("proposed_tool_calls", []),
            "verdict": "needs_review",
            "risk_score": state.get("risk_score"),
            "grounding_score": state.get("grounding_score"),
            "rationale": state.get("judge_rationale", ""),
            "policy_violations": state.get("policy_violations", []),
            "revision_count": state.get("revision_count", 0),
            "max_revisions": state.get("max_revisions", deps.max_revisions),
        }
        decision: dict[str, Any] = interrupt(interrupt_payload)

        action = str(decision.get("action", "reject"))
        feedback = decision.get("feedback")
        reviewer = decision.get("reviewer", "reviewer")
        revision_count = state.get("revision_count", 0)
        max_revisions = state.get("max_revisions", deps.max_revisions)

        if action == "revise":
            if revision_count >= max_revisions:
                action = "reject"
                feedback = f"Maximum revisions ({max_revisions}) exceeded; rejected automatically."
            else:
                revision_count += 1

        normalized_action: Literal["approve", "reject", "revise"] = (
            action if action in ("approve", "reject", "revise") else "reject"
        )
        await _emit(
            deps.publisher,
            state,
            event_type="node.completed",
            node_name="hitl_gate",
            payload={
                "action": normalized_action,
                "reviewer": reviewer,
                "revision_count": revision_count,
            },
        )
        return {
            "human_action": normalized_action,
            "reviewer_feedback": str(feedback) if feedback is not None else None,
            "revision_count": revision_count,
        }

    def route_after_hitl(state: GovernanceState) -> Literal["allow", "block", "draft"]:
        action = state.get("human_action", "reject")
        if action == "approve":
            return "allow"
        if action == "revise":
            return "draft"
        return "block"

    async def allow_node(state: GovernanceState) -> GovernanceState:
        await _emit(deps.publisher, state, event_type="node.started", node_name="allow")
        tool_results: list[dict[str, Any]] = []
        proposed = state.get("proposed_tool_calls", [])
        advisory_mode = state.get("input_payload", {}).get("_execution_mode") == "advisory"
        if proposed and not advisory_mode and deps.tool_executor is not None:
            if deps.on_side_effect_start is not None:
                await deps.on_side_effect_start()
            hitl_approved = state.get("human_action") == "approve"
            try:
                raw_tool_results = await deps.tool_executor.execute_tools(
                    state["namespace"],
                    proposed,
                    hitl_approved=hitl_approved,  # type: ignore[call-arg]
                )
            except TypeError:
                raw_tool_results = await deps.tool_executor.execute_tools(
                    state["namespace"], proposed
                )
            tool_results = truncate_json_items(raw_tool_results, MAX_TOOL_RESULT_CHARS)

        final_output = {
            "tenant_id": state.get("tenant_id", "default"),
            "response": state.get("draft_response", ""),
            "verdict": "allow",
            "execution_mode": "advisory" if advisory_mode else "execute",
            "risk_score": state.get("risk_score", 0.0),
            "grounding_score": state.get("grounding_score", 1.0),
            "rationale": state.get("judge_rationale", ""),
            "approved_tool_calls": proposed if advisory_mode else [],
            "tool_results": tool_results,
        }
        await _emit(
            deps.publisher,
            state,
            event_type="node.completed",
            node_name="allow",
            payload={"tool_results_count": len(tool_results)},
        )
        return {
            "tool_results": tool_results,
            "verdict": "allow",
            "final_status": "completed",
            "final_output": final_output,
        }

    async def block_node(state: GovernanceState) -> GovernanceState:
        await _emit(deps.publisher, state, event_type="node.started", node_name="block")
        reason = state.get("l1_reason") or state.get("judge_rationale") or "Blocked by policy"
        violations = list(state.get("policy_violations", []))
        for flag in state.get("l1_flags", []):
            if flag not in violations:
                violations.append(flag)

        risk_score = state.get("risk_score")
        if risk_score is None:
            risk_score = 1.0

        if deps.alert_notifier is not None:
            await deps.alert_notifier.notify(
                run_id=state["run_id"],
                namespace=state["namespace"],
                status="blocked",
                verdict="block",
                risk_score=risk_score,
                summary=reason,
            )

        final_output = {
            "tenant_id": state.get("tenant_id", "default"),
            "response": "Request blocked by Saddle governance policies.",
            "verdict": "block",
            "risk_score": risk_score,
            "rationale": reason,
            "policy_violations": violations,
        }
        await _emit(
            deps.publisher,
            state,
            event_type="node.completed",
            node_name="block",
            payload={"reason": reason, "violations": violations},
        )
        return {
            "verdict": "block",
            "risk_score": risk_score,
            "final_status": "blocked",
            "final_output": final_output,
        }

    graph = StateGraph(GovernanceState)
    graph.add_node("intake", intake_node)
    graph.add_node("rag_retrieve", rag_retrieve_node)
    graph.add_node("draft", draft_node)
    graph.add_node("risk_judge", risk_judge_node)
    graph.add_node("hitl_gate", hitl_gate_node)
    graph.add_node("allow", allow_node)
    graph.add_node("block", block_node)

    graph.add_edge(START, "intake")
    graph.add_conditional_edges(
        "intake",
        route_after_intake,
        {"block": "block", "rag_retrieve": "rag_retrieve"},
    )
    graph.add_edge("rag_retrieve", "draft")
    graph.add_edge("draft", "risk_judge")
    graph.add_conditional_edges(
        "risk_judge",
        route_after_judge,
        {"allow": "allow", "block": "block", "hitl_gate": "hitl_gate"},
    )
    graph.add_conditional_edges(
        "hitl_gate",
        route_after_hitl,
        {"allow": "allow", "block": "block", "draft": "draft"},
    )
    graph.add_edge("allow", END)
    graph.add_edge("block", END)

    return graph.compile(checkpointer=checkpointer)
