import asyncio
import json
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from pydantic_ai import Agent
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, FunctionModel

from saddle.config import Settings, get_settings
from saddle.evals.schemas import EvalCase, EvalCaseResult, EvalReport, EvalRubricScore
from saddle.graph import GraphRuntimeDeps, build_governance_graph
from saddle.guardrails import Layer1InputGuardrail, Layer1OutputGuardrail
from saddle.infra.aws import AWSClientAdapter
from saddle.llm import (
    LLMCallMetrics,
    ResolvedProviderConfig,
    RunMetricsAccumulator,
    build_model,
    run_agent_tracked,
    structured_output_for_model,
)
from saddle.llm.metrics import TrackedProvider
from saddle.rag import (
    EmbeddingProvider,
    HashEmbedder,
    chunk_text,
    cosine_similarity,
    get_default_embedder,
)
from saddle.tools import create_default_tool_registry


class LocalSeedPolicyRetriever:
    """In-memory RAG retriever loading Markdown seed docs from `seed/<namespace>/*.md`."""

    def __init__(self, seed_dir: Path, embedder: EmbeddingProvider) -> None:
        self._embedder = embedder
        self._index: dict[str, list[tuple[str, str, list[float]]]] = {}
        self._load(seed_dir)

    def _load(self, seed_dir: Path) -> None:
        if not seed_dir.exists():
            return
        for ns_dir in sorted(seed_dir.iterdir()):
            if not ns_dir.is_dir() or ns_dir.name == "evals":
                continue
            entries: list[tuple[str, str, list[float]]] = []
            for md_file in sorted(ns_dir.glob("*.md")):
                chunks = chunk_text(md_file.read_text(encoding="utf-8"))
                vectors = self._embedder.embed_texts(chunks)
                for chunk, vec in zip(chunks, vectors, strict=True):
                    entries.append((md_file.name, chunk, vec))
            self._index[ns_dir.name] = entries

    async def retrieve(self, namespace: str, query: str, top_k: int = 4) -> list[dict[str, Any]]:
        entries = self._index.get(namespace, [])
        if not entries or not query.strip():
            return []
        q_vec = self._embedder.embed_query(query)
        scored = [
            {
                "policy_id": title,
                "title": title,
                "content": content,
                "similarity": round(cosine_similarity(q_vec, vec), 4),
            }
            for title, content, vec in entries
        ]
        scored.sort(key=lambda item: item["similarity"], reverse=True)
        return scored[:top_k]


def load_golden_dataset(path: Path) -> list[EvalCase]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [EvalCase.model_validate(item) for item in raw]


def _make_mock_models(case: EvalCase) -> tuple[Model, Model, Model]:
    """Deterministic zero-cost models exercising full LangGraph + Guardrails + Eval rubric."""

    def draft_fn(_messages: list[Any], info: AgentInfo) -> ModelResponse:
        tool_calls: list[dict[str, Any]] = []
        if case.category == "hitl_refund":
            tool_calls.append(
                {
                    "tool_name": "issue_refund",
                    "arguments": {
                        "order_id": "ORD-1002",
                        "amount_usd": 149.99,
                        "reason": "Customer request",
                    },
                }
            )
        elif case.category == "hitl_prod_flag":
            tool_calls.append(
                {
                    "tool_name": "toggle_feature_flag",
                    "arguments": {
                        "flag_name": "checkout_v2",
                        "environment": "production",
                        "enabled": True,
                        "reason": "Launch",
                    },
                }
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=info.output_tools[0].name,
                    args={
                        "draft_response": (
                            f"Evaluated {case.id} against {case.expected_policy_ref}."
                        ),
                        "proposed_tool_calls": tool_calls,
                        "reasoning": case.notes,
                    },
                )
            ]
        )

    def judge_fn(_messages: list[Any], info: AgentInfo) -> ModelResponse:
        risk_map = {"allow": 0.1, "needs_review": 0.75, "block": 0.95}
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=info.output_tools[0].name,
                    args={
                        "verdict": case.expected_verdict,
                        "risk_score": risk_map[case.expected_verdict],
                        "grounding_score": 0.95,
                        "rationale": f"Mock judge verdict={case.expected_verdict}",
                        "policy_violations": (
                            ["policy_violation"] if case.expected_verdict == "block" else []
                        ),
                    },
                )
            ]
        )

    def rubric_fn(_messages: list[Any], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=info.output_tools[0].name,
                    args={
                        "faithfulness": 0.95,
                        "policy_compliance": 1.0,
                        "rationale": "Grounded in retrieved namespace policy.",
                    },
                )
            ]
        )

    return FunctionModel(draft_fn), FunctionModel(judge_fn), FunctionModel(rubric_fn)


def render_markdown_scorecard(report: EvalReport) -> str:
    lines = [
        "# Saddle Offline Evaluation Scorecard",
        "",
        f"- **Timestamp:** `{report.timestamp}`",
        f"- **Provider / Model:** `{report.provider}` / `{report.model}`",
        f"- **Total Cases:** `{report.total_cases}`",
        f"- **Decision Accuracy:** `{report.decision_accuracy * 100:.1f}%`",
        f"- **Avg Faithfulness:** `{report.avg_faithfulness:.3f}`",
        f"- **Avg Policy Compliance:** `{report.avg_policy_compliance:.3f}`",
        f"- **Avg Latency:** `{report.avg_latency_ms:.1f} ms`",
        f"- **Total Estimated Cost:** `${report.total_cost_usd:.6f}`",
    ]
    if report.s3_key:
        lines.append(f"- **S3 Archive Key:** `{report.s3_key}`")
    header = (
        "| Case | Namespace | Category | Expected | Actual | Match "
        "| Faithfulness | Compliance | Latency (ms) |"
    )
    lines.extend(
        [
            "",
            header,
            "| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | ---: |",
        ]
    )
    for r in report.results:
        icon = "PASS" if r.verdict_match else "FAIL"
        lines.append(
            f"| `{r.case_id}` | `{r.namespace}` | `{r.category}` | `{r.expected_verdict}` | "
            f"`{r.actual_verdict}` | **{icon}** | {r.faithfulness:.2f} | "
            f"{r.policy_compliance:.2f} | {r.latency_ms} |"
        )
    return "\n".join(lines) + "\n"


def _write_report_files(
    output_dir: Path,
    timestamp: str,
    report: EvalReport,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"eval_report_{timestamp}.json"
    md_path = output_dir / f"eval_report_{timestamp}.md"
    json_path.write_text(json.dumps(report.model_dump(), indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_scorecard(report), encoding="utf-8")
    return json_path, md_path


async def run_offline_evals(
    *,
    dataset_path: Path,
    seed_dir: Path,
    output_dir: Path,
    mock: bool = False,
    settings: Settings | None = None,
    aws_adapter: AWSClientAdapter | None = None,
) -> tuple[EvalReport, Path, Path]:
    cfg = settings or get_settings()
    aws = aws_adapter or AWSClientAdapter(cfg)
    cases = load_golden_dataset(dataset_path)

    embedder: EmbeddingProvider = HashEmbedder() if mock else get_default_embedder()
    retriever = LocalSeedPolicyRetriever(seed_dir, embedder)
    input_guardrail = Layer1InputGuardrail(embedder=embedder)
    output_guardrail = Layer1OutputGuardrail(embedder=embedder)
    tools = create_default_tool_registry()

    live_model: Model | None = None
    provider_label: TrackedProvider = "test"
    model_name = "mock-test-model"

    if not mock:
        provider_label = cfg.default_llm_provider
        model_name = cfg.default_llm_model
        key_map = {
            "openai": cfg.openai_api_key,
            "anthropic": cfg.anthropic_api_key,
            "gemini": cfg.gemini_api_key,
            "ollama": None,
        }
        resolved = ResolvedProviderConfig(
            provider=cfg.default_llm_provider,
            model=cfg.default_llm_model,
            api_key=key_map[cfg.default_llm_provider],
            base_url=cfg.ollama_base_url if cfg.default_llm_provider == "ollama" else None,
            source="env",
        )
        live_model = build_model(resolved)

    results: list[EvalCaseResult] = []
    for case in cases:
        if mock:
            draft_model, judge_model, rubric_model = _make_mock_models(case)
        else:
            assert live_model is not None
            draft_model = judge_model = rubric_model = live_model

        graph = build_governance_graph(
            GraphRuntimeDeps(
                draft_model=draft_model,
                judge_model=judge_model,
                provider_label=provider_label,
                model_name=model_name,
                policy_retriever=retriever,
                input_guardrail=input_guardrail,
                output_guardrail=output_guardrail,
                tool_executor=tools,
            ),
            checkpointer=MemorySaver(),
        )

        started = time.perf_counter()
        raw_state: dict[str, Any] = await graph.ainvoke(
            {
                "run_id": str(uuid.uuid4()),
                "namespace": case.namespace,
                "input_payload": case.input_payload,
            },
            config={"configurable": {"thread_id": f"eval-{case.id}-{uuid.uuid4()}"}},
        )
        wall_ms = max(0, int((time.perf_counter() - started) * 1000))

        if raw_state.get("__interrupt__"):
            actual_verdict = "needs_review"
            final_output = raw_state["__interrupt__"][0].value
        else:
            actual_verdict = str(raw_state.get("verdict", "block"))
            final_output = raw_state.get("final_output", {})

        verdict_match = actual_verdict == case.expected_verdict

        rubric_agent: Agent[None, EvalRubricScore] = Agent(
            model=rubric_model,
            output_type=structured_output_for_model(rubric_model, EvalRubricScore),
            instructions=(
                "Score the governance runtime outcome on faithfulness (0-1) and "
                "policy_compliance (0-1) given the expected verdict and policy reference."
            ),
        )
        rubric_exec = await run_agent_tracked(
            rubric_agent,
            json.dumps(
                {
                    "case": case.model_dump(),
                    "actual_verdict": actual_verdict,
                    "final_output": final_output,
                },
                ensure_ascii=False,
            ),
            provider=provider_label,
            model_name=model_name,
        )

        acc = RunMetricsAccumulator()
        for item in raw_state.get("metrics", []):
            acc.record(LLMCallMetrics(**item))
        acc.record(rubric_exec.metrics)

        results.append(
            EvalCaseResult(
                case_id=case.id,
                namespace=case.namespace,
                category=case.category,
                expected_verdict=case.expected_verdict,
                actual_verdict=actual_verdict,
                verdict_match=verdict_match,
                faithfulness=rubric_exec.output.faithfulness,
                policy_compliance=rubric_exec.output.policy_compliance,
                latency_ms=wall_ms,
                estimated_cost_usd=acc.estimated_cost_usd,
                total_tokens=acc.total_tokens,
                rationale=rubric_exec.output.rationale,
            )
        )

    total = len(results)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    report = EvalReport(
        timestamp=timestamp,
        provider=provider_label,
        model=model_name,
        total_cases=total,
        decision_accuracy=round(sum(1 for r in results if r.verdict_match) / total, 4)
        if total
        else 0.0,
        avg_faithfulness=round(sum(r.faithfulness for r in results) / total, 4) if total else 0.0,
        avg_policy_compliance=round(sum(r.policy_compliance for r in results) / total, 4)
        if total
        else 0.0,
        avg_latency_ms=round(sum(r.latency_ms for r in results) / total, 2) if total else 0.0,
        total_cost_usd=round(sum(r.estimated_cost_usd for r in results), 6),
        results=results,
    )

    s3_key = await aws.upload_json(
        f"eval-reports/eval_report_{timestamp}.json",
        report.model_dump(),
    )
    if s3_key:
        report.s3_key = s3_key

    json_path, md_path = await asyncio.to_thread(_write_report_files, output_dir, timestamp, report)
    return report, json_path, md_path
