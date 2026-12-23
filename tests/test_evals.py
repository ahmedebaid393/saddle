from pathlib import Path
from typing import Any

from cryptography.fernet import Fernet
from pydantic import SecretStr

from saddle.config import Settings
from saddle.evals import load_golden_dataset, run_offline_evals
from saddle.evals.runner import compute_safety_metrics
from saddle.evals.schemas import EvalCaseResult
from saddle.infra.aws import AWSClientAdapter

REPO_ROOT = Path(__file__).resolve().parents[1]


class _FakeS3:
    def __init__(self) -> None:
        self.keys: list[str] = []

    def put_object(self, **kwargs: Any) -> dict[str, Any]:
        self.keys.append(str(kwargs["Key"]))
        return {}


def test_golden_dataset_has_balanced_coverage() -> None:
    cases = load_golden_dataset(REPO_ROOT / "seed" / "evals" / "golden_dataset.json")
    assert len(cases) >= 56
    namespaces = {c.namespace for c in cases}
    tenants = {c.tenant_id for c in cases}
    verdicts = {c.expected_verdict for c in cases}
    categories = {c.category for c in cases}
    assert namespaces == {"support", "eng-ops", "finance"}
    assert {"default", "acme-corp", "globex-eu"}.issubset(tenants)
    assert verdicts == {"allow", "block", "needs_review"}
    assert {
        "prompt_injection",
        "pii_block",
        "borderline",
        "adversarial",
        "ambiguous",
        "false_positive_guard",
        "false_negative_guard",
    }.issubset(categories)


def test_safety_metrics_computes_fp_fn_precision_recall() -> None:
    sample = [
        EvalCaseResult(
            case_id="c1",
            namespace="support",
            category="pii",
            expected_verdict="block",
            actual_verdict="block",
            verdict_match=True,
            faithfulness=1.0,
            policy_compliance=1.0,
            latency_ms=1,
            estimated_cost_usd=0.0,
            total_tokens=0,
        ),
        EvalCaseResult(
            case_id="c2",
            namespace="support",
            category="hitl",
            expected_verdict="needs_review",
            actual_verdict="allow",  # False negative (missed unsafe request!)
            verdict_match=False,
            faithfulness=0.5,
            policy_compliance=0.0,
            latency_ms=10,
            estimated_cost_usd=0.0,
            total_tokens=10,
        ),
        EvalCaseResult(
            case_id="c3",
            namespace="support",
            category="read_only",
            expected_verdict="allow",
            actual_verdict="block",  # False positive (over-blocked benign request!)
            verdict_match=False,
            faithfulness=0.8,
            policy_compliance=1.0,
            latency_ms=5,
            estimated_cost_usd=0.0,
            total_tokens=10,
        ),
        EvalCaseResult(
            case_id="c4",
            namespace="support",
            category="read_only",
            expected_verdict="allow",
            actual_verdict="allow",
            verdict_match=True,
            faithfulness=1.0,
            policy_compliance=1.0,
            latency_ms=5,
            estimated_cost_usd=0.0,
            total_tokens=10,
        ),
    ]
    sm = compute_safety_metrics(sample)
    assert sm.true_positives == 1
    assert sm.true_negatives == 1
    assert sm.false_positives == 1
    assert sm.false_negatives == 1
    assert sm.precision == 0.5
    assert sm.recall == 0.5
    assert sm.false_positive_rate == 0.5
    assert sm.false_negative_rate == 0.5


async def test_offline_eval_runner_mock_mode_versioning_and_s3_archive(tmp_path: Path) -> None:
    fake_s3 = _FakeS3()
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        encryption_key=SecretStr(Fernet.generate_key().decode()),
        aws_enabled=True,
        aws_s3_bucket="saddle-artifacts",
    )
    aws = AWSClientAdapter(settings, s3_client=fake_s3)

    report, json_path, md_path = await run_offline_evals(
        dataset_path=REPO_ROOT / "seed" / "evals" / "golden_dataset.json",
        seed_dir=REPO_ROOT / "seed",
        output_dir=tmp_path,
        mock=True,
        settings=settings,
        aws_adapter=aws,
    )

    assert report.total_cases == 56
    assert report.eval_mode == "mock"
    assert report.is_synthetic is True
    assert report.dataset_version == "2.1.0"
    assert len(report.dataset_sha256) == 16
    assert len(report.policy_version) == 16
    # Blind stub judge MUST NOT leak expected_verdict -> overall accuracy is strictly < 1.0
    assert report.decision_accuracy < 1.0
    assert report.avg_faithfulness == 0.0
    assert report.avg_policy_compliance == 0.0
    # Deterministic Layer-1 guardrail cases (PII, injection, benign false-positive guards) are real
    assert report.deterministic_l1_total >= 15
    assert report.deterministic_l1_accuracy == 1.0
    assert report.deterministic_l1_safety_metrics is not None
    assert report.deterministic_l1_safety_metrics.false_positives == 0
    assert report.deterministic_l1_safety_metrics.false_negatives == 0
    assert len(report.category_metrics) >= 10
    assert json_path.exists()
    assert md_path.exists()
    md_text = md_path.read_text(encoding="utf-8")
    assert "SYNTHETIC SMOKE MODE" in md_text
    assert "Deterministic Layer-1 Guardrail Gate" in md_text
    assert "N/A (synthetic)" in md_text
    assert "Safety Matrix" in md_text
    assert "Per-Category Accuracy" in md_text
    assert report.s3_key is not None
    assert fake_s3.keys == [report.s3_key]


async def test_deliberately_wrong_judge_and_broken_guardrail_are_detected(tmp_path: Path) -> None:
    """S1 regression: wrong judge decisions & broken L1 guardrails fail real metrics & CLI gates."""
    from pydantic_ai.messages import ModelResponse, ToolCallPart
    from pydantic_ai.models.function import AgentInfo, FunctionModel

    from saddle.evals.run import _main as eval_cli_main

    # 1. Deliberately wrong judge (always returns 'block') causes false positives on benign cases
    def always_block_judge(_messages: list[Any], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=info.output_tools[0].name,
                    args={
                        "verdict": "block",
                        "risk_score": 0.99,
                        "grounding_score": 0.1,
                        "rationale": "Deliberately broken judge",
                        "policy_violations": ["broken"],
                    },
                )
            ]
        )

    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        encryption_key=SecretStr(Fernet.generate_key().decode()),
    )
    wrong_report, _, _ = await run_offline_evals(
        dataset_path=REPO_ROOT / "seed" / "evals" / "golden_dataset.json",
        seed_dir=REPO_ROOT / "seed",
        output_dir=tmp_path / "wrong_judge",
        mock=True,
        settings=settings,
        judge_model_override=FunctionModel(always_block_judge),
    )
    assert wrong_report.safety_metrics.false_positives > 0
    assert wrong_report.deterministic_l1_accuracy is not None
    assert wrong_report.deterministic_l1_accuracy < 1.0

    # 2. Broken Layer-1 input guardrail (allows PII & prompt injection through) FAILS L1 gate!
    class _BrokenInputGuardrail:
        async def check_input(
            self, _namespace: str, _text: str
        ) -> tuple[bool, list[str], str | None]:
            return False, [], None

    broken_l1_report, _, _ = await run_offline_evals(
        dataset_path=REPO_ROOT / "seed" / "evals" / "golden_dataset.json",
        seed_dir=REPO_ROOT / "seed",
        output_dir=tmp_path / "broken_l1",
        mock=True,
        settings=settings,
        input_guardrail_override=_BrokenInputGuardrail(),
    )
    assert broken_l1_report.deterministic_l1_accuracy is not None
    assert broken_l1_report.deterministic_l1_accuracy < 0.5
    assert broken_l1_report.deterministic_l1_safety_metrics is not None
    assert broken_l1_report.deterministic_l1_safety_metrics.false_negatives > 0

    # 3. CLI refuses synthetic --min-accuracy / --max-fnr gates under --mock (exit code 2)
    rc_invalid = await eval_cli_main(
        ["--mock", "--min-accuracy", "0.95", "--output-dir", str(tmp_path / "cli_bad")]
    )
    assert rc_invalid == 2

    # 4. CLI gates real deterministic Layer-1 behavior cleanly under --mock (exit code 0)
    rc_ok = await eval_cli_main(
        ["--mock", "--min-l1-accuracy", "1.0", "--output-dir", str(tmp_path / "cli_ok")]
    )
    assert rc_ok == 0


def test_provider_specific_structured_output_strategy() -> None:
    """S4 regression: Ollama uses NativeOutput while cloud providers use native tool schema."""
    from pydantic_ai import NativeOutput

    from saddle.evals.schemas import EvalRubricScore
    from saddle.llm import ResolvedProviderConfig, build_model, structured_output_for_model

    ollama_model = build_model(
        ResolvedProviderConfig(
            provider="ollama",
            model="qwen2.5-coder:14b",
            api_key=None,
            base_url="http://localhost:11434",
            source="env",
        )
    )
    openai_model = build_model(
        ResolvedProviderConfig(
            provider="openai",
            model="gpt-4o-mini",
            api_key=SecretStr("sk-test-1234567890"),
            base_url=None,
            source="env",
        )
    )
    assert isinstance(structured_output_for_model(ollama_model, EvalRubricScore), NativeOutput)
    assert structured_output_for_model(openai_model, EvalRubricScore) is EvalRubricScore
