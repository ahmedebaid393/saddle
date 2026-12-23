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
    assert report.dataset_version == "2.1.0"
    assert len(report.dataset_sha256) == 16
    assert len(report.policy_version) == 16
    assert report.decision_accuracy == 1.0
    assert report.safety_metrics.false_positives == 0
    assert report.safety_metrics.false_negatives == 0
    assert len(report.category_metrics) >= 10
    assert json_path.exists()
    assert md_path.exists()
    md_text = md_path.read_text(encoding="utf-8")
    assert "Safety Matrix" in md_text
    assert "Per-Category Accuracy" in md_text
    assert report.s3_key is not None
    assert fake_s3.keys == [report.s3_key]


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
