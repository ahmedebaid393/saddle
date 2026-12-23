from pathlib import Path
from typing import Any

from cryptography.fernet import Fernet
from pydantic import SecretStr

from saddle.config import Settings
from saddle.evals import load_golden_dataset, run_offline_evals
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
    assert len(cases) >= 25
    namespaces = {c.namespace for c in cases}
    verdicts = {c.expected_verdict for c in cases}
    assert namespaces == {"support", "eng-ops"}
    assert verdicts == {"allow", "block", "needs_review"}


async def test_offline_eval_runner_mock_mode_and_s3_archive(tmp_path: Path) -> None:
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

    assert report.total_cases == 26
    assert report.decision_accuracy == 1.0
    assert report.avg_faithfulness >= 0.9
    assert report.avg_policy_compliance == 1.0
    assert json_path.exists()
    assert md_path.exists()
    assert "# Saddle Offline Evaluation Scorecard" in md_path.read_text(encoding="utf-8")
    assert report.s3_key is not None
    assert fake_s3.keys == [report.s3_key]
