import importlib.util
import json
from pathlib import Path
from typing import Any

from cryptography.fernet import Fernet
from pydantic import SecretStr

from saddle.config import Settings
from saddle.infra.aws import AWSClientAdapter


class _FakeS3Client:
    def __init__(self) -> None:
        self.objects: list[dict[str, Any]] = []

    def put_object(self, **kwargs: Any) -> dict[str, Any]:
        self.objects.append(kwargs)
        return {"ETag": "mock-etag"}


class _FakeSecretsClient:
    def __init__(self, value: str | None = None, *, fail: bool = False) -> None:
        self._value = value
        self._fail = fail

    def get_secret_value(self, SecretId: str) -> dict[str, Any]:  # noqa: N803
        if self._fail:
            raise RuntimeError("Secrets Manager unreachable")
        return {"SecretString": self._value}


class _FakeSNSClient:
    def __init__(self) -> None:
        self.messages: list[dict[str, Any]] = []

    def publish(self, **kwargs: Any) -> dict[str, Any]:
        self.messages.append(kwargs)
        return {"MessageId": "msg-1"}


def _make_settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "encryption_key": SecretStr(Fernet.generate_key().decode()),
        "aws_enabled": False,
        "aws_s3_bucket": "saddle-artifacts",
        "aws_sns_topic_arn": "arn:aws:sns:us-east-1:000000000000:saddle-governance-alerts",
        "aws_encryption_secret_name": "saddle/master-encryption-key",
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)  # type: ignore[call-arg]


async def test_aws_adapter_noops_when_disabled() -> None:
    s3 = _FakeS3Client()
    sns = _FakeSNSClient()
    adapter = AWSClientAdapter(_make_settings(aws_enabled=False), s3_client=s3, sns_client=sns)

    assert await adapter.upload_json("evals/report.json", {"score": 1.0}) is None
    await adapter.notify(
        run_id="run-1",
        namespace="support",
        status="blocked",
        verdict="block",
        risk_score=0.95,
        summary="Blocked PII",
    )
    assert s3.objects == []
    assert sns.messages == []


async def test_aws_adapter_uploads_fetches_secret_and_publishes_sns() -> None:
    s3 = _FakeS3Client()
    secrets = _FakeSecretsClient(value="secret-from-aws")
    sns = _FakeSNSClient()
    adapter = AWSClientAdapter(
        _make_settings(aws_enabled=True),
        s3_client=s3,
        secrets_client=secrets,
        sns_client=sns,
    )

    key = await adapter.upload_json("policies/support/refund.json", {"title": "Refund Policy"})
    assert key == "policies/support/refund.json"
    assert len(s3.objects) == 1
    assert s3.objects[0]["Bucket"] == "saddle-artifacts"

    resolved_key = await adapter.get_encryption_key_with_fallback("local-fallback")
    assert resolved_key == "secret-from-aws"

    await adapter.notify(
        run_id="run-2",
        namespace="eng-ops",
        status="waiting_approval",
        verdict="needs_review",
        risk_score=0.8,
        summary="Production feature flag toggle",
    )
    assert len(sns.messages) == 1
    body = json.loads(sns.messages[0]["Message"])
    assert body["run_id"] == "run-2"
    assert body["status"] == "waiting_approval"


async def test_aws_adapter_secrets_manager_falls_back_to_env_on_error() -> None:
    adapter = AWSClientAdapter(
        _make_settings(aws_enabled=True),
        secrets_client=_FakeSecretsClient(fail=True),
    )
    assert await adapter.get_encryption_key_with_fallback("local-env-key") == "local-env-key"


def test_audit_archiver_lambda_unwraps_sns_and_reports_partial_failures() -> None:
    handler_path = Path(__file__).resolve().parents[1] / "lambdas" / "audit_archiver" / "handler.py"
    spec = importlib.util.spec_from_file_location("audit_archiver_handler", handler_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    fake_s3 = _FakeS3Client()
    sns_envelope = json.dumps(
        {
            "Type": "Notification",
            "Message": json.dumps(
                {
                    "run_id": "run-abc",
                    "namespace": "support",
                    "status": "blocked",
                    "verdict": "block",
                    "risk_score": 0.99,
                    "summary": "Prompt injection detected",
                }
            ),
        }
    )
    event = {
        "Records": [
            {"messageId": "msg-ok", "body": sns_envelope},
            {"messageId": "msg-bad", "body": "{not valid json"},
        ]
    }

    response = module.handler(event, None, s3_client=fake_s3)

    assert response["archivedKeys"] == ["audit-alerts/support/run-abc/msg-ok.json"]
    assert response["batchItemFailures"] == [{"itemIdentifier": "msg-bad"}]
    assert len(fake_s3.objects) == 1
    archived_payload = json.loads(fake_s3.objects[0]["Body"].decode("utf-8"))
    assert archived_payload["alert"]["run_id"] == "run-abc"
