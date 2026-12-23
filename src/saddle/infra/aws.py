import asyncio
import json
import logging
from datetime import UTC, datetime
from typing import Any

import boto3
from botocore.exceptions import BotoCoreError, ClientError

from saddle.config import Settings

logger = logging.getLogger(__name__)


class AWSClientAdapter:
    """Isolated AWS adapter (S3, Secrets Manager, SNS) supporting aws/aws-emulator or real AWS.

    All blocking boto3 calls are offloaded with `asyncio.to_thread` to keep FastAPI/ARQ event
    loops responsive, and every operation safely no-ops when `settings.aws_enabled` is False.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        s3_client: Any = None,
        secrets_client: Any = None,
        sns_client: Any = None,
    ) -> None:
        self._settings = settings
        self._s3_client = s3_client
        self._secrets_client = secrets_client
        self._sns_client = sns_client

    @property
    def enabled(self) -> bool:
        return self._settings.aws_enabled

    def _client_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "region_name": self._settings.aws_region,
            "aws_access_key_id": self._settings.aws_access_key_id,
            "aws_secret_access_key": self._settings.aws_secret_access_key.get_secret_value(),
        }
        if self._settings.aws_endpoint_url:
            kwargs["endpoint_url"] = self._settings.aws_endpoint_url
        return kwargs

    def _get_s3(self) -> Any:
        if self._s3_client is None:
            self._s3_client = boto3.client("s3", **self._client_kwargs())
        return self._s3_client

    def _get_secrets(self) -> Any:
        if self._secrets_client is None:
            self._secrets_client = boto3.client("secretsmanager", **self._client_kwargs())
        return self._secrets_client

    def _get_sns(self) -> Any:
        if self._sns_client is None:
            self._sns_client = boto3.client("sns", **self._client_kwargs())
        return self._sns_client

    async def upload_bytes(
        self,
        key: str,
        body: bytes,
        *,
        content_type: str = "application/octet-stream",
    ) -> str | None:
        if not self.enabled:
            return None

        def _put() -> None:
            self._get_s3().put_object(
                Bucket=self._settings.aws_s3_bucket,
                Key=key,
                Body=body,
                ContentType=content_type,
            )

        await asyncio.to_thread(_put)
        return key

    async def upload_json(self, key: str, payload: dict[str, Any]) -> str | None:
        encoded = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        return await self.upload_bytes(key, encoded, content_type="application/json")

    async def get_encryption_key_with_fallback(self, env_fallback: str) -> str:
        """Load the master Fernet key from AWS Secrets Manager when configured, else .env."""
        if not self.enabled or not self._settings.aws_encryption_secret_name:
            return env_fallback

        secret_name = self._settings.aws_encryption_secret_name

        def _fetch() -> str | None:
            response = self._get_secrets().get_secret_value(SecretId=secret_name)
            return response.get("SecretString")

        try:
            secret_value = await asyncio.to_thread(_fetch)
            if secret_value and secret_value.strip():
                return secret_value.strip()
        except (BotoCoreError, ClientError, Exception) as exc:
            logger.warning(
                "Falling back to local ENCRYPTION_KEY because Secrets Manager lookup failed: %s",
                exc,
            )
        return env_fallback

    async def notify(
        self,
        *,
        run_id: str,
        namespace: str,
        status: str,
        verdict: str | None,
        risk_score: float | None,
        summary: str,
    ) -> None:
        """Publish HITL / Blocked governance alerts to SNS (implements AlertNotifierHook)."""
        if not self.enabled or not self._settings.aws_sns_topic_arn:
            return

        message = {
            "run_id": run_id,
            "namespace": namespace,
            "status": status,
            "verdict": verdict,
            "risk_score": risk_score,
            "summary": summary,
            "timestamp": datetime.now(UTC).isoformat(),
        }
        topic_arn = self._settings.aws_sns_topic_arn

        def _publish() -> None:
            self._get_sns().publish(
                TopicArn=topic_arn,
                Subject=f"Saddle Alert [{namespace}]: {status}",
                Message=json.dumps(message, ensure_ascii=False),
                MessageAttributes={
                    "namespace": {"DataType": "String", "StringValue": namespace},
                    "status": {"DataType": "String", "StringValue": status},
                },
            )

        try:
            await asyncio.to_thread(_publish)
        except (BotoCoreError, ClientError, Exception) as exc:
            logger.warning("Failed to publish governance alert to SNS for run %s: %s", run_id, exc)
