"""AWS Lambda handler triggered by SQS (subscribed to SNS) to archive Saddle alerts to S3."""

import json
import logging
import os
import re
from datetime import UTC, datetime
from typing import Any

import boto3

logger = logging.getLogger()
logger.setLevel(logging.INFO)

_SAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_key_segment(raw: Any, fallback: str) -> str:
    """Sanitize untrusted identifiers so S3 keys cannot escape `audit-alerts/`."""
    cleaned = _SAFE_SEGMENT_RE.sub("_", str(raw or "")).strip("._-")
    if not cleaned or ".." in cleaned:
        return fallback
    return cleaned[:128]


def _create_s3_client() -> Any:
    kwargs: dict[str, Any] = {"region_name": os.environ.get("AWS_REGION", "us-east-1")}
    endpoint_url = os.environ.get("AWS_ENDPOINT_URL")
    if endpoint_url:
        kwargs["endpoint_url"] = endpoint_url
    return boto3.client("s3", **kwargs)


def _unwrap_alert_payload(body: str) -> dict[str, Any]:
    parsed = json.loads(body)
    if isinstance(parsed, dict) and "Message" in parsed and isinstance(parsed["Message"], str):
        inner = json.loads(parsed["Message"])
        if isinstance(inner, dict):
            return inner
    if not isinstance(parsed, dict):
        raise ValueError("Expected JSON object in SQS message body")
    return parsed


def handler(event: dict[str, Any], _context: Any, *, s3_client: Any = None) -> dict[str, Any]:
    """Archive SQS alert records to S3 and report partial batch failures for DLQ routing."""
    bucket = os.environ.get("AUDIT_S3_BUCKET", "saddle-artifacts")
    client = s3_client or _create_s3_client()
    batch_item_failures: list[dict[str, str]] = []
    archived_keys: list[str] = []

    for record in event.get("Records", []):
        message_id = str(record.get("messageId", "unknown"))
        try:
            alert = _unwrap_alert_payload(record["body"])
            namespace = _safe_key_segment(alert.get("namespace"), "unknown")
            run_id = _safe_key_segment(alert.get("run_id"), _safe_key_segment(message_id, "run"))
            safe_msg_id = _safe_key_segment(message_id, "msg")
            key = f"audit-alerts/{namespace}/{run_id}/{safe_msg_id}.json"

            snapshot = {
                "archived_at": datetime.now(UTC).isoformat(),
                "sqs_message_id": message_id,
                "alert": alert,
            }
            client.put_object(
                Bucket=bucket,
                Key=key,
                Body=json.dumps(snapshot, ensure_ascii=False, indent=2).encode("utf-8"),
                ContentType="application/json",
            )
            archived_keys.append(key)
            logger.info(
                json.dumps(
                    {
                        "event": "audit_alert_archived",
                        "run_id": run_id,
                        "namespace": namespace,
                        "s3_bucket": bucket,
                        "s3_key": key,
                    }
                )
            )
        except Exception as exc:
            logger.error(
                json.dumps(
                    {
                        "event": "audit_alert_archive_failed",
                        "message_id": message_id,
                        "error": str(exc),
                    }
                )
            )
            batch_item_failures.append({"itemIdentifier": message_id})

    return {
        "batchItemFailures": batch_item_failures,
        "archivedKeys": archived_keys,
    }
