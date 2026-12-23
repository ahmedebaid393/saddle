import hashlib
import hmac
import json
import time
from typing import Any, Literal

import httpx

from saddle.tools.base import ToolDefinition


def sign_webhook_payload(secret: str, timestamp: str, body: bytes) -> str:
    """Compute HMAC-SHA256 signature header (`sha256=<hex>`) over `{timestamp}.{body}`."""
    signed_input = f"{timestamp}.".encode() + body
    digest = hmac.new(secret.encode("utf-8"), signed_input, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def verify_webhook_signature(
    secret: str,
    timestamp: str,
    body: bytes,
    signature_header: str,
) -> bool:
    expected = sign_webhook_payload(secret, timestamp, body)
    return hmac.compare_digest(expected, signature_header.strip())


def build_webhook_tool_definition(
    *,
    name: str,
    namespace: str,
    description: str,
    endpoint_url: str,
    risk_level: Literal["low", "medium", "high"] = "high",
    parameters_schema: dict[str, Any] | None = None,
    signing_secret: str | None = None,
    timeout_seconds: float = 10.0,
    http_client: httpx.AsyncClient | None = None,
) -> ToolDefinition:
    """Create a ToolDefinition that invokes a customer-hosted HTTP webhook with HMAC signing."""

    async def _invoke(arguments: dict[str, Any]) -> dict[str, Any]:
        payload = {
            "namespace": namespace,
            "tool_name": name,
            "arguments": arguments,
        }
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        timestamp = str(int(time.time()))
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "saddle-webhook-connector/1.0",
            "X-Saddle-Namespace": namespace,
            "X-Saddle-Tool": name,
            "X-Saddle-Timestamp": timestamp,
        }
        if signing_secret:
            headers["X-Saddle-Signature"] = sign_webhook_payload(signing_secret, timestamp, body)

        if http_client is not None:
            response = await http_client.post(
                endpoint_url, content=body, headers=headers, timeout=timeout_seconds
            )
        else:
            async with httpx.AsyncClient(timeout=timeout_seconds) as client:
                response = await client.post(endpoint_url, content=body, headers=headers)

        response.raise_for_status()
        data = response.json()
        return data if isinstance(data, dict) else {"result": data}

    return ToolDefinition(
        name=name,
        namespace=namespace,
        description=description,
        risk_level=risk_level,
        parameters_schema=parameters_schema or {"type": "object", "properties": {}},
        handler=_invoke,
    )
