import asyncio
import hashlib
import hmac
import json
import time
from typing import Any, Literal

import httpx

from saddle.security import validate_outbound_url
from saddle.tools.base import ToolDefinition

MAX_WEBHOOK_RESPONSE_BYTES = 262_144  # 256 KiB cap prevents worker OOM from hostile webhooks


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
    allow_private: bool = False,
    max_response_bytes: int = MAX_WEBHOOK_RESPONSE_BYTES,
) -> ToolDefinition:
    """Create a ToolDefinition that invokes a customer-hosted HTTP webhook with HMAC signing."""

    async def _invoke(arguments: dict[str, Any]) -> dict[str, Any]:
        # Re-validate at invocation time (including DNS resolution in prod) against DNS rebinding
        if http_client is None:
            await asyncio.to_thread(
                validate_outbound_url,
                endpoint_url,
                allow_private=allow_private,
                resolve_dns=not allow_private,
            )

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
                endpoint_url,
                content=body,
                headers=headers,
                timeout=timeout_seconds,
                follow_redirects=False,
            )
            raw_bytes = response.content
            if len(raw_bytes) > max_response_bytes:
                raise ValueError(
                    f"Webhook response exceeded maximum allowed size of {max_response_bytes} bytes"
                )
        else:
            async with (
                httpx.AsyncClient(timeout=timeout_seconds, follow_redirects=False) as client,
                client.stream("POST", endpoint_url, content=body, headers=headers) as response,
            ):
                response.raise_for_status()
                chunks: list[bytes] = []
                total = 0
                async for chunk in response.aiter_bytes():
                    total += len(chunk)
                    if total > max_response_bytes:
                        raise ValueError(
                            "Webhook response exceeded maximum allowed size of "
                            f"{max_response_bytes} bytes"
                        )
                    chunks.append(chunk)
                raw_bytes = b"".join(chunks)
                data = json.loads(raw_bytes.decode("utf-8"))
                return data if isinstance(data, dict) else {"result": data}

        response.raise_for_status()
        data = json.loads(raw_bytes.decode("utf-8"))
        return data if isinstance(data, dict) else {"result": data}

    return ToolDefinition(
        name=name,
        namespace=namespace,
        description=description,
        risk_level=risk_level,
        parameters_schema=parameters_schema or {"type": "object", "properties": {}},
        handler=_invoke,
    )
