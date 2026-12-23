import json
import uuid
from collections.abc import AsyncIterator
from typing import Any, Literal

import httpx


def _build_headers(
    *,
    api_key: str | None = None,
    tenant_id: str | None = None,
    extra: dict[str, str] | None = None,
) -> dict[str, str]:
    headers: dict[str, str] = {"Accept": "application/json"}
    if api_key:
        headers["X-API-Key"] = api_key
    if tenant_id:
        headers["X-Tenant-ID"] = tenant_id
    if extra:
        headers.update(extra)
    return headers


class AsyncSaddleClient:
    """Async Python SDK for Saddle AI Governance & Evaluation Runtime."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        *,
        api_key: str | None = None,
        tenant_id: str | None = None,
        timeout: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers=_build_headers(api_key=api_key, tenant_id=tenant_id),
            timeout=timeout,
            transport=transport,
        )

    async def __aenter__(self) -> "AsyncSaddleClient":
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def health(self) -> dict[str, Any]:
        resp = await self._client.get("/health")
        resp.raise_for_status()
        return dict(resp.json())

    async def create_run(
        self,
        namespace: str,
        input_payload: dict[str, Any],
        *,
        idempotency_key: str | None = None,
        provider_config_id: str | uuid.UUID | None = None,
        execution_mode: Literal["execute", "advisory"] = "execute",
    ) -> dict[str, Any]:
        headers = {"Idempotency-Key": idempotency_key} if idempotency_key else {}
        body: dict[str, Any] = {
            "namespace": namespace,
            "input_payload": input_payload,
            "execution_mode": execution_mode,
        }
        if provider_config_id is not None:
            body["provider_config_id"] = str(provider_config_id)
        resp = await self._client.post("/runs", json=body, headers=headers)
        resp.raise_for_status()
        return dict(resp.json())

    async def list_runs(
        self,
        *,
        namespace: str | None = None,
        status: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"limit": limit}
        if namespace:
            params["namespace"] = namespace
        if status:
            params["status"] = status
        resp = await self._client.get("/runs", params=params)
        resp.raise_for_status()
        return list(resp.json())

    async def get_run(self, run_id: str | uuid.UUID) -> dict[str, Any]:
        resp = await self._client.get(f"/runs/{run_id}")
        resp.raise_for_status()
        return dict(resp.json())

    async def stream_run(
        self,
        run_id: str | uuid.UUID,
        *,
        last_event_id: int = 0,
    ) -> AsyncIterator[dict[str, Any]]:
        headers = {"Last-Event-ID": str(last_event_id)} if last_event_id > 0 else {}
        async with self._client.stream("GET", f"/runs/{run_id}/stream", headers=headers) as resp:
            resp.raise_for_status()
            current: dict[str, Any] = {}
            async for line in resp.aiter_lines():
                if not line:
                    if current:
                        yield current
                        current = {}
                    continue
                if line.startswith(":"):
                    continue
                if line.startswith("id:"):
                    current["id"] = line.split(":", 1)[1].strip()
                elif line.startswith("event:"):
                    current["event"] = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    raw_data = line.split(":", 1)[1].strip()
                    current["data"] = json.loads(raw_data)

    async def submit_decision(
        self,
        run_id: str | uuid.UUID,
        *,
        action: Literal["approve", "reject", "revise"],
        reviewer: str = "reviewer",
        feedback: str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"reviewer": reviewer, "action": action}
        if feedback is not None:
            body["feedback"] = feedback
        resp = await self._client.post(f"/runs/{run_id}/decision", json=body)
        resp.raise_for_status()
        return dict(resp.json())

    async def ingest_policy(
        self,
        namespace: str,
        title: str,
        content: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        resp = await self._client.post(
            "/policies/ingest",
            json={
                "namespace": namespace,
                "title": title,
                "content": content,
                "metadata": metadata or {},
            },
        )
        if resp.status_code not in (201, 409):
            resp.raise_for_status()
        return resp.status_code, dict(resp.json())

    async def resolve_policy(
        self,
        policy_id: str | uuid.UUID,
        *,
        action: Literal["replace", "ignore", "keep_both"],
        target_policy_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"action": action}
        if target_policy_ids:
            body["target_policy_ids"] = target_policy_ids
        resp = await self._client.post(f"/policies/{policy_id}/resolve", json=body)
        resp.raise_for_status()
        return dict(resp.json())

    async def upsert_profile(
        self,
        namespace: str,
        *,
        description: str = "",
        rules: list[dict[str, Any]] | None = None,
        max_revisions: int = 3,
        rate_limit_rpm: int = 60,
        monthly_budget_usd: float | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "namespace": namespace,
            "description": description,
            "rules": rules or [],
            "max_revisions": max_revisions,
            "rate_limit_rpm": rate_limit_rpm,
            "monthly_budget_usd": monthly_budget_usd,
        }
        resp = await self._client.post("/profiles", json=body)
        resp.raise_for_status()
        return dict(resp.json())


class SaddleClient:
    """Synchronous Python SDK for scripts, notebooks, and sync backends."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        *,
        api_key: str | None = None,
        tenant_id: str | None = None,
        timeout: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers=_build_headers(api_key=api_key, tenant_id=tenant_id),
            timeout=timeout,
            transport=transport,
        )

    def __enter__(self) -> "SaddleClient":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    def health(self) -> dict[str, Any]:
        resp = self._client.get("/health")
        resp.raise_for_status()
        return dict(resp.json())

    def create_run(
        self,
        namespace: str,
        input_payload: dict[str, Any],
        *,
        idempotency_key: str | None = None,
        execution_mode: Literal["execute", "advisory"] = "execute",
    ) -> dict[str, Any]:
        headers = {"Idempotency-Key": idempotency_key} if idempotency_key else {}
        resp = self._client.post(
            "/runs",
            json={
                "namespace": namespace,
                "input_payload": input_payload,
                "execution_mode": execution_mode,
            },
            headers=headers,
        )
        resp.raise_for_status()
        return dict(resp.json())

    def get_run(self, run_id: str | uuid.UUID) -> dict[str, Any]:
        resp = self._client.get(f"/runs/{run_id}")
        resp.raise_for_status()
        return dict(resp.json())
