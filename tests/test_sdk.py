import uuid
from datetime import UTC, datetime
from typing import Any

import httpx

from saddle.api.dependencies import get_run_service
from saddle.db.models import GovernanceRun, HumanDecision, RunEvent
from saddle.main import create_app
from saddle.sdk import AsyncSaddleClient
from saddle.services.runs import RunService


class _SdkRunRepo:
    def __init__(self) -> None:
        self.runs: dict[uuid.UUID, GovernanceRun] = {}
        self.events: list[RunEvent] = []
        self.decisions: list[HumanDecision] = []
        self._seq = 0

    async def get_by_id(
        self, run_id: uuid.UUID, *, tenant_id: str | None = None
    ) -> GovernanceRun | None:
        r = self.runs.get(run_id)
        if r is None or (tenant_id is not None and r.tenant_id != tenant_id):
            return None
        return r

    async def get_by_idempotency_key(
        self, key: str, *, tenant_id: str = "default"
    ) -> GovernanceRun | None:
        for r in self.runs.values():
            if r.tenant_id == tenant_id and r.idempotency_key == key:
                return r
        return None

    async def list_runs(
        self,
        *,
        tenant_id: str = "default",
        namespace: str | None = None,
        status: str | None = None,
        limit: int = 50,
    ) -> list[GovernanceRun]:
        del namespace, status, limit
        return [r for r in self.runs.values() if r.tenant_id == tenant_id]

    async def create_with_event(
        self, run: GovernanceRun, *, event_type: str, event_payload: dict[str, Any], **_kw: Any
    ) -> GovernanceRun:
        now = datetime.now(UTC)
        run.id = uuid.uuid4()
        run.revision_count = 0
        run.created_at = now
        run.updated_at = now
        self.runs[run.id] = run
        self._seq += 1
        self.events.append(
            RunEvent(
                id=self._seq,
                run_id=run.id,
                event_type=event_type,
                payload=event_payload,
                created_at=now,
            )
        )
        return run

    async def list_events(self, run_id: uuid.UUID) -> list[RunEvent]:
        return [e for e in self.events if e.run_id == run_id]

    async def list_decisions(self, _run_id: uuid.UUID) -> list[HumanDecision]:
        return []


class _EmptyProviderRepo:
    async def get_by_id(self, _pid: uuid.UUID, *, tenant_id: str | None = None) -> None:
        return None


async def test_async_sdk_create_list_and_get_run() -> None:
    repo = _SdkRunRepo()
    app = create_app()
    app.dependency_overrides[get_run_service] = lambda: RunService(
        run_repo=repo,  # type: ignore[arg-type]
        provider_repo=_EmptyProviderRepo(),  # type: ignore[arg-type]
    )

    async with AsyncSaddleClient(
        base_url="http://test",
        tenant_id="acme",
        transport=httpx.ASGITransport(app=app),
    ) as sdk:
        created = await sdk.create_run(
            "support",
            {"message": "Check order ORD-1001"},
            idempotency_key="sdk-001",
            execution_mode="advisory",
        )
        assert created["namespace"] == "support"

        runs = await sdk.list_runs()
        assert len(runs) == 1

        detail = await sdk.get_run(created["id"])
        assert detail["id"] == created["id"]
        assert detail["events"][0]["event_type"] == "run.queued"
