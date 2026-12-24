import json
import logging
import uuid
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from cryptography.fernet import Fernet
from langgraph.checkpoint.memory import MemorySaver
from pydantic import SecretStr
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from saddle.api.dependencies import get_provider_service, get_run_service
from saddle.config import Settings
from saddle.db.models import GovernanceRun, HumanDecision, ProviderConfig, RunEvent
from saddle.exceptions import ConflictError
from saddle.logging import JsonLogFormatter, bind_run_id
from saddle.main import create_app
from saddle.security import decrypt_secret, encrypt_secret, mask_secret
from saddle.services.providers import ProviderService
from saddle.services.runs import RunService
from saddle.worker import LangGraphRunExecutor, RunEventPublisher


class _InMemoryProviderRepo:
    def __init__(self) -> None:
        self.rows: dict[uuid.UUID, ProviderConfig] = {}

    async def clear_defaults(self) -> None:
        for row in self.rows.values():
            row.is_default = False

    async def create(self, provider: ProviderConfig) -> ProviderConfig:
        if any(r.name == provider.name for r in self.rows.values()):
            raise ConflictError("Provider with this name already exists")
        now = datetime.now(UTC)
        provider.id = provider.id or uuid.uuid4()
        provider.created_at = now
        provider.updated_at = now
        self.rows[provider.id] = provider
        return provider

    async def list_all(self) -> list[ProviderConfig]:
        return list(self.rows.values())

    async def get_by_id(
        self, provider_id: uuid.UUID, *, tenant_id: str | None = None
    ) -> ProviderConfig | None:
        del tenant_id
        return self.rows.get(provider_id)

    async def get_default(self, *, tenant_id: str = "default") -> ProviderConfig | None:
        del tenant_id
        for row in self.rows.values():
            if row.is_default:
                return row
        return None

    async def delete(self, provider: ProviderConfig) -> None:
        self.rows.pop(provider.id, None)


class _RaceAwareRunRepo:
    """Simulates a DB UNIQUE constraint race on Idempotency-Key during concurrent inserts."""

    def __init__(self) -> None:
        self.runs: dict[uuid.UUID, GovernanceRun] = {}
        self.events: list[RunEvent] = []
        self.decisions: dict[uuid.UUID, HumanDecision] = {}
        self.simulate_race_once = False
        self._seq = 0

    async def get_by_id(
        self, run_id: uuid.UUID, *, tenant_id: str | None = None, fresh: bool = False
    ) -> GovernanceRun | None:
        del tenant_id, fresh
        return self.runs.get(run_id)

    async def get_by_idempotency_key(
        self, key: str, *, tenant_id: str = "default"
    ) -> GovernanceRun | None:
        del tenant_id
        for run in self.runs.values():
            if run.idempotency_key == key:
                return run
        return None

    async def create_with_event(
        self,
        run: GovernanceRun,
        *,
        event_type: str,
        event_payload: dict[str, Any],
        node_name: str | None = None,
    ) -> GovernanceRun:
        if self.simulate_race_once and run.idempotency_key is not None:
            self.simulate_race_once = False
            # Another concurrent request won the DB insert right before commit
            winner = GovernanceRun(
                id=uuid.uuid4(),
                idempotency_key=run.idempotency_key,
                namespace=run.namespace,
                input_payload=run.input_payload,
                status="queued",
                revision_count=0,
                created_at=datetime.now(UTC),
                updated_at=datetime.now(UTC),
            )
            self.runs[winner.id] = winner
            raise ConflictError("Simulated concurrent Idempotency-Key race")

        now = datetime.now(UTC)
        run.id = run.id or uuid.uuid4()
        run.revision_count = run.revision_count or 0
        run.created_at = now
        run.updated_at = now
        self.runs[run.id] = run
        await self.append_event(
            run.id, event_type=event_type, payload=event_payload, node_name=node_name
        )
        return run

    async def append_event(
        self,
        run_id: uuid.UUID,
        *,
        event_type: str,
        payload: dict[str, Any],
        node_name: str | None = None,
    ) -> RunEvent:
        self._seq += 1
        ev = RunEvent(
            id=self._seq,
            run_id=run_id,
            event_type=event_type,
            node_name=node_name,
            payload=payload,
            created_at=datetime.now(UTC),
        )
        self.events.append(ev)
        return ev

    async def update_run(self, run_id: uuid.UUID, **kwargs: Any) -> GovernanceRun:
        run = self.runs[run_id]
        for key, value in kwargs.items():
            if value is not None:
                setattr(run, key, value)
        run.updated_at = datetime.now(UTC)
        return run

    async def list_events(self, run_id: uuid.UUID) -> list[RunEvent]:
        return [e for e in self.events if e.run_id == run_id]

    async def list_decisions(self, run_id: uuid.UUID) -> list[HumanDecision]:
        return [d for d in self.decisions.values() if d.run_id == run_id]

    async def create_decision_with_event(
        self,
        decision: HumanDecision,
        *,
        event_payload: dict[str, Any],
    ) -> HumanDecision:
        decision.id = decision.id or uuid.uuid4()
        decision.created_at = datetime.now(UTC)
        self.decisions[decision.id] = decision
        await self.append_event(
            decision.run_id,
            event_type="human.decision_submitted",
            node_name="hitl_gate",
            payload=event_payload,
        )
        return decision


class _NoopQueue:
    def __init__(self) -> None:
        self.enqueued: list[uuid.UUID] = []

    async def enqueue_run(self, run_id: uuid.UUID) -> None:
        self.enqueued.append(run_id)

    async def enqueue_resume(self, run_id: uuid.UUID, decision_id: uuid.UUID) -> None:
        return None

    async def close(self) -> None:
        return None


def _settings() -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        encryption_key=SecretStr(Fernet.generate_key().decode()),
    )


def test_fernet_encryption_and_masking() -> None:
    key = Fernet.generate_key().decode()
    secret = "sk-proj-super-secret-value-9999"
    cipher = encrypt_secret(secret, key)
    assert cipher != secret
    assert decrypt_secret(cipher, key) == secret
    assert mask_secret(secret) == "sk-p...9999"
    assert mask_secret("short") == "*****"
    assert mask_secret(None) is None


async def test_providers_api_never_returns_plaintext_key() -> None:
    settings = _settings()
    repo = _InMemoryProviderRepo()
    app = create_app()
    app.dependency_overrides[get_provider_service] = lambda: ProviderService(
        repo=repo,  # type: ignore[arg-type]
        settings=settings,
    )

    secret_key = "sk-live-secret-key-abcdef1234"
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        # Missing api_key for non-ollama rejected with 422
        bad = await client.post(
            "/providers",
            json={"name": "no-key", "provider": "openai", "model": "gpt-4o-mini"},
        )
        assert bad.status_code == 422

        created = await client.post(
            "/providers",
            json={
                "name": "prod-openai",
                "provider": "openai",
                "model": "gpt-4o-mini",
                "api_key": secret_key,
                "is_default": True,
            },
        )
        assert created.status_code == 201
        assert secret_key not in created.text
        assert created.json()["masked_api_key"] == "sk-l...1234"

        listed = await client.get("/providers")
        assert listed.status_code == 200
        assert secret_key not in listed.text

        deleted = await client.delete(f"/providers/{created.json()['id']}")
        assert deleted.status_code == 204


async def test_runs_api_handles_concurrent_idempotency_race_cleanly() -> None:
    run_repo = _RaceAwareRunRepo()
    run_repo.simulate_race_once = True
    queue = _NoopQueue()
    app = create_app()
    app.dependency_overrides[get_run_service] = lambda: RunService(
        run_repo=run_repo,  # type: ignore[arg-type]
        provider_repo=_InMemoryProviderRepo(),  # type: ignore[arg-type]
        job_queue=queue,
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.post(
            "/runs",
            headers={"Idempotency-Key": "race-key-001"},
            json={"namespace": "support", "input_payload": {"message": "Order status"}},
        )
        assert resp.status_code == 202
        # Losing the DB race returns the winning row without double-enqueueing
        assert queue.enqueued == []
        winner_id = resp.json()["id"]

        detail = await client.get(f"/runs/{winner_id}")
        assert detail.status_code == 200
        assert detail.json()["idempotency_key"] == "race-key-001"


def test_structured_json_logging_includes_run_id_and_redacts_pii() -> None:
    formatter = JsonLogFormatter()
    with bind_run_id("run-corr-999"):
        record = logging.LogRecord(
            name="saddle.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="User supplied SSN 123-45-6789",
            args=(),
            exc_info=None,
        )
        rendered = formatter.format(record)

    parsed = json.loads(rendered)
    assert parsed["run_id"] == "run-corr-999"
    assert "123-45-6789" not in parsed["message"]
    assert "[REDACTED_SSN]" in parsed["message"]


async def test_executor_crash_recovery_resumes_from_checkpoint_idempotently() -> None:
    run_repo = _RaceAwareRunRepo()
    publisher = RunEventPublisher(store=run_repo)
    checkpointer = MemorySaver()

    created = await run_repo.create_with_event(
        GovernanceRun(
            namespace="support",
            input_payload={"message": "Check delivery status"},
            status="queued",
        ),
        event_type="run.queued",
        event_payload={"namespace": "support"},
    )

    draft_calls = 0
    judge_calls = 0

    def draft_fn(_messages: list[Any], info: AgentInfo) -> ModelResponse:
        nonlocal draft_calls
        draft_calls += 1
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=info.output_tools[0].name,
                    args={
                        "draft_response": "Order delivered.",
                        "proposed_tool_calls": [],
                        "reasoning": "Safe.",
                    },
                )
            ]
        )

    def flaky_judge_fn(_messages: list[Any], info: AgentInfo) -> ModelResponse:
        nonlocal judge_calls
        judge_calls += 1
        if judge_calls == 1:
            raise RuntimeError("Worker killed mid-run")
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=info.output_tools[0].name,
                    args={
                        "verdict": "allow",
                        "risk_score": 0.05,
                        "grounding_score": 0.96,
                        "rationale": "Resumed cleanly.",
                        "policy_violations": [],
                    },
                )
            ]
        )

    executor = LangGraphRunExecutor(
        run_store=run_repo,
        provider_store=_InMemoryProviderRepo(),
        publisher=publisher,
        settings=_settings(),
        checkpointer=checkpointer,
        draft_model_override=FunctionModel(draft_fn),
        judge_model_override=FunctionModel(flaky_judge_fn),
    )

    with pytest.raises(RuntimeError, match="Worker killed mid-run"):
        await executor.execute(created.id)
    assert draft_calls == 1

    # Re-executing the same run_id after worker restart resumes from Postgres/Memory checkpoint
    recovered = await executor.execute(created.id)
    assert recovered.status == "completed"
    assert recovered.verdict == "allow"
    assert draft_calls == 1
    assert judge_calls == 2
