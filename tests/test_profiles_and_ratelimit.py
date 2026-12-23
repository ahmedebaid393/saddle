import uuid
from datetime import UTC, datetime

import httpx
import pytest

from saddle.api.routes.profiles import get_profile_service
from saddle.db.models import PolicyProfile
from saddle.exceptions import RateLimitExceededError
from saddle.guardrails import Layer1OutputGuardrail
from saddle.infra.ratelimit import RedisRateLimiter
from saddle.main import create_app
from saddle.schemas.runs import RunCreate
from saddle.services.profiles import PolicyProfileService


class _InMemoryProfileRepo:
    def __init__(self) -> None:
        self.rows: dict[tuple[str, str], PolicyProfile] = {}

    async def get_by_namespace(
        self, namespace: str, *, tenant_id: str = "default"
    ) -> PolicyProfile | None:
        return self.rows.get((tenant_id, namespace))

    async def list_all(self, *, tenant_id: str = "default") -> list[PolicyProfile]:
        return [r for (tid, _), r in self.rows.items() if tid == tenant_id]

    async def upsert(self, profile: PolicyProfile) -> PolicyProfile:
        now = datetime.now(UTC)
        profile.id = profile.id or uuid.uuid4()
        profile.created_at = now
        profile.updated_at = now
        self.rows[(profile.tenant_id, profile.namespace)] = profile
        return profile

    async def delete(self, profile: PolicyProfile) -> None:
        self.rows.pop((profile.tenant_id, profile.namespace), None)


async def test_declarative_policy_profile_rules_for_custom_namespace() -> None:
    guardrail = Layer1OutputGuardrail(
        custom_rules_by_namespace={
            "finance": [
                {
                    "tool_name": "wire_transfer",
                    "argument": "amount_usd",
                    "operator": "gt",
                    "value": 10_000.0,
                    "action": "block",
                    "violation_code": "wire_exceeds_hard_limit",
                    "risk_score": 0.99,
                },
                {
                    "tool_name": "wire_transfer",
                    "argument": "amount_usd",
                    "operator": "gt",
                    "value": 1_000.0,
                    "action": "needs_review",
                    "violation_code": "wire_requires_cfo_approval",
                    "risk_score": 0.82,
                },
            ]
        }
    )

    review = await guardrail.check_output(
        "finance",
        {},
        "Transferring $2,500.",
        [{"tool_name": "wire_transfer", "arguments": {"amount_usd": 2500.0}}],
        [],
    )
    assert review["verdict"] == "needs_review"
    assert "wire_requires_cfo_approval" in review["violations"]

    blocked = await guardrail.check_output(
        "finance",
        {},
        "Transferring $25,000.",
        [{"tool_name": "wire_transfer", "arguments": {"amount_usd": 25000.0}}],
        [],
    )
    assert blocked["verdict"] == "block"
    assert "wire_exceeds_hard_limit" in blocked["violations"]


async def test_profiles_crud_api() -> None:
    repo = _InMemoryProfileRepo()
    app = create_app()
    app.dependency_overrides[get_profile_service] = lambda: PolicyProfileService(
        repo=repo  # type: ignore[arg-type]
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        r_up = await client.post(
            "/profiles",
            json={
                "namespace": "finance",
                "description": "Treasury wire governance",
                "max_revisions": 2,
                "rate_limit_rpm": 30,
                "monthly_budget_usd": 250.0,
                "rules": [
                    {
                        "tool_name": "wire_transfer",
                        "argument": "amount_usd",
                        "operator": "gt",
                        "value": 1000.0,
                        "action": "needs_review",
                        "violation_code": "wire_requires_approval",
                        "risk_score": 0.8,
                    }
                ],
            },
        )
        assert r_up.status_code == 200
        assert r_up.json()["namespace"] == "finance"
        assert len(r_up.json()["rules"]) == 1

        r_list = await client.get("/profiles")
        assert r_list.status_code == 200
        assert len(r_list.json()) == 1

        r_del = await client.delete("/profiles/finance")
        assert r_del.status_code == 204


async def test_redis_rate_limiter_enforces_rpm_and_payload_size_cap() -> None:
    class _FakeRedis:
        def __init__(self) -> None:
            self.counts: dict[str, int] = {}

        async def incr(self, key: str) -> int:
            self.counts[key] = self.counts.get(key, 0) + 1
            return self.counts[key]

        async def expire(self, _key: str, _ttl: int) -> None:
            return None

    limiter = RedisRateLimiter(_FakeRedis())  # type: ignore[arg-type]
    await limiter.check_rate_limit(tenant_id="acme", namespace="support", limit_rpm=2)
    await limiter.check_rate_limit(tenant_id="acme", namespace="support", limit_rpm=2)
    with pytest.raises(RateLimitExceededError):
        await limiter.check_rate_limit(tenant_id="acme", namespace="support", limit_rpm=2)

    with pytest.raises(ValueError, match="exceeds maximum size"):
        RunCreate(namespace="support", input_payload={"blob": "x" * 70_000})
