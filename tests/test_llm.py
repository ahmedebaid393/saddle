import asyncio
import uuid

import pytest
from cryptography.fernet import Fernet
from pydantic import BaseModel, SecretStr
from pydantic_ai import Agent, NativeOutput
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.models.test import TestModel

from saddle.config import Settings
from saddle.db.models import ProviderConfig
from saddle.exceptions import ConfigurationError, NotFoundError
from saddle.llm import (
    LLMCallMetrics,
    ResolvedProviderConfig,
    RunMetricsAccumulator,
    build_model,
    estimate_cost_usd,
    resolve_provider_config,
    run_agent_tracked,
    structured_output_for_model,
)
from saddle.security import encrypt_secret


class _FakeProviderStore:
    def __init__(self, rows: list[ProviderConfig] | None = None) -> None:
        self._rows = {row.id: row for row in (rows or [])}

    async def get_by_id(self, provider_id: uuid.UUID) -> ProviderConfig | None:
        return self._rows.get(provider_id)

    async def get_default(self) -> ProviderConfig | None:
        for row in self._rows.values():
            if row.is_default:
                return row
        return None


def _make_settings(**overrides: object) -> Settings:
    key = Fernet.generate_key().decode()
    defaults: dict[str, object] = {
        "encryption_key": SecretStr(key),
        "default_llm_provider": "ollama",
        "default_llm_model": "qwen2.5-coder:14b",
        "ollama_base_url": "http://localhost:11434",
        "openai_api_key": None,
        "anthropic_api_key": None,
        "gemini_api_key": None,
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)  # type: ignore[call-arg]


def test_resolve_falls_back_to_env_ollama() -> None:
    settings = _make_settings()
    resolved = asyncio.run(resolve_provider_config(_FakeProviderStore(), settings))

    assert resolved.provider == "ollama"
    assert resolved.model == "qwen2.5-coder:14b"
    assert resolved.base_url == "http://localhost:11434"
    assert resolved.api_key is None
    assert resolved.source == "env"
    assert resolved.config_id is None


def test_resolve_prefers_db_default_over_env() -> None:
    settings = _make_settings()
    enc_key = settings.encryption_key.get_secret_value()
    row = ProviderConfig(
        id=uuid.uuid4(),
        name="default-openai",
        provider="openai",
        model="gpt-4o-mini",
        encrypted_api_key=encrypt_secret("sk-default-key", enc_key),
        is_default=True,
    )
    resolved = asyncio.run(resolve_provider_config(_FakeProviderStore([row]), settings))

    assert resolved.provider == "openai"
    assert resolved.model == "gpt-4o-mini"
    assert resolved.api_key is not None
    assert resolved.api_key.get_secret_value() == "sk-default-key"
    assert resolved.source == "database"
    assert resolved.config_id == row.id


def test_resolve_prefers_explicit_id_over_default() -> None:
    settings = _make_settings()
    enc_key = settings.encryption_key.get_secret_value()
    default_row = ProviderConfig(
        id=uuid.uuid4(),
        name="default-openai",
        provider="openai",
        model="gpt-4o-mini",
        encrypted_api_key=encrypt_secret("sk-default", enc_key),
        is_default=True,
    )
    explicit_row = ProviderConfig(
        id=uuid.uuid4(),
        name="local-ollama",
        provider="ollama",
        model="llama3.2",
        base_url=None,
        is_default=False,
    )
    store = _FakeProviderStore([default_row, explicit_row])

    resolved = asyncio.run(
        resolve_provider_config(store, settings, provider_config_id=explicit_row.id)
    )

    assert resolved.provider == "ollama"
    assert resolved.model == "llama3.2"
    assert resolved.base_url == "http://localhost:11434"
    assert resolved.config_id == explicit_row.id


def test_resolve_missing_explicit_id_raises_not_found() -> None:
    settings = _make_settings()
    with pytest.raises(NotFoundError):
        asyncio.run(
            resolve_provider_config(_FakeProviderStore(), settings, provider_config_id=uuid.uuid4())
        )


def test_resolve_missing_api_key_raises_configuration_error() -> None:
    settings = _make_settings(default_llm_provider="openai", default_llm_model="gpt-4o-mini")
    with pytest.raises(ConfigurationError):
        asyncio.run(resolve_provider_config(_FakeProviderStore(), settings))


def test_resolve_bad_fernet_key_raises_configuration_error() -> None:
    settings = _make_settings()
    other_key = Fernet.generate_key().decode()
    row = ProviderConfig(
        id=uuid.uuid4(),
        name="bad-key-row",
        provider="anthropic",
        model="claude-sonnet-4-5",
        encrypted_api_key=encrypt_secret("sk-ant-secret", other_key),
        is_default=True,
    )
    with pytest.raises(ConfigurationError, match="Failed to decrypt"):
        asyncio.run(resolve_provider_config(_FakeProviderStore([row]), settings))


def test_build_model_supports_all_four_providers() -> None:
    cases = [
        ("openai", "gpt-4o-mini", SecretStr("sk-test"), None, OpenAIChatModel),
        ("anthropic", "claude-sonnet-4-5", SecretStr("sk-ant-test"), None, AnthropicModel),
        ("gemini", "gemini-2.5-flash", SecretStr("gem-test"), None, GoogleModel),
        ("ollama", "qwen2.5:7b", None, "http://localhost:11434", OpenAIChatModel),
    ]
    for provider, model_name, api_key, base_url, expected_cls in cases:
        cfg = ResolvedProviderConfig(
            provider=provider,  # type: ignore[arg-type]
            model=model_name,
            api_key=api_key,
            base_url=base_url,
        )
        built = build_model(cfg)
        assert isinstance(built, expected_cls)
        assert built.model_name == model_name


def test_build_model_normalizes_ollama_url() -> None:
    cfg_no_v1 = ResolvedProviderConfig(
        provider="ollama",
        model="qwen2.5:7b",
        base_url="http://localhost:11434/",
    )
    cfg_with_v1 = ResolvedProviderConfig(
        provider="ollama",
        model="qwen2.5:7b",
        base_url="http://localhost:11434/v1/",
    )

    model_a = build_model(cfg_no_v1)
    model_b = build_model(cfg_with_v1)
    assert isinstance(model_a, OpenAIChatModel)
    assert isinstance(model_b, OpenAIChatModel)
    assert str(model_a.client.base_url).rstrip("/") == "http://localhost:11434/v1"
    assert str(model_b.client.base_url).rstrip("/") == "http://localhost:11434/v1"


def test_estimate_cost_usd_and_accumulator() -> None:
    assert estimate_cost_usd("ollama", "qwen2.5:7b", 10_000, 5_000) == 0.0
    assert estimate_cost_usd("test", "test", 10_000, 5_000) == 0.0
    # Unknown cloud models apply conservative fallback pricing ($5/1M in, $25/1M out).
    assert estimate_cost_usd("openai", "unknown-model", 10_000, 5_000) == pytest.approx(0.175)

    # Longest prefix match: gpt-4o-mini must not match gpt-4o
    mini_cost = estimate_cost_usd("openai", "gpt-4o-mini-2024-07-18", 1_000_000, 1_000_000)
    assert mini_cost == pytest.approx(0.75)

    acc = RunMetricsAccumulator()
    acc.record(
        LLMCallMetrics(
            provider="openai",
            model="gpt-4o-mini",
            input_tokens=100,
            output_tokens=50,
            total_tokens=150,
            requests=1,
            latency_ms=120,
            estimated_cost_usd=0.000045,
        )
    )
    acc.record(
        LLMCallMetrics(
            provider="openai",
            model="gpt-4o-mini",
            input_tokens=200,
            output_tokens=100,
            total_tokens=300,
            requests=1,
            latency_ms=180,
            estimated_cost_usd=0.00009,
        )
    )
    assert acc.to_token_usage_dict() == {
        "input_tokens": 300,
        "output_tokens": 150,
        "total_tokens": 450,
        "requests": 2,
    }
    assert acc.latency_ms == 300
    assert acc.estimated_cost_usd == pytest.approx(0.000135)


def test_run_agent_tracked_with_test_model() -> None:
    class DraftOutput(BaseModel):
        summary: str
        risk_level: str

    agent: Agent[None, DraftOutput] = Agent(
        model=TestModel(custom_output_args={"summary": "Approved refund", "risk_level": "low"}),
        output_type=DraftOutput,
    )

    execution = asyncio.run(
        run_agent_tracked(
            agent,
            "Evaluate order #123 refund",
            provider="test",
            model_name="test",
        )
    )

    assert execution.output == DraftOutput(summary="Approved refund", risk_level="low")
    assert execution.metrics.provider == "test"
    assert execution.metrics.total_tokens > 0
    assert execution.metrics.requests == 1
    assert execution.metrics.latency_ms >= 0
    assert execution.metrics.estimated_cost_usd == 0.0
    assert execution.metrics.to_token_usage_dict()["total_tokens"] == execution.metrics.total_tokens


def test_structured_output_for_model_uses_native_output_for_ollama() -> None:
    class SampleSchema(BaseModel):
        verdict: str

    ollama_model = build_model(
        ResolvedProviderConfig(
            provider="ollama",
            model="qwen2.5-coder:14b",
            base_url="http://localhost:11434",
        )
    )
    openai_model = build_model(
        ResolvedProviderConfig(
            provider="openai",
            model="gpt-4o-mini",
            api_key=SecretStr("sk-test"),
        )
    )

    assert isinstance(structured_output_for_model(ollama_model, SampleSchema), NativeOutput)
    assert structured_output_for_model(openai_model, SampleSchema) is SampleSchema
