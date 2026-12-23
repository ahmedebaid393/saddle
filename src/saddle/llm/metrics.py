import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models import Model

from saddle.schemas.providers import ProviderType

type TrackedProvider = ProviderType | Literal["test"]


@dataclass(frozen=True, slots=True)
class ModelPricing:
    """USD cost per 1M tokens."""

    input_per_1m_usd: float
    output_per_1m_usd: float


# Approximate published pricing (USD per 1M tokens) for offline/online cost estimation.
# Longest prefix match is used so dated snapshots (e.g. gpt-4o-mini-2024-07-18) resolve cleanly.
MODEL_PRICING_USD_PER_1M: dict[str, ModelPricing] = {
    "gpt-4o-mini": ModelPricing(input_per_1m_usd=0.15, output_per_1m_usd=0.60),
    "gpt-4o": ModelPricing(input_per_1m_usd=2.50, output_per_1m_usd=10.00),
    "gpt-4.1-nano": ModelPricing(input_per_1m_usd=0.10, output_per_1m_usd=0.40),
    "gpt-4.1-mini": ModelPricing(input_per_1m_usd=0.40, output_per_1m_usd=1.60),
    "gpt-4.1": ModelPricing(input_per_1m_usd=2.00, output_per_1m_usd=8.00),
    "claude-3-5-haiku": ModelPricing(input_per_1m_usd=0.80, output_per_1m_usd=4.00),
    "claude-haiku-4-5": ModelPricing(input_per_1m_usd=1.00, output_per_1m_usd=5.00),
    "claude-sonnet-4": ModelPricing(input_per_1m_usd=3.00, output_per_1m_usd=15.00),
    "claude-opus-4": ModelPricing(input_per_1m_usd=15.00, output_per_1m_usd=75.00),
    "gemini-2.0-flash": ModelPricing(input_per_1m_usd=0.10, output_per_1m_usd=0.40),
    "gemini-2.5-flash": ModelPricing(input_per_1m_usd=0.15, output_per_1m_usd=0.60),
    "gemini-2.5-pro": ModelPricing(input_per_1m_usd=1.25, output_per_1m_usd=10.00),
}


def _lookup_pricing(model: str) -> ModelPricing | None:
    normalized = model.strip().lower()
    best_match: ModelPricing | None = None
    best_len = 0
    for prefix, pricing in MODEL_PRICING_USD_PER_1M.items():
        if normalized.startswith(prefix) and len(prefix) > best_len:
            best_match = pricing
            best_len = len(prefix)
    return best_match


# Conservative upper-bound fallback pricing for unrecognized cloud model IDs.
CONSERVATIVE_UNKNOWN_CLOUD_PRICING = ModelPricing(input_per_1m_usd=5.00, output_per_1m_usd=25.00)
ESTIMATED_BASE_INPUT_TOKENS_PER_CALL = 4_000
ESTIMATED_MAX_OUTPUT_TOKENS_PER_CALL = 1_500


def estimate_max_run_cost_usd(
    *,
    provider: TrackedProvider,
    model: str,
    max_revisions: int = 3,
    input_payload_bytes: int = 0,
    default_floor_usd: float = 0.05,
) -> float:
    """Compute a conservative server-side budget reservation estimate for a governance run.

    Never trusts caller-supplied cost hints. Scales with provider/model pricing,
    maximum revision loops (2 LLM calls per draft+judge pass), and input size.
    """
    floor = round(max(default_floor_usd, 0.0), 6)
    if provider in ("ollama", "test"):
        return floor

    pricing = _lookup_pricing(model) or CONSERVATIVE_UNKNOWN_CLOUD_PRICING
    worst_case_calls = 2 * (1 + max(0, max_revisions))
    est_input_tokens = ESTIMATED_BASE_INPUT_TOKENS_PER_CALL + max(0, input_payload_bytes) // 3
    per_call_usd = (est_input_tokens / 1_000_000) * pricing.input_per_1m_usd + (
        ESTIMATED_MAX_OUTPUT_TOKENS_PER_CALL / 1_000_000
    ) * pricing.output_per_1m_usd
    computed = round(worst_case_calls * per_call_usd, 6)
    return max(computed, floor)


def estimate_cost_usd(
    provider: TrackedProvider,
    model: str,
    input_tokens: int,
    output_tokens: int,
) -> float:
    if provider in ("ollama", "test"):
        return 0.0

    pricing = _lookup_pricing(model)
    if pricing is None:
        return 0.0

    cost = (input_tokens / 1_000_000) * pricing.input_per_1m_usd + (
        output_tokens / 1_000_000
    ) * pricing.output_per_1m_usd
    return round(cost, 6)


@dataclass(frozen=True, slots=True)
class LLMCallMetrics:
    provider: TrackedProvider
    model: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    requests: int
    latency_ms: int
    estimated_cost_usd: float

    def to_token_usage_dict(self) -> dict[str, int]:
        """Shape matching GovernanceRun.token_usage JSONB column."""
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "requests": self.requests,
        }


@dataclass(slots=True)
class RunMetricsAccumulator:
    """Aggregates token usage, cost, and latency across multiple LLM calls in one governance run."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    requests: int = 0
    latency_ms: int = 0
    estimated_cost_usd: float = 0.0

    def record(self, metrics: LLMCallMetrics) -> None:
        self.input_tokens += metrics.input_tokens
        self.output_tokens += metrics.output_tokens
        self.total_tokens += metrics.total_tokens
        self.requests += metrics.requests
        self.latency_ms += metrics.latency_ms
        self.estimated_cost_usd = round(self.estimated_cost_usd + metrics.estimated_cost_usd, 6)

    def to_token_usage_dict(self) -> dict[str, int]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "requests": self.requests,
        }


@dataclass(frozen=True, slots=True)
class LLMExecutionResult[T]:
    output: T
    metrics: LLMCallMetrics


async def run_agent_tracked[T](
    agent: Agent[Any, T],
    user_prompt: str,
    *,
    provider: TrackedProvider,
    model_name: str,
    model: Model | None = None,
    deps: Any = None,
    message_history: Sequence[ModelMessage] | None = None,
) -> LLMExecutionResult[T]:
    """Execute a PydanticAI agent call and capture normalized usage, cost, and latency metrics."""
    started_at = time.perf_counter()
    result = await agent.run(
        user_prompt,
        model=model,
        deps=deps,
        message_history=message_history,
    )
    latency_ms = max(0, int((time.perf_counter() - started_at) * 1000))

    usage = result.usage
    input_tokens = usage.input_tokens or 0
    output_tokens = usage.output_tokens or 0
    total_tokens = usage.total_tokens or (input_tokens + output_tokens)
    requests = usage.requests or 0

    if usage.cost is not None:
        cost_usd = round(float(usage.cost), 6)
    else:
        cost_usd = estimate_cost_usd(
            provider=provider,
            model=model_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

    metrics = LLMCallMetrics(
        provider=provider,
        model=model_name,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        requests=requests,
        latency_ms=latency_ms,
        estimated_cost_usd=cost_usd,
    )
    return LLMExecutionResult(output=result.output, metrics=metrics)
