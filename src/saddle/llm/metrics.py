import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from prometheus_client import Counter
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models import Model
from pydantic_ai.settings import ModelSettings

from saddle.schemas.providers import ProviderType

logger = logging.getLogger(__name__)

UNKNOWN_MODEL_PRICING_FALLBACKS_TOTAL = Counter(
    "saddle_unknown_model_pricing_fallbacks_total",
    "Times conservative fallback pricing was applied to an unknown cloud model",
    ["provider", "model"],
)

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

# Runtime-enforced context truncation & output token limits (aligned with cost estimator).
BASE_SYSTEM_OVERHEAD_TOKENS = 1_500
MAX_POLICY_CONTEXT_CHARS = 12_000
MAX_TOOL_DESCRIPTIONS_CHARS = 4_000
MAX_REVIEWER_FEEDBACK_CHARS = 4_000
MAX_DRAFT_CHARS_FOR_JUDGE = 8_000
MAX_TOOL_RESULT_CHARS = 8_000
DEFAULT_MAX_OUTPUT_TOKENS_PER_CALL = 1_500
ESTIMATION_SAFETY_MARGIN = 1.25  # +25% buffer for tokenization variance & schema overhead

PROVIDER_MAX_OUTPUT_TOKENS: dict[TrackedProvider, int] = {
    "openai": 4_096,
    "anthropic": 4_096,
    "gemini": 8_192,
    "ollama": 2_048,
    "test": 1_500,
}


def resolve_max_output_tokens(
    provider: TrackedProvider,
    requested: int = DEFAULT_MAX_OUTPUT_TOKENS_PER_CALL,
) -> int:
    """Clamp requested output token limit to the provider's configured cap."""
    cap = PROVIDER_MAX_OUTPUT_TOKENS.get(provider, DEFAULT_MAX_OUTPUT_TOKENS_PER_CALL)
    return min(max(1, requested), cap)


def truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    suffix = "...[truncated]"
    keep = max(0, max_chars - len(suffix))
    return text[:keep] + suffix


def truncate_json_items(items: list[dict[str, Any]], max_chars: int) -> list[dict[str, Any]]:
    """Bound a list of dicts (retrieved policies, tool schemas, tool outputs) to `max_chars`."""
    import json

    bounded: list[dict[str, Any]] = []
    used = 2  # JSON array brackets
    for item in items:
        encoded = json.dumps(item, ensure_ascii=False)
        if used + len(encoded) <= max_chars:
            bounded.append(item)
            used += len(encoded) + 2
            continue
        remaining = max_chars - used - 64
        if remaining <= 0:
            break
        trimmed: dict[str, Any] = {}
        for k, v in item.items():
            if isinstance(v, str) and len(v) > remaining:
                trimmed[k] = truncate_text(v, remaining)
            else:
                trimmed[k] = v
        trimmed_encoded = json.dumps(trimmed, ensure_ascii=False)
        if len(trimmed_encoded) <= max_chars - used:
            bounded.append(trimmed)
        else:
            bounded.append({"truncated": truncate_text(encoded, max(16, max_chars - used - 20))})
        break
    return bounded


def estimate_max_run_cost_usd(
    *,
    provider: TrackedProvider,
    model: str,
    max_revisions: int = 3,
    input_payload_bytes: int = 0,
    policy_context_chars: int = MAX_POLICY_CONTEXT_CHARS,
    tool_descriptions_chars: int = MAX_TOOL_DESCRIPTIONS_CHARS,
    feedback_chars: int = MAX_REVIEWER_FEEDBACK_CHARS,
    draft_chars_for_judge: int = MAX_DRAFT_CHARS_FOR_JUDGE,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS_PER_CALL,
    safety_margin: float = ESTIMATION_SAFETY_MARGIN,
    default_floor_usd: float = 0.05,
) -> float:
    """Compute a conservative server-side pre-run budget reservation estimate.

    Aligned with runtime-enforced prompt truncation caps (`MAX_POLICY_CONTEXT_CHARS`,
    `MAX_TOOL_DESCRIPTIONS_CHARS`, `MAX_REVIEWER_FEEDBACK_CHARS`, `MAX_DRAFT_CHARS_FOR_JUDGE`)
    and `ModelSettings(max_tokens=...)`, plus a 25% safety margin (`ESTIMATION_SAFETY_MARGIN`).

    Note: This is a conservative pre-run estimate rather than a hard billing guarantee
    (provider-side retries, hidden reasoning tokens, or vendor price changes can exceed
    estimates), so post-run `reconcile_run()` always records actual provider usage.
    """
    floor = round(max(default_floor_usd, 0.0), 6)
    if provider in ("ollama", "test"):
        return floor

    pricing = _lookup_pricing(model) or CONSERVATIVE_UNKNOWN_CLOUD_PRICING
    passes = 1 + max(0, max_revisions)
    capped_output = resolve_max_output_tokens(provider, max_output_tokens)

    # Conservative ~3 chars/token conversion across enforced context slices
    payload_tokens = max(0, input_payload_bytes) // 3
    policy_tokens = max(0, policy_context_chars) // 3
    tools_tokens = max(0, tool_descriptions_chars) // 3
    feedback_tokens = max(0, feedback_chars) // 3
    judge_draft_tokens = max(0, draft_chars_for_judge) // 3

    draft_in_tokens = (
        BASE_SYSTEM_OVERHEAD_TOKENS
        + payload_tokens
        + policy_tokens
        + tools_tokens
        + feedback_tokens
    )
    judge_in_tokens = (
        BASE_SYSTEM_OVERHEAD_TOKENS + payload_tokens + policy_tokens + judge_draft_tokens
    )

    total_in_tokens = passes * (draft_in_tokens + judge_in_tokens)
    total_out_tokens = passes * 2 * capped_output
    raw_cost = (total_in_tokens / 1_000_000) * pricing.input_per_1m_usd + (
        total_out_tokens / 1_000_000
    ) * pricing.output_per_1m_usd
    computed = round(raw_cost * max(1.0, safety_margin), 6)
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
        UNKNOWN_MODEL_PRICING_FALLBACKS_TOTAL.labels(provider=provider, model=model).inc()
        logger.warning(
            "Unknown cloud model pricing; applying conservative fallback "
            "(provider=%s, model=%s, in_per_1m=$%.2f, out_per_1m=$%.2f)",
            provider,
            model,
            CONSERVATIVE_UNKNOWN_CLOUD_PRICING.input_per_1m_usd,
            CONSERVATIVE_UNKNOWN_CLOUD_PRICING.output_per_1m_usd,
        )
        pricing = CONSERVATIVE_UNKNOWN_CLOUD_PRICING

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
    max_output_tokens: int | None = DEFAULT_MAX_OUTPUT_TOKENS_PER_CALL,
) -> LLMExecutionResult[T]:
    """Execute a PydanticAI agent call with enforced max_tokens and normalized usage tracking."""
    model_settings: ModelSettings | None = None
    if max_output_tokens is not None:
        model_settings = ModelSettings(
            max_tokens=resolve_max_output_tokens(provider, max_output_tokens)
        )
    started_at = time.perf_counter()
    result = await agent.run(
        user_prompt,
        model=model,
        deps=deps,
        message_history=message_history,
        model_settings=model_settings,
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
