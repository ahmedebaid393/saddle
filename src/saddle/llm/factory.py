from collections.abc import Callable

from pydantic_ai import NativeOutput
from pydantic_ai.models import Model
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.google import GoogleProvider
from pydantic_ai.providers.ollama import OllamaProvider
from pydantic_ai.providers.openai import OpenAIProvider

from saddle.exceptions import ConfigurationError
from saddle.llm.resolver import ResolvedProviderConfig
from saddle.schemas.providers import ProviderType

type ModelBuilder = Callable[[ResolvedProviderConfig], Model]


def _normalize_ollama_base_url(base_url: str | None) -> str:
    if base_url is None or not base_url.strip():
        raise ConfigurationError("base_url is required for provider 'ollama'")

    normalized = base_url.strip().rstrip("/")
    if not normalized.endswith("/v1"):
        normalized = f"{normalized}/v1"
    return normalized


def _build_openai_model(config: ResolvedProviderConfig) -> Model:
    provider = OpenAIProvider(api_key=config.api_key, base_url=config.base_url)
    return OpenAIChatModel(config.model, provider=provider)


def _build_anthropic_model(config: ResolvedProviderConfig) -> Model:
    provider = AnthropicProvider(api_key=config.api_key, base_url=config.base_url)
    return AnthropicModel(config.model, provider=provider)


def _build_gemini_model(config: ResolvedProviderConfig) -> Model:
    provider = GoogleProvider(api_key=config.api_key, base_url=config.base_url)
    return GoogleModel(config.model, provider=provider)


def _build_ollama_model(config: ResolvedProviderConfig) -> Model:
    provider = OllamaProvider(
        base_url=_normalize_ollama_base_url(config.base_url),
        api_key=config.api_key,
    )
    return OpenAIChatModel(config.model, provider=provider)


_MODEL_BUILDERS: dict[ProviderType, ModelBuilder] = {
    "openai": _build_openai_model,
    "anthropic": _build_anthropic_model,
    "gemini": _build_gemini_model,
    "ollama": _build_ollama_model,
}


def build_model(config: ResolvedProviderConfig) -> Model:
    """Build a PydanticAI Model with an explicit per-request Provider (no global env mutation)."""
    builder = _MODEL_BUILDERS.get(config.provider)
    if builder is None:
        raise ConfigurationError(f"Unsupported LLM provider: {config.provider!r}")
    return builder(config)


def structured_output_for_model[T](model: Model, schema: type[T]) -> type[T] | NativeOutput[T]:
    """Use native JSON-schema output on Ollama to avoid `final_result` wrapper quirks in Qwen."""
    if isinstance(model, OpenAIChatModel) and getattr(model, "system", "") == "ollama":
        return NativeOutput(schema)
    return schema
