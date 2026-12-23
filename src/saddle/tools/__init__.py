import httpx

from saddle.tools.base import ToolDefinition, ToolExecutionRecord, ToolRegistry
from saddle.tools.eng_ops import EngOpsToolset, register_eng_ops_tools
from saddle.tools.support import SupportToolset, register_support_tools


def create_default_tool_registry(
    *,
    github_token: str | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> ToolRegistry:
    registry = ToolRegistry()
    register_support_tools(registry, SupportToolset())
    register_eng_ops_tools(
        registry,
        EngOpsToolset(github_token=github_token, http_client=http_client),
    )
    return registry


__all__ = [
    "EngOpsToolset",
    "SupportToolset",
    "ToolDefinition",
    "ToolExecutionRecord",
    "ToolRegistry",
    "create_default_tool_registry",
    "register_eng_ops_tools",
    "register_support_tools",
]
