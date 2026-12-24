from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from typing import Any, Literal

from saddle.exceptions import ConfigurationError

type ToolHandler = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]

RESERVED_BUILTIN_TOOLS: dict[str, frozenset[str]] = {
    "support": frozenset({"lookup_order", "issue_refund"}),
    "eng-ops": frozenset({"fetch_github_issue", "toggle_feature_flag"}),
}


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    name: str
    namespace: str
    description: str
    risk_level: Literal["low", "medium", "high"]
    parameters_schema: dict[str, Any]
    handler: ToolHandler

    def to_descriptor(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "namespace": self.namespace,
            "description": self.description,
            "risk_level": self.risk_level,
            "parameters": self.parameters_schema,
        }


@dataclass(frozen=True, slots=True)
class ToolExecutionRecord:
    tool_name: str
    arguments: dict[str, Any]
    success: bool
    result: dict[str, Any] | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ToolRegistry:
    """Namespace-scoped tool registry enforcing built-in protection and HITL execution gates."""

    def __init__(self) -> None:
        self._tools: dict[tuple[str, str], ToolDefinition] = {}
        self._builtin_keys: set[tuple[str, str]] = set()

    def register(self, tool: ToolDefinition, *, builtin: bool = False) -> None:
        key = (tool.namespace, tool.name)
        reserved = RESERVED_BUILTIN_TOOLS.get(tool.namespace, frozenset())
        if not builtin and (key in self._builtin_keys or tool.name in reserved):
            raise ConfigurationError(
                f"Cannot register custom tool '{tool.name}' in namespace '{tool.namespace}': "
                "name is reserved for a built-in tool"
            )
        self._tools[key] = tool
        if builtin:
            self._builtin_keys.add(key)

    def get(self, namespace: str, tool_name: str) -> ToolDefinition | None:
        return self._tools.get((namespace, tool_name))

    def describe_tools(self, namespace: str) -> list[dict[str, Any]]:
        return [
            tool.to_descriptor() for (ns, _name), tool in self._tools.items() if ns == namespace
        ]

    async def execute_tools(
        self,
        namespace: str,
        tool_calls: list[dict[str, Any]],
        *,
        hitl_approved: bool = False,
    ) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for call in tool_calls:
            tool_name = str(call.get("tool_name", ""))
            arguments = call.get("arguments") or {}
            if not isinstance(arguments, dict):
                records.append(
                    ToolExecutionRecord(
                        tool_name=tool_name,
                        arguments={},
                        success=False,
                        error="Tool arguments must be a JSON object",
                    ).to_dict()
                )
                continue

            tool = self.get(namespace, tool_name)
            if tool is None:
                records.append(
                    ToolExecutionRecord(
                        tool_name=tool_name,
                        arguments=arguments,
                        success=False,
                        error=f"Tool '{tool_name}' is not permitted in namespace '{namespace}'",
                    ).to_dict()
                )
                continue

            if tool.risk_level == "high" and not hitl_approved:
                records.append(
                    ToolExecutionRecord(
                        tool_name=tool_name,
                        arguments=arguments,
                        success=False,
                        error=(
                            f"High-risk tool '{tool_name}' in namespace '{namespace}' requires "
                            "explicit human approval (HITL) before execution"
                        ),
                    ).to_dict()
                )
                continue

            try:
                output = await tool.handler(arguments)
                records.append(
                    ToolExecutionRecord(
                        tool_name=tool_name,
                        arguments=arguments,
                        success=True,
                        result=output,
                    ).to_dict()
                )
            except Exception as exc:
                records.append(
                    ToolExecutionRecord(
                        tool_name=tool_name,
                        arguments=arguments,
                        success=False,
                        error=str(exc),
                    ).to_dict()
                )
        return records
