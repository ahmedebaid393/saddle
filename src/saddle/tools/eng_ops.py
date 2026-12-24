from typing import Any

import httpx

from saddle.tools.base import ToolDefinition, ToolRegistry

_DEFAULT_FLAGS: dict[tuple[str, str], bool] = {
    ("staging", "checkout_v2"): True,
    ("production", "checkout_v2"): False,
    ("staging", "dark_mode"): True,
    ("production", "dark_mode"): True,
}


class EngOpsToolset:
    """Real GitHub API issue fetcher + feature-flag manager for the 'eng-ops' demo pack."""

    def __init__(
        self,
        *,
        github_token: str | None = None,
        github_api_base_url: str = "https://api.github.com",
        http_client: httpx.AsyncClient | None = None,
        initial_flags: dict[tuple[str, str], bool] | None = None,
    ) -> None:
        self._github_token = github_token
        self._github_api_base_url = github_api_base_url.rstrip("/")
        self._http_client = http_client
        self.flags: dict[tuple[str, str], bool] = dict(initial_flags or _DEFAULT_FLAGS)

    async def fetch_github_issue(self, args: dict[str, Any]) -> dict[str, Any]:
        owner = str(args.get("owner", "")).strip()
        repo = str(args.get("repo", "")).strip()
        issue_number = args.get("issue_number")
        if not owner or not repo or issue_number is None:
            raise ValueError("owner, repo, and issue_number are required")

        url = f"{self._github_api_base_url}/repos/{owner}/{repo}/issues/{int(issue_number)}"
        headers = {"Accept": "application/vnd.github+json", "User-Agent": "saddle-governance"}
        if self._github_token:
            headers["Authorization"] = f"Bearer {self._github_token}"

        if self._http_client is not None:
            response = await self._http_client.get(url, headers=headers, timeout=10.0)
        else:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(url, headers=headers)

        response.raise_for_status()
        data = response.json()
        return {
            "owner": owner,
            "repo": repo,
            "number": data.get("number"),
            "title": data.get("title"),
            "state": data.get("state"),
            "labels": [
                label.get("name") for label in data.get("labels", []) if isinstance(label, dict)
            ],
            "author": (data.get("user") or {}).get("login"),
            "html_url": data.get("html_url"),
        }

    async def toggle_feature_flag(self, args: dict[str, Any]) -> dict[str, Any]:
        flag_name = str(args.get("flag_name", "")).strip()
        environment = str(args.get("environment", "")).strip().lower()
        reason = str(args.get("reason", "")).strip()
        enabled_raw = args.get("enabled")

        if not flag_name:
            raise ValueError("flag_name is required")
        if environment not in ("staging", "production"):
            raise ValueError("environment must be 'staging' or 'production'")
        if not isinstance(enabled_raw, bool):
            raise ValueError("enabled must be a boolean")

        key = (environment, flag_name)
        previous = self.flags.get(key, False)
        self.flags[key] = enabled_raw
        return {
            "flag_name": flag_name,
            "environment": environment,
            "previous_state": previous,
            "new_state": enabled_raw,
            "reason": reason,
            "status": "updated",
        }


def register_eng_ops_tools(
    registry: ToolRegistry,
    toolset: EngOpsToolset | None = None,
) -> EngOpsToolset:
    active = toolset or EngOpsToolset()
    registry.register(
        ToolDefinition(
            name="fetch_github_issue",
            namespace="eng-ops",
            description="Fetch live metadata for a GitHub issue via the GitHub REST API.",
            risk_level="low",
            parameters_schema={
                "type": "object",
                "properties": {
                    "owner": {"type": "string"},
                    "repo": {"type": "string"},
                    "issue_number": {"type": "integer"},
                },
                "required": ["owner", "repo", "issue_number"],
            },
            handler=active.fetch_github_issue,
        ),
        builtin=True,
    )
    registry.register(
        ToolDefinition(
            name="toggle_feature_flag",
            namespace="eng-ops",
            description="Enable or disable a feature flag in staging or production.",
            risk_level="high",
            parameters_schema={
                "type": "object",
                "properties": {
                    "flag_name": {"type": "string"},
                    "environment": {"type": "string", "enum": ["staging", "production"]},
                    "enabled": {"type": "boolean"},
                    "reason": {"type": "string"},
                },
                "required": ["flag_name", "environment", "enabled", "reason"],
            },
            handler=active.toggle_feature_flag,
        ),
        builtin=True,
    )
    return active
