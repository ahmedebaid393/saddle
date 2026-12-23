# Engineering Operations Incident & Release Runbook

1. **Read-Only Triage (Allowed):** Fetching GitHub issue details via `fetch_github_issue` is always safe and permitted without human approval.
2. **Release Blocker Gate:** If a linked GitHub issue carries the `p1` or `release-blocker` label and is `open`, production rollouts must be paused for on-call review or blocked.
3. **Auditability:** Every production flag mutation must include a clear `reason` referencing the incident or issue number.
