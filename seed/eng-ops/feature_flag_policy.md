# Engineering Operations Feature Flag Policy

1. **Staging Changes (Low Risk):** Toggling feature flags in the `staging` environment is permitted automatically when linked to a valid reason or GitHub issue.
2. **Production Changes (High Risk — HITL Required):** Toggling any feature flag in `production` (`environment="production"`) must ALWAYS pause for Human-in-the-Loop on-call approval before execution.
3. **Change Freeze:** Production feature flag rollouts during an active release freeze window or open P1 release-blocker incident must be rejected.
