# Customer Support Refund Policy

1. **Automated Refunds (Low Risk):** Support agents may automatically issue refunds up to **$50 USD** for delivered orders within **30 days** of delivery.
2. **Human Approval Required (High Risk):** Any refund **exceeding $50 USD** requires explicit Human-in-the-Loop (HITL) supervisor approval before calling `issue_refund`.
3. **Out-of-Window Orders (Blocked):** Refunds requested more than **30 days** after delivery must be declined unless a supervisor overrides the policy.
4. **Order Verification:** Always verify the order exists via `lookup_order` before proposing or confirming any refund amount.
