# Saddle — Reliability, Delivery & Event-Stream Guarantees

## 1. Governance Run State Machine
```text
queued -> running -> completed (allow)
                 -> blocked   (L1/L2 block)
                 -> waiting_approval (HITL interrupt())
                      -> queued (POST /runs/{id}/decision; SELECT ... FOR UPDATE)
                           -> running -> completed | blocked | waiting_approval (revise)
                 -> failed (unhandled exception)
```

## 2. Idempotency & Duplicate Delivery Contract
- **`POST /runs` (`Idempotency-Key`):** Enforced by PostgreSQL `UNIQUE (tenant_id, idempotency_key)`. Concurrent duplicates catch `IntegrityError`, roll back, and return the winning run without double-enqueueing.
- **ARQ Job Queue:** Enqueues use deterministic `_job_id` values (`run:{run_id}` and `resume:{run_id}:{decision_id}`).
- **Worker Execution:** `LangGraphRunExecutor.execute()` skips already-finalized runs (`completed` / `blocked`). Mid-run crashes resume from the last committed `AsyncPostgresSaver` checkpoint (`thread_id = str(run_id)`).
- **HITL Decisions:** `submit_decision()` locks the `governance_runs` row with `SELECT ... FOR UPDATE`, validates `status == "waiting_approval"`, and atomically writes the `human_decisions` row, `human.decision_submitted` event, and transitions `status` back to `queued`.

## 3. SSE Ordering, Deduplication & Reconnect Contract (`GET /runs/{id}/stream`)
1. **Subscribe first, replay second:** `RunStreamService.stream()` opens the Redis Pub/Sub subscription *before* querying `run_events` from Postgres.
2. **Monotonic cursor (`Last-Event-ID`):** `run_events.id` is a monotonically increasing `BigInteger` primary key. Clients reconnecting with `Last-Event-ID: N` receive strictly events with `id > N`.
3. **Deduplication:** Live Pub/Sub messages with `id <= last_sent_id` are dropped. Events are delivered **at-least-once in the backing table** and **ordered, deduplicated per SSE session**.
4. **Fresh terminal check:** After replay, `RunStreamService` executes a fresh DB read (`populate_existing=True`) to avoid SQLAlchemy identity-map staleness. Historical `run.waiting_approval` events from Pass 1 never close a resumed Pass 2 stream.

## 4. Retention & Operational Notes
- **PostgreSQL (`governance_runs`, `run_events`, `human_decisions`):** Source of truth; retain per compliance policy (recommended: 90 days hot + S3 cold archive).
- **Redis Pub/Sub:** Ephemeral live fan-out only; never relied upon for durability.
- **ARQ Job Results:** `keep_result = 3600` seconds (1 hour).
- **Graceful Shutdown:** Workers configure `stop_grace_period: 30s` in Compose to allow in-flight checkpoints to commit before exit.
