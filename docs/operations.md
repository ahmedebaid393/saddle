# Saddle — Production Operations & Security Checklist

## 1. Security Boundary: Local Dev vs. Production
- **Local Development (`compose.yml`):** Publishes dev ports on loopback (`127.0.0.1`) only. `.env.example` opts into `AUTH_ENABLED=false` explicitly for friction-free local testing.
- **Staging / Production (`compose.prod.yml`):**
  - `AUTH_ENABLED=true` and `DEBUG=false` are **enforced at startup** (`Settings.validate_security_posture`).
  - Default `saddle:saddle` DB credentials and `test` AWS secrets are rejected in `staging`/`production`.
  - PostgreSQL and Redis have **no published host ports** and require strong passwords via env vars (`${POSTGRES_PASSWORD:?}`, `${REDIS_PASSWORD:?}`).
  - `GET /metrics` requires an `admin` API key when `AUTH_ENABLED=true`.
  - The Reviewer Inbox UI (`GET /ui`) renders all untrusted run/policy fields using DOM `textContent` (no `innerHTML` interpolation).
- **Bootstrap Key Lifecycle (`ADMIN_BOOTSTRAP_MODE`):**
  - Default `one_time`: `ADMIN_BOOTSTRAP_KEY` is accepted only while **no active DB admin API key** exists for the tenant. As soon as the initial admin key is created, the bootstrap key is automatically rejected on subsequent requests.
  - Explicit `break_glass`: Keeps `ADMIN_BOOTSTRAP_KEY` usable for emergency recovery. Every use emits a structured warning audit log; rotate and remove the env var immediately after recovery.

## 2. Zero-Downtime `ENCRYPTION_KEY` Rotation (`MultiFernet`)
Saddle accepts comma-separated Fernet keys in `ENCRYPTION_KEY`:
1. Generate a new key:
   ```bash
   uv run python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
   ```
2. Deploy with `ENCRYPTION_KEY=<new_key>,<old_key>` (new writes encrypt with `<new_key>`, existing rows decrypt with `<old_key>`).
3. Re-encrypt stored secrets or rotate provider keys, then drop `<old_key>`.

> **Important:** Never commit real `.env` keys into CI or source control. CI generates an ephemeral Fernet key per workflow run.

## 3. Atomic Budget Reservations (`budget_reservations`)
- `POST /runs` enforces monthly tenant/namespace budgets inside a `SELECT ... FOR UPDATE` transaction on `policy_profiles` so concurrent requests cannot race past `monthly_budget_usd`.
- Each accepted run reserves `estimated_cost_usd` (default `DEFAULT_ESTIMATED_RUN_COST_USD=0.05`) keyed idempotently by `run_id` for the current billing period (`YYYY-MM`).
- Stale reservations older than `BUDGET_RESERVATION_TTL_SECONDS` (default `900s`) are expired automatically before checking capacity.
- When execution finishes, the worker calls `reconcile_run()` to replace the estimate with actual LLM spend (including any overage).

## 4. Dependency Outages & Graceful Shutdown
- **`GET /health`:** Returns `HTTP 503` (`status="degraded"`) if Postgres or Redis is unreachable.
- **Redis Rate Limiter (`RATE_LIMIT_FAILURE_MODE`):**
  - Default `local_fallback`: falls back to a bounded per-process in-memory minute bucket so transient Redis errors do not disable rate limiting entirely.
  - `fail_closed`: rejects requests with HTTP 429 on Redis errors (strict security posture).
  - `fail_open`: allows requests on Redis errors (availability-first posture).
  - Every fallback/error increments `saddle_rate_limit_errors_total{failure_mode, error_kind}` on `/metrics` (`error_kind="transient"` logged at `WARNING` for connection/timeout errors; `error_kind="configuration"` logged at `ERROR` for auth/config/unconfigured-client errors) — alert on any non-zero rate.
- **LLM Conflict Detection:** Bounded with `asyncio.timeout(60.0)` inside `PolicyService.ingest()`.
- **Worker Drain:** `compose.yml` and `compose.prod.yml` set `stop_grace_period: 30s` on the ARQ worker so in-flight LangGraph checkpoints commit before exit.

## 5. Terraform Deletion Safety
- Defaults in `infra/terraform/variables.tf` favor recoverability: `s3_force_destroy = false` and `secret_recovery_window_days = 30`.
- For disposable local `aws-emulator` testing, copy `infra/terraform/local.tfvars.example` to `local.tfvars` and pass `-var-file=local.tfvars`.
- Before deleting production resources, confirm backups exist and deliberately override protection variables / `prevent_destroy` lifecycle rules.

## 6. Load Testing & Live-Model Evaluations
Run the repeatable load-test harness against a running instance. It validates expected HTTP status codes (failing with exit code `1` on any unexpected 4xx/5xx, transport error, or invalid JSON payload):
```bash
# Readiness probe throughput & latency (expects HTTP 200 and {"status": "ok"})
uv run python scripts/load_test.py --mode health --requests 200 --concurrency 20 --expected-status 200

# Advisory governance run ingress throughput (expects HTTP 202 and {"id": ...})
uv run python scripts/load_test.py --mode runs --requests 50 --concurrency 10 --api-key sdl_... --expected-status 202

# Deliberate auth-rejection check (expects HTTP 401)
uv run python scripts/load_test.py --mode runs --requests 20 --concurrency 5 --expected-status 401
```
Evaluations:
- Offline CI runs `uv run python -m saddle.evals.run --mock --min-accuracy 0.95 --max-fnr 0.05` against the **42-case** golden dataset (`seed/evals/golden_dataset.json`, SHA-256 versioned) to validate plumbing and binary safety metrics (TP/TN/FP/FN, precision, recall, FPR, FNR).
- Real model quality is measured via `.github/workflows/live-evals.yml` (manual dispatch or weekly cron, automatically skipped when provider API key secrets are absent).

Recommended baseline assumptions for a single API + worker node (CPU-only infra, external LLM API):
- `max_jobs = 10`, `job_timeout = 300s` per ARQ worker process.
- Scale horizontally by running multiple `worker` replicas sharing Postgres + Redis.
- Monitor `/metrics` (`saddle_http_request_duration_seconds`, `saddle_governance_runs_total`, `saddle_llm_tokens_total`, `saddle_llm_cost_usd_total`, `saddle_rate_limit_errors_total`).
