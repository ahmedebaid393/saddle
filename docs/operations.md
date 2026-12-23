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
- Reservation amounts are calculated **exclusively server-side** (`estimate_max_run_cost_usd` in `src/saddle/llm/metrics.py`) from the resolved provider/model pricing, `max_revisions`, payload size, and runtime-enforced context/token bounds (`MAX_POLICY_CONTEXT_CHARS=12000`, `MAX_TOOL_DESCRIPTIONS_CHARS=4000`, `MAX_REVIEWER_FEEDBACK_CHARS=4000`, `MAX_DRAFT_CHARS_FOR_JUDGE=8000`, `ModelSettings(max_tokens=1500)` clamped per provider) multiplied by a **25% safety margin** (`ESTIMATION_SAFETY_MARGIN=1.25`), floored at `DEFAULT_ESTIMATED_RUN_COST_USD=0.05`. Callers cannot pass or manipulate `estimated_cost_usd`.
- This is a conservative pre-run estimate bounded by enforced truncation and `max_tokens` limits—not a mathematical billing guarantee against provider-side retries, reasoning tokens, or vendor price changes—so post-run `reconcile_run()` always records actual provider usage (including any overage).
- Active runs (`queued`, `running`, `waiting_approval`) **never** lose their reservations merely because the 900s heartbeat TTL (`BUDGET_RESERVATION_TTL_SECONDS`) elapsed. Workers periodically renew active reservations while executing, failed/cancelled runs release immediately, and genuinely abandoned runs are only reclaimed after `BUDGET_ABANDONED_RUN_TTL_SECONDS` (default `86400s` / 24h) of zero activity.
- Resumed HITL runs (`POST /runs/{id}/decision` and worker `resume()`) verify an active reservation via `ensure_active_reservation()` before invoking LLMs or tools—preventing late resumes from spending after abandonment recovery.
- When execution finishes, the worker calls `reconcile_run()` to replace the conservative estimate with actual provider spend (including any overage).

## 4. Dependency Outages & Graceful Shutdown
- **`GET /health`:** Returns `HTTP 503` (`status="degraded"`) if Postgres or Redis is unreachable.
- **Redis Rate Limiter (`RATE_LIMIT_FAILURE_MODE`):**
  - Default `local_fallback`: falls back to a bounded per-process in-memory minute bucket so transient Redis errors do not disable rate limiting entirely.
  - `fail_closed`: rejects requests with HTTP 429 on Redis errors (strict security posture).
  - `fail_open`: allows requests on Redis errors (availability-first posture).
  - Every fallback/error increments `saddle_rate_limit_errors_total{failure_mode, error_kind}` on `/metrics` (`error_kind="transient"` logged at `WARNING` for connection/timeout errors; `error_kind="configuration"` logged at `ERROR` for auth/config/unconfigured-client errors) — alert on any non-zero rate.
- **LLM Conflict Detection:** Bounded with `asyncio.timeout(60.0)` inside `PolicyService.ingest()`.
- **Worker Drain:** `compose.yml` and `compose.prod.yml` set `stop_grace_period: 30s` on the ARQ worker so in-flight LangGraph checkpoints commit before exit.

## 5. Terraform Deletion Safety & Environment Separation
- **Production root (`infra/terraform/`):**
  - Fails closed: `environment = "production"`, `s3_force_destroy = false`, and `secret_recovery_window_days = 30`.
  - Both stateful resources (`aws_s3_bucket.artifacts` and `aws_secretsmanager_secret.master_encryption_key`) enforce **literal `lifecycle { prevent_destroy = true }`** directly in `infra/terraform/main.tf` plus `precondition` guards that hard-fail `terraform plan`/`apply` if `s3_force_destroy = true` or `secret_recovery_window_days < 7` outside `local`.
  - Shared stateless audit-pipeline resources live in `infra/terraform/modules/saddle_pipeline/`.
- **Local `aws/aws-emulator` root (`infra/terraform/environments/local/`):**
  - Uses ephemeral `force_destroy = true` / `recovery_window_in_days = 0` without `prevent_destroy` for disposable local testing, and enforces a variable validation rejecting any non-local AWS endpoint (`localhost`/`127.0.0.1`/`aws-emulator` only).
- Both roots are validated in CI via `terraform init -backend=false && terraform validate && terraform test`.

### Terraform State Migration (Upgrading Pre-`59e9f72` Deployments)
Commit `59e9f72` extracted 12 stateless audit-pipeline resources from the root module into `module.pipeline` (`infra/terraform/modules/saddle_pipeline/`), while keeping `aws_s3_bucket.artifacts` and `aws_secretsmanager_secret.master_encryption_key` at their original root addresses.

`infra/terraform/moved.tf` declares `moved` blocks for all 12 refactored resources (`aws_s3_bucket_versioning.artifacts`, `aws_secretsmanager_secret_version.master_encryption_key`, `aws_sns_topic.governance_alerts`, `aws_sqs_queue.audit_alerts_dlq`, `aws_sqs_queue.audit_alerts`, `aws_sqs_queue_policy.allow_sns`, `aws_sns_topic_subscription.alerts_to_sqs`, `aws_iam_role.audit_archiver_lambda`, `aws_iam_role_policy.audit_archiver_lambda`, `aws_cloudwatch_log_group.audit_archiver`, `aws_lambda_function.audit_archiver`, and `aws_lambda_event_source_mapping.sqs_trigger`) so existing infrastructure is preserved in-place with zero downtime.

**Procedure for existing deployments:**
1. **Back up the current state before making any changes:**
   ```bash
   cd infra/terraform
   terraform state pull > "terraform.state.pre-module-migration.$(date -u +%Y%m%dT%H%M%SZ).json"
   ```
2. **Initialize the new child module and validate configuration:**
   ```bash
   terraform init
   terraform validate
   ```
3. **Generate and inspect the migration plan:**
   ```bash
   terraform plan -out=migration.tfplan
   ```
   - Verify the plan reports all 12 resources **`has moved to module.pipeline.<resource>`**.
   - Confirm **`0 to add, 0 to change, 0 to destroy`** (if any resource shows `destroy` or `replace`, stop and investigate before applying).
4. **Apply the state-only migration plan:**
   ```bash
   terraform apply migration.tfplan
   rm -f migration.tfplan
   ```
5. **Verify post-migration state and zero drift:**
   ```bash
   terraform state list
   terraform plan -detailed-exitcode   # must exit 0 (No changes)
   ```

> **Retention & Rollback:** Keep `infra/terraform/moved.tf` committed until every environment has applied the migration. If an unexpected plan appears before apply, discard `migration.tfplan` without touching live infrastructure; if a state rollback is ever required, restore the backup taken in Step 1 via `terraform state push` on the prior commit.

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
- Offline CI runs `uv run python -m saddle.evals.run --mock --min-l1-accuracy 1.0` against the **56-case** multi-tenant golden dataset (`seed/evals/golden_dataset.json`, SHA-256 versioned across `support`, `eng-ops`, and `finance`, with tenant-scoped policies under `seed/tenants/`). In `--mock` mode, blind stub models are used (never receiving `expected_verdict`), rubric scores are marked `N/A (synthetic)`, and CI gates **only deterministic Layer-1 guardrails** (`pii_block`, `prompt_injection`, `false_positive_guard`); passing `--min-accuracy` or `--max-fnr` with `--mock` is explicitly rejected.
- Real model quality is measured locally (`uv run python -m saddle.evals.run --provider ollama --model qwen2.5-coder:14b --min-accuracy 0.85 --max-fnr 0.15`) or via `.github/workflows/live-evals.yml` (manual dispatch or weekly cron, automatically skipped when provider API key secrets are absent).

Recommended baseline assumptions for a single API + worker node (CPU-only infra, external LLM API):
- `max_jobs = 10`, `job_timeout = 300s` per ARQ worker process.
- Scale horizontally by running multiple `worker` replicas sharing Postgres + Redis.
- Monitor `/metrics` (`saddle_http_request_duration_seconds`, `saddle_governance_runs_total`, `saddle_llm_tokens_total`, `saddle_llm_cost_usd_total`, `saddle_rate_limit_errors_total`).
