# Saddle — Production Operations & Security Checklist

## 1. Security Boundary: Local Dev vs. Production
- **Local Development (`compose.yml`):** Publishes dev ports on loopback (`127.0.0.1`) only. `.env.example` opts into `AUTH_ENABLED=false` explicitly for friction-free local testing.
- **Staging / Production (`compose.prod.yml`):**
  - `AUTH_ENABLED=true` and `DEBUG=false` are **enforced at startup** (`Settings.validate_security_posture`).
  - Default `saddle:saddle` DB credentials and `test` AWS secrets are rejected in `staging`/`production`.
  - PostgreSQL and Redis have **no published host ports** and require strong passwords via env vars (`${POSTGRES_PASSWORD:?}`, `${REDIS_PASSWORD:?}`).
  - `GET /metrics` requires an `admin` API key when `AUTH_ENABLED=true`.
  - The Reviewer Inbox UI (`GET /ui`) renders all untrusted run/policy fields using DOM `textContent` (no `innerHTML` interpolation).

## 2. Zero-Downtime `ENCRYPTION_KEY` Rotation (`MultiFernet`)
Saddle accepts comma-separated Fernet keys in `ENCRYPTION_KEY`:
1. Generate a new key:
   ```bash
   uv run python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
   ```
2. Deploy with `ENCRYPTION_KEY=<new_key>,<old_key>` (new writes encrypt with `<new_key>`, existing rows decrypt with `<old_key>`).
3. Re-encrypt stored secrets or rotate provider keys, then drop `<old_key>`.

> **Important:** Never commit real `.env` keys into CI or source control. CI generates an ephemeral Fernet key per workflow run.

## 3. Dependency Outages & Graceful Shutdown
- **`GET /health`:** Returns `HTTP 503` (`status="degraded"`) if Postgres or Redis is unreachable.
- **Redis Rate Limiter:** Fails open with a warning log on transient Redis errors to preserve availability.
- **LLM Conflict Detection:** Bounded with `asyncio.timeout(60.0)` inside `PolicyService.ingest()`.
- **Worker Drain:** `compose.yml` and `compose.prod.yml` set `stop_grace_period: 30s` on the ARQ worker so in-flight LangGraph checkpoints commit before exit.

## 4. Load Testing & Baseline Capacity Procedure
Run the repeatable load-test harness against a running instance:
```bash
# Readiness probe throughput & latency
uv run python scripts/load_test.py --mode health --requests 200 --concurrency 20

# Advisory governance run ingress throughput (with API key when AUTH_ENABLED=true)
uv run python scripts/load_test.py --mode runs --requests 50 --concurrency 10 --api-key sdl_...
```
Recommended baseline assumptions for a single API + worker node (CPU-only infra, external LLM API):
- `max_jobs = 10`, `job_timeout = 300s` per ARQ worker process.
- Scale horizontally by running multiple `worker` replicas sharing Postgres + Redis.
- Monitor `/metrics` (`saddle_http_request_duration_seconds`, `saddle_governance_runs_total`, `saddle_llm_tokens_total`, `saddle_llm_cost_usd_total`).
