# Saddle — Production AI Governance & Evaluation Runtime API

![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Async-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Checkpointed_HITL-1C3C3C)
![PydanticAI](https://img.shields.io/badge/PydanticAI-Multi--Provider_BYOK-E92063)
![PostgreSQL + pgvector](https://img.shields.io/badge/PostgreSQL-17_%2B_pgvector-4169E1?logo=postgresql&logoColor=white)
![Terraform + AWS Emulator](https://img.shields.io/badge/IaC-Terraform_%2B_aws--emulator-7B42BC?logo=terraform&logoColor=white)
![Ruff](https://img.shields.io/badge/Lint-Ruff-D7FF64)

**Saddle** is a standalone, open-source **AI Governance, Guardrails, and Evaluation Runtime API** built in modern Python 3.12+. It sits in front of LLM and agent workflows to enforce company policies, prevent hallucinations and PII leaks, detect conflicting policies on ingestion, pause risky tool calls behind durable **Human-in-the-Loop (HITL)** approval, stream real-time audit events over **SSE**, archive high-risk alerts through an event-driven **AWS serverless pipeline (`aws/aws-emulator` + Terraform)**, and measure quality systematically with an offline **Evaluation Suite**.

---

## System Architecture

```mermaid
flowchart LR
    Client["Client / Reviewer"] -->|"POST /runs (Idempotency-Key)\nPOST /runs/{id}/decision\nGET /runs/{id}/stream (SSE)\nPOST /policies/ingest & /resolve"| API["FastAPI API\n(routes -> services -> repos)"]
    API -->|"Persist state & replay events"| PG[("PostgreSQL 17\n+ pgvector (HNSW)\n+ LangGraph Checkpoints")]
    API -->|"Enqueue job / Subscribe SSE"| Redis[("Redis\nARQ Queue + Pub/Sub")]
    Redis -->|"Dequeue run / resume job"| Worker["ARQ Async Worker"]
    Worker -->|"Checkpoints, RAG & audit trail"| PG
    Worker -->|"Publish live step events"| Redis
    Worker -->|"Embeddings & L1 similarity"| LocalML["PyTorch\nsentence-transformers"]
    Worker -->|"Structured generation & L2 judge"| LLM["PydanticAI Model Factory\n(OpenAI / Anthropic / Gemini / Ollama)"]
    API & Worker -->|"Policy docs & eval reports (S3)\nMaster key (Secrets Manager)\nHITL & Block alerts (SNS)"| AWSEmulator["aws/aws-emulator (Terraform IaC)\nS3 · Secrets Manager · SNS -> SQS/DLQ -> Lambda -> CloudWatch"]
```

### LangGraph Governance State Machine

```mermaid
flowchart TD
    Start(["Start / Resume"]) --> L1["Intake & Layer-1 Input Guardrail\nPII regex + Prompt-Injection similarity (~20ms, $0)"]
    L1 -->|"Severe violation"| Block["Block, Audit Log & SNS Alert"]
    L1 -->|"Safe"| RAG["Policy RAG Retrieval\npgvector (active policies) + sentence-transformers"]
    RAG --> Draft["Structured Draft & Tool Proposal\n(PydanticAI + namespace-scoped tools)"]
    Draft --> Judge["Hybrid Output & Risk Evaluator\nL1 hard thresholds/PII + L2 PydanticAI Judge"]
    Judge -->|"Low risk & grounded"| Allow["Execute Safe Namespace Tools & Complete"]
    Judge -->|"Policy violation"| Block
    Judge -->|"Medium/High risk or low grounding"| HITL["LangGraph interrupt(): Waiting for Human + SNS Alert\n(POST /runs/{id}/decision)"]
    HITL -->|"approve"| Allow
    HITL -->|"reject"| Block
    HITL -->|"revise (if revisions < max)"| Draft
    Allow --> End(["Completed"])
    Block --> End
```

---

## Core Engineering Highlights

- **SOLID Layered Architecture:** Thin HTTP routes (`api/routes/`) → domain services (`services/`) → SQLAlchemy repositories (`repositories/`) + Pydantic v2 DTOs (`schemas/`), communicating via framework-agnostic domain exceptions (`exceptions.py`) and Python `Protocol` interfaces (Dependency Inversion).
- **Multi-Provider BYOK + Free Local Ollama (`src/saddle/llm/`):** Unified `PydanticAI` Strategy Registry factory supporting **OpenAI, Anthropic, Gemini, and Ollama** with per-request `Provider` instances (zero `os.environ` mutation), Fernet-encrypted DB credentials (never returned in plaintext), and `RunMetricsAccumulator` for token/cost/latency tracking.
- **Crash-Safe Durability & Race-Safe Idempotency:** Unique `Idempotency-Key` constraint + atomic `flush()`/`commit()` run+event creation, **ARQ** async worker, and **LangGraph `AsyncPostgresSaver`** checkpointing so mid-run crashes resume from the last completed node.
- **Real-Time SSE Replay + Live Tailing (`GET /runs/{id}/stream`):** Subscribes to Redis Pub/Sub *before* replaying Postgres `run_events` (`Last-Event-ID`) and deduplicates by monotonic event ID—zero missed or duplicated events.
- **Stateful 2-Step Policy Conflict Resolution (`POST /policies/ingest` & `/resolve`):** Uses `pgvector` HNSW cosine search + `PydanticAI` conflict detection (`contradiction | duplicate | overlap | no_conflict`). Conflicts return `409 Conflict` (`status="conflict_pending"`, excluded from active RAG) until resolved via `replace` (soft-archives old policy as `superseded`), `ignore` (`rejected`), or `keep_both` (`active`).
- **Hybrid Guardrails (`src/saddle/guardrails/`):** Layer 1 blocks SSNs, Luhn-validated credit cards, secret tokens, and prompt injections in milliseconds at \$0 LLM cost and enforces hard namespace thresholds (`support` > \$50 HITL / > \$500 block; `eng-ops` production flag toggle HITL) that Layer 2 cannot downgrade.
- **Local AWS Serverless Pipeline (`infra/terraform/` + `lambdas/audit_archiver/`):** Optional `aws/aws-emulator` Docker Compose profile provisioned declaratively via Terraform (`S3`, `Secrets Manager`, `SNS -> SQS (+DLQ) -> Python 3.12 Lambda`, `IAM`, `CloudWatch Logs`), isolated in `src/saddle/infra/aws.py` using `asyncio.to_thread`.
- **Multi-Tenant Security & RBAC (`src/saddle/api/auth.py`):** Optional `AUTH_ENABLED=true` enforces SHA-256 hashed API keys (`X-API-Key` / `Authorization: Bearer`) with `admin`, `reviewer`, and `runner` roles, full `tenant_id` isolation across Postgres/S3/Redis, ingress PII redaction before persistence, SSRF URL validation, `MultiFernet` key rotation, and Redis rate limiting.
- **Declarative Policy Profiles & Signed Webhook Connectors:** Define custom per-namespace rules via `POST /profiles`, register HMAC-SHA256 signed customer tool webhooks via `POST /tools/connectors`, or run Saddle in `execution_mode="advisory"` as a pure governance proxy.
- **Built-in Reviewer Inbox Web UI (`GET /ui`), Python SDK (`saddle.sdk`), & Observability (`/metrics`):** Zero-build dark-mode governance console for approving HITL runs and resolving `409` policy conflicts, typed `AsyncSaddleClient` / `SaddleClient`, Prometheus `/metrics`, and optional OpenTelemetry OTLP tracing.
- **Offline & Live Evaluation Suite (`src/saddle/evals/`):** **56-case** SHA-256 versioned golden dataset across 3 namespaces (`support`, `eng-ops`, `finance`) and multiple tenants covering prompt injection, PII/secret leakage, false-positive/false-negative guards, boundary cases, and adversarial inputs. Reports precision, recall, FPR, FNR, faithfulness, policy compliance, latency, and USD cost—exporting JSON & Markdown scorecards (archived to S3 when enabled). `--mock` validates pipeline plumbing and Layer-1 deterministic guardrails only; real LLM quality is measured via live provider runs (`--provider ollama|openai|anthropic|gemini`) and `.github/workflows/live-evals.yml`.

---

## API Reference

| Method & Path | Description |
| :--- | :--- |
| `GET /health` | Liveness + live PostgreSQL and Redis readiness probe |
| `GET /ui` | Built-in **Reviewer Inbox Web UI** (HITL Approval Queue, Policy Conflict Resolver, Recent Runs) |
| `GET /metrics` | Prometheus exposition metrics (`saddle_http_*`, `saddle_governance_runs_total`, `saddle_llm_tokens_total`) |
| `POST / GET / DELETE /auth/keys` | Manage SHA-256 hashed multi-tenant API keys (`admin`, `reviewer`, `runner`) |
| `POST / GET / DELETE /providers` | Manage Fernet-encrypted BYOK (`openai`, `anthropic`, `gemini`) or `ollama` configs (SSRF-validated) |
| `POST / GET / DELETE /profiles` | Upsert declarative per-namespace Layer-1 rules, risk thresholds, and RPM/budget limits |
| `POST / GET / DELETE /tools/connectors` | Register HMAC-SHA256 signed external HTTP webhook tools |
| `POST /policies/ingest` | Chunk, embed (`pgvector`), archive raw doc to S3 (optional), and run conflict check (`201` or `409 Conflict`) |
| `GET /policies` | List policies filtered by `namespace` and/or `status` |
| `POST /policies/{id}/resolve` | Resolve `conflict_pending` policy via `replace`, `ignore`, or `keep_both` |
| `POST /runs` | Idempotent (`Idempotency-Key`) governance run submission (`execute` or `advisory` mode, `202 Accepted`) |
| `GET /runs` | List governance runs filtered by `namespace` and/or `status` |
| `GET /runs/{id}` | Fetch full run state, metrics, audit events, and human decisions |
| `GET /runs/{id}/stream` | Server-Sent Events stream with `Last-Event-ID` Postgres replay + live Redis Pub/Sub |
| `POST /runs/{id}/decision` | Submit HITL `approve`, `reject`, or `revise` (with feedback + `max_revisions` guard) |

---

## Quickstart

> **Instant Zero-Setup Verification (No Docker, No GPU, \$0):**
> Want to verify the entire codebase in ~3 seconds before pulling any LLM?
> ```bash
> uv sync
> uv run pytest -v
> uv run python -m saddle.evals.run --mock
> ```

### Step 1: Common Setup (All Local Modes)
```bash
# Install dependencies (Python 3.12+ & uv)
uv sync

# Create .env & generate a Fernet master encryption key
cp .env.example .env
uv run python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
# Paste the output into ENCRYPTION_KEY= in .env
```

> **Model sizing note:** The default model is `qwen2.5-coder:14b` (~9–10 GB RAM, best structured-output accuracy). On an 8–16 GB laptop, switch to `DEFAULT_LLM_MODEL=qwen2.5:7b` in `.env` before starting Ollama.

---

### Step 2: Choose How to Run Saddle

#### Option A — Local Dev + Host Ollama *(Recommended on macOS / Apple Silicon)*
Host Ollama uses Apple Silicon Metal GPU acceleration and is much faster than CPU-only Docker.

```bash
# 1. Start PostgreSQL (pgvector) + Redis ONLY (do NOT add --profile ai)
docker compose up -d

# 2. Ensure host Ollama is running and has the default model
ollama pull qwen2.5-coder:14b

# 3. Apply Alembic migrations
uv run alembic upgrade head

# 4. Terminal 1 — FastAPI API
uv run uvicorn saddle.main:app --reload

# 5. Terminal 2 — ARQ Async Worker
uv run arq saddle.worker.WorkerSettings
```

#### Option B — Local Dev + Docker Ollama *(Zero Host Ollama Install)*
The `ai` profile starts `saddle-ollama` **and** runs `saddle-ollama-pull` automatically to download `DEFAULT_LLM_MODEL` (persisted in the `ollama_data` volume so it only downloads once).

```bash
# 1. Stop host Ollama first if it's already listening on port 11434
# 2. Start Postgres + Redis + Ollama (auto-pulls DEFAULT_LLM_MODEL)
docker compose --profile ai up -d
# Watch first-time model download progress:
docker logs -f saddle-ollama-pull

# 3. Apply Alembic migrations & run API/Worker on host (keep OLLAMA_BASE_URL=http://localhost:11434)
uv run alembic upgrade head
uv run uvicorn saddle.main:app --reload   # Terminal 1
uv run arq saddle.worker.WorkerSettings   # Terminal 2
```

> **macOS note:** Docker Desktop on Mac cannot pass through Metal GPU, so `saddle-ollama` runs on CPU inside Docker (slower for 14B models). Use **Option A** on Mac for best speed.

#### Option C — Full Containerized Stack (`--profile app`)
Run API, Worker, Postgres, Redis, and Ollama all in Docker:

```bash
# Point containerized API & Worker at the Docker Ollama service:
#   OLLAMA_BASE_URL=http://ollama:11434
# (Or leave http://host.docker.internal:11434 to use host Ollama instead.)

docker compose --profile app --profile ai up -d --build
docker logs -f saddle-ollama-pull   # wait for first-time model pull
```

| Mode | API / Worker | Ollama | `OLLAMA_BASE_URL` in `.env` |
| :--- | :--- | :--- | :--- |
| **Option A** | Host | Host | `http://localhost:11434` |
| **Option B** | Host | Docker (`--profile ai`) | `http://localhost:11434` |
| **Option C1** | Docker (`--profile app`) | Docker (`--profile ai`) | `http://ollama:11434` |
| **Option C2** | Docker (`--profile app`) | Host | `http://host.docker.internal:11434` |

---

### Step 3: Optional — Bring Your Own Key (BYOK)
Skip Ollama completely by registering an OpenAI, Anthropic, or Gemini config via `POST /providers`. Keys are Fernet-encrypted at rest and never returned in responses:
```bash
curl -X POST http://127.0.0.1:8000/providers \
  -H "Content-Type: application/json" \
  -d '{
    "name": "openai-default",
    "provider": "openai",
    "model": "gpt-4o-mini",
    "api_key": "sk-...",
    "is_default": true
  }'
```

### Step 4: Optional — Local AWS (`aws/aws-emulator`) + Terraform IaC
```bash
docker compose --profile aws up -d
cd infra/terraform/environments/local
terraform init
terraform apply -auto-approve
```
*(The production root at `infra/terraform/` enforces literal `lifecycle { prevent_destroy = true }` and preconditions rejecting `s3_force_destroy = true` or `secret_recovery_window_days = 0`; the local root under `infra/terraform/environments/local/` only targets `localhost`/`127.0.0.1`/`aws-emulator`.)*
Set `AWS_ENABLED=true` and paste the Terraform `sns_topic_arn` output into `.env` to activate S3 policy/eval archival, Secrets Manager fallback, and `SNS -> SQS (+DLQ) -> Lambda -> S3` governance alert archiving.

### Step 5: Open the Reviewer UI, Run the Demo & Offline Evals
```bash
# Open the built-in Reviewer Inbox UI in your browser:
#   http://127.0.0.1:8000/ui

# Run the full interactive demo against the running API + Worker
uv run python scripts/demo.py

# Run the 56-case eval suite in deterministic $0 smoke mode (gates real Layer-1 guardrails only; synthetic LLM stubs)
uv run python -m saddle.evals.run --mock --min-l1-accuracy 1.0

# Run real-model evaluations against your live Ollama or BYOK cloud provider
uv run python -m saddle.evals.run --provider ollama --model qwen2.5-coder:14b --min-accuracy 0.85 --max-fnr 0.15
```

### Python Client SDK Quickstart
```python
import asyncio
from saddle.sdk import AsyncSaddleClient


async def main():
    async with AsyncSaddleClient("http://127.0.0.1:8000", api_key="sdl_...") as client:
        run = await client.create_run(
            "support",
            {"message": "Refund $120 for ORD-1002"},
            idempotency_key="order-1002-refund",
            execution_mode="advisory",
        )
        async for event in client.stream_run(run["id"]):
            print(event["event"], event["data"])


asyncio.run(main())
```

### Step 6: Production Deployment & Documentation
- **Production Compose:** Use [compose.prod.yml](compose.prod.yml) (enforces `AUTH_ENABLED=true`, private DB/Redis network, Redis `--requirepass`, and required secrets).
- **Security & Operations Checklist:** See [docs/operations.md](docs/operations.md) (including `MultiFernet` key rotation & `scripts/load_test.py`).
- **Reliability & SSE Contract:** See [docs/reliability.md](docs/reliability.md) (state transitions, idempotency, ordering, deduplication, and retention).
- **Eval Regression Gate (CI deterministic L1 + Live LLM):**
  ```bash
  uv run python -m saddle.evals.run --mock --min-l1-accuracy 1.0
  ```

---

## Troubleshooting

- **`HTTP 500` on `/policies/ingest` or `model not found`:** If both host Ollama and Docker `saddle-ollama` exist, `saddle-ollama` may own port `11434` with an empty volume. Run `docker stop saddle-ollama` (to use host Ollama) or check `docker logs saddle-ollama-pull` (to confirm the model finished downloading into Docker).
- **Verify which Ollama is answering on `:11434`:** `curl http://localhost:11434/api/tags` — confirm `DEFAULT_LLM_MODEL` appears in the JSON list.
- **Re-run the demo cleanly from scratch:**
  ```bash
  docker exec saddle-postgres psql -U saddle -d saddle -c "TRUNCATE TABLE policy_chunks, policy_documents;"
  uv run python scripts/demo.py
  ```
- **API/Worker in Docker can't reach Ollama:** Check the `OLLAMA_BASE_URL` table in Step 2 (`ollama:11434` for Docker Ollama vs `host.docker.internal:11434` for host Ollama).

---

## Verification & Quality Gates

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -v
```

---

## Repository Layout

```text
saddle/
├── alembic/                   # Async SQLAlchemy migrations (including pgvector HNSW)
├── infra/terraform/           # Declarative AWS IaC (S3, Secrets Manager, SNS, SQS+DLQ, IAM, Lambda, CloudWatch)
├── lambdas/audit_archiver/    # Python 3.12 SQS->S3 Lambda with partial batch failure reporting
├── scripts/demo.py            # Reproducible end-to-end demo runner
├── seed/
│   ├── support/               # Support refund & PII Markdown policy pack
│   ├── eng-ops/               # Eng-Ops feature flag & incident runbook policy pack
│   └── evals/                 # 26-case golden evaluation dataset
├── src/saddle/
│   ├── api/                   # Thin FastAPI routes, DI wiring, domain exception handlers
│   ├── db/                    # Async SQLAlchemy 2.0 engine, session, ORM models
│   ├── evals/                 # Offline eval runner + LLM-as-a-Judge scorecard exporter
│   ├── graph/                 # LangGraph state machine, HITL interrupt(), Postgres checkpointer
│   ├── guardrails/            # Hybrid Layer-1 local (PII/injection/thresholds) & Layer-2 LLM judge
│   ├── infra/                 # Isolated boto3 AWS adapter (S3, Secrets Manager, SNS)
│   ├── llm/                   # PydanticAI multi-provider factory, config resolver, metrics tracker
│   ├── rag/                   # Chunker, PyTorch sentence-transformers embedder, pgvector retriever, conflict detector
│   ├── repositories/          # SQLAlchemy persistence layer
│   ├── schemas/               # Pydantic v2 DTOs
│   ├── services/              # Business rules & SSE streaming service
│   ├── tools/                 # Namespace-scoped support & eng-ops tools (real GitHub httpx client)
│   ├── worker/                # ARQ tasks, job queue, event publisher, LangGraph run executor
│   ├── config.py              # pydantic-settings typed configuration
│   ├── exceptions.py          # Framework-agnostic domain exceptions
│   ├── logging.py             # Structured JSON logging with contextvars run_id & PII redaction
│   └── security.py            # Fernet encryption & secret masking
└── tests/                     # Fast, $0-cost pytest + pytest-asyncio unit & integration test suite
```
