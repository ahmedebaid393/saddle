# Saddle — Production AI Governance & Evaluation Runtime

## Goal Description
Build **Saddle** (`/Users/ahmed.ebid/Documents/projects/saddle`), a standalone, open-source **AI Governance & Guardrails Runtime API** with an automated offline **Evaluation Suite**.

Saddle sits in front of LLM/agent features to enforce company policies, prevent hallucinations, detect conflicting policies/facts on ingestion, gate risky actions behind **Human-in-the-Loop (HITL)** approval, persist crash-safe audit trails (including an event-driven local AWS serverless archive via `aws/aws-emulator` + Terraform), and measure quality systematically across prompt and model changes.

> [!IMPORTANT]
> **Learning-by-Doing Protocol (Strict Rule)**
> - You write **all application code manually** to build Python 3.12+, FastAPI, and AI Engineering muscle memory.
> - Antigravity acts strictly as a **Mentor & Staff-Level Code Reviewer**: guiding one focused step at a time, explaining *what* to build and *why*, and reviewing your code for idiomatic Python, typing, async safety, and architecture—never generating full implementations unless explicitly asked.

---

## Locked Architectural Decisions

| Area | Decision |
| :--- | :--- |
| **Repo & Architecture** | `/Users/ahmed.ebid/Documents/projects/saddle` (`src/saddle/` layout, `uv`, `ruff`) using a **SOLID layered architecture**: `api/routes/` (thin HTTP) → `services/` (business rules + domain exceptions) → `repositories/` (SQLAlchemy) + `schemas/` (Pydantic v2 DTOs) |
| **Multi-Domain Design** | Generic policy-driven engine scoped by `namespace` (`PolicyProfile`), seeded with two demo packs: `support` (refund/PII policies + `lookup_order`, `issue_refund`) and `eng-ops` (release/runbook policies + real `fetch_github_issue`, `toggle_feature_flag`) |
| **LLM Providers (BYOK + Free Local)** | Unified `PydanticAI` model factory supporting **OpenAI, Anthropic, Gemini, and Ollama**. `.env` / Ollama defaults + encrypted per-provider configs stored in Postgres (`POST /providers`, Fernet-encrypted with an app secret, masked in API responses). Optional `ollama` Docker Compose profile (`profiles: [ai]`) + `host.docker.internal` |
| **Durability & Execution** | **FastAPI** API + **ARQ** async worker on **Redis** + **PostgreSQL** (source of truth). Crash-safe via LangGraph Postgres Checkpointer, durable `run_events` table, and race-safe `Idempotency-Key` on `POST /runs` |
| **Streaming** | `GET /runs/{id}/stream` via **SSE**: replays persisted `run_events` from Postgres (with `Last-Event-ID` support) then streams live events from Redis Pub/Sub |
| **Human-in-the-Loop (HITL)** | LangGraph `interrupt()` pauses medium/high-risk or low-grounding runs. `POST /runs/{id}/decision` supports `approve`, `reject`, and `revise` (feeds reviewer feedback back into the draft node with a `max_revisions` guard) |
| **Online Guardrails (Hybrid)** | **Layer 1 (Fast/Local):** deterministic PII regex + hard policy thresholds + PyTorch `sentence-transformers` semantic checks (~20ms, \$0). **Layer 2 (Deep):** `PydanticAI` structured risk & hallucination judge |
| **Policy / Fact Conflict Detection** | **Stateful 2-step resolution:** `POST /policies/ingest` checks active policies in the same `namespace` via `pgvector` similarity + `PydanticAI` structured conflict detector (`no_conflict \| contradiction \| duplicate \| overlap`). Conflicts are saved as `status="conflict_pending"` (inactive in RAG) and return `409 Conflict` with `policy_id` + `conflict_report`. User resolves via `POST /policies/{id}/resolve` (`replace \| ignore \| keep_both`); replaced policies are soft-archived (`status="superseded"`, `superseded_by_id`) for full audit history |
| **Local AWS (`aws/aws-emulator` + Terraform IaC)** | Optional `aws-emulator` Docker Compose profile (`profiles: [aws]`, official open-source Rust [aws/aws-emulator](https://github.com/aws/aws-emulator)) provisioned declaratively via **Terraform** (`infra/terraform/`): **S3** (raw policy docs, immutable audit snapshots, eval reports), **Secrets Manager** (master Fernet encryption key with `.env` fallback), **SNS → SQS (+ Dead-Letter Queue) → Python AWS Lambda** (`lambdas/audit_archiver/`), **IAM** roles, and **CloudWatch Logs**. Isolated in `src/saddle/infra/aws.py` so base dev & CI stay fast without AWS |
| **Offline Evals** | Golden dataset (25–30 cases across `support` & `eng-ops`) + automated eval runner measuring decision accuracy, latency, token cost, and `LLM-as-a-Judge` faithfulness/compliance scores (archived to local AWS S3 when enabled) |
| **README & Demo Video** | Expressive, architecture-first `README.md` + reproducible `scripts/demo.py` and a **60–90s end-to-end demo video** (`.mp4` + `.gif` preview embedded at the top of `README.md`) |

---

## System Architecture

```mermaid
flowchart LR
    Client["Client / Reviewer"] -->|"POST /runs (Idempotency-Key)\nPOST /runs/{id}/decision\nGET /runs/{id}/stream (SSE)\nPOST /policies/ingest & /resolve"| API["FastAPI API\n(routes -> services -> repos)"]
    API -->|"Persist state & replay events"| PG[("PostgreSQL\n+ pgvector\n+ LangGraph Checkpoints")]
    API -->|"Enqueue job / Subscribe SSE"| Redis[("Redis\nARQ Queue + Pub/Sub")]
    Redis -->|"Dequeue run / resume job"| Worker["ARQ Async Worker"]
    Worker -->|"Load checkpoints & policies\nWrite run_events & audit log"| PG
    Worker -->|"Publish live step events"| Redis
    Worker -->|"Embeddings & L1 similarity"| LocalML["PyTorch\nsentence-transformers"]
    Worker -->|"Structured generation & L2 judge"| LLM["PydanticAI Model Factory\n(OpenAI / Anthropic / Gemini / Ollama)"]
    API & Worker -->|"Policy docs / Eval reports (S3)\nMaster key (Secrets Manager)\nHITL & Block alerts (SNS)"| AWSEmulator["aws/aws-emulator (Terraform IaC)\nS3 · Secrets Manager · SNS -> SQS/DLQ -> Lambda -> CloudWatch"]
```

### LangGraph Governance State Machine

```mermaid
flowchart TD
    Start(["Start / Resume"]) --> L1["Input Guardrails (L1)\nPII regex + Injection similarity"]
    L1 -->|"Severe violation"| Block["Block, Audit Log & SNS Alert"]
    L1 -->|"Safe"| RAG["Policy RAG Retrieval\npgvector (active policies) + sentence-transformers"]
    RAG --> Draft["Structured Draft & Tool Proposal\n(PydanticAI + namespace tools)"]
    Draft --> Eval["Output & Risk Evaluator\nL1 rules/grounding + L2 PydanticAI Judge"]
    Eval -->|"Low risk & grounded"| Allow["Execute Safe Tool / Allow & Finalize"]
    Eval -->|"Policy violation"| Block
    Eval -->|"Medium/High risk or low grounding"| HITL["interrupt(): Waiting for Human + SNS Alert\n(POST /runs/{id}/decision)"]
    HITL -->|"approve"| Allow
    HITL -->|"reject"| Block
    HITL -->|"revise (if revisions < max)"| Draft
    Allow --> End(["Completed"])
    Block --> End
```

---

## Proposed Project Structure & Core Entities

### Repository Layout (`/Users/ahmed.ebid/Documents/projects/saddle`)
- `pyproject.toml` — `uv` dependencies, `ruff` & `pytest` configuration
- `compose.yml` — `postgres` (`pgvector/pgvector:pg17`), `redis`, optional `ollama` (`profiles: [ai]`), optional `aws-emulator` (`profiles: [aws]`), and later `api` + `worker`
- `.env.example` — config template (DB, Redis, app encryption secret, AWS emulator toggle/endpoint, default LLM provider/Ollama)
- `alembic/` — async SQLAlchemy migrations
- `infra/terraform/` — Terraform IaC provisioning local AWS resources on `aws/aws-emulator` (`S3`, `Secrets Manager`, `SNS`, `SQS + DLQ`, `IAM`, `Lambda`, `CloudWatch`)
- `lambdas/audit_archiver/` — Python AWS Lambda triggered by SQS to archive governance alerts to S3 and log to CloudWatch
- `seed/` — sample policy Markdown docs (`support/`, `eng-ops/`) and golden eval dataset (`evals/golden_dataset.json`)
- `scripts/demo.py` — reproducible end-to-end demo script used to record the 60–90s demo video
- `src/saddle/`
  - `config.py` — `pydantic-settings` configuration
  - `security.py` — symmetric key encryption (`cryptography.Fernet`) + key masking helpers
  - `exceptions.py` — framework-agnostic domain exceptions (`SaddleError`, `NotFoundError`, `ConflictError`)
  - `db/` — async engine/session (`SQLAlchemy 2.0`), declarative `Base`, ORM models
  - `schemas/` — Pydantic v2 request/response DTOs (`health`, `providers`, `runs`, `policies`)
  - `repositories/` — SQLAlchemy persistence layer (`providers`, `runs`, `policies`)
  - `services/` — business rules & use cases (`health`, `providers`, `runs`, `policies`)
  - `api/` — thin HTTP layer (`router.py`, `dependencies.py`, `exception_handlers.py`, `routes/`)
  - `infra/` — external infrastructure adapters (`aws.py` for `aws/aws-emulator`/AWS S3, Secrets Manager, SNS via `boto3`)
  - `llm/` — `PydanticAI` multi-provider model factory (OpenAI, Anthropic, Gemini, Ollama) + token/cost tracker
  - `rag/` — PyTorch `sentence-transformers` embedder, chunker, `pgvector` retriever, and policy conflict detector
  - `guardrails/` — Layer 1 (PII, injection similarity, policy thresholds) & Layer 2 (PydanticAI faithfulness/risk judge)
  - `tools/` — namespace-scoped tool registry (`support` tools + `eng-ops` tools including GitHub API client)
  - `graph/` — LangGraph state schema, nodes, conditional edges, Postgres Checkpointer setup
  - `worker/` — ARQ worker tasks, crash-recovery/resume handler, event publisher
  - `evals/` — offline eval runner + `LLM-as-a-Judge` scorer + report exporter (local + S3)
- `tests/` — `pytest` + `pytest-asyncio` unit & integration tests (all LLM & AWS calls mocked)
- `.github/workflows/ci.yml` — `ruff` lint/format check + `pytest`

### Core PostgreSQL Tables
1. `provider_configs` — `id`, `name`, `provider`, `model`, `base_url`, `encrypted_api_key`, `is_default`, timestamps
2. `policy_documents` & `policy_chunks` — `namespace`, `title`, `content`, `metadata`, `status` (`active | conflict_pending | superseded | rejected`), `superseded_by_id` (nullable self-FK), `conflict_report` (`JSONB`), `s3_key` (nullable), `embedding vector(384)` (`pgvector` HNSW/IVFFlat index)
3. `governance_runs` — `id`, `idempotency_key` (unique), `namespace`, `provider_config_id`, `input_payload`, `status` (`queued | running | waiting_approval | completed | blocked | failed`), `verdict`, `risk_score`, `revision_count`, `final_output`, `token_usage`, `estimated_cost_usd`, `latency_ms`, timestamps
4. `run_events` — `id` (monotonic sequence for SSE `Last-Event-ID`), `run_id`, `event_type`, `node_name`, `payload`, `created_at`
5. `human_decisions` — `id`, `run_id`, `reviewer`, `action` (`approve | reject | revise`), `feedback`, `created_at`
6. *LangGraph Checkpointer tables* — managed by LangGraph's async Postgres checkpointer for node-level crash recovery & `interrupt()` state

### Core API Endpoints
- `GET /health` — liveness + DB/Redis readiness check
- `POST /providers`, `GET /providers`, `DELETE /providers/{id}` — manage encrypted BYOK/Ollama configs (raw keys never returned)
- `POST /policies/ingest` — archive raw doc (S3 when enabled), run semantic + LLM conflict check against active namespace policies; returns `201 Created` (active) or `409 Conflict` (`conflict_pending` with `policy_id` + `conflict_report`)
- `POST /policies/{id}/resolve` — resolve a `conflict_pending` policy via `replace` (soft-archives old policy), `ignore` (`rejected`), or `keep_both` (`active`)
- `POST /runs` — idempotent run creation (`Idempotency-Key`), returns `202 Accepted` with `run_id`
- `GET /runs/{id}` — fetch full run state, audit summary, metrics, and pending approval details
- `GET /runs/{id}/stream` — SSE stream (replays persisted `run_events` + live Redis Pub/Sub updates)
- `POST /runs/{id}/decision` — submit `approve`, `reject`, or `revise` + feedback to resume a paused run

---

## Execution Roadmap (4 Phases — Mentored Step-by-Step)

### Phase 1: Modern Python, FastAPI, Postgres & Encrypted BYOK Foundation — ✅ Completed
1. ✅ Initialize `/Users/ahmed.ebid/Documents/projects/saddle` with `uv`, configure `ruff`, `src/saddle/` layout, `pydantic-settings` (`config.py`), and `GET /health`.
2. ✅ Set up `compose.yml` (`pgvector` Postgres + Redis + optional `ollama` profile), async `SQLAlchemy 2.0` engine/session, `Alembic`, and live DB/Redis readiness probe.
3. ✅ Implement `security.py` (Fernet encryption + key masking) and `provider_configs` CRUD endpoints (`POST / GET / DELETE /providers`).
4. ✅ Build `governance_runs` & `run_events` models, race-safe idempotent `POST /runs` (`Idempotency-Key`), `GET /runs/{id}`, and refactor into SOLID layered architecture (`api/routes`, `schemas`, `services`, `repositories`, `exceptions`).

### Phase 2: ARQ Worker, LangGraph State Machine, PydanticAI, HITL & Local AWS (`aws/aws-emulator`)
5. Build the `PydanticAI` multi-provider model factory (OpenAI, Anthropic, Gemini, Ollama) with token/latency tracking and `.env`/DB config resolution.
6. Set up the **ARQ** async worker (`worker/`) consuming queued runs from Redis and updating durable state in Postgres.
7. Implement the **LangGraph** workflow (`Intake -> Draft -> Risk Judge -> Route`) backed by LangGraph's async Postgres Checkpointer so crashed runs resume from the last completed node.
8. Add namespace-scoped agent tools (`lookup_order`, `issue_refund` for `support`; real `fetch_github_issue` via `httpx` + `toggle_feature_flag` for `eng-ops`).
9. Add the **Human-in-the-Loop** `interrupt()` gate and `POST /runs/{id}/decision` (`approve`, `reject`, `revise` with `max_revisions` cap).
10. Add **`aws/aws-emulator` + Terraform IaC**: `aws-emulator` service in `compose.yml` (`profiles: [aws]`), `infra/terraform/` provisioning `S3`, `Secrets Manager`, `SNS -> SQS (+DLQ) -> Python Lambda` (`lambdas/audit_archiver/`), `IAM`, and `CloudWatch Logs`, plus `src/saddle/infra/aws.py` (`boto3` adapter for Secrets Manager fallback + SNS alerts on `waiting_approval` / `blocked`).

### Phase 3: SSE Streaming, Local PyTorch RAG, Policy Conflict Resolution & Hybrid Guardrails
11. Implement `GET /runs/{id}/stream` (SSE) combining durable Postgres `run_events` replay (`Last-Event-ID`) with live Redis Pub/Sub events.
12. Enable `pgvector`, build local `sentence-transformers` (PyTorch) embedding + chunking pipeline (`POST /policies/ingest` + S3 raw doc archival), implement **Stateful 2-Step Policy/Fact Conflict Detection & Resolution** (`POST /policies/{id}/resolve` with `replace | ignore | keep_both`), and seed the `support` and `eng-ops` policy docs.
13. Implement **Hybrid Guardrails**: Layer 1 fast local PII regex + prompt-injection semantic similarity + hard business thresholds, feeding into Layer 2 `PydanticAI` hallucination/groundedness & risk judge.

### Phase 4: Testing, Offline Evals, Observability, Demo Video & Packaging
14. Write unit & async API/worker/graph integration tests with `pytest`, `pytest-asyncio`, and `httpx` (all LLM & AWS calls mocked so CI runs fast and free).
15. Add structured JSON logging (with `run_id` correlation), per-run token/cost/latency metrics, and crash-recovery idempotency tests.
16. Create the golden dataset (25–30 test cases) and offline **Eval Runner** (`LLM-as-a-Judge` faithfulness/compliance rubric + deterministic decision accuracy + Markdown/JSON scorecard archived to S3 when enabled).
17. Finalize multi-service `compose.yml`, add `.github/workflows/ci.yml` (`ruff` + `pytest`), rewrite an expressive, visual `README.md` (with BYOK, Ollama, and `aws/aws-emulator` quickstarts), and build `scripts/demo.py` + record a **60–90s end-to-end demo video** (`.mp4` + `.gif` preview embedded at the top of `README.md`).

---

## Verification Plan

### Automated Verification (Run at Each Phase & in CI)
- Lint & format check: `uv run ruff check . && uv run ruff format --check .`
- Unit & integration test suite (mocked LLMs & AWS, \$0 cost): `uv run pytest -v`
- Database migrations check: `uv run alembic upgrade head`

### End-to-End & Resilience Verification
- **Idempotency & Crash Recovery:** Send duplicate `POST /runs` with the same `Idempotency-Key` (verify single run created); kill the ARQ worker mid-run and restart it to confirm resumption from the Postgres checkpoint without lost events.
- **HITL Flow:** Submit a high-value refund (`support`) or prod flag toggle (`eng-ops`), verify SSE pauses at `waiting_approval`, test `revise` (cycles back with feedback) and `approve`/`reject`.
- **Policy Conflict Detection & Resolution:** Ingest a conflicting rule (e.g., refund limit \$100 vs existing \$50), verify `409 Conflict` with `conflict_pending`, and test `POST /policies/{id}/resolve` with `replace` (old policy becomes `superseded`), `ignore` (`rejected`), and `keep_both` (`active`).
- **Local AWS (`aws/aws-emulator`) + Terraform Pipeline:** Run `docker compose --profile aws up -d` and `terraform apply` in `infra/terraform/`, trigger a blocked/HITL run, and verify the full `SNS -> SQS -> Lambda -> S3 + CloudWatch Logs` audit flow locally.
- **Guardrails & Local Ollama:** Verify Layer 1 blocks PII/prompt-injection in milliseconds without calling an LLM, and verify full end-to-end execution using the free local `ollama` Docker Compose profile.
- **Offline Eval Suite & Demo:** Run `uv run python -m saddle.evals.run` against the golden dataset, inspect the generated scorecard, and verify `scripts/demo.py` + embedded demo preview in `README.md`.
