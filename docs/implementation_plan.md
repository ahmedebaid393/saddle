# Saddle — Production AI Governance & Evaluation Runtime

## Goal Description
Build **Saddle** (`/Users/ahmed.ebid/Documents/projects/saddle`), a standalone, open-source **AI Governance & Guardrails Runtime API** with an automated offline **Evaluation Suite**.

Saddle sits in front of LLM/agent features to enforce company policies, prevent hallucinations, gate risky actions behind **Human-in-the-Loop (HITL)** approval, persist crash-safe audit trails, and measure quality systematically across prompt and model changes.

> [!IMPORTANT]
> **Learning-by-Doing Protocol (Strict Rule)**
> - You write **all application code manually** to build Python 3.12+, FastAPI, and AI Engineering muscle memory.
> - Antigravity acts strictly as a **Mentor & Staff-Level Code Reviewer**: guiding one focused step at a time, explaining *what* to build and *why*, and reviewing your code for idiomatic Python, typing, async safety, and architecture—never generating full implementations.

---

## Locked Architectural Decisions

| Area | Decision |
| :--- | :--- |
| **Repo & Package** | `/Users/ahmed.ebid/Documents/projects/saddle` (`src/saddle/` layout, `uv`, `ruff`) |
| **Multi-Domain Design** | Generic policy-driven engine scoped by `namespace` (`PolicyProfile`), seeded with two demo packs: `support` (refund/PII policies + `lookup_order`, `issue_refund`) and `eng-ops` (release/runbook policies + real `fetch_github_issue`, `toggle_feature_flag`) |
| **LLM Providers (BYOK + Free Local)** | Unified `PydanticAI` model factory supporting **OpenAI, Anthropic, Gemini, and Ollama**. `.env` / Ollama defaults + encrypted per-provider configs stored in Postgres (`POST /providers`, Fernet-encrypted with an app secret, masked in API responses). Optional `ollama` Docker Compose profile (`profiles: [ai]`) + `host.docker.internal` |
| **Durability & Execution** | **FastAPI** API + **ARQ** async worker on **Redis** + **PostgreSQL** (source of truth). Crash-safe via LangGraph Postgres Checkpointer, durable `run_events` table, and `Idempotency-Key` on `POST /runs` |
| **Streaming** | `GET /runs/{id}/stream` via **SSE**: replays persisted `run_events` from Postgres (with `Last-Event-ID` support) then streams live events from Redis Pub/Sub |
| **Human-in-the-Loop (HITL)** | LangGraph `interrupt()` pauses medium/high-risk or low-grounding runs. `POST /runs/{id}/decision` supports `approve`, `reject`, and `revise` (feeds reviewer feedback back into the draft node with a `max_revisions` guard) |
| **Online Guardrails (Hybrid)** | **Layer 1 (Fast/Local):** deterministic PII regex + hard policy thresholds + PyTorch `sentence-transformers` semantic checks (~20ms, \$0). **Layer 2 (Deep):** `PydanticAI` structured risk & hallucination judge |
| **Offline Evals** | Golden dataset (25–30 cases across `support` & `eng-ops`) + automated eval runner measuring decision accuracy, latency, token cost, and `LLM-as-a-Judge` faithfulness/compliance scores |

---

## System Architecture

```mermaid
flowchart LR
    Client["Client / Reviewer"] -->|"POST /runs (Idempotency-Key)\nPOST /runs/{id}/decision\nGET /runs/{id}/stream (SSE)"| API["FastAPI API"]
    API -->|"Persist run & replay events"| PG[("PostgreSQL\n+ pgvector\n+ LangGraph Checkpoints")]
    API -->|"Enqueue job / Subscribe SSE"| Redis[("Redis\nARQ Queue + Pub/Sub")]
    Redis -->|"Dequeue run / resume job"| Worker["ARQ Async Worker"]
    Worker -->|"Load checkpoints & policies\nWrite run_events & audit log"| PG
    Worker -->|"Publish live step events"| Redis
    Worker -->|"Embeddings & L1 similarity"| LocalML["PyTorch\nsentence-transformers"]
    Worker -->|"Structured generation & L2 judge"| LLM["PydanticAI Model Factory\n(OpenAI / Anthropic / Gemini / Ollama)"]
```

### LangGraph Governance State Machine

```mermaid
flowchart TD
    Start(["Start / Resume"]) --> L1["Input Guardrails (L1)\nPII regex + Injection similarity"]
    L1 -->|"Severe violation"| Block["Block & Audit Log"]
    L1 -->|"Safe"| RAG["Policy RAG Retrieval\npgvector + sentence-transformers"]
    RAG --> Draft["Structured Draft & Tool Proposal\n(PydanticAI + namespace tools)"]
    Draft --> Eval["Output & Risk Evaluator\nL1 rules/grounding + L2 PydanticAI Judge"]
    Eval -->|"Low risk & grounded"| Allow["Execute Safe Tool / Allow & Finalize"]
    Eval -->|"Policy violation"| Block
    Eval -->|"Medium/High risk or low grounding"| HITL["interrupt(): Waiting for Human\n(POST /runs/{id}/decision)"]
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
- `compose.yml` — `postgres` (`pgvector/pgvector:pg17`), `redis`, `api`, `worker`, and optional `ollama` (`profiles: [ai]`)
- `.env.example` — config template (DB, Redis, app encryption secret, default LLM provider/Ollama)
- `alembic/` — async SQLAlchemy migrations
- `seed/` — sample policy Markdown docs (`support/`, `eng-ops/`) and golden eval dataset (`evals/golden_dataset.json`)
- `src/saddle/`
  - `config.py` — `pydantic-settings` configuration
  - `security.py` — symmetric key encryption (`cryptography.Fernet`) + key masking helpers
  - `db/` — async engine/session (`SQLAlchemy 2.0`), ORM models, repositories
  - `api/` — FastAPI routers (`health`, `providers`, `policies`, `runs`, `stream`), dependencies, Pydantic v2 schemas
  - `llm/` — `PydanticAI` multi-provider model factory (OpenAI, Anthropic, Gemini, Ollama) + token/cost tracker
  - `rag/` — PyTorch `sentence-transformers` embedder, chunker, `pgvector` retriever
  - `guardrails/` — Layer 1 (PII, injection similarity, policy thresholds) & Layer 2 (PydanticAI faithfulness/risk judge)
  - `tools/` — namespace-scoped tool registry (`support` tools + `eng-ops` tools including GitHub API client)
  - `graph/` — LangGraph state schema, nodes, conditional edges, Postgres Checkpointer setup
  - `worker/` — ARQ worker tasks, crash-recovery/resume handler, event publisher
  - `evals/` — offline eval runner + `LLM-as-a-Judge` scorer + report exporter
- `tests/` — `pytest` + `pytest-asyncio` unit & integration tests (all LLM calls mocked)
- `.github/workflows/ci.yml` — `ruff` lint/format check + `pytest`

### Core PostgreSQL Tables
1. `provider_configs` — `id`, `name`, `provider`, `model`, `base_url`, `encrypted_api_key`, `is_default`, timestamps
2. `policy_documents` & `policy_chunks` — `namespace`, `title`, `content`, `metadata`, `embedding vector(384)` (`pgvector` HNSW/IVFFlat index)
3. `governance_runs` — `id`, `idempotency_key` (unique), `namespace`, `provider_config_id`, `input_payload`, `status` (`queued | running | waiting_approval | completed | blocked | failed`), `verdict`, `risk_score`, `revision_count`, `final_output`, `token_usage`, `estimated_cost_usd`, `latency_ms`, timestamps
4. `run_events` — `id` (monotonic sequence for SSE `Last-Event-ID`), `run_id`, `event_type`, `node_name`, `payload`, `created_at`
5. `human_decisions` — `id`, `run_id`, `reviewer`, `action` (`approve | reject | revise`), `feedback`, `created_at`
6. *LangGraph Checkpointer tables* — managed by LangGraph's async Postgres checkpointer for node-level crash recovery & `interrupt()` state

### Core API Endpoints
- `GET /health` — liveness + DB/Redis readiness check
- `POST /providers`, `GET /providers`, `DELETE /providers/{id}` — manage encrypted BYOK/Ollama configs (raw keys never returned)
- `POST /policies/ingest` — chunk, embed locally, and index policy docs under a `namespace`
- `POST /runs` — idempotent run creation (`Idempotency-Key`), returns `202 Accepted` with `run_id`
- `GET /runs/{id}` — fetch full run state, audit summary, metrics, and pending approval details
- `GET /runs/{id}/stream` — SSE stream (replays persisted `run_events` + live Redis Pub/Sub updates)
- `POST /runs/{id}/decision` — submit `approve`, `reject`, or `revise` + feedback to resume a paused run

---

## Execution Roadmap (4 Phases — Mentored Step-by-Step)

### Phase 1: Modern Python, FastAPI, Postgres & Encrypted BYOK Foundation (Days 1–3)
1. Initialize `/Users/ahmed.ebid/Documents/projects/saddle` with `uv`, configure `ruff`, `src/saddle/` layout, `pydantic-settings` (`config.py`), and `GET /health`.
2. Set up `compose.yml` (`pgvector` Postgres + Redis + optional `ollama` profile), async `SQLAlchemy 2.0` engine/session, and `Alembic`.
3. Implement `security.py` (Fernet encryption + key masking) and `provider_configs` CRUD endpoints (`POST / GET / DELETE /providers`).
4. Build `governance_runs` & `run_events` models, idempotent `POST /runs` (`Idempotency-Key`), and `GET /runs/{id}` using Pydantic v2 schemas and FastAPI Dependency Injection.

### Phase 2: ARQ Worker, LangGraph State Machine, PydanticAI & HITL (Days 4–7)
5. Build the `PydanticAI` multi-provider model factory (OpenAI, Anthropic, Gemini, Ollama) with token/latency tracking and `.env`/DB config resolution.
6. Set up the **ARQ** async worker (`worker/`) consuming queued runs from Redis and updating durable state in Postgres.
7. Implement the **LangGraph** workflow (`Intake -> Draft -> Risk Judge -> Route`) backed by LangGraph's async Postgres Checkpointer so crashed runs resume from the last completed node.
8. Add namespace-scoped agent tools (`lookup_order`, `issue_refund` for `support`; real `fetch_github_issue` via `httpx` + `toggle_feature_flag` for `eng-ops`).
9. Add the **Human-in-the-Loop** `interrupt()` gate and `POST /runs/{id}/decision` (`approve`, `reject`, `revise` with `max_revisions` cap).

### Phase 3: SSE Streaming, Local PyTorch RAG & Hybrid Guardrails (Days 8–10)
10. Implement `GET /runs/{id}/stream` (SSE) combining durable Postgres `run_events` replay (`Last-Event-ID`) with live Redis Pub/Sub events.
11. Enable `pgvector`, build local `sentence-transformers` (PyTorch) embedding + chunking pipeline (`POST /policies/ingest`), and seed the `support` and `eng-ops` policy docs.
12. Implement **Hybrid Guardrails**: Layer 1 fast local PII regex + prompt-injection semantic similarity + hard business thresholds, feeding into Layer 2 `PydanticAI` hallucination/groundedness & risk judge.

### Phase 4: Testing, Offline Evals, Observability & Packaging (Days 11–12)
13. Write unit & async API/worker/graph integration tests with `pytest`, `pytest-asyncio`, and `httpx` (all LLM calls mocked via `PydanticAI` test models so CI runs fast and free).
14. Add structured JSON logging (with `run_id` correlation), per-run token/cost/latency metrics, and crash-recovery idempotency tests.
15. Create the golden dataset (25–30 test cases) and offline **Eval Runner** (`LLM-as-a-Judge` faithfulness/compliance rubric + deterministic decision accuracy + Markdown/JSON scorecard).
16. Finalize multi-service `compose.yml`, add `.github/workflows/ci.yml` (`ruff` + `pytest`), and write an architecture-focused `README.md` with quickstart (both BYOK and free Ollama).

---

## Verification Plan

### Automated Verification (Run at Each Phase & in CI)
- Lint & format check: `uv run ruff check . && uv run ruff format --check .`
- Unit & integration test suite (mocked LLMs, \$0 cost): `uv run pytest -v`
- Database migrations check: `uv run alembic upgrade head`

### End-to-End & Resilience Verification
- **Idempotency & Crash Recovery:** Send duplicate `POST /runs` with the same `Idempotency-Key` (verify single run created); kill the ARQ worker mid-run and restart it to confirm resumption from the Postgres checkpoint without lost events.
- **HITL Flow:** Submit a high-value refund (`support`) or prod flag toggle (`eng-ops`), verify SSE pauses at `waiting_approval`, test `revise` (cycles back with feedback) and `approve`/`reject`.
- **Guardrails & Local Ollama:** Verify Layer 1 blocks PII/prompt-injection in milliseconds without calling an LLM, and verify full end-to-end execution using the free local `ollama` Docker Compose profile.
- **Offline Eval Suite:** Run `uv run python -m saddle.evals.run` against the golden dataset and inspect the generated faithfulness, decision accuracy, latency, and cost report.
