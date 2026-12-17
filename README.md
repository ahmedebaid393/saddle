# Saddle

**Saddle** is an open-source **AI Governance & Evaluation Runtime API** built with Python 3.12+ and FastAPI. It sits in front of LLM and agent workflows to enforce company policies, prevent hallucinations, gate risky actions behind **Human-in-the-Loop (HITL)** approval, persist crash-safe audit trails, and measure quality systematically with an offline evaluation suite.

---

## Planned Architecture & Capabilities

- **Policy-Driven & Multi-Domain:** Generic runtime scoped by `namespace` (`PolicyProfile`), designed to ship with two seed packs:
  - `support` — refund/PII policies with `lookup_order` and `issue_refund` tools
  - `eng-ops` — release/runbook policies with `fetch_github_issue` and `toggle_feature_flag` tools
- **BYOK + Free Local LLM Support:** Unified `PydanticAI` model factory supporting OpenAI, Anthropic, Gemini, and local Ollama (including encrypted per-provider API key storage in PostgreSQL).
- **Hybrid Online Guardrails:**
  - **Layer 1 (Fast/Local):** Deterministic PII regex, hard policy thresholds, and local PyTorch `sentence-transformers` semantic checks.
  - **Layer 2 (Deep):** `PydanticAI` structured risk and hallucination/groundedness judge.
- **Durable Execution & HITL:** FastAPI + ARQ async worker on Redis + PostgreSQL (`pgvector`), backed by LangGraph's async Postgres Checkpointer and `interrupt()` for `approve`, `reject`, and `revise` human decisions.
- **Live Streaming & Audit Trail:** `GET /runs/{id}/stream` (SSE) replaying persisted `run_events` (`Last-Event-ID`) followed by live updates over Redis Pub/Sub.
- **Offline Evaluation Suite:** Golden dataset across `support` and `eng-ops` measuring decision accuracy, latency, token cost, and `LLM-as-a-Judge` faithfulness/compliance scores.

> For the full architecture, database schema, API contracts, and 4-phase roadmap, see [docs/implementation_plan.md](docs/implementation_plan.md).

---

## Tech Stack

- **Runtime & API:** Python 3.12+, `uv`, `FastAPI`, `Pydantic v2`, `pydantic-settings`, `SSE`
- **Persistence & Queue:** Async `SQLAlchemy 2.0`, `Alembic`, `PostgreSQL` + `pgvector`, `Redis` + `ARQ`
- **AI & Orchestration:** `LangGraph` (Postgres Checkpointer + `interrupt()`), `PydanticAI`, `sentence-transformers` (PyTorch)
- **Quality & CI:** `ruff`, `pytest`, `pytest-asyncio`, `httpx`, Docker Compose, GitHub Actions

---

## Current Repository Structure

```text
saddle/
├── docs/
│   └── implementation_plan.md   # Full architecture & 4-phase roadmap
├── src/
│   └── saddle/
│       ├── __init__.py
│       └── config.py            # Typed pydantic-settings configuration + get_settings()
├── .env.example                 # Environment variable template
├── .python-version              # Python 3.12
└── pyproject.toml               # uv dependencies & ruff configuration
```

---

## Local Setup (Current)

1. **Install dependencies:**
   ```bash
   uv sync
   ```
2. **Create your local environment file:**
   ```bash
   cp .env.example .env
   ```
3. **Verify configuration & linting:**
   ```bash
   uv run python -c "from saddle.config import get_settings; print(get_settings())"
   uv run ruff check . && uv run ruff format --check .
   ```

---

## Implementation Roadmap

- **Phase 1:** Project foundation (`uv`, `ruff`, `pydantic-settings`), FastAPI `/health`, Docker Compose (`pgvector` Postgres + Redis), async SQLAlchemy + Alembic, encrypted provider configs, and idempotent `POST /runs`. *(In progress)*
- **Phase 2:** `PydanticAI` multi-provider factory, ARQ worker, LangGraph workflow with Postgres Checkpointer, namespace tools, and HITL `interrupt()` + `POST /runs/{id}/decision`.
- **Phase 3:** SSE streaming (`run_events` replay + Redis Pub/Sub), `pgvector` + `sentence-transformers` policy RAG, and Hybrid Guardrails (L1 + L2).
- **Phase 4:** Mocked `pytest` integration suite, structured JSON logging & metrics, offline `LLM-as-a-Judge` eval runner, and GitHub Actions CI.
