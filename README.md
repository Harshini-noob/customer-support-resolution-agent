# ResolveAI

**Production-style, evidence-backed AI customer-support resolution platform.**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-0.3+-1C3C3C)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL_16-pgvector-4169E1?logo=postgresql&logoColor=white)
![React](https://img.shields.io/badge/React_19-TypeScript-61DAFB?logo=react&logoColor=black)

ResolveAI is a full-stack multi-agent platform that **investigates** customer support requests, **retrieves** company policies via `pgvector` RAG, **proposes** structured resolutions, **gates** risky actions behind human approval, and **executes & reconciles** refunds through idempotent workflows.

> **Core Principle:** **LLMs interpret and propose; deterministic services validate and enforce; authorized workflows execute.**

---

## Why ResolveAI? (The Engineering Problem)

Standard LLM chatbots fail on real operational support workflows because they:
- **Hallucinate policy rules** and miscalculate return windows or refund balances.
- **Lack financial safety**, risking duplicate refunds or unapproved mutations.
- **Have no auditability**, making it impossible to trace why an action was approved, executed, or reconciled.

ResolveAI solves this by separating **probabilistic LLM reasoning** from **deterministic business rules, human-in-the-loop approvals, and ACID ledger reconciliation**.

---

## Architecture & Workflow

```mermaid
flowchart LR
    A[Customer Portal] --> B[Investigation Agent]
    B --> C[Policy Agent + pgvector]
    C --> D[Resolution Agent]
    D --> E[Deterministic Risk Assessment]
    E -->|MEDIUM / HIGH| F[Human Reviewer Approval]
    E -->|LOW| G[Idempotent Execution]
    F -->|Approved| G
    G --> H[Outcome Verification]
    H -->|Confirmed| I[PostgreSQL Ledger Reconciliation]
```

### Specialist Agents & Hybrid Fast Paths
| Agent | Role & Deterministic Controls |
| :--- | :--- |
| **Investigation Agent** | Bounded tool-calling agent (`max_rounds=4`, `max_tool_calls=6`) that inspects customer-scoped orders, delivery timestamps, returns, and payments. |
| **Policy Agent** | Retrieves published policy chunks via **`nomic-embed-text` (`768` dims) + `pgvector`**, evaluates `POL-RET-001` & `POL-REF-001` deterministically when trusted context is complete (**`0` LLM calls**), and strictly validates verbatim citations. |
| **Resolution Agent** | Produces proposal-only `ResolutionProposal` records (`approved=False`, `executed=False`), using a **deterministic refund fast path (`~0.14s`, `0` LLM calls)** for eligible refunds and structured LLM output for ambiguous/clarification cases. |

---

## Key Engineering Highlights

- **Financial & Transaction Safety:** Integer minor-unit math (`RefundCalculationService`), FIFO payment allocation, **`SELECT ... FOR UPDATE`** row locks, canonical **SHA-256 proposal fingerprints**, deterministic idempotency keys, and durable `RefundTransaction` ledger reconciliation.
- **Risk-Based Human-in-the-Loop:** Deterministic `RiskAssessmentService` (**`LOW` / `MEDIUM` / `HIGH`**) routes `MEDIUM`/`HIGH` refunds (`> 50,000` minor units) to `HumanApprovalService` with separation-of-duties and single-use `ExecutionAuthorization`.
- **LangGraph Checkpointing & Human-Readable References:** Stateful graph backed by `AsyncSqliteSaver` for interrupt/resume, paired with concurrency-safe sequential references (**`WF-000001`**, **`WF-000002`**) mapped to internal UUID `thread_id`s.
- **Role-Based Auth & Responsive Web UI:** JWT authentication (`HS256`, `Argon2`) with strict Customer vs. Reviewer route isolation, responsive `DataTable` / `AppShell` components verified at **`1440×900`**, **`768×1024`**, and **`390×844`**, and full audit timelines.
- **Observability:** Append-only **`AuditEvent`** table, OpenTelemetry tracing, Prometheus `/metrics`, and Grafana dashboards.

---

## Verified Metrics & Live Results

| Check / Benchmark | Scope | Verified Result |
| :--- | :--- | :--- |
| **Backend Test Suite** | Full `pytest -q` (isolated `resolveai_test` DB) | **`381 passed, 0 failed`** |
| **Frontend Test Suite** | `vitest run` + `tsc --noEmit` + Vite build | **`10` test files, `38` tests passed** |
| **Security & Safety Suite** | `tests/safety/` (`32` modeled threats) | **`14 / 14` P0/P1/P2 tests passed** |
| **E2E Workflow Evaluation** | `30` synthetic scenarios (`EVAL-001`–`EVAL-030`) | **`29` passed, `1` partial*, `0` failed, `0` critical violations** |
| **RAG Retrieval Evaluation** | `32` queries on `12` policy chunks (`k=5`, distance `0.85`) | **R@5 `0.958`**, **MRR `0.946`**, **HR@5 `1.000`**, **NDCG@5 `0.930`** |
| **Live E2E Refund (Simulated)** | Eligible Order (`₹750.00` / `75000` minor units) | **`60.7s`** end-to-end; Policy **`6.47s` (`0` LLM)**, Resolution **`0.14s` (`0` LLM)**, **`8` audit events** |
| **Live Ineligible Fast Path** | Order with active `received` return | Policy **`4.10s` (`0` LLM calls)** -> safe `INELIGIBLE` / `needs_information`, **no refund authorized** |

*\*`EVAL-014` is an intentional fail-closed escalation on missing policy evidence (`NO_RELEVANT_EVIDENCE` → `ESCALATED`).*

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend & DB** | **Python 3.13**, **FastAPI**, **Pydantic v2**, **SQLAlchemy 2.0**, **PostgreSQL 16 + `pgvector`**, **Alembic** |
| **AI & Agents** | **LangGraph**, `langgraph-checkpoint-sqlite`, **Ollama (`qwen2.5:3b`, `nomic-embed-text`)** *(Groq Cloud primary + Ollama fallback audited & designed in `docs/t12.2-llm-provider-performance-audit.md`)* |
| **Frontend** | **React 19**, **TypeScript 5.7**, **Vite 6**, **React Router 7**, **TanStack Query 5**, CSS Modules |
| **Testing & Ops** | **pytest**, **HTTPX**, **Vitest**, Testing Library, **Docker Compose**, OpenTelemetry, Prometheus, Grafana |

---

## Quick Start (Local Development)

### Prerequisites
- **Python 3.12+** (tested on **3.13**), **Node.js 20+**, **Docker & Docker Compose**, and **[Ollama](https://ollama.com/)**.

```bash
# 1. Configure environment
cp .env.example .env
# Set POSTGRES_PASSWORD, DATABASE_URL, and a strong AUTH_JWT_SECRET

# 2. Start PostgreSQL (+ pgvector)
docker compose up -d db

# 3. Setup Python environment, migrate DB & seed data
python -m venv venv
.\venv\Scripts\Activate.ps1        # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
alembic upgrade head
python -m scripts.seed

# 4. Pull Ollama models & ingest policy embeddings
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
python -m scripts.ingest_and_embed_policies

# 5. Run Backend (127.0.0.1:8001) & Frontend (127.0.0.1:5173)
uvicorn app.main:app --host 127.0.0.1 --port 8001
cd frontend && npm install && npm run dev
```

### Run Tests
```bash
pytest -q
pytest tests/safety/ -q
cd frontend && npm test
```

---

## Known Limitations & Roadmap

- **Simulated Gateways:** Payment and shipping integrations use `MockPaymentProvider` and `MockShippingProvider` (**no real funds or shipments**).
- **Local CPU Inference Latency:** Non-fast-path `qwen2.5:3b` CPU calls take **`~54s–91s`**; adding **Groq Cloud (`gpt-oss-20b`) as primary with local Ollama fallback** is audited in [`docs/t12.2-llm-provider-performance-audit.md`](docs/t12.2-llm-provider-performance-audit.md) for the next milestone (**T12.3**).

---

## Author

- **GitHub:** [Harshini-noob](https://github.com/Harshini-noob)
- **LinkedIn:** [Harshini A](https://www.linkedin.com/in/harshini-a-978833306/)
