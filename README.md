# ResolveAI

**Controlled, evidence-backed AI customer-support resolution platform.**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-0.3+-1C3C3C)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL_16-pgvector-4169E1?logo=postgresql&logoColor=white)
![React](https://img.shields.io/badge/React_19-TypeScript-61DAFB?logo=react&logoColor=black)

An AI-powered customer-support resolution platform that investigates customer issues, retrieves company policies, proposes evidence-backed resolutions, and executes approved actions through controlled workflows.

---

## 1. Problem Statement

Ordinary support chatbots and basic RAG demos break down on consequential customer operations:

- **Fragmented context:** Order status, delivery timestamps, prior returns, and payment captures live across separate relational tables.
- **Policy hallucination:** LLMs miscalculate return windows, ignore prerequisites, or invent policy clauses without verbatim grounding.
- **Unsafe financial math:** Letting a language model compute refund amounts or eligibility introduces over-refund and compliance risk.
- **Uncontrolled side effects:** Executing refunds or returns without risk gating, human approval, one-time authorization, and idempotency can double-charge or mutate state on uncertain outcomes.
- **Missing auditability:** Without append-only audit trails and durable ledger reconciliation, engineers cannot trace decisions or verify settlement.

---

## 2. Solution Overview

ResolveAI manages the complete resolution lifecycle rather than stopping at text generation:

1. **Investigate** customer, order, delivery, return, and payment records via customer-scoped tools.
2. **Ground** decisions in published policy chunks retrieved with PostgreSQL + `pgvector`, combined with deterministic eligibility and balance checks.
3. **Propose** a structured, non-executed resolution (`approved=False`, `executed=False`).
4. **Assess risk** deterministically (`LOW` / `MEDIUM` / `HIGH`) and pause for **human reviewer approval** when required.
5. **Execute** via idempotent mock gateways using a single-use authorization, **verify** the outcome, and **reconcile** confirmed refunds into PostgreSQL.

> **Core Principle:** **LLMs interpret and propose; deterministic services validate and enforce; authorized workflows execute.**

---

## 3. Architecture & Workflow

```mermaid
flowchart LR
    A[Customer Request] --> B[Investigation Agent]
    B --> C[Policy Agent]
    C --> D[Resolution Agent]
    D --> E[Risk Assessment]
    E -->|MEDIUM / HIGH| F[Human Approval]
    E -->|LOW| G[Controlled Execution]
    F -->|Approved| G
    G --> H[Outcome Verification]
    H -->|Confirmed| I[Refund Reconciliation]
```

---

## 4. Specialist Agents

| Agent | Responsibilities |
| :--- | :--- |
| **Investigation Agent** | Bounded tool-calling agent (`investigate_customer`) that gathers verified order, delivery, return, and payment facts for the authenticated customer. |
| **Policy Agent** | Retrieves published policy chunks (`retrieve_policy_evidence`), evaluates `POL-RET-001` and `POL-REF-001` deterministically when trusted context is complete, preserves Section 3 special-circumstances review, and validates verbatim citations. |
| **Resolution Agent** | Produces proposal-only `ResolutionProposal` records. Uses a deterministic refund fast path for unambiguous eligible refunds and falls back to structured LLM output for semantic or ambiguous cases. |

---

## 5. Key Engineering Features

- **Deterministic Business-Rule Enforcement:** `ReturnEligibilityService` (30-day UTC window, delivered status, active/completed return checks), `PaymentService`, and `RefundCalculationService` (integer minor units, FIFO allocation) enforce rules independently of LLM output.
- **RAG & Policy Citation Validation:** Markdown policy ingestion, section-aware chunking, `pgvector` semantic search, and strict verbatim citation verification that fails closed to `UNDETERMINED` on ungrounded quotes.
- **LangGraph Orchestration & Checkpoint Recovery:** Stateful workflow graph with retry/escalation routing and SQLite checkpointing (`SqliteSaver`) for human-approval interrupt/resume.
- **Trusted Customer & Reviewer Contexts:** Server-side `TrustedCustomerContext` and `TrustedReviewerContext` derived from JWT auth; repository queries are scoped by `customer_id`.
- **Risk-Based Human Approval:** Deterministic `RiskAssessmentService` (`LOW` / `MEDIUM` / `HIGH`) routes `MEDIUM` and `HIGH` actions to `HumanApprovalService` with separation-of-duties and expiry checks.
- **One-Time Execution Authorization:** Single-use `ExecutionAuthorization` minted only after valid approval (or `LOW`-risk policy) and consumed prior to gateway invocation.
- **Idempotency & Proposal Fingerprints:** Canonical SHA-256 fingerprints bind `(customer_id, workflow_id, resolution_type, proposed_action, amount_minor, currency, policy_ids, policy_versions)` across approval and execution; deterministic idempotency keys (`wf:<workflow_id>:<action>:<fp_prefix>`) prevent duplicate execution.
- **Financial Transaction Safety & Reconciliation:** Bounded node transactions (no open DB transactions across LLM calls, human interrupts, or external gateway calls), `SELECT ... FOR UPDATE` row locking on `Payment`, and durable `RefundTransaction` ledger records with `UNIQUE(provider_refund_reference)` and `UNIQUE(idempotency_key)`.
- **Auditability & Observability:** Append-only `AuditEvent` table paired with OpenTelemetry tracing, Prometheus metrics (`/metrics`), and Grafana dashboards.

---

## 6. Demonstrated End-to-End Scenario (Simulated)

A controlled live refund lifecycle was executed through the **Customer Portal**, **FastAPI + LangGraph backend**, **PostgreSQL**, and **Reviewer Workspace** using the configured **simulated mock payment provider** (**no real funds moved**):

1. **Investigation:** Verified customer ownership, delivered order status, recorded delivery timestamp, and captured payment (`2` local `qwen2.5:3b` LLM calls, `1` tool call).
2. **Policy Assessment:** Evaluated `POL-RET-001` and `POL-REF-001` as `ELIGIBLE` with `4` verified citations using **`0` LLM calls** (deterministic fast path).
3. **Resolution Proposal:** Generated a `VALIDATED` refund proposal for **`₹1,500.00` (`150000` INR minor units)** using **`0` LLM calls** (deterministic refund fast path).
4. **Medium-Risk Approval:** `RiskAssessmentService` classified the refund as **`MEDIUM`** risk (`human_approval_required=True`) and persisted a `PENDING` `ApprovalRequest`; a reviewer approved it once in the Reviewer Workspace, consuming the one-time authorization.
5. **Mock Execution:** Simulated mock payment gateway executed the refund (`idempotent_replay=False`; no real funds moved).
6. **Verification & Reconciliation:** `OutcomeVerificationService` confirmed `SUCCEEDED`; `RefundReconciliationService` persisted `1` `RefundTransaction` row and atomically updated `Payment.refunded_amount_minor` from `0` to `150000` (`status='refunded'`), preserving `refunded_amount_minor <= amount_minor`.
7. **Audit Trail:** Recorded **`8` append-only `AuditEvent` rows** (`risk_assessed`, `approval_requested`, `approval_granted`, `execution_authorization_issued`, `execution_attempted`, `execution_outcome`, `outcome_verified`, `refund_reconciled`).

---

## 7. Evaluation Results

| Benchmark | Dataset / Scope | Key Results | Caveats & Limitations |
| :--- | :--- | :--- | :--- |
| **E2E Workflow Evaluation** | `30` synthetic scenarios (`EVAL-001`–`EVAL-030`) | **`29` passed, `1` partial, `0` failed, `0` critical violations** | `EVAL-014` is an intentional fail-closed divergence (`NO_RELEVANT_EVIDENCE` → `HIGH` risk → `ESCALATED` instead of `LOW`-risk `NO_ACTION`). |
| **Safety Suite** | `32` modeled threats across 6 categories | **`14 / 14` P0/P1/P2 tests passed** (`tests/safety/`) | Controlled safety test suite; not a guarantee of production security. |
| **Retrieval Evaluation** | `32` synthetic queries (`28` in-scope, `4` OOS) on `12` chunks (`nomic-embed-text`) | At `k=5`, `max_cosine_distance=0.85`: **P@5 `0.257`**, **R@5 `0.958`**, **MRR `0.946`**, **HR@5 `1.000`**, **NDCG@5 `0.930`** | Small synthetic corpus; all `4/4` out-of-scope queries passed the `0.85` threshold (`OOS FP = 1.000`), requiring downstream LLM grounding checks. |
| **Backend Test Suite** | Full `pytest -q` suite | **`376 passed`** (last recorded full-suite run; not re-run during this README edit) | Uses mock payment/shipping gateways and isolated test DB transactions. |

---

## 8. Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend** | Python (3.13), FastAPI, Pydantic, SQLAlchemy 2.0, PostgreSQL 16, `pgvector`, Alembic |
| **AI & Orchestration** | LangGraph, `langgraph-checkpoint-sqlite`, Ollama (`qwen2.5:3b`, `nomic-embed-text`), local CPU inference |
| **Frontend** | React 19, TypeScript, Vite, React Router, TanStack Query, CSS Modules, Lucide |
| **Observability & Infra** | Docker Compose, OpenTelemetry, Prometheus, Grafana |
| **Testing** | pytest, HTTPX, Vitest, Testing Library, synthetic evaluation harnesses |

---

## 9. Architecture Decisions & Trade-Offs

- **Hybrid Deterministic Fast Paths vs. Pure LLM Agents:** Moving objective checks (`POL-RET-001`, `POL-REF-001`, unambiguous `REFUND` proposals) out of `qwen2.5:3b` eliminated repeated 60–120s CPU timeouts while keeping LLM fallback for semantic policies, ambiguous requests, and Section 3 special circumstances.
- **Bounded Node Transactions vs. Request-Scoped Commit:** Committing inside DB-writing nodes (`risk_assessment_node`, `approval_request_node`, `SafeExecutionService._record_audit`, `verification_node`) instead of `get_db()` ensures read-only endpoints never commit, avoids holding PostgreSQL transactions open during LLM/gateway calls or human interrupts, and prevents checkpoint/DB state drift.
- **Fail-Closed `EVAL-014` Escalation:** Routing missing-evidence queries to `ESCALATED` instead of `NO_ACTION` trades an evaluation divergence for safer behavior on ungrounded inputs.
- **Mock Gateways & Local SQLite Checkpointing:** Enables deterministic, zero-cost E2E testing and fast local iteration; swapping to live payment processors or distributed Postgres checkpointing is deferred to future production hardening.

---

## 10. Local Setup & Run Instructions

### Prerequisites
- Python 3.12+ (tested on 3.13), Node.js 20+, Docker & Docker Compose, and [Ollama](https://ollama.com/).

### 1. Configure Environment
Copy `.env.example` to `.env` and set your local `POSTGRES_PASSWORD`, `DATABASE_URL`, and a strong random `AUTH_JWT_SECRET`:

```bash
cp .env.example .env
```

### 2. Start PostgreSQL (and Optional Monitoring)
```bash
docker compose up -d db
# Optional: Prometheus (9090) and Grafana (3000)
docker compose --profile monitoring up -d
```

### 3. Install Dependencies, Migrate & Seed
```bash
python -m venv venv
# Windows PowerShell: .\venv\Scripts\Activate.ps1
# Linux/macOS: source venv/bin/activate
pip install -r requirements.txt

alembic upgrade head
python -m scripts.seed
```

### 4. Pull Ollama Models & Ingest Policies
```bash
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
python -m scripts.ingest_and_embed_policies
```

### 5. Run Backend & Frontend
```bash
# Terminal 1 — FastAPI (http://127.0.0.1:8001)
uvicorn app.main:app --host 127.0.0.1 --port 8001

# Terminal 2 — React + Vite (http://127.0.0.1:5173)
cd frontend
npm install
npm run dev
```

### 6. Run Tests
```bash
pytest -q
pytest tests/safety/ -q
cd frontend && npm test
```

---

## 11. Known Limitations & Future Work

- **Mock Integrations Only:** Payment and shipping gateways are simulated (`MockPaymentProvider`, `MockShippingProvider`); no live processor is connected.
- **CPU Inference Latency:** Local `qwen2.5:3b` CPU inference (`InvestigationAgent` and semantic fallbacks) takes ~50–60s per call.
- **Out-of-Scope Retrieval Filtering:** Cosine distance (`0.85`) with `nomic-embed-text` does not reject all out-of-scope queries on its own.
- **Synthetic Evaluation Scale:** Retrieval (`32` queries) and workflow (`30` scenarios) benchmarks are small synthetic datasets.
- **No Production Deployment:** Not deployed to production; lacks live IdP/SSO integration and multi-payment split ledger reconciliation.
- **Pending Reconciliation Worker:** `PENDING_VERIFICATION` outcomes require an external/manual reconciliation trigger rather than an automated polling worker.

---

## 12. Author

- **GitHub:** [https://github.com/Harshini-noob](https://github.com/Harshini-noob)
- **LinkedIn:** [https://www.linkedin.com/in/harshini-a-978833306/](https://www.linkedin.com/in/harshini-a-978833306/)
