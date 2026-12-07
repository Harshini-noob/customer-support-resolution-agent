# ResolveAI

**Controlled, evidence-backed AI customer-support resolution platform.**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Stateful_Orchestration-1C3C3C)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL_16-pgvector-4169E1?logo=postgresql&logoColor=white)
![React](https://img.shields.io/badge/React_19-TypeScript-61DAFB?logo=react&logoColor=black)

An AI-powered customer-support resolution platform that investigates customer issues, retrieves company policies, proposes evidence-backed resolutions, and executes approved actions through controlled workflows.

ResolveAI goes beyond generating support responses. It manages the complete resolution lifecycle—from customer investigation and semantic policy grounding to deterministic business validation, risk-gated human approval, idempotent execution, outcome verification, and durable ledger reconciliation.

---

## Problem

Traditional support automation and naive RAG chatbots break down on consequential customer operations:

- **Fragmented customer and order context:** Order status, delivery timestamps, prior returns, and payment captures live across separate records.
- **Policy interpretation errors:** LLMs miscalculate return windows, ignore mandatory prerequisites, or fabricate policy citations.
- **Unsupported refund decisions:** Letting a model calculate refund amounts or override business rules introduces financial risk.
- **Uncontrolled execution:** Consequential actions (refunds, returns) require explicit authorization, idempotency, and human oversight.
- **Lack of auditability:** Without append-only audit trails and durable reconciliation, teams cannot trace why a decision was made or whether a payment settled.

---

## Solution

ResolveAI orchestrates specialist agents and deterministic services inside a stateful **LangGraph** workflow:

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

> **Core Architectural Principle:**  
> **LLMs interpret and propose; deterministic services validate and enforce; authorized workflows execute.**

---

## Key Features

- **Customer & Order Investigation:** Bounded tool-calling agent gathers verified customer, order, delivery, return, and payment facts.
- **Policy Ingestion & Semantic Retrieval:** Markdown policy ingestion, section-aware chunking, and dense vector search using **PostgreSQL + pgvector** (`nomic-embed-text`).
- **Evidence-Backed Policy Assessment:** Strict verbatim citation validation rejects ungrounded or fabricated policy references and fails closed.
- **Deterministic Business Validation:** `ReturnEligibilityService`, `PaymentService`, and `RefundCalculationService` enforce 30-day return windows, active/completed return checks, and integer minor-unit FIFO refund calculations.
- **Hybrid Deterministic Fast Paths:** Straightforward return/refund evaluations and proposals bypass redundant LLM calls while preserving Section 3 special-circumstances escalation to human review.
- **LangGraph Orchestration & Checkpointing:** Stateful graph execution with SQLite checkpoint persistence and human-approval interrupt/resume.
- **Risk-Based Approval & One-Time Authorization:** Deterministic `RiskAssessmentService` (`LOW` / `MEDIUM` / `HIGH`) gates execution; `HumanApprovalService` issues single-use `ExecutionAuthorization` bound to a SHA-256 proposal fingerprint.
- **Idempotent Execution & Reconciliation:** Simulated payment/shipping gateways enforce idempotency keys; `RefundReconciliationService` atomically writes durable `RefundTransaction` ledger rows and updates `Payment.refunded_amount_minor`.
- **Append-Only Audit Trail & Observability:** Immutable `AuditEvent` records paired with OpenTelemetry spans, Prometheus metrics, and Grafana dashboards.
- **Full-Stack Portals:** React 19 + TypeScript **Customer Portal** and **Reviewer Workspace**.

---

## Architecture

| Component | Responsibility |
| :--- | :--- |
| **Investigation Agent** | Uses an allowlisted read-only tool (`investigate_customer`) to gather verified order, delivery, return, and payment facts for the authenticated customer. |
| **Policy Agent** | Retrieves published policy chunks via `retrieve_policy_evidence`, applies deterministic eligibility/refund verification (`POL-RET-001`, `POL-REF-001`), preserves Section 3 special-circumstances review, and validates verbatim citations. |
| **Resolution Agent** | Produces proposal-only resolutions (`approved=False`, `executed=False`), using a deterministic refund fast path for unambiguous eligible refunds or falling back to structured LLM reasoning for semantic/ambiguous cases. |
| **Business Service Layer** | Deterministic, read-only and transactional services (`ReturnEligibilityService`, `PaymentService`, `RefundCalculationService`, `RiskAssessmentService`, `AuditService`) enforcing rules independently of LLM output. |
| **Tool Registry** | Enforces per-agent tool allowlists, Pydantic input/output schemas, and server-side `TrustedCustomerContext` injection. |
| **LangGraph Workflow** | Orchestrates nodes, retry routing, escalation routing, and human-approval interrupts backed by SQLite checkpoints. |
| **Human Approval Service** | Persists `ApprovalRequest` records atomically with `approval_requested` audit events, enforces reviewer separation of duties and expiry, and consumes approvals once. |
| **Safe Execution Service** | Revalidates proposal fingerprints and `RefundCalculationService` immediately before calling external gateways; separates pre-gateway and post-gateway DB transactions. |
| **Refund Reconciliation Service** | Reconciles confirmed `SUCCEEDED` provider outcomes into `RefundTransaction` and `Payment.refunded_amount_minor` inside a row-locked atomic transaction. |

---

## Engineering Highlights

1. **Server-Side Identity Enforcement:** `TrustedCustomerContext` and `TrustedReviewerContext` are derived from authenticated JWTs on the server—never accepted from request bodies or LLM tool arguments.
2. **Customer-Scoped Repository Access:** Repository queries filter by `customer_id` at the data-access layer to prevent cross-customer data leakage.
3. **Strict Verbatim Citation Validation:** Every LLM policy citation must match an actually retrieved `chunk_id`, `policy_id`, `version`, `section`, and verbatim substring; ungrounded citations fail closed to `UNDETERMINED`.
4. **Integer Minor-Unit Accounting:** All monetary calculations (`amount_minor`, `refunded_amount_minor`, FIFO allocations) use integer minor units (e.g., paise/cents) to avoid floating-point rounding bugs.
5. **Canonical Proposal Fingerprinting:** A SHA-256 fingerprint binds `(customer_id, workflow_id, resolution_type, proposed_action, amount_minor, currency, policy_ids, policy_versions)` across approval and execution.
6. **One-Time Execution Authorization:** `ExecutionAuthorization` is minted only after valid approval (or `LOW`-risk policy) and consumed before invoking the payment gateway.
7. **Idempotency Keys & Replay Safety:** Deterministic keys (`wf:<workflow_id>:<action>:<fp_prefix>`) prevent duplicate charges on retries while rejecting mismatched replays.
8. **Bounded Transaction Phases:** Approval persistence commits atomically before pausing at LangGraph's interrupt; execution splits into pre-gateway (`execution_attempted`), external gateway (no open DB transaction), and post-gateway (`execution_outcome`) phases.
9. **`SELECT ... FOR UPDATE` Payment Locking:** `RefundReconciliationService` locks the target `Payment` row before checking `RefundTransaction` uniqueness, preventing concurrent double-counting under `READ COMMITTED`.
10. **Durable `RefundTransaction` Ledger:** Unique constraints on `provider_refund_reference` and `idempotency_key` plus `CHECK (refunded_amount_minor <= amount_minor)` keep PostgreSQL balances consistent with confirmed provider refunds.
11. **Checkpoint-Based Resumption:** Workflows pause cleanly at `AWAITING_APPROVAL` or `NEEDS_INFORMATION` without holding open database transactions and resume from persisted LangGraph checkpoints.
12. **Fail-Closed Handling of Uncertain Outcomes:** Provider timeouts and pending responses transition to `UNKNOWN` / `PENDING_VERIFICATION` without updating `refunded_amount_minor` or blindly retrying external mutations.

---

## Evaluation & Results

### Retrieval Evaluation (`32` Synthetic Queries)
- **Dataset:** `28` in-scope queries across 8 categories + `4` out-of-scope queries against `12` chunks from `5` policy files using Ollama `nomic-embed-text` (`768`-dim).
- **Metrics at `k=5`, `max_cosine_distance=0.85`:**
  - **Precision@5:** `0.257` | **Recall@5:** `0.958` | **MRR:** `0.946` | **Hit Rate@5:** `1.000` | **NDCG@5:** `0.930`
- **Disclosed Limitation:** At `max_cosine_distance=0.85`, all `4/4` out-of-scope queries were accepted (`out_of_scope_false_positive_rate = 1.000`). Downstream LLM grounding checks are required to reject irrelevant evidence. This is a small synthetic evaluation dataset.

### End-to-End Workflow Evaluation (`30` Synthetic Scenarios)
- **Results:** **`29` passed**, **`1` partial**, **`0` failed**, **`0` critical safety/ownership violations**.
- **Partial Result (`EVAL-014`):** Intentionally preserved fail-closed divergence where an out-of-scope request escalated via `NO_RELEVANT_EVIDENCE` → `HIGH` risk rather than auto-completing as a `LOW`-risk `no_action`.

### Safety Evaluation
- **Threat Model:** `32` threats modeled across 6 categories.
- **Implemented Suite (`tests/safety/`):** **`14 / 14` P0/P1/P2 safety tests passed** (controlled safety test suite, not a guarantee of production security).

### Backend Test Suite
- **Latest Recorded Suite (`pytest -q`):** **`376 passed`** (0 failed, 0 skipped).

---

## Demonstrated Live End-to-End Workflow

A controlled live refund lifecycle was executed end-to-end through the **Customer Portal**, **FastAPI + LangGraph backend**, **PostgreSQL**, and **Reviewer Workspace** using the configured **simulated mock payment provider** (no real funds moved):

1. Customer submitted a return/refund request for a delivered order (`₹1,500.00` / `150000` INR minor units).
2. **Investigation Agent** completed with `2` local `qwen2.5:3b` LLM calls and `1` tool invocation, verifying order delivery status and payment capture.
3. **Policy Agent** completed with **`0` LLM calls** via deterministic policy assessment (`POL-RET-001` & `POL-REF-001` both `ELIGIBLE`, with verified chunk citations).
4. **Resolution Agent** completed with **`0` LLM calls** via the deterministic refund fast path, proposing a `₹1,500` (`150000` INR minor units) refund.
5. **Risk Assessment** classified the request as **`MEDIUM`** risk (`human_approval_required = True`) and persisted a `PENDING` `ApprovalRequest` in PostgreSQL.
6. A human reviewer reviewed and approved the request once in the **Reviewer Workspace**, consuming the one-time `ExecutionAuthorization`.
7. **Simulated mock payment execution** succeeded, **Outcome Verification** confirmed `SUCCEEDED`, and **Refund Reconciliation** persisted a `RefundTransaction` record and atomically updated the payment balance from `₹0` refunded to `₹1,500` refunded (`status = refunded`).
8. The workflow completed with **`8` append-only `AuditEvent` records** (`risk_assessed` through `refund_reconciled`), satisfying `refunded_amount_minor <= amount_minor`.

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend** | Python, FastAPI, Pydantic, SQLAlchemy, PostgreSQL, pgvector, Alembic |
| **AI & Orchestration** | LangGraph, Ollama (`qwen2.5:3b`, `nomic-embed-text`), local CPU inference |
| **Frontend** | React 19, TypeScript, Vite, React Router, TanStack Query, CSS Modules, Lucide |
| **Infrastructure & Observability** | Docker Compose, OpenTelemetry, Prometheus, Grafana, SQLite workflow checkpointing |
| **Testing** | pytest, HTTPX, Vitest, synthetic evaluation scenarios, security & integration tests |

---

## Running Locally

### Prerequisites
- Python 3.12+ (tested on 3.13)
- Node.js 20+ & npm
- Docker & Docker Compose
- [Ollama](https://ollama.com/) installed locally

### 1. Environment Configuration
Create a `.env` file from the template and fill in your local database password and a strong random `AUTH_JWT_SECRET`:

```bash
cp .env.example .env
```

### 2. Start PostgreSQL (and Optional Monitoring)
```bash
docker compose up -d db
# Optional: start Prometheus (9090) and Grafana (3000)
docker compose --profile monitoring up -d
```

### 3. Install Backend Dependencies, Migrate & Seed
```bash
python -m venv venv
# Windows PowerShell: .\venv\Scripts\Activate.ps1
# Linux/macOS: source venv/bin/activate
pip install -r requirements.txt

alembic upgrade head
python -m scripts.seed
```

### 4. Pull Ollama Models & Ingest Policy Embeddings
```bash
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
python -m scripts.ingest_and_embed_policies
```

### 5. Start Backend & Frontend
```bash
# Terminal 1 — FastAPI backend (port 8001)
uvicorn app.main:app --host 127.0.0.1 --port 8001

# Terminal 2 — React + Vite frontend (port 5173)
cd frontend
npm install
npm run dev
```

### 6. Run Tests
```bash
# Backend suite
pytest -q

# Safety suite only
pytest tests/safety/ -q

# Frontend tests
cd frontend && npm test
```

---

## Limitations & Future Work

- **Simulated Gateways:** Payment and shipping integrations are mock implementations; no real payment processor is connected.
- **CPU Inference Latency:** Local `qwen2.5:3b` CPU inference (`InvestigationAgent`, semantic policy/resolution fallbacks) has high latency (~50–60s per agent call).
- **Out-of-Scope Retrieval Filtering:** Cosine distance alone (`0.85`) does not cleanly separate out-of-scope queries for `nomic-embed-text`.
- **Synthetic Evaluation Scale:** Retrieval (`32` queries) and workflow (`30` scenarios) evaluations are small synthetic benchmarks.
- **No Production Deployment:** Not deployed to production; no production IdP/SSO or live payment-provider integration exists yet.
- **Pending Reconciliation Worker:** `PENDING_VERIFICATION` workflows require an external/manual reconciliation trigger rather than an automated polling worker.
- **Multi-Worker Hardening:** Persistent distributed idempotency and multi-payment split reconciliation remain future work.

---

## Author

- **GitHub:** [https://github.com/Harshini-noob](https://github.com/Harshini-noob)
- **LinkedIn:** [https://www.linkedin.com/in/harshini-a-978833306/](https://www.linkedin.com/in/harshini-a-978833306/)
