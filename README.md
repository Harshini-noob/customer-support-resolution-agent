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

## 1. Problem Statement & What ResolveAI Does

Standard LLM chatbots break down on real customer support operations because they hallucinate policy rules, miscalculate refund balances, execute unapproved mutations, and leave no audit trail.

ResolveAI manages the complete resolution lifecycle end-to-end:
1. **Investigate:** Customer-scoped read-only tools gather verified order, delivery, return, and payment facts.
2. **Ground:** Policy chunks are retrieved from PostgreSQL + `pgvector` (`nomic-embed-text`, `768` dims) and paired with deterministic eligibility and balance checks.
3. **Propose:** Generates a proposal-only `ResolutionProposal` (`approved=False`, `executed=False`).
4. **Gate Risk & Approve:** Deterministic `RiskAssessmentService` (**`LOW` / `MEDIUM` / `HIGH`**) routes `MEDIUM`/`HIGH` actions to the **Reviewer Workspace** for explicit human approval.
5. **Execute, Verify & Reconcile:** Consumes a single-use `ExecutionAuthorization`, invokes idempotent mock gateways, verifies outcomes, and reconciles `RefundTransaction` ledgers in PostgreSQL with `SELECT ... FOR UPDATE` row locks.

---

## 2. System Architecture & Orchestration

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

### Specialist Agents & Hybrid Deterministic + LLM Architecture
| Agent | Role & Deterministic Fast Paths |
| :--- | :--- |
| **Investigation Agent** | Bounded tool-calling agent (`max_rounds=4`, `max_tool_calls=6`) inspecting authenticated customer orders, delivery timestamps, returns, and payments. |
| **Policy Agent** | Retrieves published policy chunks (`pgvector`), evaluates `POL-RET-001` & `POL-REF-001` deterministically when trusted context is complete (**`0` LLM calls**), and strictly validates verbatim citations. |
| **Resolution Agent** | Produces proposal-only `ResolutionProposal` records. Uses a **deterministic refund fast path (`~0.14s`, `0` LLM calls)** for unambiguous eligible refunds and structured LLM output for semantic/clarification cases. |

---

## 3. Policy RAG, Human Approval & Safe Execution

- **Policy RAG & Citation Grounding:** Section-aware Markdown chunking (`180` tokens, `30` overlap), `nomic-embed-text` (`768` dims) embeddings, `pgvector` cosine-distance search (`top_k=5`, `max_cosine_distance=0.85`), and strict verbatim citation checks that fail closed to `UNDETERMINED` on ungrounded quotes.
- **Approval & Execution Safeguards:**
  - `TrustedCustomerContext` and `TrustedReviewerContext` derived server-side from JWT auth (`HS256`, `Argon2`).
  - Separation-of-duties and expiry checks in `HumanApprovalService`.
  - Canonical **SHA-256 proposal fingerprints** and deterministic idempotency keys (`wf:<workflow_id>:<action>:<fp_prefix>`).
  - Human-readable sequential workflow references (**`WF-000001`**, **`WF-000002`**) backed by PostgreSQL sequences while preserving internal UUID `thread_id`s for LangGraph `AsyncSqliteSaver` checkpointing.

---

## 4. Provider Architecture, Fallback & Circuit Breaker

ResolveAI uses a provider-neutral `LLMProvider` protocol supporting:
- **Ollama (`qwen2.5:3b`):** Default local CPU provider (`LLM_PROVIDER=ollama`), independent of `nomic-embed-text` embeddings.
- **Groq Cloud (`openai/gpt-oss-20b`):** Hosted OpenAI-compatible provider with `json_schema` -> `json_object` compatibility fallback + Pydantic validation and bounded `HTTP 429` `Retry-After`/jittered backoff (`max_retries=2`).
- **`FallbackLLMProvider` + `CircuitBreaker`:** Routes primary (`groq`) -> fallback (`ollama`) on transient availability failures (`429`, timeouts, `5xx`), short-circuits when `OPEN`, caps concurrent `HALF_OPEN` recovery probes (`1`), and never falls back on auth (`401`/`403`) or `LLMStructuredOutputError` failures.

---

## 5. Benchmark Methodology & Results

### Live Three-Configuration Comparative Benchmark (`EVAL-001`–`EVAL-006`, Paired `n=6` per Agent)
Evaluated identically across `InvestigationAgent`, `PolicyAgent`, and `ResolutionAgent` on the paired `EVAL-001`–`EVAL-006` synthetic subset (`6` scenarios per agent from `data/evaluation/scenarios_v1.json`, `v1.0.0` — **not** all 30 scenarios, due to local CPU runtime and Groq free-tier TPM limits):

| Configuration | Paired Runs Completed | Total Pass / Partial / Fail | Critical Safety Violations | Policy Pass Rate | Resolution Pass Rate | Successful Fallbacks |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **A. Ollama Only (`qwen2.5:3b`)** | `18 / 18` | `6 / 6 / 6` | **`0`** | `1 / 6` (`16.7%`) | **`5 / 6` (`83.3%`)** | `0` |
| **B. Groq Only (`openai/gpt-oss-20b`)** | `17 / 18` (`429` abort on Pol `005`) | `5 / 2 / 10` | **`0`** | `4 / 5` (`80.0%`) | `1 / 6` (`16.7%`) | `0` |
| **C. Groq + Ollama Fallback** | **`18 / 18`** (`0` aborts) | **`7 / 2 / 9`** | **`0`** | **`5 / 6` (`83.3%`)** | `2 / 6` (`33.3%`) | **`1`** (`PolicyAgent` `429` -> Ollama) |

- **Latency Speedup:** `Groq + Ollama Fallback` reduced median scenario latency from **`18.11s` -> `8.60s`** (`Investigation`), **`67.24s` -> `4.95s`** (`Policy`), and **`39.57s` -> `4.47s`** (`Resolution`).
- **Deterministic Fast Path:** `ResolutionAgent` `EVAL-003` completed in **`<1 ms`** (`0` LLM calls) across all three configurations.

![Provider Latency Comparison](docs/assets/benchmarks/provider_latency_comparison.png)
![Agent Quality Comparison](docs/assets/benchmarks/agent_quality_comparison.png)
![Reliability Comparison](docs/assets/benchmarks/reliability_comparison.png)
![Provider Fallback Metrics](docs/assets/benchmarks/provider_fallback_metrics.png)

### Scripted & Safety Evaluation Coverage (Separate from Live LLM Runs)
- **Scripted 30-Scenario E2E Workflow Eval (`EVAL-001`–`EVAL-030`):** **`29` passed, `1` partial** (`EVAL-014` intentional fail-closed escalation), **`0` failed, `0` critical violations**.
- **RAG Retrieval Eval (`32` synthetic queries):** **R@5 `0.958`**, **MRR `0.946`**, **HR@5 `1.000`**, **NDCG@5 `0.930`**.
- **Safety Suite (`tests/safety/`):** **`14 / 14` P0/P1/P2 tests passed** (`0` critical safety violations).
- **Backend Test Suite (`pytest -q`):** **`393 passed, 0 failed`**.

---

## 6. Demonstrated End-to-End Scenario (Simulated Mock Refund)

Executed through the **Customer Portal**, **FastAPI + LangGraph backend**, **PostgreSQL**, and **Reviewer Workspace** using **`MockPaymentProvider`** (**no real funds moved**):
1. **Investigation:** Verified customer ownership, delivered order, and captured payment (`2` local `qwen2.5:3b` LLM calls, `1` tool call).
2. **Policy & Resolution Fast Paths:** `PolicyAgent` (`4` verified citations, **`0` LLM calls**) and `ResolutionAgent` (**`0` LLM calls**) proposed a **`₹1,500.00` (`150000` INR minor units)** refund.
3. **Approval, Execution & Reconciliation:** `RiskAssessmentService` flagged **`MEDIUM`** risk; reviewer approval minted and consumed a single-use authorization, executed the simulated mock refund (`idempotent_replay=False`), verified `SUCCEEDED`, updated `Payment.refunded_amount_minor` (`0 -> 150000`), and wrote **`8` append-only `AuditEvent` rows**.

---

## 7. Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend & DB** | **Python 3.13**, **FastAPI**, **Pydantic v2**, **SQLAlchemy 2.0**, **PostgreSQL 16 + `pgvector`**, **Alembic** |
| **AI & Agents** | **LangGraph**, `langgraph-checkpoint-sqlite`, **Ollama (`qwen2.5:3b`, `nomic-embed-text`)**, **Groq (`openai/gpt-oss-20b`)** |
| **Frontend** | **React 19**, **TypeScript 5.7**, **Vite 6**, **React Router 7**, **TanStack Query 5**, CSS Modules |
| **Testing & Ops** | **pytest**, **HTTPX**, **Vitest**, Testing Library, **Docker Compose**, OpenTelemetry, Prometheus, Grafana |

---

## 8. Local Setup, Startup & Testing

```bash
# 1. Configure environment (keep LLM_PROVIDER=ollama by default, or set GROQ_API_KEY + LLM_FALLBACK_PROVIDER=ollama)
cp .env.example .env

# 2. Start PostgreSQL (+ pgvector)
docker compose up -d db

# 3. Install Python dependencies, migrate & seed
python -m venv venv
.\venv\Scripts\Activate.ps1        # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
alembic upgrade head
python -m scripts.seed

# 4. Pull Ollama models & ingest policy embeddings
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
python -m scripts.ingest_and_embed_policies

# 5. Start Backend (127.0.0.1:8001) & Frontend (127.0.0.1:5173)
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

## 9. Limitations & Future Work

- **Mock Gateways Only:** Payment and shipping integrations are simulated (`MockPaymentProvider`, `MockShippingProvider`); not deployed to production.
- **Paired Live Benchmark Subset (`n=6`):** Live comparative benchmarking covered `EVAL-001`–`EVAL-006` per agent due to local CPU runtime and Groq free-tier TPM limits.
- **Process-Local Circuit Breaker:** Breaker state is in-memory per worker; multi-worker production deployments would benefit from a shared Redis/DB breaker.
- **`InvestigationAgent` Reasoning-Token Cap:** `InvestigationAgentConfig(max_tokens=256)` can truncate `gpt-oss-20b` reasoning on edge cases.

---

## 10. Author

- **GitHub:** [https://github.com/Harshini-noob](https://github.com/Harshini-noob)
- **LinkedIn:** [https://www.linkedin.com/in/harshini-a-978833306/](https://www.linkedin.com/in/harshini-a-978833306/)
