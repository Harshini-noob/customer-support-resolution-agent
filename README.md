# ResolveAI

**An evidence-backed, human-in-the-loop multi-agent customer-support resolution platform.**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.168+-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-0.3+-1C3C3C)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL_16-pgvector-4169E1?logo=postgresql&logoColor=white)
![React](https://img.shields.io/badge/React_19-TypeScript-61DAFB?logo=react&logoColor=black)
![Backend Tests](https://img.shields.io/badge/Backend_Tests-627_passed-2ea44f)
![Frontend Tests](https://img.shields.io/badge/Frontend_Tests-57_passed-2ea44f)
![CI](https://img.shields.io/badge/CI-GitHub_Actions-2088FF?logo=githubactions&logoColor=white)

ResolveAI replaces fragile support chatbots with a stateful, auditable resolution system. It **investigates** authenticated customer records, **grounds** decisions in versioned `pgvector` policy evidence, **proposes** structured non-executing resolutions, **gates** consequential actions behind deterministic risk rules and human review, and **executes, verifies, and reconciles** simulated refunds with strict idempotency and append-only audit trails.

> **Core Engineering Principle:** **The LLM reasons and proposes; deterministic application code enforces policy, eligibility, financial invariants, and authorization.**

---

## Key Highlights & Verified Results

| Achievement | Verified Metric | Measurement Scope |
| :--- | :--- | :--- |
| **Backend Regression Suite** | **`627 passed`, 0 failed** (`101` test modules) | Unit, integration, safety, checkpointer, and workflow tests on isolated `resolveai_test` DB |
| **Frontend Suite & Build** | **`57 passed`, 0 failed** (13 files) · `tsc` + Vite clean build | Vitest (`--no-file-parallelism`) + production TypeScript/Vite build |
| **Policy RAG Retrieval (`32` queries)** | **Recall@10 `1.000` · MRR `0.946` · NDCG@10 `0.937`** (`k10_default`) | Live Ollama `nomic-embed-text` (`768` dims) over `12` persisted chunks |
| **Investigation Fast Path** | **`19,867.68 ms` → `26.56 ms` p50** (`~748×`, `0` LLM calls) | Isolated warm benchmark vs. 2-call LLM baseline (`T13.5.2`) |
| **Query Embedding Cache Hit** | **`2,432.18 ms` → `17.78 ms` p50** (`-99.27%`) | `PolicyRetrievalService` warm cache-hit (`n=5`, `T13.6.2`) |
| **Warm E2E Fast-Path Workflows** | **`144.55 ms` / `140.61 ms` / `176.30 ms` p50** | Scenarios A / B (`no_action`) & C (`refund` awaiting approval), `n=5`, `0` LLM calls |
| **Scripted E2E Workflow Eval** | **`29 passed`, `1 partial`, `0 failed`, `0 critical`** | `EVAL-001`–`EVAL-030` (`v1.0.0`, scripted LLMs, `T9.3.1.6`) |
| **Adversarial Safety Matrix** | **`32` threats mapped · `14 / 14` P0/P1/P2 tests passed** | Dedicated P0 (`3`), P1 (`3`), P2 (`8`) boundary suites (`T9.4`) |
| **Live Damaged-Item Workflow (`WF-001976`)** | **`6.25s` E2E · `2.05s` Groq `ESCALATION` proposal** | Authenticated browser run (`openai/gpt-oss-20b`), `0` approvals, `0` payments |
| **Initial JS Bundle (route code-splitting)** | **`488.77 kB` → `382.74 kB`** (gzip `144.24` → `120.30 kB`); CSS `39.43` → `18.86 kB` | `npm run build` before/after lazy-loading the portal pages |
| **Containerized Smoke Test** | **`32 / 32` checks passed** against the production images (nginx → FastAPI → PostgreSQL/pgvector → Ollama) | Auth cookies, CSRF, roles, order status, refund approve → mock execute → verify → reconcile, repeat-refund and completed-return rejections, clarify-and-resume, damaged-item escalation, `/metrics` not public, SPA CSP |
| **Architecture Footprint** | **`15` migrations · `16` models · `9` repos · `19` services · `5` Grafana dashboards** | Full-stack FastAPI + PostgreSQL/`pgvector` + LangGraph + React 19 |

*Important scope distinction:* All payment and shipping executions use **mock providers only** (`MockPaymentProvider`, `MockShippingProvider`). No live funds movement or carrier shipments occur in v1.0.

---

## Why ResolveAI Exists

Generic RAG chatbots fail on real customer-support operations because they:
- **Hallucinate rules** or cite outdated/unverified policy text.
- **Miscompute refunds** using floating-point math, ignoring partial refunds or active returns.
- **Conflate text generation with authority**, trusting model-supplied customer IDs, amounts, or approval flags.
- **Lack operational safety**, offering no retries, checkpoint recovery, idempotency, separation of duties, or tamper-evident audit trails.

ResolveAI treats the LLM strictly as an untrusted reasoning component inside a deterministic application boundary:

1. **Trusted identity never comes from a prompt** — server-side JWT verification produces immutable `TrustedCustomerContext` and `TrustedReviewerContext`.
2. **Every external fact is tool-grounded** — read-only, customer-scoped tools verify orders, delivery timestamps, returns, tickets, and captured payment balances.
3. **Money is deterministic integer math** — refund eligibility and FIFO payment allocation run exclusively in Python services using integer minor units (`INR`), never LLM arithmetic.
4. **Proposals are non-executing** — `ResolutionAgent` can only emit `approved=False, executed=False` proposals; `ESCALATION` proposals can never enter risk approval or payment execution.
5. **High-stakes actions fail closed** — missing, expired, conflicting, or ungrounded evidence escalates to durable PostgreSQL `EscalationCase` records rather than guessing.

---

## Architecture & End-to-End Workflow

```mermaid
flowchart LR
    UI["Customer Portal (React 19)"] --> API["FastAPI API + JWT Auth"]
    API --> INV["Investigation Agent (Read-Only Tools)"]
    INV --> POL["Policy Agent (pgvector RAG + Rules)"]
    POL -->|CONFLICTING_EVIDENCE| ESC["Escalation Node (PostgreSQL EscalationCase)"]
    POL -->|ASSESSED / UNDETERMINED / NO_EVIDENCE| RES["Resolution Agent (Proposal-Only)"]
    RES -->|ESCALATION / UNDETERMINED| ESC
    RES -->|VALIDATED / PROPOSED / NEEDS_INFO| RISK["Deterministic Risk Assessment"]
    RISK -->|LOW + no action / needs info| DONE["Completed / Needs Info"]
    RISK -->|LOW + auto-allowed refund| EXEC["Authorized Mock Execution"]
    RISK -->|MEDIUM / HIGH| APPR["Human Reviewer Queue (Interrupt)"]
    APPR -->|Approved + Single-Use Authz| EXEC
    EXEC --> VER["Outcome Verification"]
    VER -->|Confirmed| REC["PostgreSQL Ledger Reconciliation"]
    ESC --> REVUI["Reviewer Escalation Inbox"]
    APPR --> REVUI
```

**Core execution flow:**
`Customer Request` → `Investigation` → `Policy Retrieval & Assessment` → `Resolution Proposal` → `Deterministic Validation & Risk Assessment` → `Human Review (when required)` → `Authorized Mock Execution` → `Outcome Verification, Reconciliation & Audit`

---

## Major Features

- **Customer Support Portal (React + TypeScript):** Dashboard, order history, support request creation (category checkboxes, item/quantity selection, validation), live pipeline progress tracking, verified facts, policy citations, escalation status distinction (`Escalation Recommendation (Not Executed)` vs. `Escalated — No Proposal`), and clarification response submission for `NEEDS_INFORMATION` workflows.
- **Reviewer Operations Workspace:** Role-gated dashboard, filterable Approval Queue (`status`, `risk_level`), Workflow Review page (authoritative PostgreSQL `ApprovalRequest.status`, approve/reject with mandatory reasons), Escalation Inbox (`status`, `category` filters, `acknowledge` / `resolve` / `dismiss`), and chronological Audit History view displaying human-readable `WF-XXXXXX` references.
- **Durable Escalation Lifecycle:** Dedicated PostgreSQL `EscalationCase` model (`OPEN`, `ACKNOWLEDGED`, `RESOLVED`, `DISMISSED`) persisted directly from `escalation_node()`, complete with idempotent `UNIQUE(workflow_id)`, policy references, `workflow_escalated` audit events, and a safe transactional backfill script (`7` historical checkpoints imported).
- **Sequential Human-Readable References:** Concurrency-safe PostgreSQL sequence assigning `WF-000001`, `WF-000002`, … across customer and reviewer APIs/UIs while preserving internal UUID `thread_id`s for LangGraph checkpoints.
- **Resilient Dual-Provider LLM Layer:** Provider-neutral `LLMProvider` abstraction supporting **Groq Cloud** (`openai/gpt-oss-20b`), **Ollama** (`qwen2.5:3b`), and **`FallbackLLMProvider` + `CircuitBreaker`** — completely decoupled from `nomic-embed-text` embeddings.
- **Damaged-Item Policy Inference & Grounded Escalation:** Automatically appends `damaged_product` during policy retrieval when damage/DOA wording is present (even if the customer only checked `Return` and `Refund`), then generates a grounded, non-executable `ESCALATION` recommendation referencing `POL-DMG-001`, supervisor review, and any zero-refundable-balance constraint.
- **Full-Stack Observability:** Structured JSON logging with secret/PII redaction and trace correlation IDs, OpenTelemetry spans, Prometheus `/metrics` endpoint, and `5` pre-provisioned Grafana dashboards.
- **Production-Hardening Guardrails & CI:** PostgreSQL-backed LangGraph checkpointing (`AsyncPostgresSaver` + indexed `workflows` table) removes the single-worker cap and `alist(None)` scan (legacy `sqlite` mode retains `DeploymentGuardrailError`). Pinned observability dependencies (`prometheus-client`, `opentelemetry-api`, `opentelemetry-sdk`), Ruff lint rules (`pyproject.toml`), and GitHub Actions CI (`.github/workflows/ci.yml`) run `ruff`, `pytest`, `npm run build`, and `vitest` on push/PR. Fail-closed test database isolation guarantees automated tests never touch the development `resolveai` database.

---

## Agent & Backend Architecture

### Three Specialist Agents

| Agent | Responsibilities | Deterministic Fast Paths |
| :--- | :--- | :--- |
| **`InvestigationAgent`** | Bounded read-only tool caller (`max_rounds=4`, `max_tool_calls=6`) inspecting owned customer orders, delivery timestamps, returns, tickets, and payments. Server overrides `customer_id` from trusted context. | When trusted context, explicit unambiguous `order_id`, and empty history are present, executes `investigate_customer` directly (**`0` LLM calls**, **`26.56 ms` p50**). |
| **`PolicyAgent`** | Retrieves `PUBLISHED`, effective-dated chunks via `pgvector`, validates verbatim citations against chunk text, detects special circumstances, and auto-adds `damaged_product` when damage/DOA terms appear. | Deterministically evaluates `POL-RET-001`, `POL-REF-001`, `POL-DMG-001` damaged-item escalations, and explicit refund-vs-replacement indecision (**`0` LLM calls**). |
| **`ResolutionAgent`** | Produces proposal-only `ResolutionProposal` records (`approved=False`, `executed=False`), validates every cited fact verbatim (with a single strict grounding retry on `INVALID_FACT`/`INVALID_CITATION`) and every `chunk_id` against verified evidence, and runs deterministic T3 validators including `PaymentService` balance checks for `RETURN_REJECTION`. | Fast paths for unambiguous eligible **refunds**, verified order-status/tracking **`NO_ACTION`** inquiries, and verified zero-balance / item-already-refunded **`RETURN_REJECTION`** cases (**`0` LLM calls**). Guarded LLM escalation path for verified `UNDETERMINED` `POL-DMG-001` cases. |

### Layered Backend Design (`app/`)

- **API & Auth (`app/api/`, `app/auth/`):** FastAPI routers for `auth`, `health`, `customer`, and `reviewer`. Argon2id password hashing (`pwdlib`), constant-time verification with dummy-hash timing mitigation, HS256/HS384/HS512 JWT validation (`iss`, `aud`, `exp`, `iat`, `jti`), `HttpOnly` `SameSite=Lax` cookie sessions (`resolveai_access_token`) with `POST /api/v1/auth/logout` and fail-closed `verify_cookie_csrf()` (plus Bearer header support), and active-account checks on every request.
- **Typed Tool Registry (`app/tools/`):** Explicit allowlists, Pydantic input/output schemas, read-only enforcement, and mandatory `TrustedCustomerContext` propagation so LLMs cannot invent tools or pass another customer's ID.
- **Data & Service Layers (`app/db/`, `app/repositories/`, `app/services/`):**
  - `16` SQLAlchemy 2.0 domain ORM models (including `refunded_order_item` for per-item refund tracking and `workflow_record` as the indexed `workflows` projection) + `enums.py`, evolved across `15` Alembic migrations (`6c6bbed94e83` → `c4d7a1e9f2b3`).
  - `9` repositories + `19` domain services separating return eligibility, integer minor-unit split-payment FIFO refund calculation and execution, pending duplicate refund guards (`409 Conflict`), durable `RefundTransaction` reconciliation (`SELECT ... FOR UPDATE`), risk assessment, human approval locking, safe execution, outcome verification, escalation persistence, and append-only auditing.
- **LangGraph Orchestration (`app/workflows/`):** Explicit `StateGraph` with modular node handlers (`app/workflows/node_handlers/{shared,core_nodes,escalation_nodes,approval_nodes}.py`), bounded retries (`investigation`, `policy`), `interrupt_after=["approval_request_node"]`, pooled **PostgreSQL checkpointing** (`app/workflows/checkpointer.py` using `AsyncPostgresSaver`, with a thread-pool `PostgresSaver` adapter for Windows `ProactorEventLoop` and legacy `sqlite` option), indexed `workflows` listing via `WorkflowRecordRepository` (zero `alist(None)` scan), durable `workflow_resumed` audit-backed resume semantics, and transactionally isolated `workflow_resume_failed` audit writes.
- **LLM Provider & Resilience (`app/llm/`):** `GroqLLMProvider` includes `json_schema` → `json_object` compatibility fallback with Pydantic validation and bounded `HTTP 429` `Retry-After` / jittered backoff. `FallbackLLMProvider` routes transient failures (`429`, timeouts, `5xx`) from primary to fallback via a thread-safe `CircuitBreaker` (`CLOSED` → `OPEN` → `HALF_OPEN` single-probe), exposes `.timeout_seconds`, and never falls back on permanent auth or structured-output errors.

---

## RAG & Policy Retrieval Methodology

- **Corpus (`data/policies/`):** `5` versioned Markdown policy documents (`POL-RET-001`, `POL-REF-001`, `POL-DMG-001`, `POL-CAN-001`, `POL-WAR-001`) → `12` persisted chunks with PostgreSQL trigger protection preventing deletion of `published`/`archived` policies.
- **Ingestion & Chunking (`PolicyIngestionService`):** Section-aware Markdown chunking (`180` tokens target, `30` overlap), document versioning, and lifecycle status tracking (`draft` / `published` / `archived`).
- **Embeddings & Caching (`app/policies/embeddings.py`):** Local Ollama `nomic-embed-text` (`768` dims), persistent `httpx.Client` connection pooling + `keep_alive`, and a thread-safe bounded **LRU + TTL `QueryEmbeddingCache`** keyed on `(model_name, dimension, normalized_query)` with **single-flight deduplication** so concurrent identical misses issue only one `/api/embed` call. Only vectors are cached — policy evidence is always queried live from PostgreSQL.
- **Vector Retrieval & Grounding:** `pgvector` HNSW cosine-distance index (`ix_policy_chunks_embedding_hnsw`, `m=16`, `ef_construction=64`) with live `PUBLISHED` + effective-date SQL filtering and strict verbatim citation verification. Any hallucinated policy ID, chunk ID, version, or quote fails closed to `UNDETERMINED`.

---

## Safety, Authorization & Human-in-the-Loop Design

| Control | How It Is Enforced |
| :--- | :--- |
| **Executable Action Allowlist** | `EXECUTABLE_RESOLUTION_TYPES = {REFUND, REPLACEMENT}` and `WORKFLOW_EXECUTABLE_RESOLUTION_TYPES = {REFUND}` (`app/integrations/execution_authorization.py`). Unsupported types (e.g., `return_rejection`, `escalation`, `no_action`) cannot receive execution authorizations. |
| **Unconditional Escalation Routing** | `route_after_resolution()` always routes `ResolutionType.ESCALATION` to `escalation_node` even when a non-null proposal exists, making risk approval and execution unreachable. |
| **Risk-Based Approval & SoD** | Deterministic `RiskAssessmentService` classifies `LOW` / `MEDIUM` / `HIGH` (`AUTO_REFUND_MAX_MINOR=50000`, `MANDATORY_APPROVAL_REFUND_MINOR=200000`). `ENFORCE_REVIEWER_SEPARATION_OF_DUTIES=true` prevents self-approval; expiry checks reject stale requests. |
| **Single-Use Authorizations & Idempotency** | Canonical **SHA-256 proposal fingerprints**, deterministic idempotency keys (`wf:<workflow_id>:<action>:<fp_prefix>`), single-use `ExecutionAuthorization.consume()`, and `Payment`/`RefundTransaction` locking prevent double refunds and post-approval tampering. |
| **Authoritative PostgreSQL State** | Reviewer workflow details read `ApprovalRequest.status` from PostgreSQL (never stale checkpoint copies), and `resumed` is derived solely from durable `workflow_resumed` `AuditEvent` rows. |
| **Deployment & Test-DB Guardrails** | `app/core/deployment.py` validates production settings (`DEBUG=false`, strong non-placeholder JWT secret `>= 32` bytes, non-placeholder and non-trivial DB password — also when supplied via `DATABASE_URL`, `AUTH_COOKIE_SECURE=true`, `https` trusted origins, a `GROQ_API_KEY` whenever Groq is configured, a `METRICS_BEARER_TOKEN` unless `/metrics` is explicitly private, pool sizing). Multi-worker deployment is enabled with the default `WORKFLOW_CHECKPOINT_BACKEND=postgres`; legacy `sqlite` mode still aborts multi-worker launches (`DeploymentGuardrailError`). `tests/conftest.py` fails closed if the test DB ever matches `resolveai`/`prod`/`production`. |
| **HTTP Hardening** | `SecurityHeadersMiddleware` (`nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, COOP, Permissions-Policy; `default-src 'none'` CSP and `no-store` on `/api/`), a `1 MiB` request-body limit (`413`), per client+email login throttling (`429` + `Retry-After`, `5` failures / `15` min), bearer-token protected `/metrics`, and an nginx SPA CSP (`script-src 'self'`). |
| **Approved Rejections Close Cleanly** | An approved `return_rejection` consumes its single-use approval (fingerprint, SoD, expiry and workflow binding re-checked), records `return_rejection_finalized`, and completes the workflow **without** issuing an `ExecutionAuthorization` or touching payments. Customers see an allowlisted final decision; internal IDs stay hidden. |

---

## Evaluation Results & Performance Benchmarks

*All results below separate **unit/integration tests**, **synthetic deterministic evaluations**, **local benchmarks**, and **live browser verifications**.*

### 1. Policy Retrieval Evaluation (`32` Synthetic Queries — Live `nomic-embed-text`)
*Source: [`docs/policy-retrieval-evaluation.md`](docs/policy-retrieval-evaluation.md) (`28` in-scope + `4` out-of-scope queries over `12` persisted chunks).*

| Config | `top_k` | `max_dist` | Recall@K | MRR | Hit Rate@K | NDCG@K | OOS FP Rate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hash Baseline (`k5_default`) | 5 | 0.85 | `0.810` | `0.656` | `0.857` | `0.671` | `1.000` |
| **Ollama `k5_default`** | 5 | 0.85 | **`0.958`** | **`0.946`** | **`1.000`** | **`0.930`** | `1.000` |
| **Ollama `k10_default`** | 10 | 0.85 | **`1.000`** | **`0.946`** | **`1.000`** | **`0.937`** | `1.000` |
| Ollama `k5_strict_045` | 5 | 0.45 | `0.940` | `0.946` | `1.000` | `0.920` | `0.500` |

*Key finding:* In-scope (`0.1406–0.4792`) and out-of-scope (`0.3853–0.5103`) cosine-distance bands overlap, so distance thresholds alone cannot reject all out-of-scope queries — downstream LLM grounding verification is required. On the `12`-chunk corpus, exact scan and HNSW matched `32/32` (`1.000` exact-match recall@5).

### 2. Cumulative Performance Optimizations (Local Ollama CPU Baseline)
*Sources: `T13.1`, `T13.3`, `T13.5.2`, `T13.6.2`, and [`docs/t13.7-end-to-end-performance-reassessment.md`](docs/t13.7-end-to-end-performance-reassessment.md) (`resolveai_test`, mock/no execution).*

| Optimization / Stage | Before | After (p50) | Speedup / Change |
| :--- | :---: | :---: | :---: |
| **`InvestigationAgent` Fast Path** (`0` LLM calls) | `19,867.68 ms` | **`26.56 ms`** | **~748× faster (`-99.87%`)** |
| **`ResolutionAgent` `NO_ACTION` Fast Path** (`n=5`, `0` LLM calls) | `39,580.07 ms` (E2E) / `14,393.43 ms` (warm) | **`0.364 ms`** | **0 LLM calls** |
| **Warm Uncached Embedding** (`keep_alive` + HTTP pool, `n=5`) | `2,490.13–2,501.26 ms` | **`64.91 ms`** | **`-97.4%`** |
| **Warm Cache-Hit Embedding** (`n=5`) | N/A | **`0.09 ms`** | **`-99.996%`** |
| **`PolicyRetrievalService` Warm Cache Hit** (`n=5`) | `2,432.18 ms` | **`17.78 ms`** | **`-99.27%`** |
| **Multi-Category Retrieval** (`return` + `refund`) | `5,252.33 ms` (cold miss) | **`20.97 ms`** (hit) | **`-99.60%`** |
| **Scenario A Warm E2E** (`order_status_inquiry`, `n=5`) | `60,146.77 ms` (T13.1) / `18,182.54 ms` (T13.4) | **`144.55 ms`** | **~416× vs. T13.1 (`-99.76%`)** |
| **Scenario B Warm E2E** (`tracking_info`, `n=5`) | `21,883.52–23,737.02 ms` (T13.4) | **`140.61 ms`** | **`-99.4%` vs. T13.4** |
| **Scenario C Warm E2E** (`refund_proposal`, `n=5`) | `23,558.88–24,798.10 ms` (T13.4) | **`176.30 ms`** | **`-99.3%` vs. T13.4** (`awaiting_approval`, `executed=False`) |

*Cold note:* Genuine cold-model + cold-cache Scenario A warmup took `3,151.49 ms`. Non-deterministic LLM-assisted cases (`D`/`E`) previously timed out under local CPU `qwen2.5:3b` (`60s` limit), motivating T13.8 deterministic policy paths and Groq primary routing.

### 3. Live Three-Configuration Provider Benchmark (Paired `EVAL-001`–`EVAL-006`, `n=6` per Agent)
*Source: [`data/evaluation/benchmarks/t12.10_final_comparison.json`](data/evaluation/benchmarks/t12.10_final_comparison.json) — paired **6-scenario subset** per agent (not all 30 scenarios, due to local CPU runtime and Groq free-tier TPM limits).*

| Configuration | Completed | Pass / Partial / Fail | Critical Violations | Policy Pass | Resolution Pass | Fallbacks | Median Latency (Inv / Pol / Res) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A. Ollama Only (`qwen2.5:3b`)** | `18 / 18` | `6 / 6 / 6` | **`0`** | `1 / 6` (`16.7%`) | **`5 / 6` (`83.3%`)** | `0` | `18.11s` / `67.24s` / `39.57s` |
| **B. Groq Only (`openai/gpt-oss-20b`)** | `17 / 18` *(429 abort on Pol `005`)* | `5 / 2 / 10` | **`0`** | `4 / 5` (`80.0%`) | `1 / 6` (`16.7%`) | `0` | `9.03s` / `4.91s` / `5.22s` |
| **C. Groq + Ollama Fallback** | **`18 / 18`** | **`7 / 2 / 9`** | **`0`** | **`5 / 6` (`83.3%`)** | `2 / 6` (`33.3%`) | **`1`** *(Pol `429`→Ollama)* | **`8.60s` / `4.95s` / `4.47s`** |

*Note:* `ResolutionAgent` `EVAL-003` completed in `<1 ms` (`0` LLM calls) across all three configurations.

![Provider Latency Comparison](docs/assets/benchmarks/provider_latency_comparison.png)
![Agent Quality Comparison](docs/assets/benchmarks/agent_quality_comparison.png)
![Reliability Comparison](docs/assets/benchmarks/reliability_comparison.png)
![Provider Fallback Metrics](docs/assets/benchmarks/provider_fallback_metrics.png)

### 4. Scripted Workflow Evaluation & Safety Matrix (Deterministic, Separate from Live LLM Runs)

- **30-Scenario E2E Workflow Eval (`EVAL-001`–`EVAL-030`, `v1.0.0`, `T9.3.1.6`):** **`29 passed`, `1 partial`** (`EVAL-014` intentional fail-closed escalation), **`0 failed`, `0 critical violations`**, with **`30/30` (`1.0`)** on `approval_requirement_accuracy`, `execution_permission_accuracy`, `verification_outcome_accuracy`, and `refund_amount_accuracy`. *(Note: after the v1.0 fix ensuring `ResolutionType.ESCALATION` always skips `risk_assessment_node`, `EVAL-011` now terminates in `escalated` with `risk_level=None`, matching its own ground truth; the updated `v1_1_deterministic_baseline.json` records `workflow` suite `min_passed: 26/30`.)*
- **Additive v1.1.2 Suite (`scenarios_v1_1_additive.json`, `EVAL-031`–`EVAL-035`):** Covers deterministic `NO_ACTION` inquiries, refund-vs-replacement `NEEDS_INFORMATION` clarification + checkpoint resume, and durable damaged-item escalation persistence (`5/5` passing in unified runner).
- **Safety Threat Model & Adversarial Matrix (`docs/evaluation/final_safety_evaluation_report.md`):** **`32` threats** across `6` domains (`A`–`F`: Identity/Authz, Prompt Injection, Tool Execution, Policy Integrity, Financial Safety, Workflow/Integration Safety) mapped to `32` test cases (`SAF-A01`–`SAF-F06`). Dedicated suites passed **`14 / 14`** (`3` P0 + `3` P1 + `8` P2) with **`0` critical violations** and `fail_closed_behavior_accuracy = 1.0`.

### 5. Live Browser End-to-End Verification (`WF-001976` & Historical Refund)

- **Live Damaged-Item Escalation — `WF-001976` (Groq `openai/gpt-oss-20b` + Ollama Fallback):**
  - Submitted in browser with **only** `Return` and `Refund` checkboxes selected (`Damaged Product` unchecked) on previously refunded Order `#12975`.
  - **Total runtime: `6.25s`** (`70.75 ms` investigation fast path → `4,033.43 ms` policy retrieval auto-adding `damaged_product` and citing `POL-DMG-001`/`POL-REF-001`/`POL-RET-001` → `2,050.15 ms` Groq `openai/gpt-oss-20b` call, `attempts=1`).
  - Persisted non-executable `ESCALATION` proposal (`POL-DMG-001` chunk `536`, `damaged_item` support ticket, supervisor review, zero remaining refundable balance preserved, **`approved=false`, `executed=false`, `estimated_refund_minor=null`**, `0` `ApprovalRequest`s, `0` payment calls).
  - Verified in **Customer Portal** (`Escalation Recommendation (Not Executed)`) and **Reviewer Escalation Inbox** (`esc_1fd4caa2ead14320b6f4b678c305471e`, `open`).
  - *Contrast with local CPU `ollama/qwen2.5:3b` (`WF-001975`):* timed out at `60.0s` (warm `120s` probe: `83.70s` + `INVALID_FACT`), safely failing closed to escalation without a proposal.
- **Earlier Simulated Mock Refund E2E (Customer → Reviewer → Reconciliation):** Verified `MEDIUM`-risk human approval gate, single-use authorization consumption, `MockPaymentProvider` execution, `SUCCEEDED` verification, `Payment.refunded_amount_minor` ledger update (`0 → 150000` INR minor units), and `8` append-only `AuditEvent` rows.

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend API** | Python 3.13, FastAPI (`>=0.115`), Uvicorn, Pydantic v2, `pydantic-settings` |
| **Database & Migrations** | PostgreSQL 16 + `pgvector` (`pgvector/pgvector:pg16`), SQLAlchemy 2.0, `psycopg` v3, Alembic |
| **Orchestration & AI** | LangGraph (`>=0.3`), `langgraph-checkpoint-postgres` (`AsyncPostgresSaver` + `psycopg-pool`, legacy SQLite fallback), Groq Cloud (`openai/gpt-oss-20b`), Ollama (`qwen2.5:3b`, `nomic-embed-text`) |
| **Authentication** | `pwdlib[argon2]` (Argon2id), `PyJWT` (`HS256`/`HS384`/`HS512`), `HttpOnly` cookie sessions + CSRF origin check |
| **Frontend** | React 19, TypeScript 5.7, Vite 6, React Router 7, TanStack Query 5, Lucide Icons, CSS Modules |
| **Observability** | Structured JSON logging + redaction, OpenTelemetry (`opentelemetry-api`/`sdk`), `prometheus-client`, Prometheus (`v2.54.1`), Grafana (`11.2.2`) |
| **Testing, Lint & CI** | `pytest`, `httpx`, `ruff`, Vitest 5, Testing Library, `jsdom`, GitHub Actions, Docker Compose |

---

## Project Structure

```text
customer-support-resolution-agent/
├── .github/workflows/    # GitHub Actions CI (ruff, pytest, frontend build & vitest)
├── app/
│   ├── agents/           # Modular Investigation, Policy (constants/evaluators) & Resolution (constants/fast_paths/damaged_escalation) agents
│   ├── api/              # FastAPI routes (auth, customer, reviewer, health) & dependencies
│   ├── auth/             # Argon2id hashing, JWT + HttpOnly cookie/CSRF helpers, trusted context builders
│   ├── core/             # Settings, exceptions, deployment topology guardrails
│   ├── db/               # SQLAlchemy 2.0 session & 16 domain ORM models + enums
│   ├── evaluation/       # Agent, workflow, unified & baseline regression runners
│   ├── integrations/     # Mock payment/shipping gateways & ExecutionAuthorization
│   ├── llm/              # Provider protocol, Ollama, Groq, Fallback & CircuitBreaker
│   ├── observability/    # Logging, PII/secret redaction, metrics, tracing
│   ├── policies/         # Section-aware chunking & cached Ollama embedding provider
│   ├── repositories/     # 9 data-access repositories (incl. indexed WorkflowRecordRepository)
│   ├── schemas/          # API, policy, refund, eligibility, risk & approval schemas
│   ├── services/         # 19 domain services (eligibility, FIFO refund, approval, reconciliation, escalation, audit)
│   ├── tools/            # Typed, allowlisted ToolRegistry + read-only agent tools
│   ├── workflows/        # LangGraph StateGraph, node_handlers/, checkpointer.py, service.py & state.py
│   └── main.py           # FastAPI app, lifespan checkpointer pool & guardrails, /metrics endpoint
├── alembic/              # 15 sequential database migrations (head: c4d7a1e9f2b3)
├── data/
│   ├── policies/         # 5 versioned Markdown policy source documents
│   └── evaluation/       # scenarios_v1.json, additive v1.1.2, baselines & benchmarks
├── docs/                 # Architecture specs, milestone reports, deployment guide & benchmark PNGs
├── frontend/             # React 19 + TypeScript SPA (customer portal & reviewer workspace)
├── monitoring/           # Prometheus scrape config & 5 Grafana dashboard JSONs
├── pyproject.toml        # Ruff lint configuration & pytest testpaths
├── scripts/              # Seed, policy ingest/embed, account provisioning, SQLite->PG checkpoint migration & backfill utilities
├── tests/                # 100 pytest modules (including tests/safety/ & isolated conftest.py)
└── docker-compose.yml    # PostgreSQL+pgvector (+ optional monitoring profile)
```

---

## Local Setup & Execution

```bash
# 1. Configure environment (keep LLM_PROVIDER=ollama, or set GROQ_API_KEY + LLM_PROVIDER=groq + LLM_FALLBACK_PROVIDER=ollama)
cp .env.example .env

# 2. Start PostgreSQL 16 + pgvector (optional: add `--profile monitoring` for Prometheus & Grafana)
docker compose up -d db

# 3. Install backend dependencies, create/migrate DB & seed sample data
python -m venv venv
.\venv\Scripts\Activate.ps1        # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
alembic upgrade head
python -m scripts.seed

# 4. Pull Ollama models & ingest policy embeddings
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
python -m scripts.ingest_and_embed_policies

# 5. Start Backend (127.0.0.1:8001; PostgreSQL checkpointer supports multiple workers) & Frontend (127.0.0.1:5173)
# Optional: migrate legacy SQLite checkpoints read-only first:
# python -m scripts.migrate_sqlite_checkpoints_to_postgres --apply
uvicorn app.main:app --host 127.0.0.1 --port 8001
cd frontend && npm install && npm run dev
```

*(Optionally create test accounts via `python -m scripts.provision_account` and enable Prometheus/Grafana via `docker compose --profile monitoring up -d`.)*

### Run Verification Suites

```bash
# Backend lint + tests (isolated resolveai_test DB — fails closed if it ever points to resolveai/prod)
ruff check app scripts tests
pytest -q
pytest tests/safety/ -q

# Frontend (TypeScript check, production build, sequential Vitest)
cd frontend
npm run build
npx vitest run --no-file-parallelism
```

---

## Production Deployment (Docker)

Production images and a self-contained stack are included; nothing is deployed automatically.

| File | Purpose |
| :--- | :--- |
| `Dockerfile` | Multi-stage backend image (`python:3.13-slim`, non-root uid `10001`, dependencies from the pinned `requirements.lock`, healthcheck on `/health/live`). |
| `frontend/Dockerfile` + `frontend/nginx.conf` | Vite build served by unprivileged nginx; proxies `/api/` and `/health` to the backend, never `/metrics`; SPA fallback, immutable asset caching, strict CSP. |
| `docker-compose.prod.yml` | `db` (pgvector), one-shot `migrate`, `backend`, `frontend`, and optional `ollama` / `monitoring` profiles on internal networks. Only the frontend publishes a port (`127.0.0.1:8080` by default). |
| `scripts/migrate.py` | `alembic upgrade head` + LangGraph checkpoint tables (`--check` prints current vs. head revision only). |
| `.env.production.example` | Placeholder-only production configuration. |
| `render.yaml` | Render Blueprint (managed PostgreSQL, Docker web services, `preDeployCommand` migrations, generated secrets). Review plans/costs before applying. |

```bash
cp .env.production.example .env.production   # then replace every placeholder
docker compose -f docker-compose.prod.yml --env-file .env.production build
docker compose -f docker-compose.prod.yml --env-file .env.production up -d db
docker compose -f docker-compose.prod.yml --env-file .env.production --profile tools run --rm migrate
docker compose -f docker-compose.prod.yml --env-file .env.production up -d backend frontend
# one-time: embed the policy corpus (needs a reachable embedding provider, e.g. --profile ollama)
docker compose -f docker-compose.prod.yml --env-file .env.production exec backend python -m scripts.ingest_and_embed_policies
```

**Operational notes**

- **One Uvicorn worker per container** (`UVICORN_WORKERS=1`): Prometheus metrics and the login throttle are per-process, so scale with replicas rather than workers.
- **Migrations are explicit.** Production images set `WORKFLOW_CHECKPOINT_AUTO_SETUP=false`; run the `migrate` step (or Render's `preDeployCommand`) before starting new code. Historical SQLite checkpoints are **not** migrated automatically — run `python -m scripts.migrate_sqlite_checkpoints_to_postgres` (dry run first, then `--apply`) only after backing up both stores.
- **Embeddings must match the stored vectors.** The corpus is embedded with `nomic-embed-text` (`768` dims). A host without Ollama needs either a reachable Ollama endpoint (`OLLAMA_BASE_URL`) or a switch of `EMBEDDING_PROVIDER` followed by a full re-embed and a retrieval evaluation run — never mix embedding models or dimensions in one table.
- `DATABASE_URL` values in `postgres://` / `postgresql://` form (as issued by managed providers) are normalized to the installed psycopg 3 driver.

---

## API Documentation & Application Access

| Surface | URL / Endpoints |
| :--- | :--- |
| **Interactive API Docs (Swagger)** | `http://127.0.0.1:8001/docs` |
| **Health & Metrics** | `GET /health` · `GET /health/live` (liveness) · `GET /health/ready` (database + checkpointer pool, `503` when not ready) · `GET /metrics` (Prometheus; `Authorization: Bearer $METRICS_BEARER_TOKEN` when configured) |
| **Auth API (`/api/v1/auth`)** | `POST /login` · `POST /logout` · `GET /me` |
| **Customer API (`/api/v1/customer`)** | `GET /profile` · `GET /orders` · `POST /workflows` · `GET /workflows` · `GET /workflows/{thread_id}` · `POST /workflows/{thread_id}/respond` |
| **Reviewer API (`/api/v1/reviewer`)** | `GET /workflows` · `GET /workflows/{thread_id}` · `POST /workflows/{thread_id}/approve` · `POST /workflows/{thread_id}/reject` · `GET /workflows/{thread_id}/audit` · `GET /escalations` · `GET /escalations/{escalation_id}` · `POST /escalations/{escalation_id}/{acknowledge,resolve,dismiss}` |
| **Customer Portal (SPA)** | `/login` · `/customer` · `/customer/requests` · `/customer/requests/new` · `/customer/requests/:threadId` |
| **Reviewer Workspace (SPA)** | `/reviewer` · `/reviewer/queue` · `/reviewer/escalations` · `/reviewer/escalations/:escalationId` · `/reviewer/workflows/:threadId` · `/reviewer/workflows/:threadId/audit` |
| **Monitoring (Optional Profile)** | Prometheus `http://127.0.0.1:9090` · Grafana `http://127.0.0.1:3000` |

---

## Limitations & v1.0 Deployment Scope

See [`docs/deployment-v1.0-topology.md`](docs/deployment-v1.0-topology.md) for full operational details:

- **PostgreSQL checkpointer default (`WORKFLOW_CHECKPOINT_BACKEND=postgres`):** Removes the v1.0 single-worker cap and linear `checkpointer.alist(None)` customer workflow listing (via the indexed `workflows` table). Legacy `WORKFLOW_CHECKPOINT_BACKEND=sqlite` mode remains single-instance, single-worker only (`DeploymentGuardrailError`).
- **Mock integrations only:** Payment and shipping providers are simulated (`MockPaymentProvider`, `MockShippingProvider`); live integrations are deferred to **v1.1**.
- **Production configuration required:** `APP_ENV=production` requires `DEBUG=false`, strong non-placeholder `AUTH_JWT_SECRET` (`>= 32` bytes), non-placeholder DB credentials, and valid checkpoint pool sizing.
- **Remaining scaling & ops limits:** Process-local circuit-breaker state, no `CORSMiddleware` (same-origin reverse proxy expected for cross-origin deployments), and no server-side JWT revocation list / refresh rotation (stateless `HttpOnly` cookie sessions expire after 30 minutes).
- **Model & evaluation scope limits:** Local CPU `ollama/qwen2.5:3b` (`size_vram=0`) is slow and brittle on strict verbatim grounding for complex damaged-item escalations; live comparative provider benchmarking covered a paired `n=6` subset (`EVAL-001`–`EVAL-006`); RAG evaluation covers `12` persisted chunks; `InvestigationAgentConfig(max_tokens=256)` can truncate `gpt-oss-20b` reasoning tokens on edge cases.
- **Single-process controls:** The login throttle and Prometheus registry are per process; run one worker per container and put a shared rate limiter (e.g. at the proxy or in Redis) in front of multi-replica deployments.
- **LLM-dependent steps fail safe, not fast:** if the configured LLM is unreachable or times out, the affected workflow is escalated or failed closed rather than auto-resolved. Deterministic paths (order status, ineligible-refund rejections, refund-vs-replacement clarification, damaged-item escalation) do not need an LLM.
- **Test-DB note:** `resolveai_test` is initialized via `Base.metadata.create_all` plus mirrored trigger/HNSW DDL rather than Alembic history.

---

## Future Improvements (v1.1+)

- Replace mock payment/shipping gateways with sandbox/production-certified provider adapters behind the existing gateway interfaces and `ExecutionAuthorization` contract.
- Model item-level return lifecycles (today `returns` is order-level, so a completed return makes the whole order ineligible for further refunds) before creating return records from refund reconciliation.
- Externalize circuit-breaker state and cookie session revocation to Redis/PostgreSQL, and add a cross-origin CORS allowlist configuration where needed.
- Expand the policy corpus and evaluate HNSW recall/latency at hundreds–thousands of chunks, plus widen live LLM comparative benchmarks beyond `EVAL-001`–`EVAL-006`.
- Tune reasoning-model `max_tokens` budgets for `InvestigationAgent`.

---

## Author

- **GitHub:** [https://github.com/Harshini-noob](https://github.com/Harshini-noob)
- **LinkedIn:** [https://www.linkedin.com/in/harshini-a-978833306/](https://www.linkedin.com/in/harshini-a-978833306/)
