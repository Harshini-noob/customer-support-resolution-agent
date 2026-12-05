# ResolveAI Frontend Architecture and Product Design (T10.1)

**Type:** Read-Only Architecture Audit & Product Design  
**Constraint:** No backend code, database schemas, or frontend source files were created or modified. Clearly distinguishes **existing backend capabilities** from **proposed HTTP APIs**.

---

## 1. Frontend Stack Recommendation

| Layer | Choice | Rationale |
| :--- | :--- | :--- |
| **UI Library** | **React 19** + **TypeScript (strict)** | Type-safe alignment with Pydantic backend schemas and predictable component composition. |
| **Build Tool** | **Vite** | Fast HMR, clean proxy support to FastAPI (`/api` → `http://127.0.0.1:8001`), zero Node SSR complexity. |
| **Routing** | **React Router v7** | Declarative nested layouts, role-guarded route wrappers, and deep-linkable workflow/approval views. |
| **Server State** | **TanStack Query v5** | Caching, background polling for `running` / `pending_verification` workflows, and optimistic-free invalidation after approvals. |
| **Styling** | **CSS Modules + CSS Custom Properties** | Clean, restrained SaaS design tokens without Tailwind (per project constraint). |
| **Icons & Accessibility** | **Lucide React** + semantic HTML/ARIA | Crisp operational iconography and accessible status badges/timelines. |

---

## 2. Application Structure (`frontend/`)

```text
frontend/
├── index.html
├── package.json
├── vite.config.ts                  # Dev proxy (/api -> FastAPI)
└── src/
    ├── main.tsx
    ├── App.tsx                     # Router + QueryClientProvider + AuthProvider
    ├── styles/
    │   └── tokens.css              # Color, typography, spacing, elevation tokens
    ├── api/
    │   ├── client.ts               # Fetch wrapper, X-Correlation-ID, error normalization
    │   ├── types.ts                # TypeScript mirrors of WorkflowExecutionResult, etc.
    │   ├── customerApi.ts          # Customer workflow & order queries/mutations
    │   └── reviewerApi.ts          # Reviewer queue, approve/reject, audit queries
    ├── auth/
    │   ├── AuthContext.tsx         # Session/role state (customer | reviewer) from /api/v1/auth/me
    │   └── RoleGuard.tsx           # Route-level UI guard (server still enforces auth)
    ├── components/
    │   ├── layout/                 # AppShell, TopNav, SideNav, SplitPane
    │   ├── workflow/               # WorkflowTimeline, StatusBadge, StageProgress
    │   ├── evidence/               # InvestigationFactsPanel, PolicyCitationCard, UntrustedText
    │   └── financial/              # RefundSummaryCard, RiskAssessmentCard, ApprovalActionModal
    ├── pages/
    │   ├── customer/               # SubmitRequestPage, CustomerWorkflowListPage, CustomerWorkflowDetailPage
    │   └── reviewer/               # ReviewerQueuePage, ReviewerWorkflowDetailPage, AuditLogPage
    └── utils/
        ├── currency.ts             # Integer minor-unit formatting (e.g. 150000 INR -> ₹1,500.00)
        └── sanitize.ts             # Plain-text escaping for untrusted model/customer strings
```

---

## 3. Route Map

### Public / Auth
- `/login` — Role-aware sign-in (maps to server-issued session/token; never trusts client-supplied `customer_id`).

### Customer Portal (`/customer/*`, role: `customer`)
- `/customer` → redirects to `/customer/requests`
- `/customer/requests` — **Previous & Active Support Requests:** Filterable table of the customer's own workflows with status badges (`running`, `needs_information`, `awaiting_approval`, `pending_verification`, `completed`, `escalated`, `rejected`, `failed`).
- `/customer/requests/new` — **Submit Support Request:** Order selector, item/quantity picker (`RefundItemRequest`), policy category hint, and request description.
- `/customer/requests/:threadId` — **Workflow Tracking & Resolution View:** Live stage timeline, investigation findings, policy evidence citations, proposed resolution, follow-up form (when `needs_information`), and final verification outcome.

### Support / Reviewer Operations (`/reviewer/*`, role: `reviewer`)
- `/reviewer` → redirects to `/reviewer/queue`
- `/reviewer/queue` — **Incoming & Pending Approval Queue:** Prioritized operational table (`awaiting_approval`, `escalated`, `pending_verification`, `failed`) sorted by risk level and SLA/expiry.
- `/reviewer/workflows/:threadId` — **Reviewer Case Workspace:** Split-pane inspection of customer/order investigation facts, policy citations & eligibility, deterministic `RefundCalculationService` breakdown, `RiskAssessmentResult` reason codes, approve/reject controls with mandatory comment option, and `Execution` / `Verification` cards.
- `/reviewer/workflows/:threadId/audit` — **Immutable Audit History:** Chronological `AuditEventRecord` timeline (`risk_assessed`, `approval_requested`, `approval_granted`/`rejected`, `execution_attempted`, `execution_outcome`, `outcome_verified`).

---

## 4. Component Hierarchy & State Management

- **Server State (TanStack Query):**
  - `["customer", "workflows"]` & `["customer", "workflow", threadId]` (auto-polls every `2s` while `workflow_status === "running"` or `"pending_verification"`, stops on terminal states).
  - `["reviewer", "queue"]`, `["reviewer", "workflow", threadId]`, `["reviewer", "audit", threadId]`.
  - Mutations (`startWorkflow`, `respondNeedsInfo`, `approveWorkflow`, `rejectWorkflow`) invalidate the corresponding workflow and queue keys on success; no optimistic updates for financial approvals.
- **UI State (Local React State):** Form inputs, selected order items, modal confirmation state for approve/reject, and filter tabs.
- **Loading & Error States:** Skeleton loaders for panes, inline normalized API error banners (`error_code` + `X-Correlation-ID` for supportability, never raw stack traces), and explicit retry buttons for `503` / network errors.

---

## 5. Backend API Mapping & Missing APIs

### 5.1 Existing Backend Capabilities (Observed)
- **HTTP Endpoints Currently Mounted (`app/main.py`, `app/api/routes/health.py`):**
  - `GET /` (welcome JSON)
  - `GET /health` (app + PostgreSQL health check)
  - `GET /metrics` (Prometheus metrics)
  - `correlation_context_middleware` (`X-Correlation-ID` / `X-Trace-ID` propagation)
- **Python Service Layer Ready (Not Yet Exposed Over HTTP):**
  - `SupportWorkflowService`: `start_workflow()`, `get_workflow_state()`, `approve_workflow_and_resume()`, `reject_workflow()`.
  - `HumanApprovalService`: `get_pending_for_workflow()`, `approve()`, `reject()`.
  - `AuditService`: `list_events_for_workflow()`.
  - `InvestigationService`, `PaymentService`, `TicketLifecycleService`: customer-scoped read queries.

### 5.2 Missing Backend APIs Required for Frontend (To Be Built in Future Tasks)

| Endpoint (Proposed) | Purpose | Backing Service / Gap |
| :--- | :--- | :--- |
| `POST /api/v1/auth/login`, `GET /api/v1/auth/me` | Authenticate user & resolve server-side `TrustedCustomerContext` or `TrustedReviewerContext`. | **Missing:** HTTP auth dependency & session/JWT validation. |
| `GET /api/v1/customer/orders` | List authenticated customer's orders & items for request submission. | Wraps `InvestigationService` / `OrderRepository` scoped by `context.customer_id`. |
| `POST /api/v1/customer/workflows` | Submit a new support request. | Wraps `SupportWorkflowService.start_workflow()`. |
| `GET /api/v1/customer/workflows` | List customer's past/active workflows. | **Missing:** `SupportWorkflowService` lacks a list-by-customer query (checkpoints only keyed by `thread_id`). |
| `GET /api/v1/customer/workflows/{thread_id}` | Inspect customer's own workflow state. | Wraps `SupportWorkflowService.get_workflow_state()`. |
| `POST /api/v1/customer/workflows/{thread_id}/respond` | Submit additional information when `workflow_status == needs_information`. | **Missing:** `SupportWorkflowService` needs a `resume_with_customer_input()` path for `NEEDS_INFORMATION`. |
| `GET /api/v1/reviewer/workflows` | List incoming/pending workflows & approval queue across customers. | **Missing:** Reviewer queue query over `ApprovalRequest` + workflow index table. |
| `GET /api/v1/reviewer/workflows/{thread_id}` | Full reviewer inspection view. | Wraps `get_workflow_state()` + `ApprovalRequestRecord` (requires reviewer-scoped read). |
| `POST /api/v1/reviewer/workflows/{thread_id}/approve` | Approve & resume execution. | Wraps `SupportWorkflowService.approve_workflow_and_resume()`. |
| `POST /api/v1/reviewer/workflows/{thread_id}/reject` | Reject pending approval. | Wraps `SupportWorkflowService.reject_workflow()`. |
| `GET /api/v1/reviewer/workflows/{thread_id}/audit` | Chronological `AuditEventRecord` list. | Wraps `AuditService.list_events_for_workflow()`. |
| Global Error Handlers & CORS | Map `OwnershipError`→`403`, `ResourceNotFoundError`→`404`, `ValidationError`/`BusinessRuleViolationError`→`422`/`409`; allow Vite dev origin. | **Missing** in `app/main.py`. |

---

## 6. User Journeys

1. **Submit Support Request:** Customer selects order/items (optional) and enters description → `POST /api/v1/customer/workflows` → navigates to `/customer/requests/:threadId` showing `WorkflowTimeline` (`investigation` → `policy` → `resolution`).
2. **Investigation & Policy Evidence:** Timeline updates via polling; `InvestigationFactsPanel` shows grounded facts and `PolicyCitationCard` shows `policy_id`, `policy_version`, `section`, and quoted `supporting_text`.
3. **Needs Information (`needs_information`):** System displays missing details prompt; customer submits clarification via `/respond` (proposed) to re-run resolution.
4. **Human Approval (`awaiting_approval`):** Customer sees `"Under supervisor review"` with SLA/expiry; workflow appears in `/reviewer/queue`.
5. **Reviewer Decision:** Reviewer inspects investigation facts, citations, `RefundSummaryCard` (minor units formatted), and `RiskAssessmentCard` (`reason_codes`), then clicks **Approve** or **Reject** (`POST .../approve` or `.../reject`).
6. **Execution & Verification:**
   - `completed`: Shows confirmed outcome (`succeeded`).
   - `pending_verification`: Shows honest `"Verification pending with payment provider"` banner (never claims success).
   - `escalated` / `rejected` / `failed` / `interrupted`: Shows clear, non-technical status banner and safe next-step guidance without exposing internal stack traces or provider secrets.

---

## 7. Security Model

- **Zero Client Trust:** The browser never constructs `TrustedCustomerContext`, `TrustedReviewerContext`, or `ExecutionAuthorization`, and never supplies `customer_id` or `reviewer_id` for authorization. FastAPI dependencies derive identity strictly from verified server session/JWT claims.
- **Strict Role & Ownership Isolation:** Customers can only query/view their own workflows (`OwnershipError` → `403`); reviewers require verified `reviewer` role (`TrustedReviewerContext`) and remain subject to server-side Separation of Duties.
- **No Direct Financial Execution:** The frontend cannot call payment/shipping gateways; approvals/rejections only invoke backend `approve`/`reject` endpoints.
- **Secret & PII Hygiene:** Backend DTOs exposed to the customer UI omit internal `provider_reference`, `idempotency_key`, `proposal_fingerprint`, and raw error traces.
- **Untrusted Model Output Rendering:** All LLM-generated text (`proposed_action`, `explanation`, `customer_facing_response`, `supporting_text`) is rendered strictly as escaped plain text (never `dangerouslySetInnerHTML` or raw HTML/Markdown injection).

---

## 8. Visual Design System (Restrained SaaS Operations Aesthetic)

- **Typography:** `Inter` (UI) + `JetBrains Mono` (thread IDs, policy IDs, minor-unit amounts, timestamps).
- **Color Palette:** Slate-neutral canvas (`#F8FAFC` background, `#FFFFFF` cards, `#E2E8F0` 1px borders), deep navy primary (`#0F172A`), muted indigo accent (`#3B82F6`), and semantic status pills:
  - `completed` / `approved`: Emerald (`#059669` on `#ECFDF5`)
  - `awaiting_approval` / `pending_verification` / `needs_information`: Amber (`#D97706` on `#FFFBEB`)
  - `escalated` / `rejected` / `failed`: Rose (`#DC2626` on `#FEF2F2`)
- **Layout:** Persistent left navigation + top bar with role indicator and `X-Correlation-ID` copyable debug chip; split-pane reviewer workspace (left: customer/investigation/policy evidence; right: financial summary, risk assessment, and approval actions).

---

## 9. Recommended Implementation Sequence

1. **Backend API & Auth Layer:** Add FastAPI auth dependencies (`TrustedCustomerContext` / `TrustedReviewerContext`), workflow index table/listing, `/respond` for `NEEDS_INFORMATION`, customer & reviewer `/api/v1/*` routes, CORS, and exception handlers.
2. **Frontend Scaffold:** Initialize `frontend/` with Vite + React + TypeScript + React Router + TanStack Query + CSS design tokens.
3. **Shared UI & API Client:** Build `client.ts` (with `X-Correlation-ID`), `StatusBadge`, `WorkflowTimeline`, `PolicyCitationCard`, `RefundSummaryCard`, and `RiskAssessmentCard`.
4. **Customer Portal:** Implement `/customer/requests`, `/customer/requests/new`, and `/customer/requests/:threadId`.
5. **Reviewer Workspace:** Implement `/reviewer/queue`, `/reviewer/workflows/:threadId`, and `/reviewer/workflows/:threadId/audit`.
6. **End-to-End Verification:** Test customer submission, `needs_information`, `awaiting_approval` → reviewer approve/reject, `pending_verification`, and cross-customer `403` isolation.
