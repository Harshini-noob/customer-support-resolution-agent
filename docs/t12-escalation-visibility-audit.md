# T12 Manual QA — Escalation Visibility Audit Report

**Date:** 2026-12-14  
**Mode:** Strict Read-Only Audit (no application files, database records, migrations, or workflows modified)  
**Target Workflow:** `WF-000028` (`thread_id = eebdef6c3d614bf790fe0ae41ee2401b`)

---

## 1. Executive Summary & Exact Root Cause

`WF-000028` is absent from the Reviewer Dashboard (`/reviewer`) and Approval Queue (`/reviewer/queue`) because **the reviewer list API only queries PostgreSQL `approval_requests`**, whereas **escalated workflows bypass `approval_request_node` and persist their escalation state solely inside LangGraph's SQLite checkpointer (`data/workflows/checkpoints.db`) and `workflow_references`**.

Specifically:
1. **Not a frontend filtering bug:** Neither `ReviewerDashboardPage` nor `ReviewerQueuePage` filters out escalated items — `GET /api/v1/reviewer/workflows` never returns them in the first place.
2. **Backend retrieval + missing PostgreSQL escalation persistence:** `ReviewerWorkspaceService.list_approval_workflows()` runs `SELECT * FROM approval_requests`. Because `escalation_node` routes directly to `END` without creating an `ApprovalRequest` or an escalation record in PostgreSQL, escalated workflows are invisible to any reviewer list query.
3. **Single-item detail works by UUID:** `GET /api/v1/reviewer/workflows/{thread_id}` reads from the SQLite checkpointer via `SupportWorkflowService.get_workflow_state_for_reviewer()`, so an authenticated reviewer *could* inspect `WF-000028` if given its `thread_id`, but there is no list endpoint or frontend inbox to discover it.

---

## 2. Current Architecture & Data Flow

### 2.1 Reviewer Backend API
- **List Endpoint (Dashboard & Queue):** `GET /api/v1/reviewer/workflows` ([`app/api/routes/reviewer.py`](file:///d:/customer-support-resolution-agent/app/api/routes/reviewer.py#L64-L99))
  - Calls `ReviewerWorkspaceService.list_approval_workflows()` ([`app/services/reviewer_workspace_service.py`](file:///d:/customer-support-resolution-agent/app/services/reviewer_workspace_service.py#L34-L61)).
  - Query: `select(ApprovalRequest)` with optional `ApprovalRequest.status == status` and `ApprovalRequest.risk_level == ...`, ordered by `ApprovalRequest.created_at.desc(), ApprovalRequest.id.desc()`.
  - Joins `WorkflowReferenceRepository.get_reference_map()` solely to attach `WF-XXXXXX` references to returned `ApprovalRequest` rows.
  - **Does not** scan SQLite checkpoints or query `workflow_references` for non-approval workflows.
- **Detail Endpoint:** `GET /api/v1/reviewer/workflows/{thread_id}` ([`app/api/routes/reviewer.py`](file:///d:/customer-support-resolution-agent/app/api/routes/reviewer.py#L101-L126))
  - Calls `SupportWorkflowService.get_workflow_state_for_reviewer()` ([`app/workflows/service.py`](file:///d:/customer-support-resolution-agent/app/workflows/service.py#L895-L905)), which reads the LangGraph SQLite checkpoint snapshot.

### 2.2 Escalation Routing & Persistence
- **Graph Routing:** In `route_after_resolution()` ([`app/workflows/graph.py`](file:///d:/customer-support-resolution-agent/app/workflows/graph.py#L125-L154), [`L252-L261`](file:///d:/customer-support-resolution-agent/app/workflows/graph.py#L252-L261), [`L293`](file:///d:/customer-support-resolution-agent/app/workflows/graph.py#L293)), `REQUIRES_HUMAN_REVIEW` (or `UNDETERMINED` / `ESCALATED`) without a proposal routes to `escalation_node` -> `END`, bypassing `risk_assessment_node` and `approval_request_node`.
- **Node Persistence:** `SupportWorkflowNodes.escalation_node()` ([`app/workflows/nodes.py`](file:///d:/customer-support-resolution-agent/app/workflows/nodes.py#L776-L795)) writes `current_stage="escalation"`, `workflow_status="escalated"`, `escalation_reason`, and `completion_metadata={"escalated": True, "human_review_recommended": True, ...}` into the LangGraph SQLite checkpoint state (`SupportWorkflowState` in [`app/workflows/state.py`](file:///d:/customer-support-resolution-agent/app/workflows/state.py#L21-L48)).
- **PostgreSQL Tables:** No `ApprovalRequest`, no dedicated escalation table row, and no `AuditEvent` row are created when `escalation_node` runs.

### 2.3 Reviewer Frontend
- **Pages:**
  - `ReviewerDashboardPage` ([`frontend/src/features/reviewer/ReviewerDashboardPage.tsx`](file:///d:/customer-support-resolution-agent/frontend/src/features/reviewer/ReviewerDashboardPage.tsx#L33-L46)) calls `useReviewerWorkflows({ limit: 50, offset: 0 })` and `useReviewerWorkflows({ status: "pending", limit: 5, offset: 0 })`.
  - `ReviewerQueuePage` ([`frontend/src/features/reviewer/ReviewerQueuePage.tsx`](file:///d:/customer-support-resolution-agent/frontend/src/features/reviewer/ReviewerQueuePage.tsx#L32-L65)) calls `useReviewerWorkflows(...)` against `ApprovalStatus` (`pending`, `approved`, `rejected`, `expired`, `cancelled`).
- **API Client & Hooks:** `reviewerApi` ([`frontend/src/features/reviewer/reviewerApi.ts`](file:///d:/customer-support-resolution-agent/frontend/src/features/reviewer/reviewerApi.ts#L32-L70)) and `useReviewerQueries.ts` ([`frontend/src/features/reviewer/useReviewerQueries.ts`](file:///d:/customer-support-resolution-agent/frontend/src/features/reviewer/useReviewerQueries.ts#L32-L100)) expose only `listWorkflows`, `getWorkflow`, `approveWorkflow`, `rejectWorkflow`, and `getWorkflowAudit`.
- **Router ([`frontend/src/app/router.tsx`](file:///d:/customer-support-resolution-agent/frontend/src/app/router.tsx#L57-L80)):** Only `/reviewer`, `/reviewer/queue`, `/reviewer/workflows/:threadId`, and `/reviewer/workflows/:threadId/audit` exist. There is no escalation inbox view or hook.

---

## 3. Verified Read-Only Inspection of `WF-000028`

| Source | Observed Finding |
| :--- | :--- |
| **PostgreSQL `workflow_references`** | `id=28`, `reference_number='WF-000028'`, `thread_id='eebdef6c3d614bf790fe0ae41ee2401b'`, `customer_id=19`, `created_at='2026-12-14 05:45:52.028167+00:00'` |
| **PostgreSQL `approval_requests`** | **`None`** (0 rows for `workflow_id='eebdef6c3d614bf790fe0ae41ee2401b'`) |
| **PostgreSQL `audit_events`** | **`[]`** (0 rows for `workflow_id='eebdef6c3d614bf790fe0ae41ee2401b'`) |
| **SQLite `checkpoints.db` (`6` checkpoints)** | `workflow_status='escalated'`, `current_stage='escalation'`, `node_sequence=['investigation_node', 'policy_node', 'resolution_node', 'escalation_node']`, `completion_metadata={'completed_at': '2026-12-14T05:48:22.039195+00:00', 'escalated': True, 'human_review_recommended': True}` |
| **Escalation Reason** | `"Customer request mentions potential special circumstances (damaged). Under POL-RET-001 Section 3 (Exceptions), requests involving special circumstances require human supervisor review and are never auto-approved or auto-rejected."` |
| **Reviewer List API (`GET /api/v1/reviewer/workflows`)** | **Not returned** (only queries `ApprovalRequest`) |

---

## 4. Existing Service Reuse & Recommended Minimal Escalation Inbox Architecture

- **Existing Service Capability:** `ReviewerWorkspaceService` ([`app/services/reviewer_workspace_service.py`](file:///d:/customer-support-resolution-agent/app/services/reviewer_workspace_service.py)) already enforces `_require_reviewer(reviewer)`, pagination bounds, customer summaries, and `AuditService` lookups, while `SupportWorkflowService.get_workflow_state_for_reviewer()` already loads escalated checkpoint details by `thread_id`. However, `ReviewerWorkspaceService` has no PostgreSQL table for escalations (because scanning SQLite checkpoints on every reviewer list request was explicitly avoided — see docstring on `list_approval_workflows()` line 43).
- **Recommended Minimal Architecture (Separate from Approval Queue):**
  1. **PostgreSQL `workflow_escalations` Table (New Alembic Migration):** Persist one row per escalated workflow (`id`, `workflow_id` UNIQUE, `customer_id`, `escalation_reason`, `source_stage`, `status` [`open` / `acknowledged` / `resolved`], `assigned_reviewer_id`, `resolution_notes`, `created_at`, `updated_at`), written inside `escalation_node` (or `SupportWorkflowService` post-run / node hook) along with an `AuditEvent` (`workflow_escalated`). Backfill existing escalated checkpoints (`WF-000028`, etc.) in the migration.
  2. **Dedicated Reviewer Escalation Endpoints:** Keep `GET /api/v1/reviewer/workflows` strictly for `ApprovalRequest` items so approval semantics never mix with non-proposal escalations. Add `GET /api/v1/reviewer/escalations` (backed by `ReviewerWorkspaceService.list_escalations()`) and `POST /api/v1/reviewer/escalations/{thread_id}/resolve` (or `/acknowledge`) for supervisor disposition without minting `ExecutionAuthorization` or mutating payments.
  3. **Frontend Escalation Inbox:** Add `/reviewer/escalations` route, `reviewerApi.listEscalations()`, and a dedicated Escalations tab/card on `ReviewerDashboardPage` linking to `/reviewer/workflows/:threadId` (or a dedicated escalation detail view).

---

## 5. Required Authorization, Audit Controls & Tests Before Implementation

- **Authorization:** Enforce `get_trusted_reviewer_context` (`role="reviewer"`) on all new escalation endpoints; never allow customer accounts to list or resolve escalations; never let escalation resolution trigger refunds or bypass `HumanApprovalService` / `ExecutionAuthorization`.
- **Audit Controls:** Emit append-only `AuditEvent` records (`workflow_escalated`, `escalation_acknowledged`, `escalation_resolved`) with `reviewer_id`, timestamp, and sanitized notes (no PII/secrets).
- **Tests Needed Before Implementation:**
  1. `escalation_node` persists `workflow_escalations` + `AuditEvent` idempotently without creating `ApprovalRequest`.
  2. `GET /api/v1/reviewer/escalations` returns `WF-000028`-style escalated workflows while `GET /api/v1/reviewer/workflows` remains approval-only.
  3. Customer JWT receives `403 Forbidden` on `/api/v1/reviewer/escalations*`.
  4. Resolving/acknowledging an escalation records an `AuditEvent` and never triggers payment execution.
  5. Frontend Vitest tests for `ReviewerDashboardPage` escalation count and `/reviewer/escalations` table/empty/error states.
