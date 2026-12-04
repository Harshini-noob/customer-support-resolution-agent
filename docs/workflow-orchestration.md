# ResolveAI LangGraph Workflow Orchestration (T7)

## 1. Overview

The `app/workflows/` package connects `InvestigationAgent`, `PolicyAgent`, and `ResolutionAgent` into a stateful, proposal-only LangGraph `StateGraph` with local SQLite checkpointing (`AsyncSqliteSaver`).

## 2. State Schema (`SupportWorkflowState`)

Defined in `app/workflows/state.py`:
- `thread_id`, `customer_id` (server-controlled integer only), `customer_request`, `order_id`, `selected_refund_items`, `requested_policy_categories`
- Serialized agent outputs: `investigation_result`, `policy_result`, `resolution_result`
- Execution tracking: `current_stage` (`WorkflowStage`), `workflow_status` (`WorkflowStatus`), `investigation_attempts`, `policy_attempts`, `resolution_attempts`, `node_sequence`, `errors` (`WorkflowErrorRecord`), `escalation_reason`, `started_at`, `updated_at`, `completion_metadata`.

**Security:** `TrustedCustomerContext` and private capability tokens are **never** stored in checkpoint state; they are passed at runtime via `RunnableConfig(configurable={"trusted_customer_context": ...})`.

## 3. Graph Topology & Conditional Routing

```text
START
  └─> investigation_node
        ├─ (COMPLETED) ──────────────────────> policy_node
        ├─ (PROVIDER_UNAVAILABLE & retries) ─> investigation_node
        ├─ (MAX_ROUNDS / needs_escalation) ──> escalation_node ─> END
        └─ (unrecoverable failure) ──────────> failure_node ────> END

policy_node
  ├─ (ASSESSED / UNDETERMINED / NO_RELEVANT_EVIDENCE) ─> resolution_node
  ├─ (PROVIDER/RETRIEVAL_UNAVAILABLE & retries) ───────> policy_node
  ├─ (CONFLICTING_EVIDENCE) ───────────────────────────> escalation_node ─> END
  └─ (unrecoverable failure) ──────────────────────────> failure_node ────> END

resolution_node
  ├─ (FAILED) ─────────────────────────────────────────> failure_node ────> END
  └─ (VALIDATED/PROPOSED/REJECTED/NEEDS_INFO/ESCALATE) ─> END
```

## 4. Checkpointing, Thread Ownership & Resume Semantics

- Uses `langgraph-checkpoint-sqlite` (`AsyncSqliteSaver`) against `WORKFLOW_CHECKPOINT_DB_PATH` (default `data/workflows/checkpoints.db`).
- `SupportWorkflowService` (`app/workflows/service.py`) provides `start_workflow`, `get_workflow_state`, and `resume_workflow`.
- Every lookup/resume enforces `state["customer_id"] == context.customer_id` (raising `OwnershipError` on mismatch).
- **Conservative Resume:** Terminal workflows (`COMPLETED`, `ESCALATED`, `FAILED`) cannot be resumed. Interrupted workflows resume from their pending node with a fresh server-side `TrustedCustomerContext`.

## 5. Safety Guarantees & Limitations

- Proposal-only: no payment/shipping gateways or execution tools are exposed to any node.
- Human-approval interrupts (T8) and HTTP/UI endpoints (T10) are not yet implemented.
