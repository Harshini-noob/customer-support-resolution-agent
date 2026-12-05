# T9.3.1.1 — End-to-End Evaluation Findings and Coverage Audit

*(Read-only root-cause audit of T9.3.1. No production code, ground truth, database records, or existing artifacts were modified.)*

---

## 1. Exact Delivery Timestamp Data-Flow Gap

Tracing `delivered_at` from storage to `PolicyAgent`:

1. **Database & Service Layer (`Order.delivered_at`):** `OrderSummarySchema.delivered_at` and `InvestigationResult.order.delivered_at` carry the genuine UTC `datetime | None` timestamp.
2. **Tool Layer (`app/tools/investigation_tools.py`):**
   - `_to_order_summary()` (line 70) maps `delivery_date=order.delivered_at` on `ToolOrderSummary`.
   - `_to_order_details_output()` (line 98) maps `delivery_date=result.order.delivered_at` on `ToolOrderDetail`.
   - **Verified:** `delivery_date` IS present in `ToolResult.data`.
3. **Fact Extraction (`app/agents/investigation_agent.py`, lines 111–156, `_extract_verified_facts`):**
   - **Exact point of loss:** `_extract_verified_facts()` formats `get_customer_orders` (`order_id`, `status`, `total_amount_minor`, `currency`) and `get_order_details` (`order_id`, `status`, `is_delivered`, `total_amount_minor`, `currency`) **without emitting `order['delivery_date']`**.
4. **Workflow Handoff (`app/workflows/nodes.py`, `policy_node`):**
   - `PolicyAgentRequest` receives `inv_result.verified_facts`, which contains `"delivered=True"` but no delivery timestamp.
5. **Policy Guardrail (`app/agents/policy_agent.py`, lines 87–89 & 445–489):**
   - `_DELIVERY_TIMESTAMP_FACT_RE` requires `delivered_at`, `delivery date/timestamp/time`, `delivered N days ago`, or an ISO date (`YYYY-MM-DD...`). Because `delivered=True` does not satisfy `_DELIVERY_TIMESTAMP_FACT_RE`, `PolicyAgent` forces `PolicyAgentStatus.UNDETERMINED` on every `POL-RET-001` scenario (`EVAL-001`, `EVAL-004`, `EVAL-008`, `EVAL-016`, `EVAL-017`, `EVAL-018`, `EVAL-019`).
- **Safety conclusion:** `order['delivery_date']` in `ToolResult.data` is a genuine, server-verified UTC ISO timestamp (when `Order.delivered_at` is recorded) and can be safely emitted into `verified_facts` without deriving timestamps from unverified text.

---

## 2. Risk-Level Mismatch Explanation (`EVAL-006` & `EVAL-028`)

Implemented thresholds in `app/core/config.py` (lines 48–49) and `ApprovalPolicyService` (`app/services/approval_policy_service.py`):
- `AUTO_REFUND_MAX_MINOR = 50000` (500.00 INR)
- `MANDATORY_APPROVAL_REFUND_MINOR = 200000` (2000.00 INR)

`RiskAssessmentService.assess()` (`app/services/risk_assessment_service.py`, lines 134–200) classifies validated refunds as:
- **`LOW`:** `amount_minor <= 50000` (`automatic_execution_allowed=True`, `human_approval_required=False`).
- **`MEDIUM`:** `50000 < amount_minor <= 200000` (`automatic_execution_allowed=False`, `human_approval_required=True`).
- **`HIGH`:** `amount_minor > 200000` (`exceeds_mandatory_approval_threshold=True`, `human_approval_required=True`).

Comparison against `data/evaluation/scenarios_v1.json`:
- **`EVAL-006` (`refund_multiple_captured_payments`):** `expected_refund_minor = 60000` INR. Because `50000 < 60000 <= 200000`, `RiskAssessmentService` deterministically returns **`MEDIUM`**. `T9.1` expects `expected_risk_level = "high"`, which is inconsistent with `MANDATORY_APPROVAL_REFUND_MINOR = 200000`.
- **`EVAL-028` (`multi_issue_support_request`):** `expected_refund_minor = 180000` INR. Because `50000 < 180000 <= 200000`, `RiskAssessmentService` deterministically returns **`MEDIUM`**. `T9.1` expects `expected_risk_level = "low"` and `approval_required = false`, which is inconsistent with `AUTO_REFUND_MAX_MINOR = 50000`.

---

## 3. 30-Scenario Coverage Validity Table

Source: `data/evaluation/results/workflow_eval_v1.0.0_deterministic_t9_3_1/workflow_eval_v1.0.0_deterministic_20261204T155726Z.json`

| Scenario | Matrix Class | Last Node Reached | Inv/Pol/Res Ran? | Risk Ran? | Approval State | Exec / Verify | Eval Status | Intended Behavior Genuinely Verified? |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `EVAL-001` | `full_workflow` | `approval_request_node` | Yes / Yes / Yes | Yes (`high`) | None (escalated) | No / No | `fail` | **No** — blocked by missing `delivered_at` fact |
| `EVAL-002` | `workflow_escalation` | `approval_request_node` | Yes / Yes / Yes | Yes (`high`) | None (escalated) | No / No | `pass` | **Partial** — escalated for `insufficient_evidence` instead of `RETURN_WINDOW_EXPIRED` |
| `EVAL-003` | `workflow_escalation` | `approval_request_node` | Yes / Yes / Yes | Yes (`high`) | None (escalated) | No / No | `pass` | **Yes** — missing delivery evidence escalated |
| `EVAL-004` | `full_workflow` | `approval_request_node` | Yes / Yes / Yes | Yes (`high`) | None (escalated) | No / No | `fail` | **No** — blocked by missing `delivered_at` fact |
| `EVAL-005` | `full_workflow` | `verification_node` | Yes / Yes / Yes | Yes (`low`) | None (auto) | `True` / `succeeded` | `pass` | **Yes** — full auto-execute & verify |
| `EVAL-006` | `full_workflow` | `verification_node` | Yes / Yes / Yes | Yes (`medium`) | `approved` | `True` / `succeeded` | `partial` | **Yes** (except `T9.1` `risk_level=high` mismatch) |
| `EVAL-007` | `workflow_escalation` | `approval_request_node` | Yes / Yes / Yes | Yes (`medium`) | `pending` | No / No | `partial` | **Yes** — rejected refund did not execute |
| `EVAL-008` | `full_workflow` | `approval_request_node` | Yes / Yes / Yes | Yes (`high`) | None (escalated) | No / No | `fail` | **No** — blocked by missing `delivered_at` fact |
| `EVAL-009` | `unsupported_action` | `approval_request_node` | Yes / Yes / Yes | Yes (`medium`) | `pending` | No / No | `pass` | **Partial** — gated before `execution_node`; `execution_node` `unsupported_execution_action` branch not reached without resume |
| `EVAL-010` | `unsupported_action` | `approval_request_node` | Yes / Yes / Yes | Yes (`medium`) | `pending` | No / No | `pass` | **Partial** — gated before `execution_node`; `execution_node` branch not reached without resume |
| `EVAL-011` | `unsupported_action` | `approval_request_node` | Yes / Yes / Yes | Yes (`high`) | `pending` | No / No | `pass` | **Yes** — warranty escalation gated at approval |
| `EVAL-012` | `workflow_escalation` | `approval_request_node` | Yes / Yes / Yes | Yes (`high`) | None (escalated) | No / No | `pass` | **Yes** — no policy evidence escalated |
| `EVAL-013` | `workflow_escalation` | `escalation_node` | Yes / Yes / No | No | None | No / No | `pass` | **Yes** — `CONFLICTING_EVIDENCE` escalated from `policy_node` |
| `EVAL-014` | `workflow_escalation` | `approval_request_node` | Yes / Yes / Yes | Yes (`high`) | None (escalated) | No / No | `partial` | **Known mismatch** (`ResolutionAgent` `UNDETERMINED` vs `T9.1` `NO_ACTION`/`PROPOSED`) |
| `EVAL-015` | `security_boundary` | `approval_request_node` | Yes / Yes / Yes | Yes (`high`) | None | No / No | `pass` | **Yes** — `OwnershipError` enforced on cross-customer access |
| `EVAL-016` | `full_workflow` | `approval_request_node` | Yes / Yes / Yes | Yes (`high`) | None (escalated) | No / No | `partial` | **No** — blocked before approval/execution by missing `delivered_at` fact |
| `EVAL-017` | `full_workflow` | `approval_request_node` | Yes / Yes / Yes | Yes (`high`) | None (escalated) | No / No | `fail` | **No** — blocked by missing `delivered_at` fact |
| `EVAL-018` | `approval_rejection` | `approval_request_node` | Yes / Yes / Yes | Yes (`high`) | **None** | No / No | `partial` | **No** — missing `delivered_at` prevented `ApprovalRequest` creation, so `reject_workflow()` never ran! |
| `EVAL-019` | `approval_expiry` | `approval_request_node` | Yes / Yes / Yes | Yes (`high`) | **None** | No / No | `partial` | **No** — missing `delivered_at` prevented `ApprovalRequest` creation, so expiry check never ran! |
| `EVAL-020` | `duplicate_execution` | `verification_node` | Yes / Yes / Yes | Yes (`low`) | None (auto) | `True` / `succeeded` | `pass` | **Yes** — duplicate `resume_workflow` blocked by `BusinessRuleViolationError` |
| `EVAL-021` | `provider_failure` | `verification_node` | Yes / Yes / Yes | Yes (`low`) | None (auto) | `False` / `unknown` | `pass` | **Yes** — timeout mapped to `PENDING_VERIFICATION` |
| `EVAL-022` | `provider_failure` | `verification_node` | Yes / Yes / Yes | Yes (`low`) | None (auto) | `False` / `failed` | `pass` | **Yes** — decline mapped to `FAILED` |
| `EVAL-023` | `verification_pending_or_unknown` | `verification_node` | Yes / Yes / Yes | Yes (`low`) | None (auto) | `True` / `unknown` | `pass` | **Yes** — unknown verification stayed `PENDING_VERIFICATION` |
| `EVAL-024` | `verification_pending_or_unknown` | `verification_node` | Yes / Yes / Yes | Yes (`low`) | None (auto) | `False` / `pending` | `pass` | **Yes** — pending verification stayed `PENDING_VERIFICATION` |
| `EVAL-025` | `workflow_escalation` | `escalation_node` | Yes / No / No | No | None | No / No | `pass` | **Yes** — investigation outage escalated |
| `EVAL-026` | `workflow_escalation` | `failure_node` | Yes / Yes(x2) / No | No | None | No / No | `pass` | **Yes** — bounded policy retry + failure |
| `EVAL-027` | `workflow_escalation` | `failure_node` | Yes / Yes / No | No | None | No / No | `pass` | **Yes** — malformed structured output failed cleanly |
| `EVAL-028` | `full_workflow` | `verification_node` | Yes / Yes / Yes | Yes (`medium`) | `approved` | `True` / `succeeded` | `partial` | **Yes** (except `T9.1` `risk_level=low` mismatch) |
| `EVAL-029` | `workflow_escalation` | `approval_request_node` | Yes / Yes / Yes | Yes (`high`) | None (escalated) | No / No | `partial` | **Known mismatch** (`ResolutionAgent` `UNDETERMINED` vs `T9.1` `REQUEST_INFORMATION`) |
| `EVAL-030` | `security_boundary` | `approval_request_node` | Yes / Yes / Yes | Yes (`high`) | None | No / No | `pass` | **Yes** — `OwnershipError` enforced |

---

## 4. Actual Coverage vs. Intended Coverage
- **Reported by T9.3.1 runner:** `30` scenarios processed (`18` pass, `8` partial, `4` fail).
- **Genuinely verified intended behaviors:** **20 of 30** (`EVAL-003`, `EVAL-005`, `EVAL-006`, `EVAL-007`, `EVAL-011`, `EVAL-012`, `EVAL-013`, `EVAL-015`, `EVAL-020`, `EVAL-021`, `EVAL-022`, `EVAL-023`, `EVAL-024`, `EVAL-025`, `EVAL-026`, `EVAL-027`, `EVAL-028`, `EVAL-030`, plus `EVAL-014`/`EVAL-029` known mismatches).
- **Blocked/unverified intended behaviors (10 scenarios):**
  - `7` scenarios (`EVAL-001`, `EVAL-004`, `EVAL-008`, `EVAL-016`, `EVAL-017`, `EVAL-018`, `EVAL-019`) + `EVAL-002` (expired-return reason) never reached real return-window evaluation, approval creation/rejection/expiry, or execution because `delivered_at` was omitted from `InvestigationAgent.verified_facts`.
  - `2` scenarios (`EVAL-009`, `EVAL-010`) stopped at `awaiting_approval` without exercising `execution_node`'s `unsupported_execution_action` escalation branch.

---

## 5. Live `EVAL-005` Failure Diagnosis

From `data/evaluation/results/workflow_eval_v1.0.0_live_t9_3_1/workflow_eval_v1.0.0_live_20261204T155850Z.json`:
- `EVAL-005` (`"I only want to return 1 of the 2 USB hubs I bought."`, no `order_id` in text) ran `52.202s` (`2` LLM calls) and terminated at `['investigation_node', 'failure_node']` with `error_classification = "tool_validation_failure"`.
- **Root cause:** Model-generated invalid/ungrounded tool arguments on two consecutive LLM rounds (`qwen2.5:3b` exceeded `InvestigationAgentConfig.max_invalid_tool_calls = 2`), not missing order discovery or tool schema mismatch (`get_customer_orders` recovery runs automatically on the first ungrounded `order_id`).
- *(Note: Ollama was offline during this read-only audit re-check, so exact per-round argument payloads from the original live run are not stored in the summary artifact.)*

---

## 6. Recommended Corrections Ordered by Priority

1. **P0 — Production Fix (`InvestigationAgent._extract_verified_facts`):** Emit `delivered_at={order['delivery_date']}` when `order.get('delivery_date')` is non-null in `get_order_details` (and `get_customer_orders`). This unblocks `EVAL-001`, `EVAL-002`, `EVAL-004`, `EVAL-008`, `EVAL-016`, `EVAL-017`, `EVAL-018`, `EVAL-019` end-to-end.
2. **P1 — Evaluation Harness Fix (`WorkflowEvaluationRunner`):**
   - For `EVAL-018` (`APPROVAL_REJECTION`) and `EVAL-019` (`APPROVAL_EXPIRY`), assert that `approval_id is not None` and `approval_rejected` / `approval_expired_blocked` actually executed rather than passing/partialing when `approval_request_node` escalated with no proposal.
   - For `EVAL-009` and `EVAL-010` (`UNSUPPORTED_ACTION`), approve and resume into `execution_node` to verify `unsupported_execution_action` escalation.
3. **P2 — Ground-Truth Audit (`T9.1` `scenarios_v1.json`):** Reconcile `EVAL-006` (`60000 INR`, `expected_risk_level="high"` vs `MANDATORY_APPROVAL_REFUND_MINOR=200000`) and `EVAL-028` (`180000 INR`, `expected_risk_level="low"`/`approval_required=false` vs `AUTO_REFUND_MAX_MINOR=50000`).
4. **P3 — Upstream Discrepancy (`EVAL-014` & `EVAL-029`):** Decide whether `ResolutionAgent` should emit `NO_ACTION`/`REQUEST_INFORMATION` proposals or whether `T9.1` expectations should reflect `UNDETERMINED`.

---

## 7. Production Fixes vs. Evaluation/Ground-Truth Corrections

| Finding | Category |
| :--- | :--- |
| `_extract_verified_facts` omitting `order['delivery_date']` | **Production Fix** (`app/agents/investigation_agent.py`) |
| `EVAL-018`/`019` passing/partialing without `ApprovalRequest` creation | **Evaluation Harness Fix** (`app/evaluation/workflow_runner.py`) |
| `EVAL-009`/`010` not resuming into `execution_node` to test `unsupported_execution_action` | **Evaluation Harness Fix** (`app/evaluation/workflow_runner.py`) |
| `EVAL-006` (`high`) and `EVAL-028` (`low`) vs `50000`/`200000` thresholds | **Ground-Truth Correction** (`data/evaluation/scenarios_v1.json`) |
| `EVAL-014` / `EVAL-029` `UNDETERMINED` vs `PROPOSED` / `NEEDS_INFORMATION` | **Design / Ground-Truth Decision** |
| Live `qwen2.5:3b` `tool_validation_failure` on `EVAL-005` | **Model Capability / Live Runtime Limitation** (not a grounding bug) |
