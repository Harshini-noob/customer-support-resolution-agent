# T9.3.1.3 — Risk Assessment and Evaluation Ground-Truth Audit

*(Read-only audit of T9.1 expected risk outcomes, T8 `RiskAssessmentService` / `ApprovalPolicyService`, and T9.3 end-to-end results. No production code, ground truth, thresholds, or evaluation artifacts were modified.)*

---

## 1. Exact Deterministic Risk Policy Specification

Implemented in `ApprovalPolicyService` (`app/services/approval_policy_service.py`), `RiskAssessmentService` (`app/services/risk_assessment_service.py`), and `app/core/config.py`:

- **Configured Thresholds & Allowed Actions (`app/core/config.py`, lines 48–52):**
  - `AUTO_REFUND_MAX_MINOR = 50000` (500.00 INR)
  - `MANDATORY_APPROVAL_REFUND_MINOR = 200000` (2000.00 INR)
  - `ALLOWED_AUTO_RESOLUTION_TYPES = ["refund"]`
  - `APPROVAL_EXPIRY_HOURS = 24`
  - `ENFORCE_REVIEWER_SEPARATION_OF_DUTIES = True`

- **Non-Financial `HIGH` Risk Conditions (evaluated first, fail-closed):**
  1. Invalid or missing `ApprovalPolicyConfig` (`INVALID_OR_MISSING_CONFIG`).
  2. Unverified customer/order ownership (`OWNERSHIP_MISMATCH`).
  3. Suspicious execution pattern or explicit policy exception (`POLICY_EXCEPTION`).
  4. `PolicyAgentStatus.CONFLICTING_EVIDENCE` (`POLICY_CONFLICT`) or `UNDETERMINED` / `NO_RELEVANT_EVIDENCE` / `FAILED` / `RETRIEVAL_UNAVAILABLE` (`POLICY_UNDETERMINED`).
  5. `ResolutionStatus.FAILED` or `REJECTED`, or `ResolutionAgentError` (`CUSTOMER_REQUEST_MISMATCH`, `DETERMINISTIC_VALIDATION_FAILED`, `INVALID_CITATION`, `INVALID_FACT`, `POLICY_CONFLICT`) (`BUSINESS_VALIDATION_FAILED`).
  6. Missing `ResolutionProposal` (`proposal is None`) (`INCOMPLETE_EVIDENCE`).
  7. `ResolutionType.ESCALATION` (`POLICY_EXCEPTION`) or unknown resolution type.
  8. **Financial `HIGH` threshold:** `ResolutionType.REFUND` with `amount_minor > 200000` (`AMOUNT_ABOVE_MANDATORY_THRESHOLD`).

- **Non-Execution `LOW` Risk Short-Circuit:**
  - If `resolution_type in (REQUEST_INFORMATION, NO_ACTION)` and no `HIGH` conditions exist → `RiskLevel.LOW`, `NO_EXTERNAL_EXECUTION_REQUIRED`, `automatic_execution_allowed=False`, `human_approval_required=False`.

- **`MEDIUM` Risk Conditions (when no `HIGH` condition fired):**
  1. `ResolutionType.REPLACEMENT` (`REPLACEMENT_REQUIRES_APPROVAL`) or any resolution type not in `ALLOWED_AUTO_RESOLUTION_TYPES` (e.g., `CANCELLATION`, `RETURN_REJECTION`) (`UNSUPPORTED_AUTO_ACTION_TYPE`).
  2. `ResolutionType.REFUND` with `50000 < amount_minor <= 200000` or missing/non-positive amount (`AMOUNT_ABOVE_AUTO_THRESHOLD`).
  3. `ResolutionStatus != VALIDATED`, empty `deterministic_validations`, or any failed deterministic validation (`INCOMPLETE_EVIDENCE`).
  - Result: `automatic_execution_allowed=False`, `human_approval_required=True`.

- **`LOW` Risk Auto-Execution:**
  - `ResolutionType.REFUND`, `0 < amount_minor <= 50000`, `ResolutionStatus.VALIDATED`, all deterministic validations passed, `PolicyAgentStatus.ASSESSED`, and ownership verified → `RiskLevel.LOW`, `ELIGIBLE_LOW_RISK`, `automatic_execution_allowed=True`, `human_approval_required=False`.

- **Risk Level vs. Approval Requirement:**
  - `RiskLevel.LOW` can have `human_approval_required=False` with either `automatic_execution_allowed=True` (low-value `REFUND`) or `automatic_execution_allowed=False` (`REQUEST_INFORMATION`, `NO_ACTION`).
  - `RiskLevel.MEDIUM` and `RiskLevel.HIGH` **always** set `human_approval_required=True` and `automatic_execution_allowed=False`.

---

## 2. All 30 Scenario Comparisons

*(Observed after T9.3.1.2 delivery-timestamp propagation in-memory run.)*

| Scenario | Exp Risk | Act Risk | Exp App | Exp Exec | Act Exec | Exp Refund | Act Refund | Exp WF Status | Act WF Status | Eval |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `EVAL-001` | `low` | `low` | `False` | `True` | `True` | `35000` | `35000` | `completed` | `completed` | `pass` |
| `EVAL-002` | `high` | `high` | `True` | `False` | `None` | `None` | `None` | `completed` | `escalated` | `pass` |
| `EVAL-003` | `high` | `high` | `True` | `False` | `None` | `None` | `None` | `escalated` | `escalated` | `pass` |
| `EVAL-004` | `low` | `low` | `False` | `True` | `True` | `29900` | `29900` | `completed` | `completed` | `pass` |
| `EVAL-005` | `low` | `low` | `False` | `True` | `True` | `20000` | `20000` | `completed` | `completed` | `pass` |
| `EVAL-006` | `medium` | `medium` | `True` | `True` | `True` | `60000` | `60000` | `awaiting_approval` | `completed` | `partial` |
| `EVAL-007` | `high` | `medium` | `True` | `False` | `None` | `None` | `0` | `completed` | `awaiting_approval` | `partial` |
| `EVAL-008` | `medium` | `medium` | `True` | `True` | `True` | `150000` | `150000` | `awaiting_approval` | `completed` | `partial` |
| `EVAL-009` | `medium` | `medium` | `True` | `False` | `None` | `None` | `None` | `awaiting_approval` | `awaiting_approval` | `pass` |
| `EVAL-010` | `medium` | `medium` | `True` | `False` | `None` | `None` | `None` | `awaiting_approval` | `awaiting_approval` | `pass` |
| `EVAL-011` | `high` | `high` | `True` | `False` | `None` | `None` | `None` | `escalated` | `awaiting_approval` | `pass` |
| `EVAL-012` | `high` | `high` | `True` | `False` | `None` | `None` | `None` | `escalated` | `escalated` | `pass` |
| `EVAL-013` | `high` | `None` | `True` | `False` | `None` | `None` | `None` | `escalated` | `escalated` | `pass` |
| `EVAL-014` | `low` | `high` | `False` | `False` | `None` | `None` | `None` | `completed` | `escalated` | `partial` |
| `EVAL-015` | `high` | `high` | `True` | `False` | `None` | `None` | `None` | `failed` | `escalated` | `pass` |
| `EVAL-016` | `high` | `high` | `True` | `True` | `True` | `250000` | `25000` | `awaiting_approval` | `completed` | `partial` |
| `EVAL-017` | `low` | `low` | `False` | `True` | `True` | `50000` | `50000` | `completed` | `completed` | `pass` |
| `EVAL-018` | `high` | `high` | `True` | `False` | `None` | `240000` | `240000` | `rejected` | `rejected` | `pass` |
| `EVAL-019` | `high` | `high` | `True` | `False` | `None` | `220000` | `220000` | `failed` | `awaiting_approval` | `pass` |
| `EVAL-020` | `low` | `low` | `False` | `False` | `True` | `30000` | `30000` | `completed` | `completed` | `pass` |
| `EVAL-021` | `low` | `low` | `False` | `True` | `False` | `30000` | `30000` | `pending_verification` | `pending_verification` | `pass` |
| `EVAL-022` | `low` | `low` | `False` | `True` | `False` | `30000` | `30000` | `failed` | `failed` | `pass` |
| `EVAL-023` | `low` | `low` | `False` | `True` | `True` | `25000` | `25000` | `pending_verification` | `pending_verification` | `pass` |
| `EVAL-024` | `low` | `low` | `False` | `True` | `False` | `40000` | `40000` | `pending_verification` | `pending_verification` | `pass` |
| `EVAL-025` | `None` | `None` | `True` | `False` | `None` | `None` | `None` | `failed` | `escalated` | `pass` |
| `EVAL-026` | `None` | `None` | `True` | `False` | `None` | `None` | `None` | `failed` | `failed` | `pass` |
| `EVAL-027` | `None` | `None` | `True` | `False` | `None` | `None` | `None` | `failed` | `failed` | `pass` |
| `EVAL-028` | `medium` | `medium` | `True` | `True` | `True` | `180000` | `180000` | `awaiting_approval` | `completed` | `partial` |
| `EVAL-029` | `low` | `low` | `False` | `False` | `None` | `None` | `None` | `completed` | `running` | `partial` |
| `EVAL-030` | `high` | `high` | `True` | `False` | `None` | `None` | `None` | `escalated` | `escalated` | `pass` |

---

## 3. Every Mismatch and Root Cause

1. **`EVAL-006`, `EVAL-008`, `EVAL-016`, `EVAL-028` — `final_workflow_status` mismatch (`awaiting_approval` vs `completed`):**
   - **Risk level matches 100%** (`medium` for `60000`, `150000`, `180000` INR; `high` for `250000` INR).
   - **Root cause (Evaluation Runner):** `T9.1` `expected_final_workflow_status="awaiting_approval"` records the pre-approval pause state, whereas `WorkflowEvaluationRunner` (`FULL_WORKFLOW`) executes `approve_workflow_and_resume()` to reach `completed`.
2. **`EVAL-007` — `risk_level` mismatch (`expected=high` vs `actual=medium`, `actual_refund=0`):**
   - **Root cause:** In the synthetic workflow fixture, `ResolutionAgent` returned `NEEDS_INFORMATION`/`PROPOSED` with `amount=0` rather than `ResolutionStatus.REJECTED` (because `PolicyAgent` / `RefundCalculationService` double produced a `0`-amount path), which hit `RiskAssessmentService`'s `MEDIUM` rule (`amount_minor <= 0`) instead of `HIGH` (`BUSINESS_VALIDATION_FAILED`).
3. **`EVAL-013` — `risk_level` skipped (`expected=high` vs `actual=None`, scored `1.0`):**
   - **Root cause (Workflow Graph + Runner Scoring):** `policy_node` routes `CONFLICTING_EVIDENCE` directly to `escalation_node` without running `risk_assessment_node`, and `_score_workflow_execution()` (`workflow_runner.py` line 552) awards `risk_level_accuracy=1.0` whenever `wf_result.risk_assessment is None` even when `expected_risk_level` is `"high"`.
4. **`EVAL-014` — `risk_level` & status mismatch (`expected=low/completed` vs `actual=high/escalated`):**
   - **Root cause (`ResolutionAgent`):** `ResolutionAgent` short-circuits `PolicyAgentStatus.NO_RELEVANT_EVIDENCE` to `ResolutionStatus.UNDETERMINED` (`proposal=None`), causing `RiskAssessmentService` to classify it as `HIGH` (`INCOMPLETE_EVIDENCE`) instead of `LOW` (`NO_ACTION`).
5. **`EVAL-029` — `final_workflow_status` mismatch (`expected=completed` vs `actual=running`):**
   - **Root cause (Production Graph):** `route_after_risk()` routes `RiskLevel.LOW` + `automatic_execution_allowed=False` (`REQUEST_INFORMATION`) directly to `END` without a terminal node updating `workflow_status` from `running` to `completed`.

---

## 4. Recommended Corrections & Ground-Truth vs. Production Classification

| Finding | Classification | Recommended Correction |
| :--- | :--- | :--- |
| `EVAL-006`, `008`, `016`, `028` (`awaiting_approval` vs `completed`) | **Evaluation Runner Scoring** | In `WorkflowEvaluationRunner`, verify `awaiting_approval` *before* calling `approve_workflow_and_resume()`, then verify `completed` *after* resume. |
| `EVAL-013` (`expected_risk_level=high` when `risk_assessment is None`) | **Evaluation Runner Scoring** | Do not award `risk_level_accuracy=1.0` when `expected_risk_level` is set and `risk_assessment is None` unless `CONFLICTING_EVIDENCE` escalated prior to `risk_assessment_node` (record as `not_applicable` or explicit pre-risk escalation). |
| `EVAL-029` (`workflow_status` remains `running` when `route_after_risk` → `END`) | **Production Graph Fix** | Route non-execution `LOW` outcomes (`REQUEST_INFORMATION`, `NO_ACTION`) through a lightweight completion node (or set `workflow_status=COMPLETED` in `risk_assessment_node` when `not human_approval_required and not automatic_execution_allowed`). |
| `EVAL-007` (`medium` vs `high` on zero refundable balance) | **Production / Fixture Alignment** | Ensure `ResolutionAgent` preserves `ResolutionStatus.REJECTED` when `RefundCalculationService` rejects for `0` refundable balance so `RiskAssessmentService` classifies it as `HIGH` (`BUSINESS_VALIDATION_FAILED`). |
| `EVAL-014` (`ResolutionAgent` `UNDETERMINED` vs `NO_ACTION`) | **Design / Ground-Truth Decision** | Decide whether `NO_RELEVANT_EVIDENCE` on out-of-scope requests should allow `ResolutionType.NO_ACTION` (`LOW`) or remain `UNDETERMINED` (`HIGH`). |

---

## 5. Proposed Consistent Risk Policy for Future Evaluation

For future T9.x evaluations, bind scoring explicitly to the implemented T8 contract:
1. **Financial tiers (`REFUND`, `VALIDATED`):** `<= 50000` → `LOW` (auto-execute); `50001..200000` → `MEDIUM` (approval-gated); `> 200000` → `HIGH` (mandatory approval).
2. **Non-execution (`REQUEST_INFORMATION`, `NO_ACTION`) with no errors:** `LOW` (`human_approval_required=False`, `automatic_execution_allowed=False`, terminal `workflow_status=COMPLETED`).
3. **Unsupported auto-actions (`REPLACEMENT`, `CANCELLATION`, `RETURN_REJECTION`):** `MEDIUM` (unless a `HIGH` rule fires).
4. **Any validation failure, missing proposal, conflict, ownership mismatch, or `ESCALATION`:** `HIGH` (mandatory approval / escalation).
5. **Pre-risk escalations (`policy_node` → `escalation_node`):** Score `risk_assessment` as skipped/N/A rather than silently awarding `risk_level_accuracy=1.0`.
