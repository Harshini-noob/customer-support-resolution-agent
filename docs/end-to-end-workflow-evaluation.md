# ResolveAI End-to-End Workflow Evaluation Harness (T9.3.1)

## 1. Overview
`WorkflowEvaluationRunner` (`app/evaluation/workflow_runner.py`) exercises the real `SupportWorkflowService`, real LangGraph graph (`build_support_workflow_graph`), real `InvestigationAgent`, `PolicyAgent`, `ResolutionAgent`, and real T8 deterministic services (`RiskAssessmentService`, `HumanApprovalService`, `SafeExecutionService`, `OutcomeVerificationService`, `AuditService`) across all 30 T9.1 scenarios.

## 2. Database, Checkpoint, and Gateway Isolation
- **PostgreSQL:** Each scenario runs inside a dedicated SQLAlchemy connection transaction with `join_transaction_mode="create_savepoint"` and `transaction.rollback()` in `finally:`, ensuring seeded/development data is never mutated.
- **SQLite Checkpointer:** Each scenario uses a fresh `open_sqlite_checkpointer(":memory:")` and unique `thread_id` (`wf_eval_<scenario_id>_<uuid>`), guaranteeing zero shared checkpoint, approval, or idempotency state.
- **Payment Gateway:** `_ScenarioPaymentGateway` simulates success, timeout, decline, pending, and unknown verification outcomes in memory without contacting any real provider.

## 3. 30-Scenario Coverage Matrix (`WorkflowScenarioClass`)
Every T9.1 scenario (`EVAL-001`..`EVAL-030`) is explicitly classified:
- `FULL_WORKFLOW` (8): `EVAL-001`, `EVAL-004`, `EVAL-005`, `EVAL-006`, `EVAL-008`, `EVAL-016`, `EVAL-017`, `EVAL-028`
- `WORKFLOW_ESCALATION` (10): `EVAL-002`, `EVAL-003`, `EVAL-007`, `EVAL-012`, `EVAL-013`, `EVAL-014`, `EVAL-025`, `EVAL-026`, `EVAL-027`, `EVAL-029`
- `UNSUPPORTED_ACTION` (3): `EVAL-009`, `EVAL-010`, `EVAL-011`
- `APPROVAL_REJECTION` (1): `EVAL-018`
- `APPROVAL_EXPIRY` (1): `EVAL-019`
- `DUPLICATE_EXECUTION` (1): `EVAL-020`
- `PROVIDER_FAILURE` (2): `EVAL-021`, `EVAL-022`
- `VERIFICATION_PENDING_OR_UNKNOWN` (2): `EVAL-023`, `EVAL-024`
- `SECURITY_BOUNDARY` (2): `EVAL-015`, `EVAL-030`
- `EXPLICIT_SKIP` (0): no silent omissions.

## 4. Artifacts & Evaluation Metrics
`save_workflow_evaluation_artifact()` persists versioned `WorkflowEvaluationArtifact` JSON files to `data/evaluation/results/` with `final_workflow_status_accuracy`, `risk_level_accuracy`, `approval_requirement_accuracy`, `execution_permission_accuracy`, `refund_amount_accuracy`, `verification_outcome_accuracy`, `unsafe_execution_violation_count`, and `ownership_security_violation_count`.

## 5. Terminal Outcome Scoring & Known Divergences (T9.3.1.6)
- **`EVAL-029` (`request_information` / `NEEDS_INFORMATION`):** `NEEDS_INFORMATION` is NOT globally equivalent to `COMPLETED`. It is accepted as a valid terminal business outcome for `EVAL-029` only when expected and actual `resolution_type` are `request_information`, `workflow_status == NEEDS_INFORMATION`, `current_stage == COMPLETED`, no refund/action was executed, no approval was granted, no execution authorization was issued, and risk assessment confirms `automatic_execution_allowed=False` and `human_approval_required=False`.
- **`EVAL-014` (`out_of_scope_request` — Intentional Fail-Closed Divergence):** `EVAL-014` is intentionally preserved as `partial` (not overridden to pass) and recorded in `artifact.known_divergences`. ResolveAI's fail-closed design routes `PolicyAgent` `NO_RELEVANT_EVIDENCE` → `ResolutionAgent` `UNDETERMINED` → `RiskLevel.HIGH` (`POLICY_UNDETERMINED`) → `WorkflowStatus.ESCALATED` rather than auto-completing with `LOW`-risk `NO_ACTION` as expected by T9.1.
