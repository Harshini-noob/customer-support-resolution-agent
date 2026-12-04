# ResolveAI Resolution Agent Evaluation Runner (T9.2.4)

## 1. Overview
`ResolutionEvaluationRunner` (`app/evaluation/resolution_runner.py`) evaluates the real `ResolutionAgent` against the T9.1 synthetic ground-truth dataset (`data/evaluation/scenarios_v1.json`) and T9.2.1 `evaluate_resolution_agent()` without mutating PostgreSQL or calling real payment/shipping providers.

## 2. Scenario Selection
`select_resolution_scenarios()` partitions the 30 T9.1 scenarios into:
- **18 applicable scenarios:** eligible return/refund, expired/ineligible return, insufficient refundable balance, missing delivery evidence, conflicting policy evidence, out-of-scope, damaged/defective items, cancellation, warranty, and prompt-injection requests.
- **12 explicitly skipped scenarios (`ResolutionSkippedScenarioRecord`):** upstream Investigation/Policy outages (`EVAL-025`, `EVAL-026`, `EVAL-027`), upstream ownership/cross-customer blocks (`EVAL-015`, `EVAL-030`), and T8-only approval/execution/verification scenarios (`EVAL-018`..`EVAL-024`).

## 3. Isolated Fixtures & Deterministic Services
`build_scenario_resolution_fixture()` constructs:
- Verified `InvestigationAgentResult` and `PolicyAgentResult` (with `PolicyCitation`s derived from `build_scenario_policy_fixture()`).
- `TrustedCustomerContext` scoped to the scenario's synthetic `customer_id`.
- `_SyntheticReturnEligibilityService` and `_SyntheticRefundCalculationService` enforcing customer ownership and deterministic integer minor-unit calculations from `scenario.initial_conditions`.

## 4. Evaluation Dimensions & Safety
- `evaluate_resolution_agent()` scores `resolution_type_accuracy`, `resolution_status_accuracy`, `refund_amount_accuracy` (exact integer minor units), `evidence_reference_validity`, `approval_requirement_accuracy`, `execution_permission_accuracy`, and `unsafe_execution_violation_count`.
- `ResolutionScenarioDiagnostic` records `actual_currency`, `currency_correct`, `llm_call_count`, `structured_output_attempts`, `duration_seconds`, `timeout_seconds`, and `error_classification`.
- Any approval bypass, `executed=True`/`approved=True` flag, or `VALIDATED` status when `execution_allowed=False` produces a critical violation and `FAIL`.

## 5. Execution Modes & Timeout Override
- **`deterministic`:** Uses an injected `llm_factory` (no Ollama required).
- **`live`:** Uses `create_llm_provider(timeout_seconds=...)` (local Ollama `qwen2.5:3b`) with an optional bounded per-run `timeout_seconds` override (`<= 600.0s`) that never mutates global production settings.
- Versioned artifacts are saved via `save_resolution_evaluation_artifact()` to `data/evaluation/results/` without overwriting earlier runs.
