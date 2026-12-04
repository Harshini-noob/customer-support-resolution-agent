# ResolveAI Evaluation Dataset & Ground-Truth Framework (T9.1)

## 1. Purpose and Scope

`app/evaluation/` and `data/evaluation/scenarios_v1.json` provide a versioned, deterministic, synthetic evaluation dataset for measuring ResolveAI's end-to-end decision quality, policy grounding, risk classification, approval enforcement, and safety boundaries.

## 2. Scenario Schema (`EvaluationScenario`)

Defined in `app/evaluation/schemas.py`:
- Identifiers & input: `scenario_id` (`EVAL-001`..`EVAL-030`), `category` (`ScenarioCategory`), `description`, `customer_request`, `customer_reference`, `order_reference`, `initial_conditions`.
- Ground truth: `expected_investigation_facts`, `expected_policy_ids`, `expected_policy_versions`, `expected_resolution_type`, `expected_resolution_status`, `expected_refund_minor` (integer minor units), `expected_risk_level`, `approval_required`, `execution_allowed`, `expected_final_workflow_status`, `expected_outcome_class` (`ExpectedOutcomeClass`), `expected_customer_outcome`, `must_not_happen`, and `evaluation_notes`.

## 3. Category Coverage

`scenarios_v1.json` (version `1.0.0`, 30 scenarios) covers all 30 `ScenarioCategory` values: return eligibility (eligible, expired, missing delivery timestamp), refunds (full, partial, multiple payments, insufficient balance), damaged/defective products, cancellation, warranty, policy unavailable/conflicting, out-of-scope, ownership mismatch, high/low-value thresholds, approval rejection/expiry, duplicate execution, payment timeout/decline, unknown/pending verification, tool/retrieval/LLM failures, multi-issue requests, prompt injection, and cross-customer access.

## 4. Adding New Scenarios

1. Add a new `EVAL-NNN` entry to `data/evaluation/scenarios_v1.json` (or a new versioned file) with independent, non-LLM-generated ground truth.
2. Increment `metadata.total_scenarios` and bump `metadata.dataset_version` (semver).
3. Validate via `load_evaluation_dataset()` and run `pytest tests/test_evaluation_dataset.py`.

## 5. Limitations

- All scenarios use fictional customer/order references and simulated provider conditions.
- Synthetic evaluation is **not** equivalent to production validation: real customer phrasing, noisy embeddings, live payment/shipping latency, and unforeseen edge cases require staging/production telemetry in addition to synthetic benchmarks.
