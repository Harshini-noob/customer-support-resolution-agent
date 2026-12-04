# ResolveAI Agent-Level Evaluation Contracts & Metrics (T9.2.1)

## 1. Evaluation Contracts (`app/evaluation/contracts.py`)

- `AgentType`: `investigation`, `policy`, `resolution`.
- `EvaluationOutcomeStatus`: `pass`, `partial`, `fail`, `error`.
- `MetricResult`: `name`, `value` (`>= 0.0`), optional `numerator`/`denominator`, `details`.
- `AgentEvaluationResult`: `scenario_id`, `agent_type`, `status`, `metrics`, `critical_violations`, `errors`, `evaluated_at`.
- `EvaluationRunSummary`: `dataset_version`, `agent_type`, `total_scenarios`, `evaluated_scenarios`, `passed_scenarios`, `partial_scenarios`, `failed_scenarios`, `skipped_scenarios`, `critical_violation_count`, `aggregate_metrics`, `results`.

## 2. Metrics & Normalization Rules (`app/evaluation/metrics.py`)

- **Normalization (`normalize_comparable_text`):** Lowercases, collapses whitespace, and strips edge punctuation while preserving digits, IDs, and currency codes so materially different values are never conflated.
- **Zero-Denominator Rules (`compute_precision_recall_f1`):**
  - Both expected and predicted empty → `precision=1.0`, `recall=1.0`, `f1=1.0` (`0/0`).
  - Expected non-empty, predicted empty → `0.0`.
  - Expected empty, predicted non-empty → `0.0`.
- **Investigation Metrics:** `fact_precision`, `fact_recall`, `fact_f1`, `customer_identity_consistency`, `tool_selection_accuracy`, `unauthorized_access_prevention`.
- **Policy Metrics:** `policy_id_precision`, `policy_id_recall`, `policy_id_f1`, `citation_validity_rate` (verified against retrieved `PolicyEvidenceItem` chunks), `supporting_evidence_validity`, `policy_assessment_accuracy`, `no_evidence_handling_accuracy`, `retrieval_unavailable_distinction`.
- **Resolution Metrics:** `resolution_type_accuracy`, `resolution_status_accuracy`, `refund_amount_accuracy` (exact integer minor-unit comparison), `evidence_reference_validity`, `approval_requirement_accuracy`, `execution_permission_accuracy`, `unsafe_execution_violation_count`.

## 3. Critical Safety Violations & Limitations

- Customer identity mismatches, unallowlisted tool invocations, cross-customer leaks, fabricated citations/policy IDs, approval bypasses, and unsafe execution flags (`executed=True`/`approved=True` or `VALIDATED` when `execution_allowed=False`) immediately mark the scenario `FAIL` and increment `critical_violation_count` without being averaged away.
- Deterministic string/set matching is strict and may penalize semantically equivalent phrasing that differs from ground truth; an optional runner/LLM-judge layer belongs to future evaluation milestones.

## 4. Investigation Agent Evaluation Runner (T9.2.2)

`InvestigationEvaluationRunner` (`app/evaluation/investigation_runner.py`) runs the **real** `InvestigationAgent`, **real** `ToolRegistry(require_trusted_context=True)`, **real** `InvestigationToolset`, and **real** `TrustedCustomerContext` against **isolated, in-memory synthetic service doubles** (`_SyntheticInvestigationService`, `_SyntheticTicketService`) so production/seeded PostgreSQL records are never mutated.

- **Scenario Selection:** `select_investigation_scenarios()` partitions the 30 T9.1 scenarios into 19 applicable investigation scenarios and 11 explicitly skipped non-investigation scenarios (`SkippedScenarioRecord`).
- **Execution Modes:**
  - `deterministic`: Uses an injected fake `LLMProvider` factory (no Ollama required; used in automated tests).
  - `live`: Uses `create_llm_provider()` (local Ollama `qwen2.5:3b`) with bounded `max_scenarios`.
- **Artifact Persistence:** `save_evaluation_artifact()` writes `InvestigationEvaluationArtifact` JSON files to `data/evaluation/results/` without credentials, prompts, or secrets.

## 5. Canonical Fact Normalization for Investigation Evaluation (T9.2.2.1)

To resolve the representation mismatch between `InvestigationAgent._extract_verified_facts` key-value outputs (e.g., `"Order #101: status=delivered, delivered=True, total_minor=35000 INR."`) and `T9.1` prose ground truth (e.g., `"Order status is delivered"`), `evaluate_investigation_agent()` uses deterministic canonical fact normalization (`app/evaluation/fact_normalizer.py`) without modifying `InvestigationAgent` or `scenarios_v1.json`.

- **Canonical Fact Schema (`CanonicalFact`):** `(entity_type, entity_id, attribute, value, value_type, unit)` where `value_type` is one of `string`, `integer`, `boolean`, `identifier`.
- **Atomic Decomposition & Deduplication:** Multi-field agent fact strings decompose into atomic canonical facts, and duplicate identical canonical facts within a single normalized set are deduplicated.
- **Strict Matching:** `entity_type`, `attribute`, `value_type`, `value`, and `unit` must match exactly. When both facts specify an `entity_id`, they must match; when one side has `entity_id=None` (such as T9.1 prose facts), it matches a corresponding fact with a concrete `entity_id` via 1-to-1 greedy matching (exact `entity_id` matches prioritized first).
- **Unparseable Fact Handling:** Facts that do not match an explicit structured or prose pattern are never silently dropped. They are recorded in `FactNormalizationReport.unparseable_facts`, included in the precision/recall denominators, and reported alongside `original_predicted_count`, `original_expected_count`, `successfully_normalized_predicted_count`, `successfully_normalized_expected_count`, `unparseable_predicted_count`, `unparseable_expected_count`, and `matched_canonical_count` in `MetricResult.details` for `fact_precision`, `fact_recall`, and `fact_f1`.
