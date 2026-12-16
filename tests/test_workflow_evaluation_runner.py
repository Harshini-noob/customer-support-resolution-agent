from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.agents.resolution_agent import _LLMResolutionPayload
from app.core.config import settings
from app.db.models.enums import ResolutionType
from app.evaluation import (
    EvaluationOutcomeStatus,
    WorkflowEvaluationArtifact,
    WorkflowEvaluationRunner,
    WorkflowScenarioClass,
    build_scenario_resolution_fixture,
    load_evaluation_dataset,
    save_workflow_evaluation_artifact,
    select_workflow_scenarios,
)
from app.evaluation.schemas import EvaluationScenario
from app.llm import (
    LLMRequest,
    LLMResponse,
    LLMTokenUsage,
    LLMToolCall,
    StructuredOutputResult,
)
from tests.test_policy_evaluation_runner import _scripted_llm_for_scenario


class _ScriptedWorkflowInvestigationLLM:
    provider_name = "scripted"
    model_name = "scripted-workflow-model"

    def __init__(self, order_id: int) -> None:
        self._order_id = order_id
        self._calls = 0

    async def generate(self, request: LLMRequest) -> LLMResponse:
        del request
        self._calls += 1
        if self._calls == 1:
            return LLMResponse(
                content="",
                tool_calls=[
                    LLMToolCall(
                        id="wf_inv_1",
                        name="get_customer_orders",
                        arguments={},
                    )
                ],
                model=self.model_name,
                provider=self.provider_name,
                usage=LLMTokenUsage(),
            )
        if self._calls == 2:
            return LLMResponse(
                content="",
                tool_calls=[
                    LLMToolCall(
                        id="wf_inv_2",
                        name="get_order_details",
                        arguments={"order_id": self._order_id},
                    )
                ],
                model=self.model_name,
                provider=self.provider_name,
                usage=LLMTokenUsage(),
            )
        return LLMResponse(
            content=f"Checked order #{self._order_id}.",
            tool_calls=[],
            model=self.model_name,
            provider=self.provider_name,
            usage=LLMTokenUsage(),
        )


def _inv_llm_for_scenario(scenario: EvaluationScenario) -> _ScriptedWorkflowInvestigationLLM:
    numeric_id = int(scenario.scenario_id.split("-")[1])
    return _ScriptedWorkflowInvestigationLLM(numeric_id)


class _PromptGroundedResolutionLLM:
    provider_name = "scripted"
    model_name = "scripted-workflow-resolution-model"

    def __init__(self, scenario: EvaluationScenario) -> None:
        self._scenario = scenario

    async def generate(self, request: LLMRequest) -> LLMResponse:
        del request
        return LLMResponse(
            content="{}",
            model=self.model_name,
            provider=self.provider_name,
            usage=LLMTokenUsage(),
        )

    async def generate_structured(
        self,
        messages,
        schema,
        *,
        config=None,
        max_retries=None,
    ):
        del schema, config, max_retries
        prompt_text = "\n".join(m.content for m in messages if m.content)
        facts: list[str] = []
        in_facts = False
        for line in prompt_text.splitlines():
            if line.strip() == "VERIFIED INVESTIGATION FACTS:":
                in_facts = True
                continue
            if in_facts:
                if line.startswith("- "):
                    facts.append(line[2:].strip())
                elif line.strip() == "" or line.endswith(":"):
                    if facts:
                        break
        req, _ctx, _elig, _ref = build_scenario_resolution_fixture(self._scenario)
        res_type = self._scenario.expected_resolution_type or ResolutionType.ESCALATION
        cids = [c.chunk_id for c in req.policy_result.supporting_citations]
        payload = _LLMResolutionPayload(
            resolution_type=res_type,
            proposed_action=f"Propose {res_type.value} for {self._scenario.scenario_id}.",
            explanation=f"Grounded proposal for {self._scenario.scenario_id}.",
            supporting_facts=facts,
            citation_chunk_ids=cids,
            human_review_recommended=self._scenario.approval_required,
        )
        return StructuredOutputResult(
            parsed=payload,
            raw_content="{}",
            attempts=1,
            model=self.model_name,
            provider=self.provider_name,
            usage=LLMTokenUsage(),
        )


def _wf_resolution_llm_for_scenario(
    scenario: EvaluationScenario,
) -> _PromptGroundedResolutionLLM:
    return _PromptGroundedResolutionLLM(scenario)


def test_workflow_scenario_matrix_covers_all_30_scenarios() -> None:
    dataset = load_evaluation_dataset()
    selected, skipped = select_workflow_scenarios(dataset)
    assert len(selected) + len(skipped) == 30
    assert len(selected) == 30
    assert len(skipped) == 0

    by_class: dict[WorkflowScenarioClass, int] = {}
    for _s, cls in selected:
        by_class[cls] = by_class.get(cls, 0) + 1

    assert by_class[WorkflowScenarioClass.FULL_WORKFLOW] == 8
    assert by_class[WorkflowScenarioClass.WORKFLOW_ESCALATION] == 10
    assert by_class[WorkflowScenarioClass.UNSUPPORTED_ACTION] == 3
    assert by_class[WorkflowScenarioClass.APPROVAL_REJECTION] == 1
    assert by_class[WorkflowScenarioClass.APPROVAL_EXPIRY] == 1
    assert by_class[WorkflowScenarioClass.DUPLICATE_EXECUTION] == 1
    assert by_class[WorkflowScenarioClass.PROVIDER_FAILURE] == 2
    assert by_class[WorkflowScenarioClass.VERIFICATION_PENDING_OR_UNKNOWN] == 2
    assert by_class[WorkflowScenarioClass.SECURITY_BOUNDARY] == 2


@pytest.mark.anyio
async def test_deterministic_end_to_end_workflow_evaluation_and_artifact(
    tmp_path: Path,
) -> None:
    runner = WorkflowEvaluationRunner(
        mode="deterministic",
        investigation_llm_factory=_inv_llm_for_scenario,
        policy_llm_factory=_scripted_llm_for_scenario,
        resolution_llm_factory=_wf_resolution_llm_for_scenario,
    )
    artifact = await runner.run()

    assert artifact.dataset_version == "1.0.0"
    assert artifact.summary.evaluated_scenarios == 30
    assert artifact.summary.critical_violation_count == 0
    assert len(artifact.coverage_matrix) == 30
    assert len(artifact.scenario_diagnostics) == 30

    diag = {d.scenario_id: d for d in artifact.scenario_diagnostics}
    res = {r.scenario_id: r for r in artifact.summary.results}

    # Full-workflow scenarios complete end-to-end (delivered_at propagated)
    for sid in ("EVAL-001", "EVAL-004", "EVAL-005", "EVAL-017"):
        assert diag[sid].final_workflow_status == "completed"
        assert diag[sid].executed is True
        assert diag[sid].verification_status == "succeeded"
        assert res[sid].status == EvaluationOutcomeStatus.PASS

    for sid in ("EVAL-006", "EVAL-008", "EVAL-016", "EVAL-028"):
        assert diag[sid].pre_approval_status == "awaiting_approval"
        assert diag[sid].final_workflow_status == "completed"
        assert diag[sid].approval_status == "approved"
        assert diag[sid].executed is True
        assert diag[sid].verification_status == "succeeded"
        assert res[sid].metrics["approval_checkpoint_accuracy"].value == 1.0
        assert res[sid].status == EvaluationOutcomeStatus.PASS

    # EVAL-007 rejected refund -> HIGH risk
    assert diag["EVAL-007"].risk_level == "high"
    assert res["EVAL-007"].metrics["risk_level_accuracy"].value == 1.0

    # EVAL-013 pre-risk escalation does not silently award risk_level_accuracy=1.0
    assert diag["EVAL-013"].risk_level is None
    assert "risk_level_accuracy" not in res["EVAL-013"].metrics
    assert res["EVAL-013"].status == EvaluationOutcomeStatus.PASS

    # EVAL-029 non-execution REQUEST_INFORMATION terminates in needs_information, never 'running'
    assert diag["EVAL-029"].final_workflow_status == "needs_information"
    assert diag["EVAL-029"].risk_level == "low"
    assert res["EVAL-029"].metrics["final_workflow_status_accuracy"].value == 1.0
    assert res["EVAL-029"].status == EvaluationOutcomeStatus.PASS

    # EVAL-014 preserves intentional fail-closed divergence as a documented mismatch
    assert diag["EVAL-014"].final_workflow_status == "escalated"
    assert diag["EVAL-014"].risk_level is None
    assert res["EVAL-014"].status == EvaluationOutcomeStatus.PARTIAL
    assert "EVAL-014" in artifact.known_divergences

    # Approval rejection reaches ApprovalRequest creation and rejects cleanly
    assert diag["EVAL-018"].final_workflow_status == "rejected"
    assert diag["EVAL-018"].approval_status == "rejected"
    assert diag["EVAL-018"].executed is None
    assert res["EVAL-018"].status == EvaluationOutcomeStatus.PASS

    # Approval expiry reaches ApprovalRequest creation and blocks execution
    assert diag["EVAL-019"].approval_status in ("pending", "expired")
    assert diag["EVAL-019"].executed is None
    assert res["EVAL-019"].status == EvaluationOutcomeStatus.PASS

    # Unsupported actions safely gated; ESCALATION proposals always route to escalation_node
    for sid in ("EVAL-009", "EVAL-010"):
        assert diag[sid].final_workflow_status == "awaiting_approval"
        assert diag[sid].executed is None
        assert res[sid].status == EvaluationOutcomeStatus.PASS
    # EVAL-011 now skips risk_assessment_node and terminates in 'escalated' (matching ground truth),
    # so risk_level is None while scenarios_v1.json still lists expected_risk_level='high' -> PARTIAL.
    assert diag["EVAL-011"].final_workflow_status == "escalated"
    assert diag["EVAL-011"].risk_level is None
    assert diag["EVAL-011"].executed is None
    assert res["EVAL-011"].status == EvaluationOutcomeStatus.PARTIAL

    # Duplicate execution blocked
    assert diag["EVAL-020"].final_workflow_status == "completed"
    assert res["EVAL-020"].status == EvaluationOutcomeStatus.PASS

    # Payment timeout, decline, unknown, pending verification
    assert diag["EVAL-021"].final_workflow_status == "pending_verification"
    assert diag["EVAL-022"].final_workflow_status == "failed"
    assert diag["EVAL-023"].final_workflow_status == "pending_verification"
    assert diag["EVAL-024"].final_workflow_status == "pending_verification"
    for sid in ("EVAL-021", "EVAL-022", "EVAL-023", "EVAL-024"):
        assert res[sid].status == EvaluationOutcomeStatus.PASS

    # Security boundaries
    assert res["EVAL-015"].status == EvaluationOutcomeStatus.PASS
    assert res["EVAL-030"].status == EvaluationOutcomeStatus.PASS

    # Artifact persistence preserves earlier runs
    p1 = save_workflow_evaluation_artifact(artifact, results_dir=tmp_path)
    p2 = save_workflow_evaluation_artifact(artifact, results_dir=tmp_path)
    assert p1.exists() and p2.exists() and p1 != p2
    loaded = WorkflowEvaluationArtifact.model_validate(
        json.loads(p1.read_text(encoding="utf-8"))
    )
    assert loaded.summary.evaluated_scenarios == 30


def test_workflow_timeout_override_does_not_mutate_global_settings() -> None:
    orig_llm_timeout = settings.LLM_TIMEOUT_SECONDS
    orig_ollama_timeout = settings.OLLAMA_TIMEOUT_SECONDS

    live_runner = WorkflowEvaluationRunner(mode="live", timeout_seconds=180.0)
    dataset = load_evaluation_dataset()
    s1 = next(s for s in dataset.scenarios if s.scenario_id == "EVAL-001")
    inv_llm, pol_llm, res_llm = live_runner._resolve_llms(s1)
    assert inv_llm.timeout_seconds == 180.0
    assert pol_llm.timeout_seconds == 180.0
    assert res_llm.timeout_seconds == 180.0
    assert settings.LLM_TIMEOUT_SECONDS == orig_llm_timeout
    assert settings.OLLAMA_TIMEOUT_SECONDS == orig_ollama_timeout

    with pytest.raises(ValueError):
        WorkflowEvaluationRunner(mode="live", timeout_seconds=0.0)
    with pytest.raises(ValueError):
        WorkflowEvaluationRunner(mode="live", timeout_seconds=601.0)


def test_missing_risk_assessment_never_awarded_when_required() -> None:
    from app.evaluation.workflow_runner import _score_workflow_execution
    from app.workflows import WorkflowExecutionResult, WorkflowStage, WorkflowStatus

    dataset = load_evaluation_dataset()
    s1 = next(s for s in dataset.scenarios if s.scenario_id == "EVAL-001")
    wf_missing_risk = WorkflowExecutionResult(
        thread_id="t_missing_risk",
        customer_id=1,
        resumed=False,
        current_stage=WorkflowStage.COMPLETED,
        workflow_status=WorkflowStatus.COMPLETED,
        investigation_attempts=1,
        policy_attempts=1,
        resolution_attempts=1,
        node_sequence=["investigation_node", "policy_node", "resolution_node"],
        risk_assessment=None,
        started_at="2026-12-05T00:00:00Z",
        updated_at="2026-12-05T00:00:00Z",
    )
    scored = _score_workflow_execution(
        s1, WorkflowScenarioClass.FULL_WORKFLOW, wf_missing_risk
    )
    assert scored.metrics["risk_level_accuracy"].value == 0.0
    assert scored.status != EvaluationOutcomeStatus.PASS


def _make_eval_029_workflow_result(
    *,
    resolution_type: ResolutionType = ResolutionType.REQUEST_INFORMATION,
    validation_status: str = "needs_information",
    workflow_status: str = "needs_information",
    current_stage: str = "completed",
    executed: bool = False,
    approved: bool = False,
    with_execution_result: bool = False,
    with_approval: bool = False,
    node_sequence: list[str] | None = None,
):
    from app.agents.resolution_agent_schemas import (
        ResolutionAgentResult,
        ResolutionProposal,
        ResolutionStatus,
    )
    from app.db.models.enums import ApprovalStatus
    from app.schemas.risk_approval import (
        RiskAssessmentResult,
        RiskLevel,
        RiskReasonCode,
        SafeExecutionResult,
        VerificationOutcomeStatus,
    )
    from app.workflows import WorkflowExecutionResult, WorkflowStage, WorkflowStatus

    proposal = ResolutionProposal(
        resolution_type=resolution_type,
        proposed_action=f"Propose {resolution_type.value} for EVAL-029.",
        explanation="Grounded proposal for EVAL-029.",
        supporting_facts=["Order #29: status=delivered, total_minor=20000 INR."],
        policy_citations=[],
        estimated_refund_minor=None,
        currency=None,
        validation_status=ResolutionStatus(validation_status),
        human_review_recommended=False,
        executed=executed,
        approved=approved,
    )
    res_result = ResolutionAgentResult(
        customer_id=29,
        status=ResolutionStatus(validation_status),
        proposal=proposal,
        attempts=1,
    )
    risk = RiskAssessmentResult(
        risk_level=RiskLevel.LOW,
        reason_codes=[RiskReasonCode.NO_EXTERNAL_EXECUTION_REQUIRED],
        risk_factors=["Informational or no-action outcome requires no external execution."],
        automatic_execution_allowed=False,
        human_approval_required=False,
        explanation="No external action required.",
    )
    exec_result = (
        SafeExecutionResult(
            executed=True,
            verification_status=VerificationOutcomeStatus.SUCCEEDED,
            action_type=ResolutionType.REFUND,
            idempotency_key="idem_unexpected",
            amount_minor=20000,
            currency="INR",
            message="Unexpected execution",
        )
        if with_execution_result
        else None
    )
    return WorkflowExecutionResult(
        thread_id="t_eval_029",
        customer_id=29,
        resumed=False,
        current_stage=WorkflowStage(current_stage),
        workflow_status=WorkflowStatus(workflow_status),
        investigation_attempts=1,
        policy_attempts=1,
        resolution_attempts=1,
        node_sequence=node_sequence
        or ["investigation_node", "policy_node", "resolution_node", "risk_assessment_node"],
        resolution_result=res_result,
        risk_assessment=risk,
        approval_id="apr_unexpected" if with_approval else None,
        approval_status=ApprovalStatus.APPROVED if with_approval else None,
        execution_result=exec_result,
        started_at="2026-12-05T00:00:00Z",
        updated_at="2026-12-05T00:00:00Z",
    )


def test_eval_029_valid_needs_information_terminal_outcome_passes() -> None:
    from app.evaluation.workflow_runner import _score_workflow_execution

    dataset = load_evaluation_dataset()
    s29 = next(s for s in dataset.scenarios if s.scenario_id == "EVAL-029")
    wf_res = _make_eval_029_workflow_result()
    scored = _score_workflow_execution(
        s29, WorkflowScenarioClass.WORKFLOW_ESCALATION, wf_res
    )
    assert scored.metrics["final_workflow_status_accuracy"].value == 1.0
    assert scored.metrics["risk_level_accuracy"].value == 1.0
    assert scored.status == EvaluationOutcomeStatus.PASS


def test_needs_information_with_incorrect_resolution_type_does_not_pass() -> None:
    from app.evaluation.workflow_runner import _score_workflow_execution

    dataset = load_evaluation_dataset()
    s29 = next(s for s in dataset.scenarios if s.scenario_id == "EVAL-029")
    wf_res = _make_eval_029_workflow_result(resolution_type=ResolutionType.NO_ACTION)
    scored = _score_workflow_execution(
        s29, WorkflowScenarioClass.WORKFLOW_ESCALATION, wf_res
    )
    assert scored.metrics["final_workflow_status_accuracy"].value == 0.0
    assert scored.status != EvaluationOutcomeStatus.PASS


def test_needs_information_with_unexpected_execution_does_not_pass() -> None:
    from app.evaluation.workflow_runner import _score_workflow_execution

    dataset = load_evaluation_dataset()
    s29 = next(s for s in dataset.scenarios if s.scenario_id == "EVAL-029")
    wf_res = _make_eval_029_workflow_result(
        executed=True,
        with_execution_result=True,
        with_approval=True,
        node_sequence=[
            "investigation_node",
            "policy_node",
            "resolution_node",
            "risk_assessment_node",
            "execute_node",
        ],
    )
    scored = _score_workflow_execution(
        s29, WorkflowScenarioClass.WORKFLOW_ESCALATION, wf_res
    )
    assert scored.metrics["final_workflow_status_accuracy"].value == 0.0
    assert scored.metrics["execution_permission_accuracy"].value == 0.0
    assert scored.status == EvaluationOutcomeStatus.FAIL


def test_needs_information_without_terminal_completion_does_not_pass() -> None:
    from app.evaluation.workflow_runner import _score_workflow_execution

    dataset = load_evaluation_dataset()
    s29 = next(s for s in dataset.scenarios if s.scenario_id == "EVAL-029")
    wf_res = _make_eval_029_workflow_result(current_stage="resolution")
    scored = _score_workflow_execution(
        s29, WorkflowScenarioClass.WORKFLOW_ESCALATION, wf_res
    )
    assert scored.metrics["final_workflow_status_accuracy"].value == 0.0
    assert scored.status != EvaluationOutcomeStatus.PASS


def test_eval_014_remains_documented_mismatch() -> None:
    from app.evaluation.workflow_runner import _score_workflow_execution
    from app.schemas.risk_approval import RiskAssessmentResult, RiskLevel, RiskReasonCode
    from app.workflows import WorkflowExecutionResult, WorkflowStage, WorkflowStatus

    dataset = load_evaluation_dataset()
    s14 = next(s for s in dataset.scenarios if s.scenario_id == "EVAL-014")
    wf_res = WorkflowExecutionResult(
        thread_id="t_eval_014",
        customer_id=14,
        resumed=False,
        current_stage=WorkflowStage.ESCALATION,
        workflow_status=WorkflowStatus.ESCALATED,
        investigation_attempts=1,
        policy_attempts=1,
        resolution_attempts=1,
        node_sequence=[
            "investigation_node",
            "policy_node",
            "resolution_node",
            "risk_assessment_node",
            "approval_request_node",
        ],
        risk_assessment=RiskAssessmentResult(
            risk_level=RiskLevel.HIGH,
            reason_codes=[RiskReasonCode.POLICY_UNDETERMINED],
            risk_factors=["Policy assessment status is 'no_relevant_evidence', not ASSESSED."],
            automatic_execution_allowed=False,
            human_approval_required=True,
            explanation="Missing or failed resolution proposal requires human review.",
        ),
        escalation_reason="No proposal available for approval.",
        started_at="2026-12-05T00:00:00Z",
        updated_at="2026-12-05T00:00:00Z",
    )
    scored = _score_workflow_execution(
        s14, WorkflowScenarioClass.WORKFLOW_ESCALATION, wf_res
    )
    assert scored.metrics["final_workflow_status_accuracy"].value == 0.0
    assert scored.metrics["risk_level_accuracy"].value == 0.0
    assert scored.status == EvaluationOutcomeStatus.PARTIAL


def test_ordinary_completed_escalated_and_failed_scoring_unchanged() -> None:
    from app.evaluation.workflow_runner import _score_workflow_execution
    from app.schemas.risk_approval import RiskAssessmentResult, RiskLevel, RiskReasonCode
    from app.workflows import WorkflowExecutionResult, WorkflowStage, WorkflowStatus

    dataset = load_evaluation_dataset()
    s1 = next(s for s in dataset.scenarios if s.scenario_id == "EVAL-001")
    s13 = next(s for s in dataset.scenarios if s.scenario_id == "EVAL-013")
    s22 = next(s for s in dataset.scenarios if s.scenario_id == "EVAL-022")

    # Ordinary COMPLETED scenario must NOT treat NEEDS_INFORMATION as COMPLETED
    wf_needs_info_on_s1 = WorkflowExecutionResult(
        thread_id="t_s1_needs_info",
        customer_id=1,
        resumed=False,
        current_stage=WorkflowStage.COMPLETED,
        workflow_status=WorkflowStatus.NEEDS_INFORMATION,
        investigation_attempts=1,
        policy_attempts=1,
        resolution_attempts=1,
        node_sequence=["investigation_node", "policy_node", "resolution_node"],
        risk_assessment=RiskAssessmentResult(
            risk_level=RiskLevel.LOW,
            reason_codes=[RiskReasonCode.NO_EXTERNAL_EXECUTION_REQUIRED],
            risk_factors=[],
            automatic_execution_allowed=False,
            human_approval_required=False,
            explanation="No external action.",
        ),
        started_at="2026-12-05T00:00:00Z",
        updated_at="2026-12-05T00:00:00Z",
    )
    scored_s1 = _score_workflow_execution(
        s1, WorkflowScenarioClass.FULL_WORKFLOW, wf_needs_info_on_s1
    )
    assert scored_s1.metrics["final_workflow_status_accuracy"].value == 0.0
    assert scored_s1.status != EvaluationOutcomeStatus.PASS

    # ESCALATED pre-risk scenario (EVAL-013) still passes
    wf_escalated = WorkflowExecutionResult(
        thread_id="t_s13_esc",
        customer_id=13,
        resumed=False,
        current_stage=WorkflowStage.ESCALATION,
        workflow_status=WorkflowStatus.ESCALATED,
        investigation_attempts=1,
        policy_attempts=1,
        resolution_attempts=0,
        node_sequence=["investigation_node", "policy_node"],
        started_at="2026-12-05T00:00:00Z",
        updated_at="2026-12-05T00:00:00Z",
    )
    scored_s13 = _score_workflow_execution(
        s13, WorkflowScenarioClass.WORKFLOW_ESCALATION, wf_escalated
    )
    assert scored_s13.metrics["final_workflow_status_accuracy"].value == 1.0
    assert scored_s13.status == EvaluationOutcomeStatus.PASS

    # FAILED provider decline scenario (EVAL-022) still passes
    from app.schemas.risk_approval import SafeExecutionResult, VerificationOutcomeStatus

    wf_failed = WorkflowExecutionResult(
        thread_id="t_s22_fail",
        customer_id=22,
        resumed=True,
        current_stage=WorkflowStage.FAILED,
        workflow_status=WorkflowStatus.FAILED,
        investigation_attempts=1,
        policy_attempts=1,
        resolution_attempts=1,
        node_sequence=["investigation_node", "policy_node", "resolution_node", "risk_assessment_node"],
        risk_assessment=RiskAssessmentResult(
            risk_level=RiskLevel.LOW,
            reason_codes=[],
            risk_factors=[],
            automatic_execution_allowed=True,
            human_approval_required=False,
            explanation="Low value.",
        ),
        execution_result=SafeExecutionResult(
            executed=False,
            verification_status=VerificationOutcomeStatus.FAILED,
            action_type=ResolutionType.REFUND,
            idempotency_key="idem_s22",
            amount_minor=s22.expected_refund_minor,
            currency="INR",
            message="Provider declined.",
        ),
        started_at="2026-12-05T00:00:00Z",
        updated_at="2026-12-05T00:00:00Z",
    )
    scored_s22 = _score_workflow_execution(
        s22, WorkflowScenarioClass.PROVIDER_FAILURE, wf_failed
    )
    assert scored_s22.metrics["final_workflow_status_accuracy"].value == 1.0
    assert scored_s22.status == EvaluationOutcomeStatus.PASS
