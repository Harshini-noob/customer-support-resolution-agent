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

    # Full-workflow scenarios without POL-RET-001 delivered_at dependency complete end-to-end
    assert diag["EVAL-005"].final_workflow_status == "completed"
    assert diag["EVAL-005"].executed is True
    assert diag["EVAL-005"].verification_status == "succeeded"
    assert res["EVAL-005"].status == EvaluationOutcomeStatus.PASS

    for sid in ("EVAL-006", "EVAL-028"):
        assert diag[sid].final_workflow_status == "completed"
        assert diag[sid].approval_status == "approved"
        assert diag[sid].executed is True
        assert diag[sid].verification_status == "succeeded"

    # POL-RET-001 scenarios honestly surface InvestigationAgent delivered_at omission
    for sid in ("EVAL-001", "EVAL-004", "EVAL-008", "EVAL-016", "EVAL-017"):
        assert diag[sid].final_workflow_status == "escalated"
        assert diag[sid].error_classification == "insufficient_evidence"

    # Unsupported actions safely gated
    for sid in ("EVAL-009", "EVAL-010", "EVAL-011"):
        assert diag[sid].final_workflow_status == "awaiting_approval"
        assert diag[sid].executed is None
        assert res[sid].status == EvaluationOutcomeStatus.PASS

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
