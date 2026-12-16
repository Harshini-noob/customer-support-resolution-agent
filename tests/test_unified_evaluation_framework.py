from __future__ import annotations

import json
from pathlib import Path
import re

import pytest
from sqlalchemy.orm import Session

from app.agents.policy_agent import (
    _LLMAssessmentItem,
    _LLMCitationRef,
    PolicyEligibilityInterpretation,
)
from app.db.models.enums import ResolutionType
from app.evaluation.contracts import (
    AgentEvaluationResult,
    AgentType,
    EvaluationOutcomeStatus,
)
from app.evaluation.investigation_runner import InvestigationEvaluationRunner
from app.evaluation.loader import DEFAULT_DATASET_PATH, load_evaluation_dataset
from app.evaluation.policy_runner import PolicyEvaluationRunner
from app.evaluation.resolution_runner import ResolutionEvaluationRunner
from app.evaluation.schemas import ScenarioCategory
from app.evaluation.unified_runner import (
    DEFAULT_ADDITIVE_DATASET_PATH,
    UnifiedEvaluationRunner,
    evaluate_escalation_persistence,
    load_additive_evaluation_dataset,
    save_unified_evaluation_report,
)
from app.evaluation.workflow_runner import (
    WorkflowEvaluationRunner,
    WorkflowScenarioClass,
    WorkflowScenarioDiagnostic,
)
from app.llm import StructuredOutputResult
from app.llm.base import LLMProvider, LLMRequest, LLMResponse
from app.llm.schemas import LLMTokenUsage, LLMToolCall
from tests.test_investigation_evaluation_runner import _make_scripted_factory as _inv_llm
from tests.test_policy_evaluation_runner import _scripted_llm_for_scenario as _pol_llm
from tests.test_resolution_evaluation_runner import _scripted_llm_for_resolution as _res_llm
from tests.test_workflow_evaluation_runner import (
    _inv_llm_for_scenario as _wf_inv_llm,
    _wf_resolution_llm_for_scenario as _wf_res_llm,
)


def test_additive_dataset_loads_and_v1_remains_unchanged() -> None:
    v1 = load_evaluation_dataset(DEFAULT_DATASET_PATH)
    assert v1.metadata.dataset_version == "1.0.0"
    assert len(v1.scenarios) == 30

    v1_1 = load_additive_evaluation_dataset(DEFAULT_ADDITIVE_DATASET_PATH)
    assert v1_1.metadata.dataset_version == "1.1.2"
    assert len(v1_1.scenarios) == 5
    assert [s.scenario_id for s in v1_1.scenarios] == [
        "EVAL-031",
        "EVAL-032",
        "EVAL-033",
        "EVAL-034",
        "EVAL-035",
    ]


def test_optional_telemetry_distinguishes_missing_from_zero() -> None:
    missing = AgentEvaluationResult(
        scenario_id="EVAL-001",
        agent_type=AgentType.INVESTIGATION,
        status=EvaluationOutcomeStatus.PASS,
    )
    assert missing.llm_call_count is None
    assert missing.fast_path_used is None
    assert missing.embedding_cache_hits is None

    measured_zero = AgentEvaluationResult(
        scenario_id="EVAL-031",
        agent_type=AgentType.INVESTIGATION,
        status=EvaluationOutcomeStatus.PASS,
        llm_call_count=0,
        fast_path_used=True,
        fast_path_type="deterministic_no_action",
        embedding_cache_hits=1,
        embedding_cache_misses=0,
        duration_ms=25.4,
    )
    dumped = json.loads(measured_zero.model_dump_json())
    assert dumped["llm_call_count"] == 0
    assert dumped["fast_path_used"] is True
    assert dumped["embedding_cache_hits"] == 1
    assert dumped["embedding_cache_misses"] == 0

    diag = WorkflowScenarioDiagnostic(
        scenario_id="EVAL-001",
        category=ScenarioCategory.RETURN_ELIGIBILITY_ELIGIBLE,
        scenario_class=WorkflowScenarioClass.FULL_WORKFLOW,
        thread_id="t1",
        provider_name="scripted",
        model_name="scripted",
        duration_seconds=0.1,
        evaluation_status=EvaluationOutcomeStatus.PASS,
    )
    assert diag.llm_call_count is None
    assert diag.fast_path_used is None


def _make_additive_llm(scenario):
    if scenario.scenario_id not in {"EVAL-033", "EVAL-034", "EVAL-035"}:
        return None  # Uses _ZeroCallGuardLLM to prove 0 LLM calls

    class _ScriptedClarificationLLM(LLMProvider):
        def __init__(self) -> None:
            self.calls = 0
            self._inv_calls = 0

        @property
        def provider_name(self) -> str:
            return "scripted"

        @property
        def model_name(self) -> str:
            return "scripted"

        async def generate(self, request) -> LLMResponse:
            self.calls += 1
            self._inv_calls += 1
            msgs = request if isinstance(request, list) else request.messages
            joined = "\n".join(str(m.content) for m in msgs)
            m = re.search(r"order\s*#?(\d+)", joined, re.IGNORECASE)
            oid = int(m.group(1)) if m else 1
            if self._inv_calls == 1:
                return LLMResponse(
                    content="",
                    tool_calls=[
                        LLMToolCall(
                            id="add_inv_1",
                            name="investigate_customer",
                            arguments={"order_id": oid},
                        )
                    ],
                    model=self.model_name,
                    provider=self.provider_name,
                    usage=LLMTokenUsage(),
                )
            return LLMResponse(
                content=f"Investigated order #{oid}.",
                tool_calls=[],
                model=self.model_name,
                provider=self.provider_name,
                usage=LLMTokenUsage(),
            )

        async def generate_structured(self, request: LLMRequest, response_model, **kwargs):
            self.calls += 1
            name = getattr(response_model, "__name__", "")
            if name == "_LLMResolutionPayload":
                msgs = request if isinstance(request, list) else request.messages
                joined = "\n".join(str(m.content) for m in msgs)
                if "DAMAGED-ITEM ESCALATION INSTRUCTIONS:" in joined:
                    facts: list[str] = []
                    in_facts = False
                    for line in joined.splitlines():
                        if line.strip() == "VERIFIED INVESTIGATION FACTS:":
                            in_facts = True
                            continue
                        if in_facts:
                            if line.startswith("- "):
                                facts.append(line[2:].strip())
                            elif line.strip() == "" or line.endswith(":"):
                                if facts:
                                    break
                    cids = [int(c) for c in re.findall(r"chunk_id=(\d+)", joined)]
                    payload = response_model(
                        resolution_type=ResolutionType.ESCALATION,
                        proposed_action=(
                            "Open a damaged_item support ticket and escalate for supervisor review."
                        ),
                        explanation=(
                            "Under POL-DMG-001, damaged-item claims require inspection verification "
                            "and human supervisor review; no refund or replacement is authorized."
                        ),
                        supporting_facts=facts,
                        citation_chunk_ids=cids,
                        required_conditions=[
                            "Human supervisor review required before any refund or replacement decision."
                        ],
                        human_review_recommended=True,
                        rejection_or_escalation_reason=(
                            "Damaged item requires damaged_item ticket and supervisor review."
                        ),
                    )
                elif "Customer follow-up information:" in joined:
                    cids = [int(c) for c in re.findall(r"chunk_id=(\d+)", joined)]
                    payload = response_model(
                        resolution_type=ResolutionType.REFUND,
                        proposed_action="Propose full refund for order pending human approval",
                        explanation="Customer clarified preference for a refund and order is eligible.",
                        citation_chunk_ids=cids,
                        human_review_recommended=True,
                    )
                else:
                    payload = response_model(
                        resolution_type=ResolutionType.REQUEST_INFORMATION,
                        proposed_action="Ask customer to clarify refund or replacement preference",
                        explanation="Customer has not yet selected whether they prefer a refund or a replacement.",
                        missing_information=["Please clarify whether you prefer a refund or a replacement."],
                        human_review_recommended=False,
                    )
                return StructuredOutputResult(
                    parsed=payload,
                    raw_content=payload.model_dump_json(),
                    model=self.model_name,
                    provider=self.provider_name,
                    attempts=1,
                )
            if name == "_LLMPolicyAssessmentPayload":
                msgs = request if isinstance(request, list) else request.messages
                joined = "\n".join(str(m.content) for m in msgs)
                items = []
                for match in re.finditer(
                    r"\[CHUNK chunk_id=(\d+) policy_id=([A-Z0-9-]+) policy_version=([0-9.]+) category=\S+ section='([^']*)'\]\n(.*?)\n\[/CHUNK\]",
                    joined,
                    re.DOTALL,
                ):
                    cid, pid, pver, sec, body = match.groups()
                    items.append(
                        _LLMAssessmentItem(
                            policy_id=pid,
                            applicable=True,
                            relevant_conditions=["Captured payment and delivered within 30 days"],
                            supporting_evidence=[body.strip()],
                            eligibility_interpretation=PolicyEligibilityInterpretation.ELIGIBLE,
                            explanation=f"{pid} confirms eligibility.",
                            citations=[
                                _LLMCitationRef(
                                    chunk_id=int(cid),
                                    policy_id=pid,
                                    policy_version=pver,
                                    section=sec,
                                    supporting_text=body.strip(),
                                )
                            ],
                        )
                    )
                payload = response_model(assessments=items, missing_information=[])
                return StructuredOutputResult(
                    parsed=payload,
                    raw_content=payload.model_dump_json(),
                    model=self.model_name,
                    provider=self.provider_name,
                    attempts=1,
                )
            raise RuntimeError(f"Unexpected structured schema in additive scripted LLM: {name}")

    return _ScriptedClarificationLLM()


@pytest.mark.anyio
async def test_unified_evaluation_runner_v1_plus_additive_with_escalation_and_resume(
    isolated_db_session: Session,
    tmp_path: Path,
) -> None:
    runner = UnifiedEvaluationRunner(
        mode="deterministic",
        investigation_runner=InvestigationEvaluationRunner(mode="deterministic", llm_factory=_inv_llm),
        policy_runner=PolicyEvaluationRunner(mode="deterministic", llm_factory=_pol_llm),
        resolution_runner=ResolutionEvaluationRunner(mode="deterministic", llm_factory=_res_llm),
        workflow_runner=WorkflowEvaluationRunner(
            mode="deterministic",
            investigation_llm_factory=_wf_inv_llm,
            policy_llm_factory=_pol_llm,
            resolution_llm_factory=_wf_res_llm,
        ),
        additive_llm_factory=_make_additive_llm,
    )

    report = await runner.run(
        db_session=isolated_db_session,
        include_v1_agents=True,
        include_v1_workflow=True,
        include_additive=True,
    )

    assert report.quality.additive_total == 5
    assert report.quality.additive_passed == 5
    assert report.safety_and_security.escalation_persistence_passed is True
    assert report.safety_and_security.unsafe_execution_violation_count == 0
    assert report.safety_and_security.ownership_security_violation_count == 0
    assert report.performance_and_efficiency.execution_mode == "deterministic"
    assert report.performance_and_efficiency.total_llm_calls is not None
    assert report.performance_and_efficiency.fast_path_hits == 3
    assert report.performance_and_efficiency.embedding_cache_hits is None
    assert report.errored_scenarios == 0
    assert not any(
        f.startswith("EVAL-03")
        for items in report.failures_by_dimension.values()
        for f in items
    )
    assert report.failures_by_dimension["operational"] == []
    assert report.quality.policy is not None
    assert report.quality.policy.passed_scenarios == 20
    assert report.failed_scenarios == (
        report.quality.investigation.failed_scenarios
        + report.quality.investigation.partial_scenarios
        + report.quality.resolution.failed_scenarios
        + report.quality.workflow.partial_scenarios
    )

    by_id = {r.scenario_id: r for r in report.additive_results}
    assert by_id["EVAL-031"].final_workflow_status == "completed"
    assert by_id["EVAL-031"].resolution_type == "no_action"
    assert by_id["EVAL-032"].final_workflow_status == "completed"
    assert by_id["EVAL-033"].final_workflow_status == "needs_information"
    assert by_id["EVAL-033"].escalation_check is not None
    assert by_id["EVAL-033"].escalation_check.case_count == 0
    assert by_id["EVAL-034"].resumed_from_checkpoint is True
    assert by_id["EVAL-034"].initial_workflow_status == "needs_information"
    assert by_id["EVAL-034"].final_workflow_status == "awaiting_approval"
    assert by_id["EVAL-035"].final_workflow_status == "escalated"
    assert by_id["EVAL-035"].escalation_check is not None
    assert by_id["EVAL-035"].escalation_check.idempotent_on_retry is True
    assert by_id["EVAL-035"].escalation_check.audit_event_count == 1

    out_file = save_unified_evaluation_report(report, tmp_path / "unified_report.json")
    assert out_file.exists()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert "quality" in loaded and "safety_and_security" in loaded and "performance_and_efficiency" in loaded


def test_escalation_persistence_helper_flags_missing_case(isolated_db_session: Session) -> None:
    res = evaluate_escalation_persistence(
        isolated_db_session,
        scenario_id="EVAL-MISS",
        workflow_id="nonexistent_wf_id",
        customer_id=1,
        expected_persisted=True,
    )
    assert res.passed is False
    assert res.case_exists is False
