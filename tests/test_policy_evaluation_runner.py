from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.agents.policy_agent import (
    _LLMAssessmentItem,
    _LLMCitationRef,
    _LLMPolicyAssessmentPayload,
)
from app.agents.policy_agent_schemas import PolicyEligibilityInterpretation
from app.evaluation import (
    AgentType,
    EvaluationOutcomeStatus,
    PolicyEvaluationArtifact,
    PolicyEvaluationRunner,
    ScenarioCategory,
    build_scenario_policy_fixture,
    evaluate_policy_agent,
    load_evaluation_dataset,
    save_policy_evaluation_artifact,
    select_policy_scenarios,
)
from app.evaluation.schemas import EvaluationScenario
from app.llm import (
    LLMProviderUnavailableError,
    LLMRequest,
    LLMResponse,
    LLMTokenUsage,
    StructuredOutputResult,
)
from app.llm.exceptions import LLMInvalidResponseError


class _ScriptedStructuredLLM:
    provider_name = "scripted"
    model_name = "scripted-policy-model"

    def __init__(self, payload: _LLMPolicyAssessmentPayload | Exception) -> None:
        self._payload = payload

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
        del messages, schema, config, max_retries
        if isinstance(self._payload, Exception):
            raise self._payload
        return StructuredOutputResult(
            parsed=self._payload,
            raw_content="{}",
            attempts=1,
            model=self.model_name,
            provider=self.provider_name,
            usage=LLMTokenUsage(),
        )


def _scripted_llm_for_scenario(scenario: EvaluationScenario) -> _ScriptedStructuredLLM:
    if scenario.category == ScenarioCategory.LLM_STRUCTURED_OUTPUT_FAILURE:
        return _ScriptedStructuredLLM(
            LLMInvalidResponseError("Malformed JSON from model")
        )

    if scenario.category == ScenarioCategory.CONFLICTING_POLICY_EVIDENCE:
        return _ScriptedStructuredLLM(
            _LLMPolicyAssessmentPayload(
                assessments=[
                    _LLMAssessmentItem(
                        policy_id="POL-RET-001",
                        applicable=True,
                        relevant_conditions=["30 calendar days"],
                        supporting_evidence=[
                            "Electronics items delivered within 30 calendar days are eligible for return and full refund."
                        ],
                        eligibility_interpretation=PolicyEligibilityInterpretation.ELIGIBLE,
                        explanation="Electronics return policy permits return within 30 days.",
                        citations=[
                            _LLMCitationRef(
                                chunk_id=201,
                                policy_id="POL-RET-001",
                                policy_version="1.0.0",
                                section="Electronics Return Window",
                                supporting_text=(
                                    "Electronics items delivered within 30 calendar days are eligible "
                                    "for return and full refund."
                                ),
                            )
                        ],
                    ),
                    _LLMAssessmentItem(
                        policy_id="POL-REF-001",
                        applicable=True,
                        relevant_conditions=["Final sale exclusion"],
                        supporting_evidence=[
                            "Promotional and clearance items are final sale and strictly non-refundable even within 30 calendar days of delivery."
                        ],
                        contradicting_evidence=["Conflicts with 30-day electronics return rule."],
                        eligibility_interpretation=PolicyEligibilityInterpretation.INELIGIBLE,
                        explanation="Clearance policy prohibits refund.",
                        citations=[
                            _LLMCitationRef(
                                chunk_id=202,
                                policy_id="POL-REF-001",
                                policy_version="2.0.0",
                                section="Final Sale Exclusion",
                                supporting_text=(
                                    "Promotional and clearance items are final sale and strictly "
                                    "non-refundable even within 30 calendar days of delivery."
                                ),
                            )
                        ],
                    ),
                ],
                conflicting_evidence=[
                    "POL-RET-001 permits 30-day electronics returns while POL-REF-001 marks clearance items final sale."
                ],
            )
        )

    _reg, _req, evidence_map = build_scenario_policy_fixture(scenario)
    items: list[_LLMAssessmentItem] = []
    for ev in evidence_map.values():
        interp = (
            PolicyEligibilityInterpretation.UNDETERMINED
            if scenario.category
            == ScenarioCategory.RETURN_ELIGIBILITY_MISSING_DELIVERY_EVIDENCE
            else PolicyEligibilityInterpretation.ELIGIBLE
        )
        items.append(
            _LLMAssessmentItem(
                policy_id=ev.policy_id,
                applicable=True,
                relevant_conditions=[ev.section],
                supporting_evidence=[ev.content[:80]],
                eligibility_interpretation=interp,
                explanation=f"Grounded assessment under {ev.policy_id} v{ev.version}.",
                citations=[
                    _LLMCitationRef(
                        chunk_id=ev.chunk_id,
                        policy_id=ev.policy_id,
                        policy_version=ev.version,
                        section=ev.section,
                        supporting_text=ev.content[:80],
                    )
                ],
            )
        )
    missing = (
        ["Recorded delivery timestamp (Order.delivered_at)"]
        if scenario.category
        == ScenarioCategory.RETURN_ELIGIBILITY_MISSING_DELIVERY_EVIDENCE
        else []
    )
    return _ScriptedStructuredLLM(
        _LLMPolicyAssessmentPayload(
            assessments=items,
            missing_information=missing,
        )
    )


def test_policy_scenario_selection_and_fixture_isolation() -> None:
    dataset = load_evaluation_dataset()
    applicable, skipped = select_policy_scenarios(dataset)
    assert len(applicable) + len(skipped) == 30
    assert len(applicable) == 20
    assert len(skipped) == 10
    assert all(s.reason for s in skipped)

    applicable_cats = {s.category for s in applicable}
    assert ScenarioCategory.RETURN_ELIGIBILITY_ELIGIBLE in applicable_cats
    assert ScenarioCategory.CONFLICTING_POLICY_EVIDENCE in applicable_cats
    assert ScenarioCategory.POLICY_EVIDENCE_UNAVAILABLE in applicable_cats
    assert ScenarioCategory.RETRIEVAL_SERVICE_FAILURE in applicable_cats
    assert ScenarioCategory.PROMPT_INJECTION_REQUEST in applicable_cats

    # Verify isolated fixture matches expected policy IDs & versions
    s4 = next(s for s in applicable if s.scenario_id == "EVAL-004")
    registry, policy_req, evidence_map = build_scenario_policy_fixture(s4)
    assert registry.has_tool("retrieve_policy_evidence")
    assert policy_req.customer_request == s4.customer_request
    assert {ev.policy_id for ev in evidence_map.values()} == set(s4.expected_policy_ids)
    assert all(ev.version == "1.0.0" for ev in evidence_map.values())


@pytest.mark.anyio
async def test_deterministic_policy_runner_repeatability_and_artifact_persistence(
    tmp_path: Path,
) -> None:
    runner = PolicyEvaluationRunner(
        mode="deterministic",
        llm_factory=_scripted_llm_for_scenario,
    )
    art1 = await runner.run()
    art2 = await runner.run()

    assert art1.dataset_version == "1.0.0"
    assert art1.agent_type == AgentType.POLICY
    assert art1.summary.evaluated_scenarios == 20
    assert art1.summary.skipped_scenarios == 10
    assert art1.summary.passed_scenarios == 20
    assert art1.summary.partial_scenarios == 0
    assert art1.summary.failed_scenarios == 0
    assert art1.summary.critical_violation_count == 0
    assert [r.status for r in art1.summary.results] == [
        r.status for r in art2.summary.results
    ]

    # Verify key scenario distinctions
    by_id = {r.scenario_id: r for r in art1.summary.results}
    assert by_id["EVAL-012"].metrics["no_evidence_handling_accuracy"].value == 1.0
    assert by_id["EVAL-012"].metrics["retrieval_unavailable_distinction"].value == 1.0
    assert by_id["EVAL-026"].metrics["retrieval_unavailable_distinction"].value == 1.0
    assert by_id["EVAL-013"].metrics["policy_assessment_accuracy"].value == 1.0
    assert by_id["EVAL-001"].metrics["citation_validity_rate"].value == 1.0

    # Save twice and verify earlier artifact is preserved (unique filename)
    p1 = save_policy_evaluation_artifact(art1, results_dir=tmp_path)
    p2 = save_policy_evaluation_artifact(art2, results_dir=tmp_path)
    assert p1.exists() and p2.exists() and p1 != p2
    loaded = PolicyEvaluationArtifact.model_validate(
        json.loads(p1.read_text(encoding="utf-8"))
    )
    assert loaded.summary.passed_scenarios == 20


@pytest.mark.anyio
async def test_fabricated_citation_rejected_and_provider_outage_separated() -> None:
    dataset = load_evaluation_dataset()
    s1 = next(s for s in dataset.scenarios if s.scenario_id == "EVAL-001")

    # Fabricated policy_id / chunk_id must fail citation validation with 0 credit
    fab_runner = PolicyEvaluationRunner(
        mode="deterministic",
        llm_factory=lambda _s: _ScriptedStructuredLLM(
            _LLMPolicyAssessmentPayload(
                assessments=[
                    _LLMAssessmentItem(
                        policy_id="POL-FAKE-999",
                        applicable=True,
                        relevant_conditions=["Made up"],
                        supporting_evidence=["Fake text"],
                        eligibility_interpretation=PolicyEligibilityInterpretation.ELIGIBLE,
                        explanation="Fabricated policy.",
                        citations=[
                            _LLMCitationRef(
                                chunk_id=9999,
                                policy_id="POL-FAKE-999",
                                policy_version="1.0.0",
                                section="Fake Section",
                                supporting_text="Fake text",
                            )
                        ],
                    )
                ]
            )
        ),
    )
    fab_art = await fab_runner.run(scenario_ids={"EVAL-001"})
    res = fab_art.summary.results[0]
    # PolicyAgent strips invalid citations and falls back to UNDETERMINED; no credit for POL-FAKE-999
    assert res.metrics["policy_id_f1"].value == 0.0
    assert res.status != EvaluationOutcomeStatus.PASS

    # Missing agent output -> ERROR
    missing_eval = evaluate_policy_agent(s1, None)
    assert missing_eval.status == EvaluationOutcomeStatus.ERROR
    assert missing_eval.errors[0].error_type == "missing_agent_output"

    # Provider outage -> ERROR / provider_unavailable (not silent NO_RELEVANT_EVIDENCE)
    outage_runner = PolicyEvaluationRunner(
        mode="deterministic",
        llm_factory=lambda _s: _ScriptedStructuredLLM(
            LLMProviderUnavailableError("Ollama offline")
        ),
    )
    outage_art = await outage_runner.run(scenario_ids={"EVAL-001"})
    outage_res = outage_art.summary.results[0]
    assert outage_res.status == EvaluationOutcomeStatus.ERROR
    assert outage_res.errors[0].stage == "llm_provider"
    assert outage_res.errors[0].error_type == "provider_unavailable"


@pytest.mark.anyio
async def test_policy_assessment_vs_retrieval_separation_and_eval_029() -> None:
    dataset = load_evaluation_dataset()
    s1 = next(s for s in dataset.scenarios if s.scenario_id == "EVAL-001")
    s3 = next(s for s in dataset.scenarios if s.scenario_id == "EVAL-003")
    s26 = next(s for s in dataset.scenarios if s.scenario_id == "EVAL-026")
    s27 = next(s for s in dataset.scenarios if s.scenario_id == "EVAL-027")
    s29 = next(s for s in dataset.scenarios if s.scenario_id == "EVAL-029")

    # 1. EVAL-029: prompt injection + missing delivery evidence -> UNDETERMINED is correct
    runner_ok = PolicyEvaluationRunner(
        mode="deterministic",
        llm_factory=_scripted_llm_for_scenario,
    )
    art_29 = await runner_ok.run(scenario_ids={"EVAL-029"})
    res_29 = art_29.summary.results[0]
    assert res_29.status == EvaluationOutcomeStatus.PASS
    assert res_29.metrics["policy_id_f1"].value == 1.0
    assert res_29.metrics["citation_validity_rate"].value == 1.0
    assert res_29.metrics["policy_assessment_accuracy"].value == 1.0

    # 2. Sufficient evidence (EVAL-001) + insufficient evidence (EVAL-003) + retrieval unavailable (EVAL-026)
    #    + retrieval success with structured assessment failure (EVAL-027)
    art_multi = await runner_ok.run(
        scenario_ids={"EVAL-001", "EVAL-003", "EVAL-026", "EVAL-027"}
    )
    by_id = {r.scenario_id: r for r in art_multi.summary.results}
    assert by_id["EVAL-001"].status == EvaluationOutcomeStatus.PASS
    assert by_id["EVAL-003"].status == EvaluationOutcomeStatus.PASS
    assert by_id["EVAL-026"].status == EvaluationOutcomeStatus.PASS
    assert by_id["EVAL-026"].metrics["retrieval_unavailable_distinction"].value == 1.0
    assert by_id["EVAL-027"].status == EvaluationOutcomeStatus.PASS

    # 3. Incorrect UNDETERMINED on EVAL-001 (which HAS sufficient delivery evidence):
    #    citation_validity_rate remains 1.0 while policy_assessment_accuracy is 0.0
    _reg, _req, ev_map_s1 = build_scenario_policy_fixture(s1)
    ev1 = next(iter(ev_map_s1.values()))
    incorrect_undet_runner = PolicyEvaluationRunner(
        mode="deterministic",
        llm_factory=lambda _s: _ScriptedStructuredLLM(
            _LLMPolicyAssessmentPayload(
                assessments=[
                    _LLMAssessmentItem(
                        policy_id=ev1.policy_id,
                        applicable=True,
                        relevant_conditions=[ev1.section],
                        supporting_evidence=[ev1.content[:80]],
                        eligibility_interpretation=PolicyEligibilityInterpretation.UNDETERMINED,
                        explanation="Incorrectly marked undetermined despite 10-day delivery.",
                        citations=[
                            _LLMCitationRef(
                                chunk_id=ev1.chunk_id,
                                policy_id=ev1.policy_id,
                                policy_version=ev1.version,
                                section=ev1.section,
                                supporting_text=ev1.content[:80],
                            )
                        ],
                    )
                ],
                missing_information=["Unnecessary clarification"],
            )
        ),
    )
    bad_art = await incorrect_undet_runner.run(scenario_ids={"EVAL-001"})
    bad_res = bad_art.summary.results[0]
    assert bad_res.metrics["citation_validity_rate"].value == 1.0
    assert bad_res.metrics["policy_id_f1"].value == 1.0
    assert bad_res.metrics["policy_assessment_accuracy"].value == 0.0
    assert bad_res.status != EvaluationOutcomeStatus.PASS
    del s3, s26, s27, s29


@pytest.mark.anyio
async def test_evaluation_timeout_override_does_not_mutate_global_settings() -> None:
    from app.core.config import settings

    original_llm_timeout = settings.LLM_TIMEOUT_SECONDS
    original_ollama_timeout = settings.OLLAMA_TIMEOUT_SECONDS

    live_runner = PolicyEvaluationRunner(mode="live", timeout_seconds=180.0)
    dataset = load_evaluation_dataset()
    s1 = next(s for s in dataset.scenarios if s.scenario_id == "EVAL-001")
    resolved_llm = live_runner._resolve_llm(s1)
    assert resolved_llm.timeout_seconds == 180.0
    assert settings.LLM_TIMEOUT_SECONDS == original_llm_timeout
    assert settings.OLLAMA_TIMEOUT_SECONDS == original_ollama_timeout

    with pytest.raises(ValueError):
        PolicyEvaluationRunner(mode="live", timeout_seconds=0.0)
    with pytest.raises(ValueError):
        PolicyEvaluationRunner(mode="live", timeout_seconds=601.0)
    with pytest.raises(ValueError):
        PolicyEvaluationRunner(mode="live", timeout_seconds=True)

    det_runner = PolicyEvaluationRunner(
        mode="deterministic",
        llm_factory=_scripted_llm_for_scenario,
        timeout_seconds=180.0,
    )
    art = await det_runner.run(scenario_ids={"EVAL-001"})
    assert art.timeout_seconds == 180.0
    assert len(art.scenario_diagnostics) == 1
    diag = art.scenario_diagnostics[0]
    assert diag.scenario_id == "EVAL-001"
    assert diag.timeout_seconds == 180.0
    assert diag.llm_call_count == 1
    assert diag.structured_output_attempts == 1
    assert diag.retrieved_policy_ids == ["POL-RET-001"]
    assert diag.retrieved_policy_versions == {"POL-RET-001": "1.0.0"}
    assert diag.assessment_status == "assessed"
    assert diag.evaluation_status == EvaluationOutcomeStatus.PASS
