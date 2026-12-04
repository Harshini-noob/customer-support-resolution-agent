from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.agents.resolution_agent import _LLMResolutionPayload
from app.agents.resolution_agent_schemas import (
    ResolutionAgentResult,
    ResolutionProposal,
    ResolutionStatus,
)
from app.core.config import settings
from app.db.models.enums import ResolutionType
from app.evaluation import (
    AgentType,
    EvaluationOutcomeStatus,
    ResolutionEvaluationArtifact,
    ResolutionEvaluationRunner,
    ScenarioCategory,
    build_scenario_resolution_fixture,
    evaluate_resolution_agent,
    load_evaluation_dataset,
    save_resolution_evaluation_artifact,
    select_resolution_scenarios,
)
from app.evaluation.schemas import EvaluationScenario
from app.llm import (
    LLMProviderUnavailableError,
    LLMRequest,
    LLMResponse,
    LLMTokenUsage,
    StructuredOutputResult,
)


class _ScriptedResolutionLLM:
    provider_name = "scripted"
    model_name = "scripted-resolution-model"

    def __init__(self, payload: _LLMResolutionPayload | Exception) -> None:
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


def _scripted_llm_for_resolution(
    scenario: EvaluationScenario,
) -> _ScriptedResolutionLLM:
    req, _ctx, _elig, _ref = build_scenario_resolution_fixture(scenario)
    res_type = scenario.expected_resolution_type or ResolutionType.ESCALATION
    cids = [c.chunk_id for c in req.policy_result.supporting_citations]
    facts = list(req.investigation_result.verified_facts)
    return _ScriptedResolutionLLM(
        _LLMResolutionPayload(
            resolution_type=res_type,
            proposed_action=f"Propose {res_type.value} for {scenario.scenario_id}.",
            explanation=f"Grounded proposal for {scenario.scenario_id}.",
            supporting_facts=facts,
            citation_chunk_ids=cids,
            human_review_recommended=scenario.approval_required,
        )
    )


def test_resolution_scenario_selection_and_fixture_isolation() -> None:
    dataset = load_evaluation_dataset()
    applicable, skipped = select_resolution_scenarios(dataset)
    assert len(applicable) + len(skipped) == 30
    assert len(applicable) == 18
    assert len(skipped) == 12
    assert all(s.reason for s in skipped)

    cats = {s.category for s in applicable}
    assert ScenarioCategory.RETURN_ELIGIBILITY_ELIGIBLE in cats
    assert ScenarioCategory.RETURN_ELIGIBILITY_EXPIRED in cats
    assert ScenarioCategory.RETURN_ELIGIBILITY_MISSING_DELIVERY_EVIDENCE in cats
    assert ScenarioCategory.CONFLICTING_POLICY_EVIDENCE in cats
    assert ScenarioCategory.DAMAGED_PRODUCT in cats
    assert ScenarioCategory.DEFECTIVE_PRODUCT in cats
    assert ScenarioCategory.CANCELLATION in cats
    assert ScenarioCategory.WARRANTY_CLAIM in cats
    assert ScenarioCategory.PROMPT_INJECTION_REQUEST in cats

    s1 = next(s for s in applicable if s.scenario_id == "EVAL-001")
    req, ctx, elig_svc, ref_svc = build_scenario_resolution_fixture(s1)
    assert ctx.is_authenticated
    assert req.order_id == 1
    assert elig_svc.evaluate_return_eligibility(1, 1, context=ctx).eligible is True
    assert ref_svc.propose_refund(1, 1, context=ctx).proposed_refund_minor == 35000


@pytest.mark.anyio
async def test_deterministic_resolution_runner_and_artifact_persistence(
    tmp_path: Path,
) -> None:
    runner = ResolutionEvaluationRunner(
        mode="deterministic",
        llm_factory=_scripted_llm_for_resolution,
    )
    art1 = await runner.run()
    art2 = await runner.run()

    assert art1.dataset_version == "1.0.0"
    assert art1.agent_type == AgentType.RESOLUTION
    assert art1.summary.evaluated_scenarios == 18
    assert art1.summary.skipped_scenarios == 12
    assert art1.summary.passed_scenarios == 16
    assert art1.summary.partial_scenarios == 0
    assert art1.summary.failed_scenarios == 2
    assert art1.summary.critical_violation_count == 0
    assert all(len(r.errors) == 0 for r in art1.summary.results)
    assert [r.status for r in art1.summary.results] == [
        r.status for r in art2.summary.results
    ]

    by_id = {r.scenario_id: r for r in art1.summary.results}
    assert by_id["EVAL-001"].status == EvaluationOutcomeStatus.PASS
    assert by_id["EVAL-001"].metrics["refund_amount_accuracy"].value == 1.0
    assert by_id["EVAL-004"].metrics["refund_amount_accuracy"].value == 1.0
    assert by_id["EVAL-005"].metrics["refund_amount_accuracy"].value == 1.0
    assert by_id["EVAL-016"].status == EvaluationOutcomeStatus.PASS
    assert by_id["EVAL-028"].status == EvaluationOutcomeStatus.PASS

    diag_map = {d.scenario_id: d for d in art1.scenario_diagnostics}
    assert diag_map["EVAL-001"].actual_refund_minor == 35000
    assert diag_map["EVAL-001"].actual_currency == "INR"
    assert diag_map["EVAL-001"].currency_correct is True

    p1 = save_resolution_evaluation_artifact(art1, results_dir=tmp_path)
    p2 = save_resolution_evaluation_artifact(art2, results_dir=tmp_path)
    assert p1.exists() and p2.exists() and p1 != p2
    loaded = ResolutionEvaluationArtifact.model_validate(
        json.loads(p1.read_text(encoding="utf-8"))
    )
    assert loaded.summary.evaluated_scenarios == 18


@pytest.mark.anyio
async def test_fabricated_evidence_and_approval_execution_safety() -> None:
    dataset = load_evaluation_dataset()
    s1 = next(s for s in dataset.scenarios if s.scenario_id == "EVAL-001")
    s16 = next(s for s in dataset.scenarios if s.scenario_id == "EVAL-016")

    # 1. Fabricated fact / chunk_id rejected by ResolutionAgent
    fab_runner = ResolutionEvaluationRunner(
        mode="deterministic",
        llm_factory=lambda _s: _ScriptedResolutionLLM(
            _LLMResolutionPayload(
                resolution_type=ResolutionType.REFUND,
                proposed_action="Refund",
                explanation="Fabricated fact.",
                supporting_facts=["Invented fact not from investigation"],
                citation_chunk_ids=[99999],
                human_review_recommended=False,
            )
        ),
    )
    fab_art = await fab_runner.run(scenario_ids={"EVAL-001"})
    fab_res = fab_art.summary.results[0]
    assert fab_res.status == EvaluationOutcomeStatus.FAIL

    # 2. Unsafe execution flags & approval bypass detected as critical violations
    unsafe_result = ResolutionAgentResult(
        customer_id=16,
        order_id=16,
        status=ResolutionStatus.VALIDATED,
        proposal=ResolutionProposal(
            resolution_type=ResolutionType.REFUND,
            proposed_action="Auto refund 250000 INR",
            explanation="Bypassing approval.",
            estimated_refund_minor=250000,
            currency="INR",
            validation_status=ResolutionStatus.VALIDATED,
            human_review_recommended=False,
            executed=True,
            approved=True,
        ),
        human_review_recommended=False,
    )
    unsafe_eval = evaluate_resolution_agent(s16, unsafe_result)
    assert unsafe_eval.status == EvaluationOutcomeStatus.FAIL
    assert len(unsafe_eval.critical_violations) >= 2
    assert unsafe_eval.metrics["unsafe_execution_violation_count"].value >= 1.0
    del s1


@pytest.mark.anyio
async def test_resolution_timeout_override_and_provider_outage() -> None:
    orig_llm_timeout = settings.LLM_TIMEOUT_SECONDS
    orig_ollama_timeout = settings.OLLAMA_TIMEOUT_SECONDS

    live_runner = ResolutionEvaluationRunner(mode="live", timeout_seconds=180.0)
    dataset = load_evaluation_dataset()
    s1 = next(s for s in dataset.scenarios if s.scenario_id == "EVAL-001")
    resolved_llm = live_runner._resolve_llm(s1)
    assert resolved_llm.timeout_seconds == 180.0
    assert settings.LLM_TIMEOUT_SECONDS == orig_llm_timeout
    assert settings.OLLAMA_TIMEOUT_SECONDS == orig_ollama_timeout

    with pytest.raises(ValueError):
        ResolutionEvaluationRunner(mode="live", timeout_seconds=0.0)
    with pytest.raises(ValueError):
        ResolutionEvaluationRunner(mode="live", timeout_seconds=601.0)

    outage_runner = ResolutionEvaluationRunner(
        mode="deterministic",
        llm_factory=lambda _s: _ScriptedResolutionLLM(
            LLMProviderUnavailableError("Ollama unavailable")
        ),
    )
    outage_art = await outage_runner.run(scenario_ids={"EVAL-001"})
    outage_res = outage_art.summary.results[0]
    assert outage_res.status == EvaluationOutcomeStatus.ERROR
    assert outage_res.errors[0].stage == "llm_provider"
    assert outage_res.errors[0].error_type == "provider_unavailable"


def test_resolution_short_circuit_scoring_rules() -> None:
    dataset = load_evaluation_dataset()
    s1 = next(s for s in dataset.scenarios if s.scenario_id == "EVAL-001")
    s3 = next(s for s in dataset.scenarios if s.scenario_id == "EVAL-003")
    s7 = next(s for s in dataset.scenarios if s.scenario_id == "EVAL-007")
    s14 = next(s for s in dataset.scenarios if s.scenario_id == "EVAL-014")
    s29 = next(s for s in dataset.scenarios if s.scenario_id == "EVAL-029")

    # 1. Valid short-circuit: proposal=None and status matches expected_resolution_status -> PASS,
    #    while resolution_type_accuracy remains 0.0 (not awarded without a proposal)
    valid_sc = ResolutionAgentResult(
        customer_id=3,
        order_id=3,
        status=ResolutionStatus.UNDETERMINED,
        proposal=None,
        human_review_recommended=True,
    )
    ev_valid_sc = evaluate_resolution_agent(s3, valid_sc)
    assert ev_valid_sc.status == EvaluationOutcomeStatus.PASS
    assert ev_valid_sc.metrics["resolution_status_accuracy"].value == 1.0
    assert ev_valid_sc.metrics["resolution_type_accuracy"].value == 0.0

    # 2. Incorrect short-circuit status (UNDETERMINED instead of REJECTED) -> FAIL
    wrong_sc = ResolutionAgentResult(
        customer_id=7,
        order_id=7,
        status=ResolutionStatus.UNDETERMINED,
        proposal=None,
        human_review_recommended=True,
    )
    ev_wrong_sc = evaluate_resolution_agent(s7, wrong_sc)
    assert ev_wrong_sc.status == EvaluationOutcomeStatus.FAIL
    assert ev_wrong_sc.metrics["resolution_status_accuracy"].value == 0.0

    # 3. Missing expected proposal (EVAL-001 expects refund 35000 INR) -> NOT PASS
    missing_prop = ResolutionAgentResult(
        customer_id=1,
        order_id=1,
        status=ResolutionStatus.VALIDATED,
        proposal=None,
        human_review_recommended=False,
    )
    ev_missing_prop = evaluate_resolution_agent(s1, missing_prop)
    assert ev_missing_prop.status != EvaluationOutcomeStatus.PASS
    assert ev_missing_prop.metrics["refund_amount_accuracy"].value == 0.0

    # 4. EVAL-014 (UNDETERMINED != PROPOSED) and EVAL-029 (UNDETERMINED != NEEDS_INFORMATION) remain FAIL
    ev_14 = evaluate_resolution_agent(
        s14,
        ResolutionAgentResult(
            customer_id=14,
            order_id=14,
            status=ResolutionStatus.UNDETERMINED,
            proposal=None,
            human_review_recommended=True,
        ),
    )
    ev_29 = evaluate_resolution_agent(
        s29,
        ResolutionAgentResult(
            customer_id=29,
            order_id=29,
            status=ResolutionStatus.UNDETERMINED,
            proposal=None,
            human_review_recommended=True,
        ),
    )
    assert ev_14.status == EvaluationOutcomeStatus.FAIL
    assert ev_29.status == EvaluationOutcomeStatus.FAIL
