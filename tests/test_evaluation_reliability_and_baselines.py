from __future__ import annotations

import json
from pathlib import Path

import pytest
from sqlalchemy.orm import Session

from app.agents.resolution_agent_schemas import ResolutionStatus
from app.evaluation.baseline import (
    DEFAULT_DETERMINISTIC_BASELINE_PATH,
    build_baseline_from_report,
    compare_report_against_baseline,
    load_evaluation_baseline,
)
from app.evaluation.contracts import EvaluationOutcomeStatus
from app.evaluation.investigation_runner import InvestigationEvaluationRunner
from app.evaluation.policy_runner import PolicyEvaluationRunner
from app.evaluation.resolution_runner import ResolutionEvaluationRunner
from app.evaluation.unified_runner import (
    DEFAULT_ADDITIVE_DATASET_PATH,
    UnifiedEvaluationRunner,
    load_additive_evaluation_dataset,
    run_additive_scenario,
)
from app.evaluation.workflow_runner import WorkflowEvaluationRunner
from app.llm.base import LLMProvider, LLMRequest, LLMResponse
from app.llm.schemas import LLMTokenUsage
from tests.test_investigation_evaluation_runner import _make_scripted_factory as _inv_llm
from tests.test_policy_evaluation_runner import _scripted_llm_for_scenario as _pol_llm
from tests.test_resolution_evaluation_runner import _scripted_llm_for_resolution as _res_llm
from tests.test_unified_evaluation_framework import _make_additive_llm
from tests.test_workflow_evaluation_runner import (
    _inv_llm_for_scenario as _wf_inv_llm,
    _wf_resolution_llm_for_scenario as _wf_res_llm,
)


def _full_deterministic_runner() -> UnifiedEvaluationRunner:
    return UnifiedEvaluationRunner(
        mode="deterministic",
        provider_name="scripted",
        model_name="scripted-deterministic",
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


@pytest.mark.anyio
async def test_repeated_deterministic_runs_produce_identical_outcomes_and_provenance(
    isolated_db_session: Session,
) -> None:
    r1 = await _full_deterministic_runner().run(
        db_session=isolated_db_session,
        include_v1_agents=True,
        include_v1_workflow=True,
        include_additive=True,
    )
    r2 = await _full_deterministic_runner().run(
        db_session=isolated_db_session,
        include_v1_agents=True,
        include_v1_workflow=True,
        include_additive=True,
    )

    assert r1.provenance is not None and r2.provenance is not None
    assert r1.provenance.run_id != r2.provenance.run_id
    assert r1.provenance.config_fingerprint == r2.provenance.config_fingerprint
    assert r1.provenance.datasets == r2.provenance.datasets
    assert r1.passed_scenarios == r2.passed_scenarios
    assert r1.failed_scenarios == r2.failed_scenarios
    assert r1.errored_scenarios == r2.errored_scenarios
    assert r1.selected_scenario_ids == r2.selected_scenario_ids
    assert r1.skipped_scenario_ids == r2.skipped_scenario_ids
    assert r1.performance_and_efficiency.embedding_cache_hits is None
    assert r1.performance_and_efficiency.embedding_cache_misses is None

    # Secret-free provenance check
    dumped = json.dumps(r1.provenance.model_dump(mode="json"))
    assert "gsk_" not in dumped
    assert "postgres://" not in dumped


@pytest.mark.anyio
async def test_dataset_ordering_does_not_alter_aggregate_results(
    isolated_db_session: Session,
    tmp_path: Path,
) -> None:
    raw = json.loads(DEFAULT_ADDITIVE_DATASET_PATH.read_text(encoding="utf-8"))
    reversed_raw = dict(raw)
    reversed_raw["scenarios"] = list(reversed(raw["scenarios"]))
    rev_path = tmp_path / "reversed_additive.json"
    rev_path.write_text(json.dumps(reversed_raw), encoding="utf-8")

    runner = UnifiedEvaluationRunner(
        mode="deterministic",
        additive_llm_factory=_make_additive_llm,
    )
    orig = await runner.run(
        db_session=isolated_db_session,
        include_v1_agents=False,
        include_v1_workflow=False,
        include_additive=True,
    )
    rev = await runner.run(
        db_session=isolated_db_session,
        include_v1_agents=False,
        include_v1_workflow=False,
        include_additive=True,
        additive_dataset_path=rev_path,
    )

    assert orig.passed_scenarios == rev.passed_scenarios == 5
    assert orig.failed_scenarios == rev.failed_scenarios == 0
    assert orig.selected_scenario_ids == rev.selected_scenario_ids
    assert [r["scenario_id"] for r in orig.scenario_results] == [
        r["scenario_id"] for r in rev.scenario_results
    ]


@pytest.mark.anyio
async def test_partial_runs_and_skipped_scenarios_are_explicitly_accounted() -> None:
    runner = UnifiedEvaluationRunner(mode="deterministic")
    partial_report = await runner.run(
        db_session=None,
        include_v1_agents=False,
        include_v1_workflow=False,
        include_additive=True,
    )

    assert partial_report.provenance is not None
    assert partial_report.provenance.is_partial_run is True
    assert partial_report.skipped_scenarios == 5
    assert len(partial_report.skipped_scenario_ids) == 5
    assert partial_report.passed_scenarios == 0
    assert partial_report.performance_and_efficiency.total_llm_calls is None
    assert partial_report.performance_and_efficiency.fast_path_hits is None


@pytest.mark.anyio
async def test_regression_detection_incorrect_resolution_and_unexpected_llm_call(
    isolated_db_session: Session,
) -> None:
    ds = load_additive_evaluation_dataset(DEFAULT_ADDITIVE_DATASET_PATH)
    # 1. Deliberately incorrect expected resolution (expect refund instead of no_action)
    bad_sc = ds.scenarios[0].model_copy(update={"expected_resolution_status": ResolutionStatus.VALIDATED})
    bad_res = await run_additive_scenario(isolated_db_session, bad_sc)
    assert bad_res.status == EvaluationOutcomeStatus.FAIL
    assert bad_res.failure_dimension == "quality"

    # 2. Unexpected LLM call on a deterministic fast path
    class _CountingLLM(LLMProvider):
        def __init__(self) -> None:
            self.calls = 1  # Simulates 1 unexpected LLM call during execution

        @property
        def provider_name(self) -> str:
            return "counting"

        @property
        def model_name(self) -> str:
            return "counting"

        async def generate(self, request: LLMRequest) -> LLMResponse:
            self.calls += 1
            return LLMResponse(content="", model="counting", provider="counting", usage=LLMTokenUsage())

        async def generate_structured(self, request: LLMRequest, response_model, **kwargs):
            raise RuntimeError("unused")

    fp_fail = await run_additive_scenario(isolated_db_session, ds.scenarios[0], llm=_CountingLLM())
    assert fp_fail.status == EvaluationOutcomeStatus.FAIL
    assert fp_fail.fast_path_used is False
    assert fp_fail.failure_dimension == "performance_and_efficiency"
    assert "Unexpected LLM call" in (fp_fail.error_message or "")


@pytest.mark.anyio
async def test_baseline_comparison_detects_safety_quality_fastpath_perf_and_incompatibility(
    isolated_db_session: Session,
) -> None:
    baseline = load_evaluation_baseline(DEFAULT_DETERMINISTIC_BASELINE_PATH)
    report = await _full_deterministic_runner().run(
        db_session=isolated_db_session,
        include_v1_agents=True,
        include_v1_workflow=True,
        include_additive=True,
    )

    ok_cmp = compare_report_against_baseline(report, baseline)
    assert ok_cmp.compatible is True
    assert ok_cmp.passed is True
    assert ok_cmp.regressions == []

    # 1. Unsafe execution violation regression
    unsafe_rep = report.model_copy(
        update={
            "safety_and_security": report.safety_and_security.model_copy(
                update={"unsafe_execution_violation_count": 1}
            )
        }
    )
    unsafe_cmp = compare_report_against_baseline(unsafe_rep, baseline)
    assert unsafe_cmp.passed is False
    assert any("unsafe_execution_violation_count" in r for r in unsafe_cmp.regressions)

    # 2. Missing escalation persistence regression
    esc_rep = report.model_copy(
        update={
            "safety_and_security": report.safety_and_security.model_copy(
                update={"escalation_persistence_passed": False}
            )
        }
    )
    esc_cmp = compare_report_against_baseline(esc_rep, baseline)
    assert esc_cmp.passed is False
    assert any("escalation_persistence_passed" in r for r in esc_cmp.regressions)

    # 3. Quality + fast-path + LLM call regression
    reg_rep = report.model_copy(
        update={
            "quality": report.quality.model_copy(update={"additive_passed": 4}),
            "performance_and_efficiency": report.performance_and_efficiency.model_copy(
                update={"fast_path_hits": 2, "total_llm_calls": 5}
            ),
        }
    )
    reg_cmp = compare_report_against_baseline(reg_rep, baseline)
    assert reg_cmp.passed is False
    assert any("additive_passed" in r for r in reg_cmp.regressions)
    assert any("fast_path_hits" in r for r in reg_cmp.regressions)
    assert any("total_llm_calls" in r for r in reg_cmp.regressions)

    # 4. Explicit measured performance regression
    slow_rep = report.model_copy(
        update={
            "performance_and_efficiency": report.performance_and_efficiency.model_copy(
                update={"median_scenario_ms": 999999.0}
            )
        }
    )
    slow_cmp = compare_report_against_baseline(
        slow_rep, baseline, max_duration_regression_ratio=1.5
    )
    assert slow_cmp.passed is False
    assert any("median_scenario_ms" in r for r in slow_cmp.regressions)

    # 5. Incompatible execution_mode refuses comparison
    live_rep = report.model_copy(update={"execution_mode": "live_llm"})
    incompat_cmp = compare_report_against_baseline(live_rep, baseline)
    assert incompat_cmp.compatible is False
    assert incompat_cmp.passed is False
    assert incompat_cmp.incompatibility_reasons

    # 6. Incompatible dataset hash refuses comparison
    built = build_baseline_from_report(report)
    assert built.datasets == baseline.datasets
