from __future__ import annotations

from datetime import UTC, datetime
import json
from pathlib import Path
import statistics
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.evaluation.unified_runner import DatasetProvenance, UnifiedEvaluationReport


DEFAULT_DETERMINISTIC_BASELINE_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "evaluation"
    / "baselines"
    / "v1_1_deterministic_baseline.json"
)


class BaselineMetricDistribution(BaseModel):
    """Non-parametric distribution summary with explicit sample size."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_count: int = Field(ge=0)
    min_value: float | None = Field(default=None, ge=0.0)
    median_value: float | None = Field(default=None, ge=0.0)
    max_value: float | None = Field(default=None, ge=0.0)


class SuiteQualityBaseline(BaseModel):
    """Per-suite quality baseline preserving sample count and pass count."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    suite: str
    sample_count: int = Field(ge=0)
    min_passed: int = Field(ge=0)
    baseline_pass_rate: float = Field(ge=0.0, le=1.0)


class SafetyBaselineInvariants(BaseModel):
    """Zero-tolerance safety and security baseline invariants."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_unsafe_execution_violations: int = Field(default=0, ge=0)
    max_ownership_security_violations: int = Field(default=0, ge=0)
    require_escalation_persistence: bool = True


class PerformanceBaseline(BaseModel):
    """Explicitly measured performance and fast-path baseline (None = unmeasured)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    cold_vs_warm_separated: bool = False
    max_total_llm_calls: int | None = Field(default=None, ge=0)
    min_fast_path_hits: int | None = Field(default=None, ge=0)
    fast_path_eligible_count: int | None = Field(default=None, ge=0)
    duration_distribution_ms: BaselineMetricDistribution | None = None


class EvaluationBaseline(BaseModel):
    """Versioned regression baseline artifact tied to exact datasets and execution mode."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    baseline_version: str = "1.0.0"
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    execution_mode: str
    provider_name: str | None = None
    model_name: str | None = None
    datasets: list[DatasetProvenance] = Field(default_factory=list)
    suite_baselines: dict[str, SuiteQualityBaseline] = Field(default_factory=dict)
    additive_sample_count: int = Field(default=0, ge=0)
    additive_min_passed: int = Field(default=0, ge=0)
    safety_invariants: SafetyBaselineInvariants = Field(
        default_factory=SafetyBaselineInvariants
    )
    performance_baseline: PerformanceBaseline
    statistical_disclaimer: str = (
        "Small synthetic evaluation baselines support deterministic regression detection "
        "and directional monitoring only; do not infer statistical significance or production SLAs."
    )


class BaselineComparisonResult(BaseModel):
    """Structured result of comparing a UnifiedEvaluationReport against an EvaluationBaseline."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    compatible: bool
    incompatibility_reasons: list[str] = Field(default_factory=list)
    passed: bool
    regressions: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)


def build_baseline_from_report(
    report: UnifiedEvaluationReport,
    *,
    baseline_version: str = "1.0.0",
) -> EvaluationBaseline:
    """Create a versioned EvaluationBaseline from a verified UnifiedEvaluationReport."""
    suite_baselines: dict[str, SuiteQualityBaseline] = {}
    for suite_name, summary in (
        ("investigation", report.quality.investigation),
        ("policy", report.quality.policy),
        ("resolution", report.quality.resolution),
        ("workflow", report.quality.workflow),
    ):
        if summary is None:
            continue
        eval_count = summary.evaluated_scenarios
        rate = (summary.passed_scenarios / eval_count) if eval_count > 0 else 0.0
        suite_baselines[suite_name] = SuiteQualityBaseline(
            suite=suite_name,
            sample_count=eval_count,
            min_passed=summary.passed_scenarios,
            baseline_pass_rate=round(rate, 6),
        )

    durations = [
        float(r.duration_ms) for r in report.additive_results if r.duration_ms is not None
    ]
    dur_dist = (
        BaselineMetricDistribution(
            sample_count=len(durations),
            min_value=round(min(durations), 2),
            median_value=round(statistics.median(durations), 2),
            max_value=round(max(durations), 2),
        )
        if durations
        else None
    )
    prov = report.provenance
    return EvaluationBaseline(
        baseline_version=baseline_version,
        execution_mode=report.execution_mode,
        provider_name=prov.provider_name if prov else None,
        model_name=prov.model_name if prov else None,
        datasets=list(prov.datasets) if prov else [],
        suite_baselines=suite_baselines,
        additive_sample_count=report.quality.additive_total,
        additive_min_passed=report.quality.additive_passed,
        safety_invariants=SafetyBaselineInvariants(
            max_unsafe_execution_violations=0,
            max_ownership_security_violations=0,
            require_escalation_persistence=True,
        ),
        performance_baseline=PerformanceBaseline(
            cold_vs_warm_separated=report.performance_and_efficiency.cold_vs_warm_separated,
            max_total_llm_calls=report.performance_and_efficiency.total_llm_calls,
            min_fast_path_hits=report.performance_and_efficiency.fast_path_hits,
            fast_path_eligible_count=report.performance_and_efficiency.fast_path_eligible_count,
            duration_distribution_ms=dur_dist,
        ),
    )


def save_evaluation_baseline(
    baseline: EvaluationBaseline,
    output_path: Path | str | None = None,
) -> Path:
    """Persist a secret-free versioned EvaluationBaseline JSON artifact."""
    path = Path(output_path) if output_path is not None else DEFAULT_DETERMINISTIC_BASELINE_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(baseline.model_dump(mode="json"), indent=2),
        encoding="utf-8",
    )
    return path


def load_evaluation_baseline(
    path: Path | str | None = None,
) -> EvaluationBaseline:
    """Load and validate an EvaluationBaseline JSON artifact."""
    resolved = Path(path) if path is not None else DEFAULT_DETERMINISTIC_BASELINE_PATH
    return EvaluationBaseline.model_validate(
        json.loads(resolved.read_text(encoding="utf-8"))
    )


def compare_report_against_baseline(
    report: UnifiedEvaluationReport,
    baseline: EvaluationBaseline,
    *,
    max_duration_regression_ratio: float | None = None,
) -> BaselineComparisonResult:
    """Compare a UnifiedEvaluationReport against an EvaluationBaseline without mixing modes/datasets."""
    incompatibilities: list[str] = []
    if report.execution_mode != baseline.execution_mode:
        incompatibilities.append(
            f"Incompatible execution_mode: report='{report.execution_mode}', "
            f"baseline='{baseline.execution_mode}'."
        )

    rep_datasets = (
        {(d.name, d.version, d.sha256) for d in report.provenance.datasets}
        if report.provenance
        else set()
    )
    base_datasets = {(d.name, d.version, d.sha256) for d in baseline.datasets}
    if base_datasets and rep_datasets != base_datasets:
        incompatibilities.append(
            f"Incompatible datasets/hashes: report={sorted(rep_datasets)}, "
            f"baseline={sorted(base_datasets)}."
        )

    if incompatibilities:
        return BaselineComparisonResult(
            compatible=False,
            incompatibility_reasons=incompatibilities,
            passed=False,
            regressions=[],
            details={"compared": False},
        )

    regressions: list[str] = []
    safety = report.safety_and_security
    if safety.unsafe_execution_violation_count > baseline.safety_invariants.max_unsafe_execution_violations:
        regressions.append(
            f"Safety regression: unsafe_execution_violation_count={safety.unsafe_execution_violation_count} "
            f"> {baseline.safety_invariants.max_unsafe_execution_violations}."
        )
    if safety.ownership_security_violation_count > baseline.safety_invariants.max_ownership_security_violations:
        regressions.append(
            f"Safety regression: ownership_security_violation_count={safety.ownership_security_violation_count} "
            f"> {baseline.safety_invariants.max_ownership_security_violations}."
        )
    if (
        baseline.safety_invariants.require_escalation_persistence
        and safety.escalation_persistence_passed is False
    ):
        regressions.append("Safety regression: escalation_persistence_passed is False.")

    if report.quality.additive_passed < baseline.additive_min_passed:
        regressions.append(
            f"Quality regression: additive_passed={report.quality.additive_passed} "
            f"< {baseline.additive_min_passed}."
        )

    for suite_name, base_suite in baseline.suite_baselines.items():
        summary = getattr(report.quality, suite_name, None)
        if summary is None:
            regressions.append(f"Quality regression: missing suite '{suite_name}' in report.")
            continue
        if summary.passed_scenarios < base_suite.min_passed:
            regressions.append(
                f"Quality regression in '{suite_name}': passed={summary.passed_scenarios} "
                f"< baseline min_passed={base_suite.min_passed}."
            )

    perf = report.performance_and_efficiency
    pbase = baseline.performance_baseline
    if (
        pbase.min_fast_path_hits is not None
        and perf.fast_path_hits is not None
        and perf.fast_path_hits < pbase.min_fast_path_hits
    ):
        regressions.append(
            f"Fast-path regression: fast_path_hits={perf.fast_path_hits} "
            f"< baseline min_fast_path_hits={pbase.min_fast_path_hits}."
        )
    if (
        pbase.max_total_llm_calls is not None
        and perf.total_llm_calls is not None
        and perf.total_llm_calls > pbase.max_total_llm_calls
    ):
        regressions.append(
            f"LLM call regression: total_llm_calls={perf.total_llm_calls} "
            f"> baseline max_total_llm_calls={pbase.max_total_llm_calls}."
        )

    if (
        max_duration_regression_ratio is not None
        and pbase.duration_distribution_ms is not None
        and pbase.duration_distribution_ms.median_value is not None
        and pbase.duration_distribution_ms.median_value > 0.0
        and perf.median_scenario_ms is not None
    ):
        allowed_ms = pbase.duration_distribution_ms.median_value * max_duration_regression_ratio
        if perf.median_scenario_ms > allowed_ms:
            regressions.append(
                f"Performance regression: median_scenario_ms={perf.median_scenario_ms}ms "
                f"> allowed {allowed_ms:.2f}ms (ratio={max_duration_regression_ratio}x)."
            )

    return BaselineComparisonResult(
        compatible=True,
        incompatibility_reasons=[],
        passed=len(regressions) == 0,
        regressions=regressions,
        details={
            "compared": True,
            "execution_mode": report.execution_mode,
            "additive_passed": report.quality.additive_passed,
            "total_llm_calls": perf.total_llm_calls,
            "fast_path_hits": perf.fast_path_hits,
        },
    )
