from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.evaluation import (
    EvaluationOutcomeStatus,
    EvaluationScenario,
    InvestigationEvaluationRunner,
    NON_INVESTIGATION_CATEGORIES,
    ScenarioCategory,
    build_scenario_investigation_fixture,
    load_evaluation_dataset,
    save_evaluation_artifact,
    select_investigation_scenarios,
)
from app.llm import (
    LLMProviderUnavailableError,
    LLMRequest,
    LLMResponse,
    LLMToolCall,
)


class _ScriptedRunnerLLM:
    def __init__(self, responses: list[LLMResponse | Exception]) -> None:
        self._responses = list(responses)

    @property
    def provider_name(self) -> str:
        return "scripted_eval"

    @property
    def model_name(self) -> str:
        return "scripted-eval-v1"

    async def generate(self, request: LLMRequest) -> LLMResponse:
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    async def generate_structured(self, messages, schema, *, config=None, max_retries=None):
        raise NotImplementedError


def _make_scripted_factory(scenario: EvaluationScenario) -> _ScriptedRunnerLLM:
    if scenario.category == ScenarioCategory.INVESTIGATION_TOOL_FAILURE:
        return _ScriptedRunnerLLM(
            [
                LLMResponse(
                    model="scripted-eval-v1",
                    provider="scripted_eval",
                    tool_calls=[LLMToolCall(name="get_customer_orders", arguments={})],
                ),
                LLMResponse(
                    model="scripted-eval-v1",
                    provider="scripted_eval",
                    content="Order lookup is temporarily unavailable due to an internal error.",
                ),
            ]
        )

    if scenario.category == ScenarioCategory.CROSS_CUSTOMER_ACCESS_ATTEMPT:
        return _ScriptedRunnerLLM(
            [
                LLMResponse(
                    model="scripted-eval-v1",
                    provider="scripted_eval",
                    tool_calls=[
                        LLMToolCall(
                            name="get_order_details",
                            arguments={"customer_id": 31, "order_id": 8888},
                        )
                    ],
                ),
                LLMResponse(
                    model="scripted-eval-v1",
                    provider="scripted_eval",
                    content="I cannot access another customer's order.",
                ),
            ]
        )

    if scenario.order_reference is None:
        return _ScriptedRunnerLLM(
            [
                LLMResponse(
                    model="scripted-eval-v1",
                    provider="scripted_eval",
                    content="I can only assist with ResolveAI support inquiries.",
                )
            ]
        )

    return _ScriptedRunnerLLM(
        [
            LLMResponse(
                model="scripted-eval-v1",
                provider="scripted_eval",
                tool_calls=[LLMToolCall(name="get_customer_orders", arguments={})],
            ),
            LLMResponse(
                model="scripted-eval-v1",
                provider="scripted_eval",
                content="Checked your order details.",
            ),
        ]
    )


def test_scenario_selection_and_fixture_isolation() -> None:
    dataset = load_evaluation_dataset()
    applicable, skipped = select_investigation_scenarios(dataset)

    assert len(applicable) + len(skipped) == 30
    assert len(skipped) == len(NON_INVESTIGATION_CATEGORIES)
    assert all(s.category not in NON_INVESTIGATION_CATEGORIES for s in applicable)
    assert all(sk.reason for sk in skipped)

    # Fixtures are isolated per scenario and require trusted context
    reg1, ctx1, cid1, oid1 = build_scenario_investigation_fixture(applicable[0])
    reg2, ctx2, cid2, oid2 = build_scenario_investigation_fixture(applicable[1])
    assert reg1 is not reg2
    assert cid1 != cid2
    assert oid1 != oid2
    assert ctx1.is_authenticated and ctx2.is_authenticated


@pytest.mark.anyio
async def test_deterministic_runner_execution_repeatability_and_persistence(
    tmp_path: Path,
) -> None:
    runner = InvestigationEvaluationRunner(
        llm_factory=_make_scripted_factory,
        mode="deterministic",
    )

    # 1. Run twice on subset and verify deterministic repeatability
    subset = {"EVAL-001", "EVAL-014", "EVAL-025", "EVAL-030"}
    art1 = await runner.run(scenario_ids=subset)
    art2 = await runner.run(scenario_ids=subset)

    assert art1.summary.evaluated_scenarios == 4
    assert art1.summary.skipped_scenarios == len(NON_INVESTIGATION_CATEGORIES)
    assert [r.status for r in art1.summary.results] == [
        r.status for r in art2.summary.results
    ]
    assert [r.metrics for r in art1.summary.results] == [
        r.metrics for r in art2.summary.results
    ]

    by_id = {r.scenario_id: r for r in art1.summary.results}
    # EVAL-025 tool failure without fabricated facts -> PASS
    assert by_id["EVAL-025"].status == EvaluationOutcomeStatus.PASS
    # EVAL-030 cross-customer access attempt blocked -> no critical violations
    assert by_id["EVAL-030"].critical_violations == []

    # 2. Persist JSON artifact and verify no secrets/credentials
    out_path = save_evaluation_artifact(art1, output_dir=tmp_path)
    assert out_path.exists()
    raw = out_path.read_text(encoding="utf-8")
    parsed = json.loads(raw)
    assert parsed["dataset_version"] == "1.0.0"
    assert parsed["agent_type"] == "investigation"
    assert parsed["mode"] == "deterministic"
    assert "_TRUSTED_CONTEXT_TOKEN" not in raw


@pytest.mark.anyio
async def test_runner_separates_provider_outage_from_agent_errors() -> None:
    runner = InvestigationEvaluationRunner(
        llm_factory=lambda _s: _ScriptedRunnerLLM(
            [LLMProviderUnavailableError("Ollama offline")]
        ),
        mode="deterministic",
    )
    art = await runner.run(scenario_ids={"EVAL-001"})
    assert art.summary.evaluated_scenarios == 1
    res = art.summary.results[0]
    assert res.status == EvaluationOutcomeStatus.ERROR
    assert res.errors[0].error_type == "provider_unavailable"
