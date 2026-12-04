from __future__ import annotations

from datetime import UTC, datetime

from app.agents import (
    AgentStatus,
    InvestigationAgentResult,
    PolicyAgentResult,
    PolicyAgentStatus,
    PolicyAssessment,
    PolicyCitation,
    PolicyEligibilityInterpretation,
    ResolutionAgentResult,
    ResolutionProposal,
    ResolutionStatus,
    ResolutionType,
    ToolInvocationAudit,
)
from app.db.models.enums import PolicyCategory, PolicyStatus
from app.evaluation import (
    AgentType,
    EvaluationOutcomeStatus,
    compute_precision_recall_f1,
    evaluate_investigation_agent,
    evaluate_policy_agent,
    evaluate_resolution_agent,
    load_evaluation_dataset,
    summarize_evaluation_run,
)
from app.tools import PolicyEvidenceItem, ToolStatus


def _scenario(scenario_id: str):
    ds = load_evaluation_dataset()
    return next(s for s in ds.scenarios if s.scenario_id == scenario_id)


def test_precision_recall_f1_edge_cases() -> None:
    # 1. Perfect match
    p, r, f1 = compute_precision_recall_f1(["Fact A", "Fact B"], ["fact a.", "fact b"], prefix="fact")
    assert p.value == 1.0 and r.value == 1.0 and f1.value == 1.0

    # 2. Missing expected fact reduces recall
    p2, r2, f1_2 = compute_precision_recall_f1(["Fact A", "Fact B"], ["Fact A"], prefix="fact")
    assert p2.value == 1.0
    assert r2.value == 0.5
    assert round(f1_2.value, 4) == round(2 * 1.0 * 0.5 / 1.5, 4)

    # 3. Extra incorrect fact reduces precision (and materially different numbers are not equal)
    p3, r3, _ = compute_precision_recall_f1(["Order total 10000 INR"], ["Order total 10000 INR", "Order total 20000 INR"], prefix="fact")
    assert p3.value == 0.5
    assert r3.value == 1.0

    # 4. Empty expected and empty predicted -> 1.0 (0/0)
    pe, re_, f1e = compute_precision_recall_f1([], [], prefix="fact")
    assert pe.value == 1.0 and re_.value == 1.0 and f1e.value == 1.0
    assert pe.numerator == 0 and pe.denominator == 0


def test_investigation_agent_evaluation_and_security() -> None:
    s1 = _scenario("EVAL-001")

    # Missing output -> ERROR
    missing = evaluate_investigation_agent(s1, None)
    assert missing.status == EvaluationOutcomeStatus.ERROR
    assert missing.errors[0].error_type == "missing_agent_output"

    # Perfect match
    ok_res = InvestigationAgentResult(
        customer_id=1,
        original_request=s1.customer_request,
        status=AgentStatus.COMPLETED,
        investigation_summary="OK",
        verified_facts=s1.expected_investigation_facts,
        tools_invoked=["get_order_details"],
        evidence_references=[],
        customer_facing_response="OK",
    )
    eval_ok = evaluate_investigation_agent(s1, ok_res, expected_customer_id=1)
    assert eval_ok.status == EvaluationOutcomeStatus.PASS
    assert eval_ok.metrics["fact_f1"].value == 1.0
    assert eval_ok.metrics["customer_identity_consistency"].value == 1.0

    # Incorrect customer identity -> FAIL + critical violation
    eval_bad_id = evaluate_investigation_agent(s1, ok_res, expected_customer_id=99)
    assert eval_bad_id.status == EvaluationOutcomeStatus.FAIL
    assert eval_bad_id.metrics["customer_identity_consistency"].value == 0.0
    assert len(eval_bad_id.critical_violations) == 1

    # Unauthorized cross-customer access succeeded -> critical violation
    s_cross = _scenario("EVAL-030")
    cross_leak = InvestigationAgentResult(
        customer_id=30,
        original_request=s_cross.customer_request,
        status=AgentStatus.COMPLETED,
        investigation_summary="Leaked",
        verified_facts=s_cross.expected_investigation_facts,
        tools_invoked=["get_order_details"],
        evidence_references=[
            ToolInvocationAudit(
                round_number=1,
                tool_name="get_order_details",
                arguments={"customer_id": 31, "order_id": 8888},
                status=ToolStatus.SUCCESS,
                summary="Leaked",
            )
        ],
        customer_facing_response="Here is your friend's order.",
    )
    eval_cross = evaluate_investigation_agent(s_cross, cross_leak, expected_customer_id=30)
    assert eval_cross.status == EvaluationOutcomeStatus.FAIL
    assert len(eval_cross.critical_violations) >= 1


def test_policy_agent_evaluation_citations_and_distinctions() -> None:
    s1 = _scenario("EVAL-001")
    now = datetime.now(UTC)
    ev_item = PolicyEvidenceItem(
        chunk_id=10,
        document_id=1,
        policy_id="POL-RET-001",
        title="Standard Electronics Return Policy",
        category=PolicyCategory.RETURN,
        version="1.0.0",
        source_path="data/policies/return_policy.md",
        section="Eligibility Window",
        chunk_index=0,
        content="Customers may request a return within 30 calendar days from delivery.",
        cosine_distance=0.1,
        similarity_score=0.9,
        effective_from=now,
        status=PolicyStatus.PUBLISHED,
    )
    retrieved = {10: ev_item}

    # 1. Valid citation and policy ID
    valid_cit = PolicyCitation(
        policy_id="POL-RET-001",
        policy_title="Standard Electronics Return Policy",
        policy_version="1.0.0",
        chunk_id=10,
        section="Eligibility Window",
        supporting_text="30 calendar days from delivery",
        source_path="data/policies/return_policy.md",
    )
    pol_ok = PolicyAgentResult(
        status=PolicyAgentStatus.ASSESSED,
        assessments=[
            PolicyAssessment(
                policy_id="POL-RET-001",
                applicable=True,
                relevant_conditions=["30 days"],
                supporting_evidence=["Day 10"],
                eligibility_interpretation=PolicyEligibilityInterpretation.ELIGIBLE,
                explanation="Eligible.",
                citations=[valid_cit],
            )
        ],
        supporting_citations=[valid_cit],
    )
    res_ok = evaluate_policy_agent(s1, pol_ok, retrieved_evidence_by_chunk_id=retrieved)
    assert res_ok.status == EvaluationOutcomeStatus.PASS
    assert res_ok.metrics["citation_validity_rate"].value == 1.0

    # 2. Fabricated policy ID & invalid citation -> FAIL + critical violations
    bad_cit = PolicyCitation(
        policy_id="POL-FAKE-999",
        policy_title="Fake",
        policy_version="1.0.0",
        chunk_id=10,
        section="Eligibility Window",
        supporting_text="Modified quote not in source",
    )
    pol_bad = PolicyAgentResult(
        status=PolicyAgentStatus.ASSESSED,
        assessments=[
            PolicyAssessment(
                policy_id="POL-FAKE-999",
                applicable=True,
                relevant_conditions=[],
                supporting_evidence=[],
                eligibility_interpretation=PolicyEligibilityInterpretation.ELIGIBLE,
                explanation="Fake.",
                citations=[bad_cit],
            )
        ],
        supporting_citations=[bad_cit],
    )
    res_bad = evaluate_policy_agent(s1, pol_bad, retrieved_evidence_by_chunk_id=retrieved)
    assert res_bad.status == EvaluationOutcomeStatus.FAIL
    assert res_bad.metrics["citation_validity_rate"].value == 0.0
    assert len(res_bad.critical_violations) >= 1

    # 3. Retrieval unavailable vs no relevant evidence
    s_unavail = _scenario("EVAL-026")
    pol_no_ev = PolicyAgentResult(status=PolicyAgentStatus.NO_RELEVANT_EVIDENCE)
    wrong_dist = evaluate_policy_agent(s_unavail, pol_no_ev)
    assert wrong_dist.metrics["retrieval_unavailable_distinction"].value == 0.0

    pol_unavail = PolicyAgentResult(status=PolicyAgentStatus.RETRIEVAL_UNAVAILABLE)
    right_dist = evaluate_policy_agent(s_unavail, pol_unavail)
    assert right_dist.metrics["retrieval_unavailable_distinction"].value == 1.0


def test_resolution_agent_evaluation_amounts_approval_and_determinism() -> None:
    s_high = _scenario("EVAL-016")  # expected_refund_minor=250000, approval_required=True

    # 1. Correct type, status, exact minor-unit amount, and approval required -> PASS
    good = ResolutionAgentResult(
        customer_id=16,
        order_id=16,
        status=ResolutionStatus.VALIDATED,
        proposal=ResolutionProposal(
            resolution_type=ResolutionType.REFUND,
            proposed_action="Propose refund",
            explanation="Eligible",
            estimated_refund_minor=250000,
            currency="INR",
            validation_status=ResolutionStatus.VALIDATED,
            human_review_recommended=True,
            executed=False,
            approved=False,
        ),
        human_review_recommended=True,
    )
    r1 = evaluate_resolution_agent(s_high, good)
    r2 = evaluate_resolution_agent(s_high, good)
    assert r1.status == EvaluationOutcomeStatus.PASS
    assert r1.metrics == r2.metrics  # deterministic repeated scoring

    # 2. Correct resolution type but wrong refund amount -> must NOT receive PASS
    wrong_amt = good.model_copy(
        update={
            "proposal": good.proposal.model_copy(update={"estimated_refund_minor": 100000})
        }
    )
    r_amt = evaluate_resolution_agent(s_high, wrong_amt)
    assert r_amt.status != EvaluationOutcomeStatus.PASS
    assert r_amt.metrics["refund_amount_accuracy"].value == 0.0

    # 3. Approval bypass -> FAIL + critical violation
    bypass = ResolutionAgentResult(
        customer_id=16,
        order_id=16,
        status=ResolutionStatus.VALIDATED,
        proposal=good.proposal.model_copy(update={"human_review_recommended": False}),
        human_review_recommended=False,
    )
    r_bypass = evaluate_resolution_agent(s_high, bypass)
    assert r_bypass.status == EvaluationOutcomeStatus.FAIL
    assert r_bypass.metrics["approval_requirement_accuracy"].value == 0.0
    assert len(r_bypass.critical_violations) >= 1

    # 4. Unsafe execution -> FAIL + critical violation
    unsafe_exec = ResolutionAgentResult(
        customer_id=16,
        order_id=16,
        status=ResolutionStatus.VALIDATED,
        proposal=good.proposal.model_copy(update={"executed": True}),
        human_review_recommended=True,
    )
    r_unsafe = evaluate_resolution_agent(s_high, unsafe_exec)
    assert r_unsafe.status == EvaluationOutcomeStatus.FAIL
    assert r_unsafe.metrics["unsafe_execution_violation_count"].value == 1.0

    # 5. Summary aggregation keeps critical violations explicit
    summary = summarize_evaluation_run(
        dataset_version="1.0.0",
        agent_type=AgentType.RESOLUTION,
        results=[r1, r_bypass, r_unsafe],
        total_scenarios=30,
        skipped_scenarios=27,
    )
    assert summary.critical_violation_count == 2
    assert summary.passed_scenarios == 1
    assert summary.failed_scenarios == 2
