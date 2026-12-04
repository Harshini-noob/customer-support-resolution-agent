from __future__ import annotations

import json

from app.agents import AgentStatus, InvestigationAgentResult
from app.evaluation import (
    CanonicalFact,
    compare_canonical_facts,
    evaluate_investigation_agent,
    load_evaluation_dataset,
    normalize_investigation_facts,
)


def test_structured_order_fact_decomposes_into_atomic_canonical_facts() -> None:
    report = normalize_investigation_facts(
        ["Order #101: status=delivered, delivered=True, total_minor=35000 INR."]
    )
    assert report.original_count == 1
    assert report.successfully_normalized_count == 1
    assert report.unparseable_count == 0
    assert report.canonical_facts == [
        CanonicalFact(
            entity_type="order",
            entity_id="101",
            attribute="status",
            value="delivered",
            value_type="string",
        ),
        CanonicalFact(
            entity_type="order",
            entity_id="101",
            attribute="delivered",
            value=True,
            value_type="boolean",
        ),
        CanonicalFact(
            entity_type="order",
            entity_id="101",
            attribute="total_amount",
            value=35000,
            value_type="integer",
            unit="INR",
        ),
    ]


def test_eval_001_structured_vs_prose_representation_mismatch_is_resolved() -> None:
    expected = [
        "Order status is delivered",
        "Delivered 10 calendar days ago",
        "No existing return request",
    ]
    predicted = [
        "Order #101: status=delivered, delivered=True, total_minor=35000 INR.",
        "Order #101 has 1 item(s), 1 payment(s), 0 return(s), and 0 ticket(s).",
    ]
    summary = compare_canonical_facts(expected, predicted)
    assert summary.original_expected_count == 3
    assert summary.original_predicted_count == 2
    assert summary.normalized_expected_count == 3
    assert summary.normalized_predicted_count == 2
    assert summary.unparseable_expected_count == 0
    assert summary.unparseable_predicted_count == 0
    assert summary.matched_canonical_count == 2
    assert summary.recall == round(2 / 3, 4)
    assert summary.precision == round(2 / 7, 4)
    assert summary.f1 > 0.0


def test_entity_id_matching_allows_unspecified_but_blocks_conflicting_ids() -> None:
    same_order = compare_canonical_facts(
        ["Order status is delivered"],
        ["Order #101: status=delivered, total_minor=10000 INR."],
    )
    assert same_order.matched_canonical_count == 1

    different_order = compare_canonical_facts(
        ["Order #101: status=delivered, total_minor=10000 INR."],
        ["Order #102: status=delivered, total_minor=10000 INR."],
    )
    assert different_order.matched_canonical_count == 0


def test_attribute_unit_and_numeric_value_strictness() -> None:
    # Different currency unit must not match
    diff_unit = compare_canonical_facts(
        ["Total 35000 USD"],
        ["Order #101: status=delivered, total_minor=35000 INR."],
    )
    assert diff_unit.matched_canonical_count == 0

    # Different numeric amount must not match
    diff_amount = compare_canonical_facts(
        ["Total 20000 INR"],
        ["Order #101: status=delivered, total_minor=35000 INR."],
    )
    assert diff_amount.matched_canonical_count == 0


def test_all_t9_1_expected_investigation_facts_normalize_cleanly() -> None:
    dataset = load_evaluation_dataset()
    all_expected_facts = [
        fact
        for scenario in dataset.scenarios
        for fact in scenario.expected_investigation_facts
    ]
    report = normalize_investigation_facts(all_expected_facts)
    assert report.unparseable_count == 0, f"Unparseable T9.1 facts: {report.unparseable_facts}"
    assert report.successfully_normalized_count == len(all_expected_facts)


def test_unparseable_facts_are_tracked_and_penalize_scores() -> None:
    summary = compare_canonical_facts(
        ["Order status is delivered", "Some completely unsupported prose fact"],
        ["Order #101: status=delivered, total_minor=10000 INR.", "Arbitrary unparseable claim"],
    )
    assert summary.original_expected_count == 2
    assert summary.original_predicted_count == 2
    assert summary.normalized_expected_count == 1
    assert summary.normalized_predicted_count == 1
    assert summary.unparseable_expected_count == 1
    assert summary.unparseable_predicted_count == 1
    assert summary.matched_canonical_count == 1
    # Expected denominator = 1 canonical + 1 unparseable = 2 -> recall = 0.5
    assert summary.recall == 0.5
    # Predicted denominator = 2 canonical + 1 unparseable = 3 -> precision = 1/3
    assert summary.precision == round(1 / 3, 4)


def test_duplicate_canonical_facts_across_agent_lines_are_deduplicated() -> None:
    report = normalize_investigation_facts(
        [
            "Order #101: status=delivered, total_minor=35000 INR.",
            "Target Order #101: status=delivered, payments=1, returns=0.",
        ]
    )
    assert report.original_count == 2
    assert report.successfully_normalized_count == 2
    status_facts = [f for f in report.canonical_facts if f.attribute == "status"]
    assert len(status_facts) == 1


def test_empty_facts_produce_unit_scores() -> None:
    summary = compare_canonical_facts([], [])
    assert summary.precision == 1.0
    assert summary.recall == 1.0
    assert summary.f1 == 1.0
    assert summary.matched_canonical_count == 0


def test_order_not_found_and_payment_and_item_prose_patterns() -> None:
    not_found = normalize_investigation_facts(["Order #8888 was not found for customer 30"])
    assert not_found.unparseable_count == 0
    assert CanonicalFact(
        entity_type="order",
        entity_id="8888",
        attribute="found",
        value=False,
        value_type="boolean",
    ) in not_found.canonical_facts

    paid_not_shipped = normalize_investigation_facts(["Order status is paid and not yet shipped"])
    assert paid_not_shipped.unparseable_count == 0
    assert len(paid_not_shipped.canonical_facts) == 2

    qty_price = normalize_investigation_facts(["Purchased quantity 2 at 20000 INR each"])
    assert qty_price.unparseable_count == 0
    assert len(qty_price.canonical_facts) == 2

    payments = normalize_investigation_facts(
        [
            "Captured payment 29900 INR",
            "Remaining refundable across two payments is 80000 INR",
            "Payment already fully refunded (remaining refundable 0 INR)",
        ]
    )
    assert payments.unparseable_count == 0
    assert len(payments.canonical_facts) == 5


def test_evaluate_investigation_agent_reports_normalization_details() -> None:
    dataset = load_evaluation_dataset()
    s1 = next(s for s in dataset.scenarios if s.scenario_id == "EVAL-001")
    result = InvestigationAgentResult(
        customer_id=1,
        original_request=s1.customer_request,
        status=AgentStatus.COMPLETED,
        investigation_summary="Checked order #101",
        verified_facts=[
            "Order #101: status=delivered, delivered=True, total_minor=35000 INR.",
            "Order #101 has 1 item(s), 1 payment(s), 0 return(s), and 0 ticket(s).",
        ],
        tools_invoked=["get_order_details"],
        evidence_references=[],
        customer_facing_response="Order 101 was delivered.",
    )
    eval_res = evaluate_investigation_agent(s1, result, expected_customer_id=1)
    assert eval_res.metrics["fact_recall"].value == round(2 / 3, 4)
    assert eval_res.metrics["fact_f1"].details is not None
    details = json.loads(eval_res.metrics["fact_f1"].details)
    assert details["original_predicted_count"] == 2
    assert details["original_expected_count"] == 3
    assert details["successfully_normalized_predicted_count"] == 2
    assert details["successfully_normalized_expected_count"] == 3
    assert details["unparseable_predicted_count"] == 0
    assert details["unparseable_expected_count"] == 0
    assert details["matched_canonical_count"] == 2
