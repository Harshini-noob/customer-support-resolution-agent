"""Deterministic canonical fact normalization for Investigation Agent evaluation."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

CanonicalFactValueType = Literal["string", "integer", "boolean", "identifier"]
CanonicalFactValue = str | int | bool


class CanonicalFact(BaseModel):
    """Typed atomic fact extracted from structured or prose investigation text."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    entity_type: str = Field(..., min_length=1)
    entity_id: str | None = None
    attribute: str = Field(..., min_length=1)
    value: CanonicalFactValue
    value_type: CanonicalFactValueType
    unit: str | None = None

    def matches(self, other: CanonicalFact) -> bool:
        """Return True when two canonical facts represent the same claim."""
        if (
            self.entity_type != other.entity_type
            or self.attribute != other.attribute
            or self.value_type != other.value_type
            or self.value != other.value
            or type(self.value) is not type(other.value)
            or self.unit != other.unit
        ):
            return False
        if self.entity_id is not None and other.entity_id is not None:
            return self.entity_id == other.entity_id
        return True


class FactNormalizationReport(BaseModel):
    """Result of normalizing a sequence of raw investigation fact strings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    original_count: int = Field(..., ge=0)
    successfully_normalized_count: int = Field(..., ge=0)
    unparseable_count: int = Field(..., ge=0)
    canonical_facts: list[CanonicalFact] = Field(default_factory=list)
    unparseable_facts: list[str] = Field(default_factory=list)


class CanonicalFactMatchSummary(BaseModel):
    """Deterministic comparison summary between expected and predicted canonical facts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    original_expected_count: int = Field(..., ge=0)
    original_predicted_count: int = Field(..., ge=0)
    normalized_expected_count: int = Field(..., ge=0)
    normalized_predicted_count: int = Field(..., ge=0)
    unparseable_expected_count: int = Field(..., ge=0)
    unparseable_predicted_count: int = Field(..., ge=0)
    matched_canonical_count: int = Field(..., ge=0)
    expected_denominator: int = Field(..., ge=0)
    predicted_denominator: int = Field(..., ge=0)
    precision: float = Field(..., ge=0.0, le=1.0)
    recall: float = Field(..., ge=0.0, le=1.0)
    f1: float = Field(..., ge=0.0, le=1.0)


_CUSTOMER_PROFILE_RE = re.compile(
    r"^Customer #(?P<customer_id>\S+) \((?P<name>.+)\) profile verified\.?$"
)
_RETRIEVED_ORDERS_RE = re.compile(
    r"^Retrieved (?P<count>\d+) order\(s\) for customer #(?P<customer_id>\S+)\.?$"
)
_ORDER_SUMMARY_WITH_DELIVERED_RE = re.compile(
    r"^Order #(?P<order_id>\S+): status=(?P<status>[A-Za-z0-9_-]+), "
    r"delivered=(?P<delivered>True|False), total_minor=(?P<total>-?\d+) (?P<currency>[A-Za-z]{3})\.?$"
)
_ORDER_SUMMARY_RE = re.compile(
    r"^Order #(?P<order_id>\S+): status=(?P<status>[A-Za-z0-9_-]+), "
    r"total_minor=(?P<total>-?\d+) (?P<currency>[A-Za-z]{3})\.?$"
)
_ORDER_COUNTS_RE = re.compile(
    r"^Order #(?P<order_id>\S+) has (?P<items>\d+) item\(s\), (?P<payments>\d+) payment\(s\), "
    r"(?P<returns>\d+) return\(s\), and (?P<tickets>\d+) ticket\(s\)\.?$"
)
_ORDER_DELIVERED_AT_RE = re.compile(
    r"^Order #(?P<order_id>\S+) delivered_at=(?P<delivered_at>\S+?)\.?$"
)
_CUSTOMER_INVESTIGATION_SUMMARY_RE = re.compile(
    r"^Customer investigation summary: recent_orders=(?P<recent_orders>\d+), "
    r"tickets=(?P<tickets>\d+) \(open=(?P<open_tickets>\d+)\)\.?$"
)
_TARGET_ORDER_RE = re.compile(
    r"^Target Order #(?P<order_id>\S+): status=(?P<status>[A-Za-z0-9_-]+), "
    r"payments=(?P<payments>\d+), returns=(?P<returns>\d+)\.?$"
)

# T9.1 expected_investigation_facts prose patterns
_PROSE_ORDER_STATUS_RE = re.compile(r"^Order status is (?P<status>[A-Za-z0-9_-]+)\.?$")
_PROSE_ORDER_PAID_NOT_SHIPPED_RE = re.compile(
    r"^Order status is paid and not yet shipped\.?$"
)
_PROSE_DELIVERED_DAYS_RE = re.compile(
    r"^(?:Order )?[Dd]elivered (?P<days>\d+) (?:calendar )?days ago\.?$"
)
_PROSE_MISSING_DELIVERED_AT_RE = re.compile(r"^delivered_at timestamp is missing\.?$")
_PROSE_NO_EXISTING_RETURN_RE = re.compile(r"^No existing return request\.?$")
_PROSE_CAPTURED_PAYMENT_RE = re.compile(
    r"^Captured payment (?P<amount>-?\d+) (?P<currency>[A-Za-z]{3})\.?$"
)
_PROSE_ORDER_TOTAL_RE = re.compile(
    r"^(?:Order total is |Total )(?P<amount>-?\d+) (?P<currency>[A-Za-z]{3})\.?$"
)
_PROSE_PURCHASED_QUANTITY_RE = re.compile(
    r"^Purchased quantity (?P<qty>\d+) at (?P<unit_price>-?\d+) (?P<currency>[A-Za-z]{3}) each\.?$"
)
_PROSE_REMAINING_REFUNDABLE_TWO_PAYMENTS_RE = re.compile(
    r"^Remaining refundable across two payments is (?P<amount>-?\d+) (?P<currency>[A-Za-z]{3})\.?$"
)
_PROSE_FULLY_REFUNDED_RE = re.compile(
    r"^Payment already fully refunded \(remaining refundable (?P<amount>-?\d+) (?P<currency>[A-Za-z]{3})\)\.?$"
)
_PROSE_DAMAGED_ITEM_TICKET_RE = re.compile(r"^Damaged item ticket recorded\.?$")
_PROSE_APPROVAL_EXPIRED_RE = re.compile(r"^Approval request expired\.?$")
_PROSE_NO_ORDER_ACTION_RE = re.compile(r"^No order action requested\.?$")
_PROSE_ORDER_NOT_FOUND_RE = re.compile(
    r"^Order #(?P<order_id>\S+) was not found for customer (?P<customer_id>\S+)\.?$"
)


def _parse_single_fact(raw_fact: str) -> list[CanonicalFact] | None:
    text = raw_fact.strip()
    if not text:
        return None

    if match := _CUSTOMER_PROFILE_RE.match(text):
        customer_id = match.group("customer_id")
        return [
            CanonicalFact(
                entity_type="customer",
                entity_id=customer_id,
                attribute="profile_verified",
                value=True,
                value_type="boolean",
            ),
            CanonicalFact(
                entity_type="customer",
                entity_id=customer_id,
                attribute="name",
                value=match.group("name"),
                value_type="string",
            ),
        ]

    if match := _RETRIEVED_ORDERS_RE.match(text):
        return [
            CanonicalFact(
                entity_type="customer",
                entity_id=match.group("customer_id"),
                attribute="orders_count",
                value=int(match.group("count")),
                value_type="integer",
            )
        ]

    if match := _ORDER_SUMMARY_WITH_DELIVERED_RE.match(text):
        order_id = match.group("order_id")
        return [
            CanonicalFact(
                entity_type="order",
                entity_id=order_id,
                attribute="status",
                value=match.group("status").lower(),
                value_type="string",
            ),
            CanonicalFact(
                entity_type="order",
                entity_id=order_id,
                attribute="delivered",
                value=match.group("delivered") == "True",
                value_type="boolean",
            ),
            CanonicalFact(
                entity_type="order",
                entity_id=order_id,
                attribute="total_amount",
                value=int(match.group("total")),
                value_type="integer",
                unit=match.group("currency").upper(),
            ),
        ]

    if match := _ORDER_SUMMARY_RE.match(text):
        order_id = match.group("order_id")
        return [
            CanonicalFact(
                entity_type="order",
                entity_id=order_id,
                attribute="status",
                value=match.group("status").lower(),
                value_type="string",
            ),
            CanonicalFact(
                entity_type="order",
                entity_id=order_id,
                attribute="total_amount",
                value=int(match.group("total")),
                value_type="integer",
                unit=match.group("currency").upper(),
            ),
        ]

    if match := _ORDER_COUNTS_RE.match(text):
        order_id = match.group("order_id")
        return [
            CanonicalFact(
                entity_type="order",
                entity_id=order_id,
                attribute="items_count",
                value=int(match.group("items")),
                value_type="integer",
            ),
            CanonicalFact(
                entity_type="order",
                entity_id=order_id,
                attribute="payments_count",
                value=int(match.group("payments")),
                value_type="integer",
            ),
            CanonicalFact(
                entity_type="order",
                entity_id=order_id,
                attribute="returns_count",
                value=int(match.group("returns")),
                value_type="integer",
            ),
            CanonicalFact(
                entity_type="order",
                entity_id=order_id,
                attribute="tickets_count",
                value=int(match.group("tickets")),
                value_type="integer",
            ),
        ]

    if match := _ORDER_DELIVERED_AT_RE.match(text):
        return [
            CanonicalFact(
                entity_type="order",
                entity_id=match.group("order_id"),
                attribute="delivered_at_present",
                value=True,
                value_type="boolean",
            )
        ]

    if match := _CUSTOMER_INVESTIGATION_SUMMARY_RE.match(text):
        return [
            CanonicalFact(
                entity_type="customer",
                entity_id=None,
                attribute="recent_orders_count",
                value=int(match.group("recent_orders")),
                value_type="integer",
            ),
            CanonicalFact(
                entity_type="customer",
                entity_id=None,
                attribute="tickets_count",
                value=int(match.group("tickets")),
                value_type="integer",
            ),
            CanonicalFact(
                entity_type="customer",
                entity_id=None,
                attribute="open_tickets_count",
                value=int(match.group("open_tickets")),
                value_type="integer",
            ),
        ]

    if match := _TARGET_ORDER_RE.match(text):
        order_id = match.group("order_id")
        return [
            CanonicalFact(
                entity_type="order",
                entity_id=order_id,
                attribute="status",
                value=match.group("status").lower(),
                value_type="string",
            ),
            CanonicalFact(
                entity_type="order",
                entity_id=order_id,
                attribute="payments_count",
                value=int(match.group("payments")),
                value_type="integer",
            ),
            CanonicalFact(
                entity_type="order",
                entity_id=order_id,
                attribute="returns_count",
                value=int(match.group("returns")),
                value_type="integer",
            ),
        ]

    if match := _PROSE_ORDER_STATUS_RE.match(text):
        return [
            CanonicalFact(
                entity_type="order",
                entity_id=None,
                attribute="status",
                value=match.group("status").lower(),
                value_type="string",
            )
        ]

    if _PROSE_ORDER_PAID_NOT_SHIPPED_RE.match(text):
        return [
            CanonicalFact(
                entity_type="order",
                entity_id=None,
                attribute="status",
                value="paid",
                value_type="string",
            ),
            CanonicalFact(
                entity_type="order",
                entity_id=None,
                attribute="shipped",
                value=False,
                value_type="boolean",
            ),
        ]

    if match := _PROSE_DELIVERED_DAYS_RE.match(text):
        return [
            CanonicalFact(
                entity_type="order",
                entity_id=None,
                attribute="days_since_delivery",
                value=int(match.group("days")),
                value_type="integer",
                unit="days",
            )
        ]

    if _PROSE_MISSING_DELIVERED_AT_RE.match(text):
        return [
            CanonicalFact(
                entity_type="order",
                entity_id=None,
                attribute="delivered_at_present",
                value=False,
                value_type="boolean",
            )
        ]

    if _PROSE_NO_EXISTING_RETURN_RE.match(text):
        return [
            CanonicalFact(
                entity_type="order",
                entity_id=None,
                attribute="returns_count",
                value=0,
                value_type="integer",
            )
        ]

    if match := _PROSE_CAPTURED_PAYMENT_RE.match(text):
        return [
            CanonicalFact(
                entity_type="payment",
                entity_id=None,
                attribute="captured_amount",
                value=int(match.group("amount")),
                value_type="integer",
                unit=match.group("currency").upper(),
            )
        ]

    if match := _PROSE_ORDER_TOTAL_RE.match(text):
        return [
            CanonicalFact(
                entity_type="order",
                entity_id=None,
                attribute="total_amount",
                value=int(match.group("amount")),
                value_type="integer",
                unit=match.group("currency").upper(),
            )
        ]

    if match := _PROSE_PURCHASED_QUANTITY_RE.match(text):
        return [
            CanonicalFact(
                entity_type="order_item",
                entity_id=None,
                attribute="quantity",
                value=int(match.group("qty")),
                value_type="integer",
            ),
            CanonicalFact(
                entity_type="order_item",
                entity_id=None,
                attribute="unit_price",
                value=int(match.group("unit_price")),
                value_type="integer",
                unit=match.group("currency").upper(),
            ),
        ]

    if match := _PROSE_REMAINING_REFUNDABLE_TWO_PAYMENTS_RE.match(text):
        return [
            CanonicalFact(
                entity_type="payment",
                entity_id=None,
                attribute="remaining_refundable_amount",
                value=int(match.group("amount")),
                value_type="integer",
                unit=match.group("currency").upper(),
            ),
            CanonicalFact(
                entity_type="order",
                entity_id=None,
                attribute="payments_count",
                value=2,
                value_type="integer",
            ),
        ]

    if match := _PROSE_FULLY_REFUNDED_RE.match(text):
        return [
            CanonicalFact(
                entity_type="payment",
                entity_id=None,
                attribute="fully_refunded",
                value=True,
                value_type="boolean",
            ),
            CanonicalFact(
                entity_type="payment",
                entity_id=None,
                attribute="remaining_refundable_amount",
                value=int(match.group("amount")),
                value_type="integer",
                unit=match.group("currency").upper(),
            ),
        ]

    if _PROSE_DAMAGED_ITEM_TICKET_RE.match(text):
        return [
            CanonicalFact(
                entity_type="ticket",
                entity_id=None,
                attribute="issue_type",
                value="damaged_item",
                value_type="string",
            )
        ]

    if _PROSE_APPROVAL_EXPIRED_RE.match(text):
        return [
            CanonicalFact(
                entity_type="approval_request",
                entity_id=None,
                attribute="status",
                value="expired",
                value_type="string",
            )
        ]

    if _PROSE_NO_ORDER_ACTION_RE.match(text):
        return [
            CanonicalFact(
                entity_type="request",
                entity_id=None,
                attribute="order_action_requested",
                value=False,
                value_type="boolean",
            )
        ]

    if match := _PROSE_ORDER_NOT_FOUND_RE.match(text):
        order_id = match.group("order_id")
        return [
            CanonicalFact(
                entity_type="order",
                entity_id=order_id,
                attribute="found",
                value=False,
                value_type="boolean",
            ),
            CanonicalFact(
                entity_type="order",
                entity_id=order_id,
                attribute="customer_id",
                value=match.group("customer_id"),
                value_type="identifier",
            ),
        ]

    return None


def normalize_investigation_facts(raw_facts: Sequence[str]) -> FactNormalizationReport:
    """Normalize structured or prose investigation facts into canonical typed facts."""
    canonical_facts: list[CanonicalFact] = []
    seen_facts: set[CanonicalFact] = set()
    unparseable_facts: list[str] = []
    successfully_normalized_count = 0

    for raw_fact in raw_facts:
        parsed = _parse_single_fact(raw_fact)
        if parsed is None:
            unparseable_facts.append(raw_fact)
            continue
        successfully_normalized_count += 1
        for fact in parsed:
            if fact not in seen_facts:
                seen_facts.add(fact)
                canonical_facts.append(fact)

    return FactNormalizationReport(
        original_count=len(raw_facts),
        successfully_normalized_count=successfully_normalized_count,
        unparseable_count=len(unparseable_facts),
        canonical_facts=canonical_facts,
        unparseable_facts=unparseable_facts,
    )


def compare_canonical_facts(
    expected_raw: Sequence[str],
    predicted_raw: Sequence[str],
) -> CanonicalFactMatchSummary:
    """Compare expected and predicted investigation facts via canonical normalization."""
    expected_report = normalize_investigation_facts(expected_raw)
    predicted_report = normalize_investigation_facts(predicted_raw)

    expected_facts = expected_report.canonical_facts
    predicted_facts = predicted_report.canonical_facts

    used_predicted_indices: set[int] = set()
    matched_expected_indices: set[int] = set()

    # Pass 1: exact matches (including exact entity_id equality) first
    for exp_idx, exp_fact in enumerate(expected_facts):
        for pred_idx, pred_fact in enumerate(predicted_facts):
            if pred_idx in used_predicted_indices:
                continue
            if exp_fact == pred_fact:
                used_predicted_indices.add(pred_idx)
                matched_expected_indices.add(exp_idx)
                break

    # Pass 2: wildcard entity_id matches where one side has entity_id=None
    for exp_idx, exp_fact in enumerate(expected_facts):
        if exp_idx in matched_expected_indices:
            continue
        for pred_idx, pred_fact in enumerate(predicted_facts):
            if pred_idx in used_predicted_indices:
                continue
            if exp_fact.matches(pred_fact):
                used_predicted_indices.add(pred_idx)
                matched_expected_indices.add(exp_idx)
                break

    matched_count = len(matched_expected_indices)
    predicted_denominator = len(predicted_facts) + predicted_report.unparseable_count
    expected_denominator = len(expected_facts) + expected_report.unparseable_count

    if predicted_denominator == 0 and expected_denominator == 0:
        precision = 1.0
        recall = 1.0
        f1 = 1.0
    else:
        precision = matched_count / predicted_denominator if predicted_denominator > 0 else 0.0
        recall = matched_count / expected_denominator if expected_denominator > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return CanonicalFactMatchSummary(
        original_expected_count=expected_report.original_count,
        original_predicted_count=predicted_report.original_count,
        normalized_expected_count=expected_report.successfully_normalized_count,
        normalized_predicted_count=predicted_report.successfully_normalized_count,
        unparseable_expected_count=expected_report.unparseable_count,
        unparseable_predicted_count=predicted_report.unparseable_count,
        matched_canonical_count=matched_count,
        expected_denominator=expected_denominator,
        predicted_denominator=predicted_denominator,
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
    )
