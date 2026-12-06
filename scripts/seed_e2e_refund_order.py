"""Development-only idempotent fixture script for E2E refund validation.

Creates one refund-eligible delivered order (150000 INR minor units, 5 days ago,
1 OrderItem, 1 CAPTURED Payment, 0 Returns) for existing customer_id=19.

Usage:
    .\\venv\\Scripts\\python.exe scripts/seed_e2e_refund_order.py --confirm-dev-fixture
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.agents.policy_agent_schemas import PolicyCitation  # noqa: E402
from app.agents.resolution_agent_schemas import (  # noqa: E402
    DeterministicValidationRecord,
    ResolutionAgentResult,
    ResolutionProposal,
    ResolutionStatus,
)
from app.core.config import settings  # noqa: E402
from app.db.models import (  # noqa: E402
    Customer,
    Order,
    OrderItem,
    OrderStatus,
    Payment,
    PaymentStatus,
    Return,
)
from app.db.models.enums import ResolutionType  # noqa: E402
from app.db.session import SessionLocal  # noqa: E402
from app.schemas.refund import RefundItemRequest  # noqa: E402
from app.schemas.risk_approval import RiskLevel  # noqa: E402
from app.services.dependencies import create_repository_bundle  # noqa: E402
from app.services.refund_calculation_service import RefundCalculationService  # noqa: E402
from app.services.return_eligibility_service import ReturnEligibilityService  # noqa: E402
from app.services.risk_assessment_service import RiskAssessmentService  # noqa: E402

ALLOWED_DEV_ENVS: frozenset[str] = frozenset(
    {"development", "dev", "local", "test", "testing"}
)
_UNSET = object()
FIXTURE_CUSTOMER_ID = 19
FIXTURE_SKU = "SKU-E2E-REFUND-01"
FIXTURE_PRODUCT_NAME = "ResolveAI E2E Synthetic Audio Adapter"
FIXTURE_PROVIDER_REF = "pay_e2e_dev_refund_fixture_01"
FIXTURE_CURRENCY = "INR"
FIXTURE_AMOUNT_MINOR = 150000
FIXTURE_DELIVERED_DAYS_AGO = 5


class FixtureSafetyError(RuntimeError):
    """Raised when environment or safety preconditions fail."""


class FixtureConsistencyError(RuntimeError):
    """Raised when an existing fixture record is inconsistent."""


@dataclass(frozen=True)
class DevFixtureResult:
    created: bool
    customer_id: int
    order_id: int
    order_item_id: int
    payment_id: int
    provider_reference: str
    eligible: bool
    eligibility_reason_code: str
    proposed_refund_minor: int
    currency: str
    risk_level: str
    human_approval_required: bool


def assert_dev_environment(app_env: str | None) -> str:
    """Fail closed unless APP_ENV explicitly identifies a dev/test environment."""
    normalized = (app_env or "").strip().lower()
    if normalized not in ALLOWED_DEV_ENVS:
        raise FixtureSafetyError(
            f"Refusing to run dev fixture in non-development environment: {app_env!r}."
        )
    return normalized


def _validate_existing_fixture(
    session: Session,
    *,
    payment: Payment | None,
    sku_items: list[OrderItem],
) -> DevFixtureResult:
    if payment is None or not sku_items:
        raise FixtureConsistencyError(
            "Partial E2E fixture detected (missing matching payment or order item); refusing to repair."
        )
    if len(sku_items) != 1:
        raise FixtureConsistencyError(
            f"Expected exactly 1 item for {FIXTURE_SKU}, found {len(sku_items)}."
        )
    item = sku_items[0]
    order = session.get(Order, payment.order_id)
    if order is None or order.id != item.order_id:
        raise FixtureConsistencyError(
            "Existing fixture payment and order item point to different or missing orders."
        )
    if order.customer_id != FIXTURE_CUSTOMER_ID:
        raise FixtureConsistencyError(
            f"Existing fixture order belongs to customer {order.customer_id}, expected {FIXTURE_CUSTOMER_ID}."
        )
    if (
        order.status != OrderStatus.DELIVERED
        or order.currency != FIXTURE_CURRENCY
        or order.total_amount_minor != FIXTURE_AMOUNT_MINOR
        or order.delivered_at is None
    ):
        raise FixtureConsistencyError(
            "Existing fixture order state/amount/currency/delivered_at does not match expected specification."
        )
    if (
        item.quantity != 1
        or item.unit_price_minor != FIXTURE_AMOUNT_MINOR
        or len(order.items) != 1
    ):
        raise FixtureConsistencyError(
            "Existing fixture order items do not match expected specification."
        )
    if (
        payment.status != PaymentStatus.CAPTURED
        or payment.amount_minor != FIXTURE_AMOUNT_MINOR
        or payment.refunded_amount_minor != 0
        or payment.currency != FIXTURE_CURRENCY
    ):
        raise FixtureConsistencyError(
            "Existing fixture payment state/amount/refunded/currency does not match expected specification."
        )
    existing_returns = list(
        session.scalars(select(Return).where(Return.order_id == order.id)).all()
    )
    if existing_returns:
        raise FixtureConsistencyError(
            f"Existing fixture order {order.id} has {len(existing_returns)} return record(s); expected 0."
        )

    return _verify_fixture_services(
        session,
        created=False,
        order=order,
        item=item,
        payment=payment,
    )


def _verify_fixture_services(
    session: Session,
    *,
    created: bool,
    order: Order,
    item: OrderItem,
    payment: Payment,
) -> DevFixtureResult:
    repos = create_repository_bundle(session)
    eligibility = ReturnEligibilityService(repos).evaluate_return_eligibility(
        FIXTURE_CUSTOMER_ID, order.id
    )
    if not eligibility.eligible:
        raise FixtureConsistencyError(
            f"Fixture order {order.id} failed eligibility: {eligibility.explanation}"
        )

    refund_proposal = RefundCalculationService(repos).propose_refund(
        FIXTURE_CUSTOMER_ID,
        order.id,
        [RefundItemRequest(order_item_id=item.id, quantity=1)],
    )
    if (
        refund_proposal.proposed_refund_minor != FIXTURE_AMOUNT_MINOR
        or refund_proposal.currency != FIXTURE_CURRENCY
        or refund_proposal.executed is not False
    ):
        raise FixtureConsistencyError(
            "RefundCalculationService returned unexpected amount, currency, or executed state."
        )

    synthetic_res = ResolutionAgentResult(
        customer_id=FIXTURE_CUSTOMER_ID,
        order_id=order.id,
        status=ResolutionStatus.VALIDATED,
        deterministic_validations=[
            DeterministicValidationRecord(
                validator_name="ReturnEligibilityService",
                passed=True,
                reason_code=eligibility.reason_code.value,
                message=eligibility.explanation,
                eligibility_result=eligibility,
            ),
            DeterministicValidationRecord(
                validator_name="RefundCalculationService",
                passed=True,
                reason_code=refund_proposal.proposal_status.value,
                message=refund_proposal.reason,
                refund_proposal=refund_proposal,
            ),
        ],
        proposal=ResolutionProposal(
            resolution_type=ResolutionType.REFUND,
            proposed_action=f"Refund {FIXTURE_AMOUNT_MINOR} {FIXTURE_CURRENCY}",
            explanation="Deterministic validation passed for dev E2E fixture.",
            supporting_citations=[
                PolicyCitation(
                    policy_id="POL-RET-001",
                    policy_title="Standard Electronics Return Policy",
                    policy_version="1.0.0",
                    chunk_id=1,
                    section="Return Window",
                    supporting_text="30 calendar days from delivery.",
                    source_path="data/policies/return_policy.md",
                )
            ],
            estimated_refund_minor=refund_proposal.proposed_refund_minor,
            currency=refund_proposal.currency,
            validation_status=ResolutionStatus.VALIDATED,
            human_review_recommended=True,
        ),
        human_review_recommended=True,
    )
    risk = RiskAssessmentService().assess(synthetic_res)
    if risk.risk_level != RiskLevel.MEDIUM or not risk.human_approval_required:
        raise FixtureConsistencyError(
            f"Expected MEDIUM risk with human_approval_required=True, got {risk.risk_level.value}."
        )

    return DevFixtureResult(
        created=created,
        customer_id=FIXTURE_CUSTOMER_ID,
        order_id=order.id,
        order_item_id=item.id,
        payment_id=payment.id,
        provider_reference=payment.provider_reference,
        eligible=eligibility.eligible,
        eligibility_reason_code=eligibility.reason_code.value,
        proposed_refund_minor=refund_proposal.proposed_refund_minor,
        currency=refund_proposal.currency,
        risk_level=risk.risk_level.value,
        human_approval_required=risk.human_approval_required,
    )


def ensure_dev_refund_fixture(
    session: Session,
    *,
    app_env: str | None | object = _UNSET,
    confirm_dev_fixture: bool = False,
) -> DevFixtureResult:
    """Idempotently create and verify the dev-only E2E refund fixture for customer_id=19."""
    if not confirm_dev_fixture:
        raise FixtureSafetyError(
            "Explicit --confirm-dev-fixture flag is required to create the dev fixture."
        )
    resolved_env: str | None = (
        settings.APP_ENV if app_env is _UNSET else app_env  # type: ignore[assignment]
    )
    assert_dev_environment(resolved_env)

    customer = session.get(Customer, FIXTURE_CUSTOMER_ID)
    if customer is None:
        raise FixtureConsistencyError(
            f"Target customer_id={FIXTURE_CUSTOMER_ID} does not exist in customers table."
        )

    existing_payment = session.scalar(
        select(Payment).where(Payment.provider_reference == FIXTURE_PROVIDER_REF)
    )
    existing_items = list(
        session.scalars(
            select(OrderItem)
            .join(Order, OrderItem.order_id == Order.id)
            .where(
                Order.customer_id == FIXTURE_CUSTOMER_ID,
                OrderItem.product_id == FIXTURE_SKU,
            )
        ).all()
    )

    if existing_payment is not None or existing_items:
        return _validate_existing_fixture(
            session,
            payment=existing_payment,
            sku_items=existing_items,
        )

    now = datetime.now(UTC)
    delivered_at = now - timedelta(days=FIXTURE_DELIVERED_DAYS_AGO)

    order = Order(
        customer_id=FIXTURE_CUSTOMER_ID,
        status=OrderStatus.DELIVERED,
        currency=FIXTURE_CURRENCY,
        total_amount_minor=FIXTURE_AMOUNT_MINOR,
        delivered_at=delivered_at,
        created_at=delivered_at - timedelta(days=2),
        updated_at=delivered_at,
    )
    session.add(order)
    session.flush()

    item = OrderItem(
        order_id=order.id,
        product_id=FIXTURE_SKU,
        product_name=FIXTURE_PRODUCT_NAME,
        quantity=1,
        unit_price_minor=FIXTURE_AMOUNT_MINOR,
    )
    payment = Payment(
        order_id=order.id,
        provider_reference=FIXTURE_PROVIDER_REF,
        status=PaymentStatus.CAPTURED,
        amount_minor=FIXTURE_AMOUNT_MINOR,
        refunded_amount_minor=0,
        currency=FIXTURE_CURRENCY,
        created_at=delivered_at - timedelta(days=2),
    )
    session.add_all([item, payment])
    session.flush()

    return _verify_fixture_services(
        session,
        created=True,
        order=order,
        item=item,
        payment=payment,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Create idempotent development-only E2E refund fixture for customer_id=19."
    )
    parser.add_argument(
        "--confirm-dev-fixture",
        action="store_true",
        help="Explicitly confirm creation of the development-only fixture.",
    )
    args = parser.parse_args(argv)

    session = SessionLocal()
    try:
        result = ensure_dev_refund_fixture(
            session,
            app_env=settings.APP_ENV,
            confirm_dev_fixture=args.confirm_dev_fixture,
        )
        session.commit()
    except (FixtureSafetyError, FixtureConsistencyError) as exc:
        session.rollback()
        print(f"Fixture aborted: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        session.rollback()
        print(f"Fixture failed ({exc.__class__.__name__}).", file=sys.stderr)
        return 1
    finally:
        session.close()

    status_label = "CREATED" if result.created else "ALREADY_EXISTS"
    print(
        f"[{status_label}] customer_id={result.customer_id} "
        f"order_id={result.order_id} order_item_id={result.order_item_id} "
        f"payment_id={result.payment_id} provider_reference={result.provider_reference} "
        f"eligible={result.eligible} ({result.eligibility_reason_code}) "
        f"proposed_refund={result.proposed_refund_minor} {result.currency} "
        f"risk={result.risk_level} human_approval_required={result.human_approval_required}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
