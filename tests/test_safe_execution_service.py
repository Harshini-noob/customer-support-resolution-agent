from __future__ import annotations

from collections.abc import Generator
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.orm import Session

from app.agents import ResolutionProposal, ResolutionStatus, ResolutionType
from app.db.models import (
    Customer,
    Order,
    OrderItem,
    OrderStatus,
    Payment,
    PaymentStatus,
)
from app.db.session import SessionLocal, engine
from app.integrations import (
    ExecutionAuthorization,
    MockPaymentProvider,
    MockShippingProvider,
    PaymentIntegrationGateway,
    PickupAddress,
    ShippingIntegrationGateway,
    issue_execution_authorization,
)
from app.schemas import RefundItemRequest
from app.schemas.risk_approval import (
    RiskAssessmentResult,
    RiskLevel,
    RiskReasonCode,
    VerificationOutcomeStatus,
)
from app.services import (
    AuditService,
    BusinessRuleViolationError,
    RefundCalculationService,
    SafeExecutionService,
    compute_proposal_fingerprint,
    create_repository_bundle,
)


@pytest.fixture()
def db_session() -> Generator[Session, None, None]:
    connection = engine.connect()
    transaction = connection.begin()
    session = SessionLocal(bind=connection, join_transaction_mode="create_savepoint")
    try:
        yield session
    finally:
        session.close()
        transaction.rollback()
        connection.close()


def _seed_order(session: Session, *, payment_ref: str = "pay_exec_ok"):
    now = datetime.now(UTC)
    c = Customer(name="Exec User", email=f"{payment_ref}@example.com")
    o = Order(
        customer=c,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=40000,
        delivered_at=now - timedelta(days=3),
    )
    item = OrderItem(
        order=o,
        product_id="SKU-EXEC-1",
        product_name="USB Cable",
        quantity=1,
        unit_price_minor=40000,
    )
    p = Payment(
        order=o,
        provider_reference=payment_ref,
        status=PaymentStatus.CAPTURED,
        amount_minor=40000,
        currency="INR",
    )
    session.add_all([c, o, item, p])
    session.flush()
    return c, o, item, p


def _low_risk() -> RiskAssessmentResult:
    return RiskAssessmentResult(
        risk_level=RiskLevel.LOW,
        reason_codes=[RiskReasonCode.ELIGIBLE_LOW_RISK],
        risk_factors=["Low risk"],
        automatic_execution_allowed=True,
        human_approval_required=False,
        explanation="Low risk",
    )


def _med_risk() -> RiskAssessmentResult:
    return RiskAssessmentResult(
        risk_level=RiskLevel.MEDIUM,
        reason_codes=[RiskReasonCode.REPLACEMENT_REQUIRES_APPROVAL],
        risk_factors=["Replacement requires approval"],
        automatic_execution_allowed=False,
        human_approval_required=True,
        explanation="Requires approval",
    )


def _refund_proposal(amount: int = 40000, currency: str = "INR") -> ResolutionProposal:
    return ResolutionProposal(
        resolution_type=ResolutionType.REFUND,
        proposed_action="Refund 1 unit",
        explanation="Eligible",
        estimated_refund_minor=amount,
        currency=currency,
        validation_status=ResolutionStatus.VALIDATED,
        human_review_recommended=False,
        executed=False,
        approved=False,
    )


def test_authorized_refund_executes_once_and_blocks_replay_or_tampering(
    db_session: Session,
) -> None:
    c, o, item, _p = _seed_order(db_session)
    repos = create_repository_bundle(db_session)
    pay_provider = MockPaymentProvider()
    audit = AuditService(db_session)
    exec_svc = SafeExecutionService(
        payment_gateway=PaymentIntegrationGateway(pay_provider),
        refund_service=RefundCalculationService(repos),
        audit_service=audit,
    )

    prop = _refund_proposal(40000, "INR")
    fp = compute_proposal_fingerprint(prop, customer_id=c.id, workflow_id="wf-ex-1")
    auth = issue_execution_authorization(
        customer_id=c.id,
        workflow_id="wf-ex-1",
        proposal_fingerprint=fp,
        action_type=ResolutionType.REFUND,
        amount_minor=40000,
        currency="INR",
        risk_assessment=_low_risk(),
    )

    res = exec_svc.execute_refund(
        authorization=auth,
        customer_id=c.id,
        workflow_id="wf-ex-1",
        order_id=o.id,
        proposal=prop,
        selected_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
    )
    assert res.executed is True
    assert res.verification_status == VerificationOutcomeStatus.SUCCEEDED
    assert res.amount_minor == 40000
    assert auth.is_consumed is True

    # 1. Consumed authorization cannot execute twice
    with pytest.raises(BusinessRuleViolationError):
        exec_svc.execute_refund(
            authorization=auth,
            customer_id=c.id,
            workflow_id="wf-ex-1",
            order_id=o.id,
            proposal=prop,
            selected_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
        )

    # 2. Forged authorization blocked
    forged = ExecutionAuthorization(
        customer_id=c.id,
        workflow_id="wf-ex-1",
        proposal_fingerprint=fp,
        action_type=ResolutionType.REFUND,
        amount_minor=40000,
        currency="INR",
        risk_assessment=_low_risk(),
        approval_id=None,
        expires_at=datetime.now(UTC) + timedelta(minutes=10),
        _authorized=True,
    )
    with pytest.raises(BusinessRuleViolationError):
        exec_svc.execute_refund(
            authorization=forged,
            customer_id=c.id,
            workflow_id="wf-ex-1",
            order_id=o.id,
            proposal=prop,
            selected_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
        )

    # 3. Modified proposal / wrong amount / wrong currency blocked
    bad_prop = _refund_proposal(30000, "INR")
    auth_bad = issue_execution_authorization(
        customer_id=c.id,
        workflow_id="wf-ex-2",
        proposal_fingerprint=compute_proposal_fingerprint(
            bad_prop, customer_id=c.id, workflow_id="wf-ex-2"
        ),
        action_type=ResolutionType.REFUND,
        amount_minor=30000,
        currency="INR",
        risk_assessment=_low_risk(),
    )
    with pytest.raises(BusinessRuleViolationError):
        exec_svc.execute_refund(
            authorization=auth_bad,
            customer_id=c.id,
            workflow_id="wf-ex-2",
            order_id=o.id,
            proposal=bad_prop,
            selected_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
        )


def test_provider_decline_timeout_and_replacement_approval_required(
    db_session: Session,
) -> None:
    # 1. Declined refund
    c1, o1, item1, _p1 = _seed_order(db_session, payment_ref="pay_declined_1")
    repos = create_repository_bundle(db_session)
    pay_provider = MockPaymentProvider()
    exec_svc = SafeExecutionService(
        payment_gateway=PaymentIntegrationGateway(pay_provider),
        shipping_gateway=ShippingIntegrationGateway(MockShippingProvider()),
        refund_service=RefundCalculationService(repos),
    )

    prop = _refund_proposal(40000, "INR")
    fp1 = compute_proposal_fingerprint(prop, customer_id=c1.id, workflow_id="wf-dec")
    auth1 = issue_execution_authorization(
        customer_id=c1.id,
        workflow_id="wf-dec",
        proposal_fingerprint=fp1,
        action_type=ResolutionType.REFUND,
        amount_minor=40000,
        currency="INR",
        risk_assessment=_low_risk(),
    )
    dec_res = exec_svc.execute_refund(
        authorization=auth1,
        customer_id=c1.id,
        workflow_id="wf-dec",
        order_id=o1.id,
        proposal=prop,
        selected_items=[RefundItemRequest(order_item_id=item1.id, quantity=1)],
    )
    assert dec_res.executed is False
    assert dec_res.verification_status == VerificationOutcomeStatus.FAILED

    # 2. Timeout -> UNKNOWN (never treated as definite success or failure)
    c2, o2, item2, _p2 = _seed_order(db_session, payment_ref="pay_timeout_1")
    fp2 = compute_proposal_fingerprint(prop, customer_id=c2.id, workflow_id="wf-to")
    auth2 = issue_execution_authorization(
        customer_id=c2.id,
        workflow_id="wf-to",
        proposal_fingerprint=fp2,
        action_type=ResolutionType.REFUND,
        amount_minor=40000,
        currency="INR",
        risk_assessment=_low_risk(),
    )
    to_res = exec_svc.execute_refund(
        authorization=auth2,
        customer_id=c2.id,
        workflow_id="wf-to",
        order_id=o2.id,
        proposal=prop,
        selected_items=[RefundItemRequest(order_item_id=item2.id, quantity=1)],
    )
    assert to_res.executed is False
    assert to_res.verification_status == VerificationOutcomeStatus.UNKNOWN

    # 3. Replacement requires mandatory approval_id
    rep_prop = ResolutionProposal(
        resolution_type=ResolutionType.REPLACEMENT,
        proposed_action="Ship replacement",
        explanation="Damaged item",
        validation_status=ResolutionStatus.REQUIRES_HUMAN_REVIEW,
        human_review_recommended=True,
    )
    rep_fp = compute_proposal_fingerprint(rep_prop, customer_id=c1.id, workflow_id="wf-rep")
    with pytest.raises(BusinessRuleViolationError):
        issue_execution_authorization(
            customer_id=c1.id,
            workflow_id="wf-rep",
            proposal_fingerprint=rep_fp,
            action_type=ResolutionType.REPLACEMENT,
            amount_minor=None,
            currency=None,
            risk_assessment=_med_risk(),
            approval_id=None,
        )

    rep_auth = issue_execution_authorization(
        customer_id=c1.id,
        workflow_id="wf-rep",
        proposal_fingerprint=rep_fp,
        action_type=ResolutionType.REPLACEMENT,
        amount_minor=None,
        currency=None,
        risk_assessment=_med_risk(),
        approval_id="apr_123",
    )
    rep_res = exec_svc.execute_replacement_pickup(
        authorization=rep_auth,
        customer_id=c1.id,
        workflow_id="wf-rep",
        order_id=o1.id,
        proposal=rep_prop,
        pickup_address=PickupAddress(
            recipient_name="Exec User",
            street="100 MG Rd",
            city="Bengaluru",
            state="KA",
            postal_code="560001",
            country_code="IN",
        ),
    )
    assert rep_res.executed is True
    assert rep_res.verification_status == VerificationOutcomeStatus.SUCCEEDED
