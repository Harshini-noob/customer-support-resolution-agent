from __future__ import annotations

from collections.abc import Generator
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.orm import Session

from app.agents import ResolutionProposal, ResolutionStatus, ResolutionType
from app.db.models import ApprovalStatus, Customer
from app.db.session import SessionLocal, engine
from app.schemas.risk_approval import (
    RiskAssessmentResult,
    RiskLevel,
    RiskReasonCode,
    TrustedReviewerContext,
    create_trusted_reviewer_context,
)
from app.services import (
    AuditService,
    BusinessRuleViolationError,
    HumanApprovalService,
    OwnershipError,
    compute_proposal_fingerprint,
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


def _proposal(amount: int = 100000) -> ResolutionProposal:
    return ResolutionProposal(
        resolution_type=ResolutionType.REFUND,
        proposed_action="Propose refund",
        explanation="Within window",
        estimated_refund_minor=amount,
        currency="INR",
        validation_status=ResolutionStatus.VALIDATED,
        human_review_recommended=True,
        executed=False,
        approved=False,
    )


def _high_risk() -> RiskAssessmentResult:
    return RiskAssessmentResult(
        risk_level=RiskLevel.HIGH,
        reason_codes=[RiskReasonCode.AMOUNT_ABOVE_MANDATORY_THRESHOLD],
        risk_factors=["Above threshold"],
        automatic_execution_allowed=False,
        human_approval_required=True,
        explanation="Requires approval",
    )


def _reviewer(reviewer_id: str = "sup_1") -> TrustedReviewerContext:
    return create_trusted_reviewer_context(
        reviewer_id, auth_source="sso_reviewer", authenticated=True
    )


def test_approval_lifecycle_and_audit_immutability(db_session: Session) -> None:
    c1 = Customer(name="Apr User", email="apr.user@example.com")
    db_session.add(c1)
    db_session.flush()

    audit = AuditService(db_session)
    svc = HumanApprovalService(db_session, audit_service=audit)
    prop = _proposal(100000)
    fp = compute_proposal_fingerprint(prop, customer_id=c1.id, workflow_id="wf-1")

    req = svc.submit_for_approval(
        workflow_id="wf-1",
        customer_id=c1.id,
        proposal=prop,
        risk_assessment=_high_risk(),
        requester_id=f"customer:{c1.id}",
    )
    assert req.status == ApprovalStatus.PENDING
    assert req.proposal_fingerprint == fp

    # Approve by authenticated reviewer
    approved = svc.approve(
        req.approval_id,
        reviewer=_reviewer("sup_alice"),
        customer_id=c1.id,
        workflow_id="wf-1",
        expected_fingerprint=fp,
        comments="Verified return photo.",
    )
    assert approved.status == ApprovalStatus.APPROVED
    assert approved.reviewer_id == "sup_alice"

    # Consume once -> issues ExecutionAuthorization
    auth = svc.authorize_from_approved_record(
        req.approval_id,
        customer_id=c1.id,
        workflow_id="wf-1",
        proposal=prop,
        risk_assessment=_high_risk(),
    )
    assert auth.is_valid() is True
    assert auth.approval_id == req.approval_id

    # Reusing already-consumed approval is rejected
    with pytest.raises(BusinessRuleViolationError):
        svc.authorize_from_approved_record(
            req.approval_id,
            customer_id=c1.id,
            workflow_id="wf-1",
            proposal=prop,
            risk_assessment=_high_risk(),
        )

    # Audit events recorded and AuditService exposes no update/delete methods
    events = audit.list_events_for_workflow("wf-1", c1.id)
    assert [e.event_type for e in events] == [
        "approval_requested",
        "approval_granted",
        "execution_authorization_issued",
    ]
    assert not hasattr(audit, "delete_event")
    assert not hasattr(audit, "update_event")


def test_approval_security_rejections(db_session: Session) -> None:
    c1 = Customer(name="Sec One", email="sec.one@example.com")
    c2 = Customer(name="Sec Two", email="sec.two@example.com")
    db_session.add_all([c1, c2])
    db_session.flush()

    svc = HumanApprovalService(db_session)
    prop = _proposal(100000)
    fp = compute_proposal_fingerprint(prop, customer_id=c1.id, workflow_id="wf-sec-1")

    req = svc.submit_for_approval(
        workflow_id="wf-sec-1",
        customer_id=c1.id,
        proposal=prop,
        risk_assessment=_high_risk(),
        requester_id="agent_op_1",
    )

    # 1. Unauthenticated / forged reviewer rejected
    forged = TrustedReviewerContext(
        reviewer_id="sup_1", auth_source="forged", _is_authenticated=True
    )
    assert forged.is_authenticated is False
    with pytest.raises(OwnershipError):
        svc.approve(
            req.approval_id,
            reviewer=forged,
            customer_id=c1.id,
            workflow_id="wf-sec-1",
            expected_fingerprint=fp,
        )
    with pytest.raises(OwnershipError):
        svc.approve(
            req.approval_id,
            reviewer=None,
            customer_id=c1.id,
            workflow_id="wf-sec-1",
            expected_fingerprint=fp,
        )

    # 2. Separation of duties: requester cannot approve own request
    with pytest.raises(BusinessRuleViolationError):
        svc.approve(
            req.approval_id,
            reviewer=_reviewer("agent_op_1"),
            customer_id=c1.id,
            workflow_id="wf-sec-1",
            expected_fingerprint=fp,
        )

    # 3. Cross-customer and cross-workflow rejected
    with pytest.raises(OwnershipError):
        svc.approve(
            req.approval_id,
            reviewer=_reviewer("sup_2"),
            customer_id=c2.id,
            workflow_id="wf-sec-1",
            expected_fingerprint=fp,
        )
    with pytest.raises(OwnershipError):
        svc.approve(
            req.approval_id,
            reviewer=_reviewer("sup_2"),
            customer_id=c1.id,
            workflow_id="wf-other",
            expected_fingerprint=fp,
        )

    # 4. Modified proposal fingerprint mismatch rejected
    modified_fp = compute_proposal_fingerprint(
        _proposal(999999), customer_id=c1.id, workflow_id="wf-sec-1"
    )
    with pytest.raises(BusinessRuleViolationError):
        svc.approve(
            req.approval_id,
            reviewer=_reviewer("sup_2"),
            customer_id=c1.id,
            workflow_id="wf-sec-1",
            expected_fingerprint=modified_fp,
        )

    # 5. Rejection transitions to REJECTED and cannot be approved afterward
    rejected = svc.reject(
        req.approval_id,
        reviewer=_reviewer("sup_2"),
        customer_id=c1.id,
        workflow_id="wf-sec-1",
        comments="Policy exception denied.",
    )
    assert rejected.status == ApprovalStatus.REJECTED
    with pytest.raises(BusinessRuleViolationError):
        svc.approve(
            req.approval_id,
            reviewer=_reviewer("sup_2"),
            customer_id=c1.id,
            workflow_id="wf-sec-1",
            expected_fingerprint=fp,
        )

    # 6. Expired approval rejected
    now = datetime.now(UTC)
    req_exp = svc.submit_for_approval(
        workflow_id="wf-exp",
        customer_id=c1.id,
        proposal=prop,
        risk_assessment=_high_risk(),
        now=now - timedelta(hours=48),
    )
    fp_exp = compute_proposal_fingerprint(prop, customer_id=c1.id, workflow_id="wf-exp")
    with pytest.raises(BusinessRuleViolationError):
        svc.approve(
            req_exp.approval_id,
            reviewer=_reviewer("sup_2"),
            customer_id=c1.id,
            workflow_id="wf-exp",
            expected_fingerprint=fp_exp,
            now=now,
        )
