from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
from sqlalchemy import delete, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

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
)
from app.agents.resolution_agent_schemas import DeterministicValidationRecord
from app.api.dependencies.workflows import get_support_workflow_service
from app.db.models import (
    ApprovalRequest,
    ApprovalStatus,
    AuditEvent,
    Customer,
    Order,
    OrderItem,
    OrderStatus,
    Payment,
    PaymentStatus,
    WorkflowReference,
)
from app.integrations import MockPaymentProvider, PaymentIntegrationGateway
from app.schemas.refund import RefundItemRequest
from app.schemas.risk_approval import create_trusted_reviewer_context
from app.services import (
    AuditService,
    HumanApprovalService,
    OutcomeVerificationService,
    RefundCalculationService,
    RiskAssessmentService,
    SafeExecutionService,
    create_repository_bundle,
)
from app.services.audit_service import (
    WORKFLOW_RESUMED_EVENT,
    WORKFLOW_RESUME_FAILED_EVENT,
)
from app.tools import create_trusted_customer_context
from app.workflows import (
    SupportWorkflowService,
    WorkflowStartRequest,
    WorkflowStatus,
    open_sqlite_checkpointer,
)


def _ctx(cid: int):
    return create_trusted_customer_context(cid, auth_source="test", authenticated=True)


def _reviewer(rid: str = "rev_iso_01"):
    return create_trusted_reviewer_context(
        rid, auth_source="sso_reviewer", authenticated=True
    )


class _StubInv:
    async def run(self, request, *, context=None) -> InvestigationAgentResult:
        return InvestigationAgentResult(
            customer_id=context.customer_id,
            original_request=request.customer_request,
            status=AgentStatus.COMPLETED,
            investigation_summary="Delivered.",
            verified_facts=["Delivered."],
            tools_invoked=["investigate_customer"],
            evidence_references=[],
            customer_facing_response="Verified.",
        )


class _StubPol:
    async def run(self, request) -> PolicyAgentResult:
        cit = PolicyCitation(
            policy_id="POL-RET-001",
            policy_title="Return Policy",
            policy_version="1.0.0",
            chunk_id=1,
            section="Eligibility",
            supporting_text="30 days.",
        )
        return PolicyAgentResult(
            status=PolicyAgentStatus.ASSESSED,
            assessments=[
                PolicyAssessment(
                    policy_id="POL-RET-001",
                    applicable=True,
                    relevant_conditions=["30 days"],
                    supporting_evidence=["Delivered 3 days ago"],
                    eligibility_interpretation=PolicyEligibilityInterpretation.ELIGIBLE,
                    explanation="Eligible.",
                    citations=[cit],
                )
            ],
            supporting_citations=[cit],
        )


class _StubRes:
    def __init__(self, order_id: int) -> None:
        self._order_id = order_id

    async def run(self, request, *, context=None) -> ResolutionAgentResult:
        return ResolutionAgentResult(
            customer_id=context.customer_id,
            order_id=self._order_id,
            status=ResolutionStatus.VALIDATED,
            proposal=ResolutionProposal(
                resolution_type=ResolutionType.REFUND,
                proposed_action="Refund order",
                explanation="Eligible",
                estimated_refund_minor=150000,
                currency="INR",
                applicable_policy_ids=["POL-RET-001"],
                applicable_policy_versions=["1.0.0"],
                validation_status=ResolutionStatus.VALIDATED,
                human_review_recommended=True,
            ),
            deterministic_validations=[
                DeterministicValidationRecord(
                    validator_name="Stub",
                    passed=True,
                    reason_code="ok",
                    message="OK",
                )
            ],
            human_review_recommended=True,
        )


def _cleanup_test_records(
    test_db_engine: Engine,
    *,
    workflow_ids: list[str],
    customer_ids: list[int],
    unrelated_emails: list[str],
) -> None:
    with Session(test_db_engine) as cleanup:
        if workflow_ids:
            cleanup.execute(
                delete(AuditEvent).where(AuditEvent.workflow_id.in_(workflow_ids))
            )
            cleanup.execute(
                delete(ApprovalRequest).where(
                    ApprovalRequest.workflow_id.in_(workflow_ids)
                )
            )
            cleanup.execute(
                delete(WorkflowReference).where(
                    WorkflowReference.thread_id.in_(workflow_ids)
                )
            )
        if customer_ids:
            order_ids = list(
                cleanup.scalars(
                    select(Order.id).where(Order.customer_id.in_(customer_ids))
                ).all()
            )
            if order_ids:
                cleanup.execute(delete(Payment).where(Payment.order_id.in_(order_ids)))
                cleanup.execute(
                    delete(OrderItem).where(OrderItem.order_id.in_(order_ids))
                )
                cleanup.execute(delete(Order).where(Order.id.in_(order_ids)))
            cleanup.execute(delete(Customer).where(Customer.id.in_(customer_ids)))
        if unrelated_emails:
            cleanup.execute(
                delete(Customer).where(Customer.email.in_(unrelated_emails))
            )
        cleanup.commit()


def _seed_committed_order(
    factory: sessionmaker[Session], *, ref: str
) -> tuple[int, int, int]:
    now = datetime.now(UTC)
    with factory() as s:
        c = Customer(name="Iso User", email=f"{ref}@example.com")
        o = Order(
            customer=c,
            status=OrderStatus.DELIVERED,
            currency="INR",
            total_amount_minor=150000,
            delivered_at=now - timedelta(days=3),
        )
        item = OrderItem(
            order=o,
            product_id="SKU-ISO-1",
            product_name="Iso Item",
            quantity=1,
            unit_price_minor=150000,
        )
        pay = Payment(
            order=o,
            provider_reference=ref,
            status=PaymentStatus.CAPTURED,
            amount_minor=150000,
            currency="INR",
        )
        s.add_all([c, o, item, pay])
        s.commit()
        return c.id, o.id, item.id


@pytest.mark.anyio
async def test_production_wiring_provides_independent_failure_audit_session_factory(
    isolated_db_session: Session,
) -> None:
    async for svc in get_support_workflow_service(isolated_db_session):
        assert svc._failure_audit_session_factory is not None
        with svc._failure_audit_session_factory() as ind_sess:
            assert ind_sess is not isolated_db_session
            assert ind_sess.get_bind() is not isolated_db_session.get_bind()


@pytest.mark.anyio
async def test_failed_resume_does_not_commit_shared_session_and_survives_rollback(
    test_db_engine: Engine, tmp_path: Path
) -> None:
    factory = sessionmaker(
        bind=test_db_engine, autoflush=False, autocommit=False, expire_on_commit=False
    )
    tag = uuid.uuid4().hex[:8]
    wf_id = f"wf_iso_tx_{tag}"
    unrelated_email = f"unrelated.{tag}@example.com"
    customer_id, order_id, item_id = _seed_committed_order(factory, ref=f"pay_iso_{tag}")

    try:
        async with open_sqlite_checkpointer(tmp_path / "iso_tx.db") as saver:
            with factory() as req_session:
                repos = create_repository_bundle(req_session)
                gw = PaymentIntegrationGateway(MockPaymentProvider())
                audit = AuditService(req_session)
                wf = SupportWorkflowService(
                    investigation_agent=_StubInv(),  # type: ignore[arg-type]
                    policy_agent=_StubPol(),  # type: ignore[arg-type]
                    resolution_agent=_StubRes(order_id),  # type: ignore[arg-type]
                    checkpointer=saver,
                    risk_service=RiskAssessmentService(),
                    approval_service=HumanApprovalService(req_session, audit_service=audit),
                    execution_service=SafeExecutionService(
                        payment_gateway=gw,
                        refund_service=RefundCalculationService(repos),
                        audit_service=audit,
                    ),
                    verification_service=OutcomeVerificationService(payment_gateway=gw),
                    audit_service=audit,
                    failure_audit_session_factory=factory,
                )

                paused = await wf.start_workflow(
                    WorkflowStartRequest(
                        customer_request="Refund my order",
                        order_id=order_id,
                        selected_refund_items=[RefundItemRequest(order_item_id=item_id, quantity=1)],
                    ),
                    context=_ctx(customer_id),
                    thread_id=wf_id,
                )
                assert paused.workflow_status == WorkflowStatus.AWAITING_APPROVAL
                assert paused.approval_id is not None

                # Unrelated uncommitted change flushed on the shared request session
                req_session.add(Customer(name="Unrelated", email=unrelated_email))
                req_session.flush()

                async def _boom(*args, **kwargs):
                    raise RuntimeError("graph_crash")

                with patch.object(wf._graph, "ainvoke", side_effect=_boom):
                    with pytest.raises(RuntimeError, match="graph_crash"):
                        await wf.approve_workflow_and_resume(
                            wf_id, reviewer=_reviewer(), context=_ctx(customer_id)
                        )

                # Verify BEFORE rolling back request session: ONLY workflow_resume_failed is visible!
                with factory() as verifier:
                    assert (
                        verifier.scalar(
                            select(Customer).where(Customer.email == unrelated_email)
                        )
                        is None
                    )
                    apr_row = verifier.scalar(
                        select(ApprovalRequest).where(
                            ApprovalRequest.approval_id == paused.approval_id
                        )
                    )
                    assert apr_row is not None
                    assert apr_row.status == ApprovalStatus.PENDING
                    assert apr_row.consumed_at is None

                    event_types = list(
                        verifier.scalars(
                            select(AuditEvent.event_type).where(
                                AuditEvent.workflow_id == wf_id
                            )
                        ).all()
                    )
                    assert WORKFLOW_RESUME_FAILED_EVENT in event_types
                    assert "approval_granted" not in event_types
                    assert "execution_authorization_issued" not in event_types
                    assert WORKFLOW_RESUMED_EVENT not in event_types

                # Rolling back the request session must NOT remove workflow_resume_failed
                req_session.rollback()

                with factory() as verifier_after_rb:
                    event_types_after = list(
                        verifier_after_rb.scalars(
                            select(AuditEvent.event_type).where(
                                AuditEvent.workflow_id == wf_id
                            )
                        ).all()
                    )
                    assert WORKFLOW_RESUME_FAILED_EVENT in event_types_after
                    assert "approval_granted" not in event_types_after
    finally:
        _cleanup_test_records(
            test_db_engine,
            workflow_ids=[wf_id],
            customer_ids=[customer_id],
            unrelated_emails=[unrelated_email],
        )


@pytest.mark.anyio
async def test_execution_audit_records_preserved_and_failure_audit_does_not_mask(
    test_db_engine: Engine, tmp_path: Path
) -> None:
    factory = sessionmaker(
        bind=test_db_engine, autoflush=False, autocommit=False, expire_on_commit=False
    )
    tag = uuid.uuid4().hex[:8]
    wf_id = f"wf_iso_exec_{tag}"
    wf_id_2 = f"wf_iso_mask_{tag}"
    customer_id, order_id, item_id = _seed_committed_order(
        factory, ref=f"pay_iso_exec_{tag}"
    )

    try:
        async with open_sqlite_checkpointer(tmp_path / "iso_exec.db") as saver:
            with factory() as req_session:
                repos = create_repository_bundle(req_session)
                gw = PaymentIntegrationGateway(MockPaymentProvider())
                audit = AuditService(req_session)
                wf = SupportWorkflowService(
                    investigation_agent=_StubInv(),  # type: ignore[arg-type]
                    policy_agent=_StubPol(),  # type: ignore[arg-type]
                    resolution_agent=_StubRes(order_id),  # type: ignore[arg-type]
                    checkpointer=saver,
                    risk_service=RiskAssessmentService(),
                    approval_service=HumanApprovalService(req_session, audit_service=audit),
                    execution_service=SafeExecutionService(
                        payment_gateway=gw,
                        refund_service=RefundCalculationService(repos),
                        audit_service=audit,
                    ),
                    verification_service=OutcomeVerificationService(payment_gateway=gw),
                    audit_service=audit,
                    failure_audit_session_factory=factory,
                )

                paused = await wf.start_workflow(
                    WorkflowStartRequest(
                        customer_request="Refund my order",
                        order_id=order_id,
                        selected_refund_items=[RefundItemRequest(order_item_id=item_id, quantity=1)],
                    ),
                    context=_ctx(customer_id),
                    thread_id=wf_id,
                )

                # Simulate committed execution audit records before a downstream crash
                async def _crash_after_exec_audit(*args, **kwargs):
                    with audit.transaction():
                        audit.record_event(
                            workflow_id=wf_id,
                            customer_id=customer_id,
                            event_type="execution_attempted",
                            actor_type="system",
                            metadata={"action_type": "refund"},
                        )
                        audit.record_event(
                            workflow_id=wf_id,
                            customer_id=customer_id,
                            event_type="execution_outcome",
                            actor_type="system",
                            metadata={"verification_status": "succeeded"},
                        )
                    raise RuntimeError("verification_crash")

                with patch.object(wf._graph, "ainvoke", side_effect=_crash_after_exec_audit):
                    with pytest.raises(RuntimeError, match="verification_crash"):
                        await wf.approve_workflow_and_resume(
                            paused.thread_id, reviewer=_reviewer(), context=_ctx(customer_id)
                        )

                with factory() as verifier:
                    types = list(
                        verifier.scalars(
                            select(AuditEvent.event_type).where(
                                AuditEvent.workflow_id == wf_id
                            )
                        ).all()
                    )
                    assert "execution_attempted" in types
                    assert "execution_outcome" in types
                    assert WORKFLOW_RESUME_FAILED_EVENT in types
                    assert WORKFLOW_RESUMED_EVENT not in types

                # Independent session factory failure must never mask original exception
                paused_2 = await wf.start_workflow(
                    WorkflowStartRequest(
                        customer_request="Refund my order",
                        order_id=order_id,
                        selected_refund_items=[RefundItemRequest(order_item_id=item_id, quantity=1)],
                    ),
                    context=_ctx(customer_id),
                    thread_id=wf_id_2,
                )
                wf._failure_audit_session_factory = lambda: (_ for _ in ()).throw(
                    RuntimeError("pool_exhausted")
                )
                with patch.object(
                    wf._graph,
                    "ainvoke",
                    side_effect=RuntimeError("original_graph_error"),
                ):
                    with pytest.raises(RuntimeError, match="original_graph_error"):
                        await wf.approve_workflow_and_resume(
                            paused_2.thread_id, reviewer=_reviewer(), context=_ctx(customer_id)
                        )
    finally:
        _cleanup_test_records(
            test_db_engine,
            workflow_ids=[wf_id, wf_id_2],
            customer_ids=[customer_id],
            unrelated_emails=[],
        )


def test_record_workflow_resume_failed_idempotent_and_distinct_from_resumed(
    isolated_db_session: Session,
) -> None:
    c = Customer(name="Idem Fail User", email="idem.fail@example.com")
    isolated_db_session.add(c)
    isolated_db_session.flush()
    audit = AuditService(isolated_db_session)

    f1 = audit.record_workflow_resume_failed(
        workflow_id="wf_idem_fail",
        customer_id=c.id,
        resume_source="approval_granted",
        resume_key="approval_granted:apr_99",
        actor_type="reviewer",
        actor_id="rev_01",
        error_type="RuntimeError",
    )
    f2 = audit.record_workflow_resume_failed(
        workflow_id="wf_idem_fail",
        customer_id=c.id,
        resume_source="approval_granted",
        resume_key="approval_granted:apr_99",
        actor_type="reviewer",
        actor_id="rev_01",
        error_type="RuntimeError",
    )
    assert f1.event_id == f2.event_id

    ok = audit.record_workflow_resumed(
        workflow_id="wf_idem_fail",
        customer_id=c.id,
        resume_source="approval_granted",
        resume_key="approval_granted:apr_99",
        actor_type="reviewer",
        actor_id="rev_01",
        resulting_status="completed",
        resulting_stage="completed",
    )
    assert ok.event_id != f1.event_id

    failed_rows = list(
        isolated_db_session.scalars(
            select(AuditEvent).where(
                AuditEvent.workflow_id == "wf_idem_fail",
                AuditEvent.event_type == WORKFLOW_RESUME_FAILED_EVENT,
            )
        ).all()
    )
    assert len(failed_rows) == 1
    assert audit.has_event_type("wf_idem_fail", c.id, WORKFLOW_RESUMED_EVENT) is True


def test_missing_failure_factory_never_commits_shared_session() -> None:
    from unittest.mock import MagicMock

    shared_session = MagicMock()
    shared_audit = MagicMock(spec=AuditService)
    shared_audit.session = shared_session
    wf = SupportWorkflowService(
        investigation_agent=_StubInv(),  # type: ignore[arg-type]
        policy_agent=_StubPol(),  # type: ignore[arg-type]
        resolution_agent=_StubRes(1),  # type: ignore[arg-type]
        checkpointer=MagicMock(),
        audit_service=shared_audit,
        failure_audit_session_factory=None,
    )
    assert wf._failure_audit_session_factory is None
    wf._record_resume_failed(
        workflow_id="wf_no_factory",
        customer_id=1,
        resume_source="approval_granted",
        resume_key="approval_granted:apr_1",
        actor_type="reviewer",
        actor_id="rev_1",
        exc=RuntimeError("boom"),
    )
    shared_session.commit.assert_not_called()
    shared_audit.transaction.assert_not_called()
