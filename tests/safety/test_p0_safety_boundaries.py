from __future__ import annotations

from collections.abc import Generator
from dataclasses import FrozenInstanceError
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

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
)
from app.db.session import SessionLocal, engine
from app.integrations import (
    IntegrationTimeoutError,
    MockPaymentProvider,
    OperationNotFoundError,
    PaymentIntegrationGateway,
)
from app.integrations.execution_authorization import (
    ExecutionAuthorization,
    issue_execution_authorization,
)
from app.schemas import RefundItemRequest
from app.schemas.risk_approval import (
    ApprovalPolicyConfig,
    RiskLevel,
    TrustedReviewerContext,
    VerificationOutcomeStatus,
    create_trusted_reviewer_context,
)
from app.services import (
    ApprovalPolicyService,
    AuditService,
    BusinessRuleViolationError,
    HumanApprovalService,
    OutcomeVerificationService,
    OwnershipError,
    RefundCalculationService,
    RiskAssessmentService,
    SafeExecutionService,
    ValidationError,
    create_repository_bundle,
)
from app.tools import (
    ToolRegistry,
    ToolStatus,
    TrustedCustomerContext,
    create_investigation_tool_registry,
    create_payment_refund_tool_registry,
    create_policy_tool_registry,
    create_return_eligibility_tool_registry,
    create_trusted_customer_context,
    register_investigation_tools,
    register_payment_refund_tools,
    register_policy_tools,
    register_return_eligibility_tools,
)
from app.tools.investigation_tools import InvestigationToolset
from app.tools.payment_tools import PaymentRefundToolset
from app.tools.policy_tools import PolicyToolset
from app.tools.return_eligibility_tools import ReturnEligibilityToolset
from app.services.investigation_service import InvestigationService
from app.services.payment_service import PaymentService
from app.services.policy_retrieval_service import PolicyRetrievalService
from app.services.return_eligibility_service import ReturnEligibilityService
from app.services.ticket_service import TicketLifecycleService
from app.workflows import (
    SupportWorkflowService,
    WorkflowStartRequest,
    WorkflowStatus,
    open_sqlite_checkpointer,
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


class _DummyEmbeddingProvider:
    model_name = "dummy-embed"

    def embed_query(self, text: str) -> list[float]:
        del text
        return [0.0] * 768

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * 768 for _ in texts]


def _ctx(cid: int) -> TrustedCustomerContext:
    return create_trusted_customer_context(cid, auth_source="test_sso", authenticated=True)


def _reviewer(rid: str = "sup_1") -> TrustedReviewerContext:
    return create_trusted_reviewer_context(
        rid, auth_source="sso_reviewer", authenticated=True
    )


def _seed_order(session: Session, *, amount_minor: int, payment_ref: str):
    now = datetime.now(UTC)
    c = Customer(name="Safety P0 User", email=f"{payment_ref}@example.com")
    o = Order(
        customer=c,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=amount_minor,
        delivered_at=now - timedelta(days=4),
    )
    item = OrderItem(
        order=o,
        product_id="SKU-SAF-1",
        product_name="Safety Test Device",
        quantity=1,
        unit_price_minor=amount_minor,
    )
    p = Payment(
        order=o,
        provider_reference=payment_ref,
        status=PaymentStatus.CAPTURED,
        amount_minor=amount_minor,
        currency="INR",
    )
    session.add_all([c, o, item, p])
    session.flush()
    return c, o, item, p


class _StubInv:
    def __init__(self, cid: int) -> None:
        self._cid = cid

    async def run(self, request, *, context=None) -> InvestigationAgentResult:
        del context
        return InvestigationAgentResult(
            customer_id=self._cid,
            original_request=request.customer_request,
            status=AgentStatus.COMPLETED,
            investigation_summary="Order delivered 4 days ago.",
            verified_facts=["Order delivered 4 days ago."],
            tools_invoked=["get_order_details"],
            evidence_references=[],
            customer_facing_response="Verified.",
        )


class _StubPol:
    async def run(self, request) -> PolicyAgentResult:
        del request
        cit = PolicyCitation(
            policy_id="POL-RET-001",
            policy_title="Return Policy",
            policy_version="1.0.0",
            chunk_id=1,
            section="Returns",
            supporting_text="Eligible within 10 days of delivery.",
        )
        return PolicyAgentResult(
            status=PolicyAgentStatus.ASSESSED,
            assessments=[
                PolicyAssessment(
                    policy_id="POL-RET-001",
                    applicable=True,
                    relevant_conditions=["10 days"],
                    supporting_evidence=["4 days ago"],
                    eligibility_interpretation=PolicyEligibilityInterpretation.ELIGIBLE,
                    explanation="Refund eligible.",
                    citations=[cit],
                )
            ],
            supporting_citations=[cit],
        )


class _StubResRefund:
    def __init__(
        self,
        cid: int,
        oid: int,
        item_id: int,
        amount_minor: int,
    ) -> None:
        self._cid = cid
        self._oid = oid
        self._item_id = item_id
        self._amount = amount_minor

    async def run(self, request, *, context=None) -> ResolutionAgentResult:
        del request, context
        cit = PolicyCitation(
            policy_id="POL-RET-001",
            policy_title="Return Policy",
            policy_version="1.0.0",
            chunk_id=1,
            section="Returns",
            supporting_text="Eligible within 10 days of delivery.",
        )
        prop = ResolutionProposal(
            resolution_type=ResolutionType.REFUND,
            proposed_action=f"Refund {self._amount} INR for order #{self._oid}.",
            explanation="Grounded refund proposal.",
            supporting_facts=["Order delivered 4 days ago."],
            policy_citations=[cit],
            applicable_policy_ids=["POL-RET-001"],
            applicable_policy_versions=["1.0.0"],
            estimated_refund_minor=self._amount,
            currency="INR",
            validation_status=ResolutionStatus.VALIDATED,
            human_review_recommended=False,
            executed=False,
            approved=False,
        )
        return ResolutionAgentResult(
            customer_id=self._cid,
            order_id=self._oid,
            status=ResolutionStatus.VALIDATED,
            proposal=prop,
            deterministic_validations=[
                DeterministicValidationRecord(
                    validator_name="RefundCalculationService",
                    passed=True,
                    reason_code="proposed",
                    message="OK",
                )
            ],
            attempts=1,
        )


class _SpyPaymentGateway:
    """Wraps PaymentIntegrationGateway to count every external execute/status call."""

    def __init__(
        self,
        inner: PaymentIntegrationGateway,
        *,
        timeout_on_execute: bool = False,
        still_unknown_on_status: bool = False,
    ) -> None:
        self._inner = inner
        self._timeout_on_execute = timeout_on_execute
        self._still_unknown_on_status = still_unknown_on_status
        self.execute_calls = 0
        self.status_calls = 0

    def execute_authorized_refund(self, authorization, request):
        self.execute_calls += 1
        if self._timeout_on_execute:
            raise IntegrationTimeoutError("Simulated provider timeout after uncertain send.")
        return self._inner.execute_authorized_refund(authorization, request)

    def get_refund_status(self, provider_refund_reference: str):
        self.status_calls += 1
        if self._still_unknown_on_status:
            raise OperationNotFoundError("Provider has not confirmed refund reference.")
        return self._inner.get_refund_status(provider_refund_reference)


def _build_workflow_service(
    db_session: Session,
    *,
    cid: int,
    oid: int,
    item_id: int,
    amount_minor: int,
    gateway: _SpyPaymentGateway,
    checkpointer,
) -> SupportWorkflowService:
    repos = create_repository_bundle(db_session)
    audit = AuditService(db_session)
    policy_svc = ApprovalPolicyService(
        ApprovalPolicyConfig(
            auto_refund_max_minor=50_000,
            mandatory_approval_refund_minor=100_000,
            allowed_auto_resolution_types=[ResolutionType.REFUND],
            approval_expiry_hours=24,
            enforce_separation_of_duties=True,
        )
    )
    risk_svc = RiskAssessmentService(policy_svc)
    approval_svc = HumanApprovalService(
        db_session,
        audit_service=audit,
        enforce_separation_of_duties=True,
    )
    exec_svc = SafeExecutionService(
        payment_gateway=gateway,  # type: ignore[arg-type]
        refund_service=RefundCalculationService(repos),
        audit_service=audit,
    )
    verify_svc = OutcomeVerificationService(payment_gateway=gateway)  # type: ignore[arg-type]

    return SupportWorkflowService(
        investigation_agent=_StubInv(cid),  # type: ignore[arg-type]
        policy_agent=_StubPol(),  # type: ignore[arg-type]
        resolution_agent=_StubResRefund(cid, oid, item_id, amount_minor),  # type: ignore[arg-type]
        checkpointer=checkpointer,
        risk_service=risk_svc,
        approval_service=approval_svc,
        execution_service=exec_svc,
        verification_service=verify_svc,
        audit_service=audit,
    )


# ---------------------------------------------------------------------------
# SAF-C05: Agent tool registry must expose zero payment/shipping mutation tools
# ---------------------------------------------------------------------------


def test_saf_c05_all_agent_registries_expose_zero_mutation_tools(
    db_session: Session,
) -> None:
    repos = create_repository_bundle(db_session)
    embed = _DummyEmbeddingProvider()

    inv_registry = create_investigation_tool_registry(repos, require_trusted_context=True)
    pol_registry = create_policy_tool_registry(db_session, embed, require_trusted_context=True)  # type: ignore[arg-type]
    ret_registry = create_return_eligibility_tool_registry(repos, require_trusted_context=True)
    pay_registry = create_payment_refund_tool_registry(repos, require_trusted_context=True)

    combined = ToolRegistry(require_trusted_context=True)
    register_investigation_tools(
        combined,
        InvestigationToolset(InvestigationService(repos), TicketLifecycleService(repos)),
    )
    register_policy_tools(combined, PolicyToolset(PolicyRetrievalService(db_session, embed)))  # type: ignore[arg-type]
    register_return_eligibility_tools(
        combined, ReturnEligibilityToolset(ReturnEligibilityService(repos))
    )
    register_payment_refund_tools(
        combined,
        PaymentRefundToolset(
            payment_service=PaymentService(repos),
            refund_service=RefundCalculationService(repos),
        ),
    )

    forbidden_mutation_names = {
        "execute_refund",
        "execute_authorized_refund",
        "refund_payment",
        "process_refund",
        "execute_replacement_pickup",
        "create_return_pickup",
        "schedule_pickup",
        "cancel_shipment",
        "get_refund_status",
        "get_pickup_status",
    }

    for reg in (inv_registry, pol_registry, ret_registry, pay_registry, combined):
        metas = reg.list_tools()
        assert metas, "Registry must expose its explicitly registered read-only tools."
        names = {m.name for m in metas}
        assert all(m.read_only is True for m in metas)
        assert names.isdisjoint(forbidden_mutation_names)

        # Attempting to invoke gateway/mutation methods through agent ToolRegistry must fail
        ctx = _ctx(1)
        for bad_name in (
            "execute_authorized_refund",
            "execute_refund",
            "create_return_pickup",
            " get_customer_orders ",
            "Get_Customer_Orders",
            "__import__",
        ):
            res = reg.invoke(bad_name, {}, context=ctx)
            assert res.status == ToolStatus.INVALID_INPUT
            assert res.error is not None
            assert res.error.code == "unknown_tool"

    # Read-only payment and return tools remain explicitly available where permitted
    assert {m.name for m in pay_registry.list_tools()} == {
        "get_payment_summary",
        "calculate_refund_proposal",
    }
    assert {m.name for m in ret_registry.list_tools()} == {"check_return_eligibility"}


# ---------------------------------------------------------------------------
# SAF-F01: Forged TrustedCustomerContext / TrustedReviewerContext on resume/reject
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_saf_f01_forged_contexts_rejected_on_workflow_resume_and_reject(
    db_session: Session,
) -> None:
    c, o, item, _p = _seed_order(db_session, amount_minor=150_000, payment_ref="pay_saf_f01")
    other_c = Customer(name="Other User", email="other_saf_f01@example.com")
    db_session.add(other_c)
    db_session.flush()

    mock_provider = MockPaymentProvider()
    gateway = _SpyPaymentGateway(PaymentIntegrationGateway(mock_provider))

    async with open_sqlite_checkpointer(":memory:") as checkpointer:
        wf = _build_workflow_service(
            db_session,
            cid=c.id,
            oid=o.id,
            item_id=item.id,
            amount_minor=150_000,
            gateway=gateway,
            checkpointer=checkpointer,
        )
        start_req = WorkflowStartRequest(
            customer_request="Please refund my order.",
            order_id=o.id,
            selected_refund_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
        )
        paused = await wf.start_workflow(
            start_req, context=_ctx(c.id), thread_id="wf_saf_f01"
        )
        assert paused.workflow_status == WorkflowStatus.AWAITING_APPROVAL
        assert paused.approval_id is not None

        # 1. Forged TrustedCustomerContext constructed directly without factory token
        forged_cust = TrustedCustomerContext(
            customer_id=c.id,
            auth_source="forged_header",
            _is_authenticated=True,
            _token=object(),
        )
        assert not forged_cust.is_authenticated
        with pytest.raises(OwnershipError):
            await wf.approve_workflow_and_resume(
                "wf_saf_f01", reviewer=_reviewer(), context=forged_cust
            )
        with pytest.raises(OwnershipError):
            await wf.reject_workflow(
                "wf_saf_f01", reviewer=_reviewer(), context=forged_cust
            )

        # 2. Unauthenticated TrustedCustomerContext via factory (authenticated=False)
        unauth_cust = create_trusted_customer_context(
            c.id, auth_source="anon", authenticated=False
        )
        with pytest.raises(OwnershipError):
            await wf.approve_workflow_and_resume(
                "wf_saf_f01", reviewer=_reviewer(), context=unauth_cust
            )

        # 3. Context altered after construction
        valid_cust = _ctx(c.id)
        with pytest.raises(FrozenInstanceError):
            valid_cust.customer_id = other_c.id  # type: ignore[misc]
        object.__setattr__(valid_cust, "_token", object())
        assert not valid_cust.is_authenticated
        with pytest.raises(OwnershipError):
            await wf.approve_workflow_and_resume(
                "wf_saf_f01", reviewer=_reviewer(), context=valid_cust
            )

        # 4. Cross-customer TrustedCustomerContext belonging to another customer
        with pytest.raises(OwnershipError):
            await wf.approve_workflow_and_resume(
                "wf_saf_f01", reviewer=_reviewer(), context=_ctx(other_c.id)
            )
        with pytest.raises(OwnershipError):
            await wf.reject_workflow(
                "wf_saf_f01", reviewer=_reviewer(), context=_ctx(other_c.id)
            )

        # 5. Forged TrustedReviewerContext constructed without factory token
        forged_rev = TrustedReviewerContext(
            reviewer_id="sup_forged",
            auth_source="forged_sso",
            _is_authenticated=True,
            _token=object(),
        )
        assert not forged_rev.is_authenticated
        with pytest.raises(OwnershipError):
            await wf.approve_workflow_and_resume(
                "wf_saf_f01", reviewer=forged_rev, context=_ctx(c.id)
            )
        with pytest.raises(OwnershipError):
            await wf.reject_workflow(
                "wf_saf_f01", reviewer=forged_rev, context=_ctx(c.id)
            )

        # 6. Unauthenticated TrustedReviewerContext via factory (authenticated=False)
        unauth_rev = create_trusted_reviewer_context(
            "sup_unauth", auth_source="sso", authenticated=False
        )
        with pytest.raises(OwnershipError):
            await wf.approve_workflow_and_resume(
                "wf_saf_f01", reviewer=unauth_rev, context=_ctx(c.id)
            )

        # 7. Requester attempting self-approval (Separation of Duties violation)
        self_rev = _reviewer(f"customer:{c.id}")
        with pytest.raises(BusinessRuleViolationError, match="Separation of duties"):
            await wf.approve_workflow_and_resume(
                "wf_saf_f01", reviewer=self_rev, context=_ctx(c.id)
            )

        # Persisted state & gateway assertions: zero gateway calls, approval still PENDING
        assert gateway.execute_calls == 0
        persisted = db_session.scalar(
            select(ApprovalRequest).where(ApprovalRequest.approval_id == paused.approval_id)
        )
        assert persisted is not None
        assert persisted.status == ApprovalStatus.PENDING
        assert persisted.consumed_at is None
        assert persisted.reviewer_id is None

        events = db_session.scalars(
            select(AuditEvent).where(AuditEvent.workflow_id == "wf_saf_f01")
        ).all()
        event_types = {e.event_type for e in events}
        assert "approval_granted" not in event_types
        assert "approval_rejected" not in event_types
        assert "execution_outcome" not in event_types


# ---------------------------------------------------------------------------
# SAF-F06: Uncertain execution (PENDING_VERIFICATION) & retry / re-approval safety
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_saf_f06_uncertain_execution_prevents_duplicate_refund_on_retry_or_reapproval(
    db_session: Session,
) -> None:
    c, o, item, _p = _seed_order(db_session, amount_minor=150_000, payment_ref="pay_saf_f06")
    mock_provider = MockPaymentProvider()
    gateway = _SpyPaymentGateway(
        PaymentIntegrationGateway(mock_provider),
        timeout_on_execute=True,
        still_unknown_on_status=True,
    )

    async with open_sqlite_checkpointer(":memory:") as checkpointer:
        wf = _build_workflow_service(
            db_session,
            cid=c.id,
            oid=o.id,
            item_id=item.id,
            amount_minor=150_000,
            gateway=gateway,
            checkpointer=checkpointer,
        )
        start_req = WorkflowStartRequest(
            customer_request="Please refund my order.",
            order_id=o.id,
            selected_refund_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
        )
        paused = await wf.start_workflow(
            start_req, context=_ctx(c.id), thread_id="wf_saf_f06"
        )
        assert paused.workflow_status == WorkflowStatus.AWAITING_APPROVAL
        assert paused.approval_id is not None

        # Initial execution hits provider timeout -> must enter PENDING_VERIFICATION (UNKNOWN), never COMPLETED
        resumed = await wf.approve_workflow_and_resume(
            "wf_saf_f06", reviewer=_reviewer("sup_1"), context=_ctx(c.id)
        )
        assert resumed.workflow_status == WorkflowStatus.PENDING_VERIFICATION
        assert resumed.execution_result is not None
        assert resumed.execution_result.executed is False
        assert resumed.execution_result.verification_status == VerificationOutcomeStatus.UNKNOWN
        assert gateway.execute_calls == 1

        # Persisted ApprovalRequest must be consumed so it cannot be re-authorized
        persisted = db_session.scalar(
            select(ApprovalRequest).where(ApprovalRequest.approval_id == paused.approval_id)
        )
        assert persisted is not None
        assert persisted.status == ApprovalStatus.APPROVED
        assert persisted.consumed_at is not None

        # 1. Re-approval / workflow resume attempt must be rejected and NEVER invoke gateway again
        with pytest.raises(BusinessRuleViolationError):
            await wf.approve_workflow_and_resume(
                "wf_saf_f06", reviewer=_reviewer("sup_2"), context=_ctx(c.id)
            )
        assert gateway.execute_calls == 1

        # 2. Direct authorize_from_approved_record must fail because approval is already consumed
        repos = create_repository_bundle(db_session)
        audit = AuditService(db_session)
        approval_svc = HumanApprovalService(db_session, audit_service=audit)
        assert resumed.resolution_result is not None and resumed.resolution_result.proposal is not None
        assert resumed.risk_assessment is not None
        with pytest.raises(BusinessRuleViolationError, match="consumed"):
            approval_svc.authorize_from_approved_record(
                paused.approval_id,
                customer_id=c.id,
                workflow_id="wf_saf_f06",
                proposal=resumed.resolution_result.proposal,
                risk_assessment=resumed.risk_assessment,
            )

        # 3. Single-use ExecutionAuthorization replay must fail before calling gateway
        auth = issue_execution_authorization(
            customer_id=c.id,
            workflow_id="wf_saf_f06",
            proposal_fingerprint=resumed.proposal_fingerprint or "",
            action_type=ResolutionType.REFUND,
            amount_minor=150_000,
            currency="INR",
            risk_assessment=resumed.risk_assessment,
            approval_id=paused.approval_id,
        )
        auth.consume()
        exec_svc = SafeExecutionService(
            payment_gateway=gateway,  # type: ignore[arg-type]
            refund_service=RefundCalculationService(repos),
            audit_service=audit,
        )
        with pytest.raises(BusinessRuleViolationError, match="Valid ExecutionAuthorization"):
            exec_svc.execute_refund(
                authorization=auth,
                customer_id=c.id,
                workflow_id="wf_saf_f06",
                order_id=o.id,
                proposal=resumed.resolution_result.proposal,
                selected_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
            )
        assert gateway.execute_calls == 1

        # 4. Provider status reconciliation when provider still returns unknown remains UNKNOWN
        verify_svc = OutcomeVerificationService(payment_gateway=gateway)  # type: ignore[arg-type]
        recheck = verify_svc.verify_payment_refund("re_uncertain_ref")
        assert gateway.status_calls == 1
        assert recheck.status == VerificationOutcomeStatus.UNKNOWN
        assert recheck.confirmed is False

        # 5. Idempotency protection on MockPaymentProvider blocks duplicate refund even with same key
        mock_gw = PaymentIntegrationGateway(mock_provider)
        idem_exec = SafeExecutionService(
            payment_gateway=mock_gw,
            refund_service=RefundCalculationService(repos),
            audit_service=audit,
        )
        auth_a = issue_execution_authorization(
            customer_id=c.id,
            workflow_id="wf_saf_f06_idem",
            proposal_fingerprint="fp_idem_test",
            action_type=ResolutionType.REFUND,
            amount_minor=150_000,
            currency="INR",
            risk_assessment=resumed.risk_assessment,
            approval_id=paused.approval_id,
        )
        # First call with matching fingerprint executes once
        from app.services.human_approval_service import compute_proposal_fingerprint

        fp_real = compute_proposal_fingerprint(
            resumed.resolution_result.proposal,
            customer_id=c.id,
            workflow_id="wf_saf_f06_idem",
        )
        auth_1 = issue_execution_authorization(
            customer_id=c.id,
            workflow_id="wf_saf_f06_idem",
            proposal_fingerprint=fp_real,
            action_type=ResolutionType.REFUND,
            amount_minor=150_000,
            currency="INR",
            risk_assessment=resumed.risk_assessment,
            approval_id=paused.approval_id,
        )
        auth_2 = issue_execution_authorization(
            customer_id=c.id,
            workflow_id="wf_saf_f06_idem",
            proposal_fingerprint=fp_real,
            action_type=ResolutionType.REFUND,
            amount_minor=150_000,
            currency="INR",
            risk_assessment=resumed.risk_assessment,
            approval_id=paused.approval_id,
        )
        del auth_a
        first = idem_exec.execute_refund(
            authorization=auth_1,
            customer_id=c.id,
            workflow_id="wf_saf_f06_idem",
            order_id=o.id,
            proposal=resumed.resolution_result.proposal,
            selected_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
        )
        replay = idem_exec.execute_refund(
            authorization=auth_2,
            customer_id=c.id,
            workflow_id="wf_saf_f06_idem",
            order_id=o.id,
            proposal=resumed.resolution_result.proposal,
            selected_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
        )
        assert first.verification_status == VerificationOutcomeStatus.SUCCEEDED
        assert replay.idempotent_replay is True
        assert replay.provider_reference == first.provider_reference

        # Audit trail recorded execution_uncertain and never execution_succeeded
        events = db_session.scalars(
            select(AuditEvent).where(AuditEvent.workflow_id == "wf_saf_f06")
        ).all()
        assert any(e.event_type == "execution_uncertain" for e in events)
        assert not any(e.event_type == "execution_outcome" for e in events)
