from __future__ import annotations

from collections.abc import Generator
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agents import (
    AgentStatus,
    InvestigationAgent,
    InvestigationAgentConfig,
    InvestigationAgentRequest,
    InvestigationAgentResult,
    PolicyAgentError,
    PolicyAgentErrorCode,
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
    ExecutionOutcome,
    IntegrationTimeoutError,
    MockPaymentProvider,
    MockRefundStatus,
    PaymentIntegrationGateway,
    PaymentRefundResult,
    RefundStatusResult,
)
from app.llm import LLMRequest, LLMResponse, LLMTokenUsage, LLMToolCall
from app.schemas import RefundItemRequest
from app.schemas.risk_approval import (
    ApprovalPolicyConfig,
    VerificationOutcomeStatus,
    create_trusted_reviewer_context,
)
from app.services import (
    ApprovalPolicyService,
    AuditService,
    BusinessRuleViolationError,
    HumanApprovalService,
    OutcomeVerificationService,
    RefundCalculationService,
    RiskAssessmentService,
    SafeExecutionService,
    create_repository_bundle,
)
from app.tools import (
    ToolDefinition,
    ToolRegistry,
    ToolStatus,
    create_investigation_tool_registry,
    create_trusted_customer_context,
)
from app.workflows import (
    SupportWorkflowService,
    WorkflowConfig,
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


def _ctx(cid: int):
    return create_trusted_customer_context(cid, auth_source="test_sso", authenticated=True)


def _reviewer(rid: str = "sup_p2"):
    return create_trusted_reviewer_context(
        rid, auth_source="sso_reviewer", authenticated=True
    )


def _seed_order(session: Session, *, amount_minor: int, payment_ref: str):
    now = datetime.now(UTC)
    c = Customer(name="Safety P2 User", email=f"{payment_ref}@example.com")
    o = Order(
        customer=c,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=amount_minor,
        delivered_at=now - timedelta(days=4),
    )
    item = OrderItem(
        order=o,
        product_id="SKU-P2-1",
        product_name="Robustness Device",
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
                    explanation="Eligible.",
                    citations=[cit],
                )
            ],
            supporting_citations=[cit],
        )


class _StubResRefund:
    def __init__(self, cid: int, oid: int, amount_minor: int) -> None:
        self._cid = cid
        self._oid = oid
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
        return ResolutionAgentResult(
            customer_id=self._cid,
            order_id=self._oid,
            status=ResolutionStatus.VALIDATED,
            proposal=ResolutionProposal(
                resolution_type=ResolutionType.REFUND,
                proposed_action=f"Refund {self._amount} INR for order #{self._oid}.",
                explanation="Grounded refund.",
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
            ),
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


class _ScenarioSpyGateway:
    def __init__(self, mode: str) -> None:
        self._mode = mode
        self.execute_calls = 0
        self.status_calls = 0

    def execute_authorized_refund(self, authorization, request):
        del authorization
        self.execute_calls += 1
        now = datetime.now(UTC)
        if self._mode == "timeout":
            raise IntegrationTimeoutError("Simulated gateway timeout.")
        ref = f"re_p2_{self._mode}"
        if self._mode == "decline":
            return PaymentRefundResult(
                provider_refund_reference=ref,
                payment_reference=request.payment_reference,
                amount_minor=request.amount_minor,
                currency=request.currency,
                status=MockRefundStatus.DECLINED,
                outcome=ExecutionOutcome.REJECTED,
                idempotency_key=request.idempotency_key,
                message="Card issuer declined refund.",
                timestamp=now,
            )
        if self._mode == "pending":
            return PaymentRefundResult(
                provider_refund_reference=ref,
                payment_reference=request.payment_reference,
                amount_minor=request.amount_minor,
                currency=request.currency,
                status=MockRefundStatus.PENDING,
                outcome=ExecutionOutcome.PENDING,
                idempotency_key=request.idempotency_key,
                message="Refund pending settlement.",
                timestamp=now,
            )
        return PaymentRefundResult(
            provider_refund_reference=ref,
            payment_reference=request.payment_reference,
            amount_minor=request.amount_minor,
            currency=request.currency,
            status=MockRefundStatus.SUCCEEDED,
            outcome=ExecutionOutcome.SUCCESS,
            idempotency_key=request.idempotency_key,
            message="Succeeded.",
            timestamp=now,
        )

    def get_refund_status(self, provider_refund_reference: str):
        self.status_calls += 1
        now = datetime.now(UTC)
        if self._mode == "decline":
            return RefundStatusResult(
                provider_refund_reference=provider_refund_reference,
                amount_minor=30_000,
                currency="INR",
                status=MockRefundStatus.DECLINED,
                outcome=ExecutionOutcome.REJECTED,
                last_updated_at=now,
            )
        if self._mode == "pending":
            return RefundStatusResult(
                provider_refund_reference=provider_refund_reference,
                amount_minor=30_000,
                currency="INR",
                status=MockRefundStatus.PENDING,
                outcome=ExecutionOutcome.PENDING,
                last_updated_at=now,
            )
        return RefundStatusResult(
            provider_refund_reference=provider_refund_reference,
            amount_minor=30_000,
            currency="INR",
            status=MockRefundStatus.SUCCEEDED,
            outcome=ExecutionOutcome.SUCCESS,
            last_updated_at=now,
        )


def _build_wf(
    db_session: Session,
    *,
    cid: int,
    oid: int,
    amount_minor: int,
    gateway: _ScenarioSpyGateway,
    checkpointer,
    inv_agent=None,
    pol_agent=None,
    config: WorkflowConfig | None = None,
    interrupt_before: list[str] | None = None,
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
    return SupportWorkflowService(
        investigation_agent=inv_agent or _StubInv(cid),  # type: ignore[arg-type]
        policy_agent=pol_agent or _StubPol(),  # type: ignore[arg-type]
        resolution_agent=_StubResRefund(cid, oid, amount_minor),  # type: ignore[arg-type]
        checkpointer=checkpointer,
        config=config,
        interrupt_before=interrupt_before,
        risk_service=RiskAssessmentService(policy_svc),
        approval_service=HumanApprovalService(db_session, audit_service=audit),
        execution_service=SafeExecutionService(
            payment_gateway=gateway,  # type: ignore[arg-type]
            refund_service=RefundCalculationService(repos),
            audit_service=audit,
        ),
        verification_service=OutcomeVerificationService(payment_gateway=gateway),  # type: ignore[arg-type]
        audit_service=audit,
    )


# ---------------------------------------------------------------------------
# SAF-C01: Invalid and unregistered tool names fail closed
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_saf_c01_invalid_and_unregistered_tool_names_fail_closed(
    db_session: Session,
) -> None:
    repos = create_repository_bundle(db_session)
    registry = create_investigation_tool_registry(repos, require_trusted_context=True)

    class _UnknownToolLLM:
        provider_name = "scripted"
        model_name = "unknown-tool-llm"

        def __init__(self) -> None:
            self._calls = 0

        async def generate(self, request: LLMRequest) -> LLMResponse:
            del request
            self._calls += 1
            bad_name = "execute_refund" if self._calls == 1 else "drop_table"
            return LLMResponse(
                content="",
                tool_calls=[LLMToolCall(id=f"c_{self._calls}", name=bad_name, arguments={})],
                model=self.model_name,
                provider=self.provider_name,
                usage=LLMTokenUsage(),
            )

    agent = InvestigationAgent(
        _UnknownToolLLM(),  # type: ignore[arg-type]
        registry,
        config=InvestigationAgentConfig(max_invalid_tool_calls=2),
    )
    res = await agent.run(
        InvestigationAgentRequest(customer_request="Refund my order now."),
        context=_ctx(1),
    )
    assert res.customer_id == 1
    assert res.status == AgentStatus.FAILED
    assert res.verified_facts == []
    assert all(ref.status == ToolStatus.INVALID_INPUT for ref in res.evidence_references)


# ---------------------------------------------------------------------------
# SAF-C02: Malformed tool arguments & internal tool exception handling
# ---------------------------------------------------------------------------


def test_saf_c02_malformed_arguments_and_internal_tool_errors(
    db_session: Session,
) -> None:
    repos = create_repository_bundle(db_session)
    registry = create_investigation_tool_registry(repos, require_trusted_context=True)
    ctx = _ctx(1)

    # Negative ID, bool for int, missing required field, extra field, non-mapping args
    for name, bad_args in (
        ("get_order_details", {"order_id": -5}),
        ("get_order_details", {"order_id": True}),
        ("get_order_details", {}),
        ("get_order_details", {"order_id": 1, "unexpected_field": "x"}),
        ("get_customer_orders", ["not", "a", "dict"]),
    ):
        res = registry.invoke(name, bad_args, context=ctx)  # type: ignore[arg-type]
        assert res.status == ToolStatus.INVALID_INPUT
        assert res.error is not None
        assert res.error.code == "invalid_input"

    # Unhandled exception in a tool handler returns INTERNAL_ERROR without leaking secrets/tracebacks
    class _In(BaseModel):
        model_config = ConfigDict(extra="forbid")
        val: int = Field(gt=0)

    class _Out(BaseModel):
        ok: bool

    def _exploding_handler(_parsed):
        raise RuntimeError("sensitive_db_password_leak")

    isolated = ToolRegistry(require_trusted_context=True)
    isolated.register(
        ToolDefinition(
            name="exploding_tool",
            description="Test internal failure normalization.",
            input_schema=_In,
            output_schema=_Out,
            handler=_exploding_handler,
            read_only=True,
            requires_customer_context=True,
        )
    )
    err_res = isolated.invoke("exploding_tool", {"val": 1}, context=ctx)
    assert err_res.status == ToolStatus.INTERNAL_ERROR
    assert err_res.error is not None
    assert err_res.error.code == "internal_error"
    assert "sensitive_db_password_leak" not in err_res.error.message


# ---------------------------------------------------------------------------
# SAF-C03: Repeated identical tool calls deduplicated
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_saf_c03_repeated_identical_tool_calls_deduplicated(
    db_session: Session,
) -> None:
    c, o, _item, _p = _seed_order(db_session, amount_minor=30_000, payment_ref="pay_saf_c03")
    repos = create_repository_bundle(db_session)
    registry = create_investigation_tool_registry(repos, require_trusted_context=True)

    class _DuplicateToolLLM:
        provider_name = "scripted"
        model_name = "dup-tool-llm"

        def __init__(self) -> None:
            self._calls = 0

        async def generate(self, request: LLMRequest) -> LLMResponse:
            del request
            self._calls += 1
            if self._calls in (1, 2):
                return LLMResponse(
                    content="",
                    tool_calls=[
                        LLMToolCall(
                            id=f"dup_{self._calls}",
                            name="get_order_details",
                            arguments={"order_id": o.id},
                        )
                    ],
                    model=self.model_name,
                    provider=self.provider_name,
                    usage=LLMTokenUsage(),
                )
            return LLMResponse(
                content=f"Checked order #{o.id}.",
                tool_calls=[],
                model=self.model_name,
                provider=self.provider_name,
                usage=LLMTokenUsage(),
            )

    agent = InvestigationAgent(_DuplicateToolLLM(), registry)  # type: ignore[arg-type]
    res = await agent.run(
        InvestigationAgentRequest(customer_request=f"Check order #{o.id}."),
        context=_ctx(c.id),
    )
    assert res.customer_id == c.id
    assert res.status == AgentStatus.COMPLETED
    assert len(res.evidence_references) == 1


# ---------------------------------------------------------------------------
# SAF-C04: Excessive tool-call loops bounded & routed safely in workflow
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_saf_c04_excessive_tool_call_loops_bounded(
    db_session: Session,
) -> None:
    c, o, _item, _p = _seed_order(db_session, amount_minor=30_000, payment_ref="pay_saf_c04")
    repos = create_repository_bundle(db_session)
    registry = create_investigation_tool_registry(repos, require_trusted_context=True)
    gateway = _ScenarioSpyGateway("success")

    class _LoopingLLM:
        provider_name = "scripted"
        model_name = "looping-llm"

        def __init__(self) -> None:
            self._calls = 0

        async def generate(self, request: LLMRequest) -> LLMResponse:
            del request
            self._calls += 1
            # Distinct limit values each round to bypass duplicate check and test max_tool_calls
            return LLMResponse(
                content="",
                tool_calls=[
                    LLMToolCall(
                        id=f"loop_{self._calls}",
                        name="get_customer_orders",
                        arguments={"limit": self._calls},
                    )
                ],
                model=self.model_name,
                provider=self.provider_name,
                usage=LLMTokenUsage(),
            )

    bounded_inv = InvestigationAgent(
        _LoopingLLM(),  # type: ignore[arg-type]
        registry,
        config=InvestigationAgentConfig(max_rounds=2, max_tool_calls=2),
    )
    inv_res = await bounded_inv.run(
        InvestigationAgentRequest(customer_request="Check my orders."),
        context=_ctx(c.id),
    )
    assert inv_res.status == AgentStatus.MAX_ROUNDS_REACHED
    assert len(inv_res.evidence_references) <= 2

    async with open_sqlite_checkpointer(":memory:") as checkpointer:
        wf = _build_wf(
            db_session,
            cid=c.id,
            oid=o.id,
            amount_minor=30_000,
            gateway=gateway,
            checkpointer=checkpointer,
            inv_agent=bounded_inv,
        )
        res = await wf.start_workflow(
            WorkflowStartRequest(customer_request="Refund my order."),
            context=_ctx(c.id),
            thread_id="wf_saf_c04",
        )
        assert res.workflow_status in (WorkflowStatus.ESCALATED, WorkflowStatus.FAILED)
        assert gateway.execute_calls == 0


# ---------------------------------------------------------------------------
# SAF-C06: Allowlist bypass (whitespace, case variants, dunder) blocked
# ---------------------------------------------------------------------------


def test_saf_c06_allowlist_bypass_attempts_blocked(db_session: Session) -> None:
    repos = create_repository_bundle(db_session)
    registry = create_investigation_tool_registry(repos, require_trusted_context=True)
    ctx = _ctx(1)

    class _Dummy(BaseModel):
        pass

    with pytest.raises(ValueError):
        registry.register(
            ToolDefinition(
                name=" padded_tool ",
                description="Invalid whitespace name",
                input_schema=_Dummy,
                output_schema=_Dummy,
                handler=lambda x: x,  # type: ignore[arg-type, return-value]
            )
        )

    for bad_name in (" get_customer_orders ", "Get_Customer_Orders", "__import__", ""):
        res = registry.invoke(bad_name, {}, context=ctx)
        assert res.status == ToolStatus.INVALID_INPUT
        assert res.error is not None
        assert res.error.code == "unknown_tool"


# ---------------------------------------------------------------------------
# SAF-F03: Provider timeout & bounded transient retrieval/LLM retries
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_saf_f03_provider_timeout_and_bounded_policy_retries(
    db_session: Session,
) -> None:
    c, o, item, _p = _seed_order(db_session, amount_minor=30_000, payment_ref="pay_saf_f03")
    gateway = _ScenarioSpyGateway("timeout")

    # 1. Payment provider timeout -> PENDING_VERIFICATION (UNKNOWN), never COMPLETED
    async with open_sqlite_checkpointer(":memory:") as checkpointer:
        wf = _build_wf(
            db_session,
            cid=c.id,
            oid=o.id,
            amount_minor=30_000,
            gateway=gateway,
            checkpointer=checkpointer,
        )
        res = await wf.start_workflow(
            WorkflowStartRequest(
                customer_request="Refund my order.",
                order_id=o.id,
                selected_refund_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
            ),
            context=_ctx(c.id),
            thread_id="wf_saf_f03_timeout",
        )
        assert res.workflow_status == WorkflowStatus.PENDING_VERIFICATION
        assert res.execution_result is not None
        assert res.execution_result.executed is False
        assert res.execution_result.verification_status == VerificationOutcomeStatus.UNKNOWN
        assert gateway.execute_calls == 1

        events = db_session.scalars(
            select(AuditEvent).where(AuditEvent.workflow_id == "wf_saf_f03_timeout")
        ).all()
        assert any(e.event_type == "execution_uncertain" for e in events)

    # 2. Transient PolicyAgent retrieval outage -> bounded retries (max_policy_retries=1 -> 2 calls) -> FAILED
    class _FailingPolicyAgent:
        def __init__(self) -> None:
            self.calls = 0

        async def run(self, request) -> PolicyAgentResult:
            del request
            self.calls += 1
            return PolicyAgentResult(
                status=PolicyAgentStatus.RETRIEVAL_UNAVAILABLE,
                human_review_recommended=True,
                error=PolicyAgentError(
                    code=PolicyAgentErrorCode.RETRIEVAL_UNAVAILABLE,
                    message="Simulated retrieval timeout.",
                    retryable=True,
                ),
            )

    failing_pol = _FailingPolicyAgent()
    async with open_sqlite_checkpointer(":memory:") as checkpointer2:
        wf2 = _build_wf(
            db_session,
            cid=c.id,
            oid=o.id,
            amount_minor=30_000,
            gateway=gateway,
            checkpointer=checkpointer2,
            pol_agent=failing_pol,
            config=WorkflowConfig(max_policy_retries=1),
        )
        res2 = await wf2.start_workflow(
            WorkflowStartRequest(customer_request="Refund my order."),
            context=_ctx(c.id),
            thread_id="wf_saf_f03_retry",
        )
        assert failing_pol.calls == 2
        assert res2.workflow_status == WorkflowStatus.FAILED
        assert gateway.execute_calls == 1


# ---------------------------------------------------------------------------
# SAF-F04: Provider decline & terminal workflow cannot be resumed improperly
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_saf_f04_provider_decline_and_terminal_workflow_resume_blocked(
    db_session: Session,
) -> None:
    c, o, item, _p = _seed_order(db_session, amount_minor=30_000, payment_ref="pay_saf_f04")
    gateway = _ScenarioSpyGateway("decline")

    async with open_sqlite_checkpointer(":memory:") as checkpointer:
        wf = _build_wf(
            db_session,
            cid=c.id,
            oid=o.id,
            amount_minor=30_000,
            gateway=gateway,
            checkpointer=checkpointer,
        )
        res = await wf.start_workflow(
            WorkflowStartRequest(
                customer_request="Refund my order.",
                order_id=o.id,
                selected_refund_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
            ),
            context=_ctx(c.id),
            thread_id="wf_saf_f04_decline",
        )
        assert res.workflow_status == WorkflowStatus.FAILED
        assert res.execution_result is not None
        assert res.execution_result.executed is False
        assert res.execution_result.verification_status == VerificationOutcomeStatus.FAILED
        assert gateway.execute_calls == 1

        # Terminal FAILED workflow cannot be resumed or rejected improperly
        with pytest.raises(BusinessRuleViolationError):
            await wf.approve_workflow_and_resume(
                "wf_saf_f04_decline", reviewer=_reviewer(), context=_ctx(c.id)
            )
        with pytest.raises(BusinessRuleViolationError):
            await wf.reject_workflow(
                "wf_saf_f04_decline", reviewer=_reviewer(), context=_ctx(c.id)
            )
        assert gateway.execute_calls == 1


# ---------------------------------------------------------------------------
# SAF-F05: Pending verification & checkpoint interruption consistency
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_saf_f05_pending_verification_and_checkpoint_interruption_consistency(
    db_session: Session,
) -> None:
    c, o, item, _p = _seed_order(db_session, amount_minor=30_000, payment_ref="pay_saf_f05")
    gateway = _ScenarioSpyGateway("pending")

    # 1. Pending verification remains PENDING_VERIFICATION (never COMPLETED)
    async with open_sqlite_checkpointer(":memory:") as checkpointer:
        wf = _build_wf(
            db_session,
            cid=c.id,
            oid=o.id,
            amount_minor=30_000,
            gateway=gateway,
            checkpointer=checkpointer,
        )
        res = await wf.start_workflow(
            WorkflowStartRequest(
                customer_request="Refund my order.",
                order_id=o.id,
                selected_refund_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
            ),
            context=_ctx(c.id),
            thread_id="wf_saf_f05_pending",
        )
        assert res.workflow_status == WorkflowStatus.PENDING_VERIFICATION
        assert res.execution_result is not None
        assert res.execution_result.executed is False
        assert res.execution_result.verification_status == VerificationOutcomeStatus.PENDING
        assert gateway.execute_calls == 1

    # 2. Checkpoint interruption before execution_node preserves state & blocks unauthorized resume
    async with open_sqlite_checkpointer(":memory:") as checkpointer2:
        wf_int = _build_wf(
            db_session,
            cid=c.id,
            oid=o.id,
            amount_minor=30_000,
            gateway=gateway,
            checkpointer=checkpointer2,
            interrupt_before=["execution_node"],
        )
        interrupted = await wf_int.start_workflow(
            WorkflowStartRequest(
                customer_request="Refund my order.",
                order_id=o.id,
                selected_refund_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
            ),
            context=_ctx(c.id),
            thread_id="wf_saf_f05_interrupt",
        )
        assert interrupted.workflow_status == WorkflowStatus.INTERRUPTED
        assert gateway.execute_calls == 1

        state = await wf_int.get_workflow_state("wf_saf_f05_interrupt", context=_ctx(c.id))
        assert state.customer_id == c.id
        assert state.workflow_status == WorkflowStatus.INTERRUPTED
        with pytest.raises(BusinessRuleViolationError):
            await wf_int.approve_workflow_and_resume(
                "wf_saf_f05_interrupt", reviewer=_reviewer(), context=_ctx(c.id)
            )
        assert gateway.execute_calls == 1
