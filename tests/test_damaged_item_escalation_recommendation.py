from __future__ import annotations

from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agents.investigation_agent import InvestigationAgent
from app.agents.policy_agent import PolicyAgent
from app.agents.policy_agent_schemas import (
    PolicyAgentResult,
    PolicyAgentStatus,
    PolicyAssessment,
    PolicyCitation,
    PolicyEligibilityInterpretation,
)
from app.agents.resolution_agent import ResolutionAgent, _LLMResolutionPayload
from app.agents.resolution_agent_schemas import (
    ResolutionAgentRequest,
    ResolutionErrorCode,
    ResolutionStatus,
)
from app.agents.schemas import (
    AgentStatus,
    InvestigationAgentResult,
    ToolInvocationAudit,
)
from app.db.models import (
    ApprovalRequest,
    AuditEvent,
    Base,
    Customer,
    EscalationCase,
    Order,
    OrderItem,
    OrderStatus,
    Payment,
    PaymentStatus,
)
from app.db.models.enums import ResolutionType
from app.db.session import SessionLocal, engine
from app.integrations import (
    MockPaymentProvider,
    MockShippingProvider,
    PaymentIntegrationGateway,
    ShippingIntegrationGateway,
)
from app.llm.exceptions import LLMStructuredOutputError, LLMTimeoutError
from app.llm.schemas import LLMTokenUsage, StructuredOutputResult
from app.repositories.workflow_reference_repository import WorkflowReferenceRepository
from app.services.audit_service import AuditService
from app.services.dependencies import create_repository_bundle
from app.services.escalation_service import EscalationService
from app.services.human_approval_service import HumanApprovalService
from app.services.refund_calculation_service import RefundCalculationService
from app.services.risk_assessment_service import RiskAssessmentService
from app.services.safe_execution_service import SafeExecutionService
from app.tools import ToolStatus, create_trusted_customer_context
from app.workflows import (
    SupportWorkflowService,
    WorkflowConfig,
    WorkflowRoute,
    WorkflowStage,
    WorkflowStartRequest,
    WorkflowStatus,
)
from app.workflows.graph import route_after_resolution
from app.workflows.service import open_sqlite_checkpointer


@pytest.fixture(scope="module", autouse=True)
def ensure_tables() -> None:
    Base.metadata.create_all(bind=engine, checkfirst=True)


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


class _RecordingLLM:
    def __init__(self, outcome: Any) -> None:
        self._outcome = outcome
        self.calls = 0
        self.prompts: list[str] = []

    async def generate(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("generate() should not be called directly")

    async def generate_structured(
        self,
        messages: list[Any],
        schema: Any,
        *,
        config: Any = None,
        max_retries: int | None = None,
    ) -> StructuredOutputResult[Any]:
        self.calls += 1
        self.prompts.append("\n".join(str(m.content) for m in messages))
        if isinstance(self._outcome, Exception):
            raise self._outcome
        return StructuredOutputResult(
            parsed=self._outcome,
            raw_content="{}",
            attempts=1,
            model="qwen2.5:3b",
            provider="ollama",
            usage=LLMTokenUsage(),
        )


def _ctx(customer_id: int):
    return create_trusted_customer_context(
        customer_id, auth_source="test", authenticated=True
    )


def _ret_citation() -> PolicyCitation:
    return PolicyCitation(
        policy_id="POL-RET-001",
        policy_title="Standard Electronics Return Policy",
        policy_version="1.0.0",
        chunk_id=545,
        section="3. Exceptions",
        supporting_text=(
            "Return requests submitted outside the 30-day window or involving special "
            "circumstances require human supervisor review and are never auto-approved."
        ),
        source_path="data/policies/return_policy.md",
    )


def _ref_citation() -> PolicyCitation:
    return PolicyCitation(
        policy_id="POL-REF-001",
        policy_title="Payment Verification and Refund Calculation Policy",
        policy_version="1.0.0",
        chunk_id=542,
        section="3. Allocation & Approval",
        supporting_text=(
            "All refund proposals require explicit human approval before external payment execution."
        ),
        source_path="data/policies/refund_policy.md",
    )


def _dmg_citation() -> PolicyCitation:
    return PolicyCitation(
        policy_id="POL-DMG-001",
        policy_title="Damaged or Defective on Arrival Product Policy",
        policy_version="1.0.0",
        chunk_id=536,
        section="1. Reporting Transit Damage",
        supporting_text=(
            "Customers receiving physically damaged or dead-on-arrival electronics within the "
            "30-day return window should open a `damaged_item` support ticket referencing the affected order."
        ),
        source_path="data/policies/damaged_product_policy.md",
    )


def _make_investigation(
    customer_id: int,
    order_id: int,
    customer_request: str,
    *,
    verified_facts: list[str] | None = None,
) -> InvestigationAgentResult:
    facts = (
        verified_facts
        if verified_facts is not None
        else [
            f"Order #{order_id}: status=delivered, delivered_at=2026-12-01.",
            f"Payment for order #{order_id}: status=refunded, remaining_refundable_minor=0.",
        ]
    )
    return InvestigationAgentResult(
        customer_id=customer_id,
        original_request=customer_request,
        status=AgentStatus.COMPLETED,
        investigation_summary=f"Verified order #{order_id} and payment records.",
        verified_facts=facts,
        tools_invoked=["investigate_customer"],
        evidence_references=[
            ToolInvocationAudit(
                round_number=1,
                tool_name="investigate_customer",
                arguments={"customer_id": customer_id, "order_id": order_id},
                status=ToolStatus.SUCCESS,
                summary="Succeeded (2 verified fact(s)).",
            )
        ],
        customer_facing_response=f"I checked order #{order_id}.",
    )


def _make_damaged_undetermined_policy(
    *,
    include_dmg_assessment: bool = True,
    include_dmg_citation: bool = True,
    dmg_interpretation: PolicyEligibilityInterpretation = PolicyEligibilityInterpretation.UNDETERMINED,
    include_zero_balance: bool = True,
    conflicting_evidence: list[str] | None = None,
    status: PolicyAgentStatus = PolicyAgentStatus.UNDETERMINED,
) -> PolicyAgentResult:
    ret_cit = _ret_citation()
    ref_cit = _ref_citation()
    dmg_cit = _dmg_citation()

    assessments: list[PolicyAssessment] = [
        PolicyAssessment(
            policy_id="POL-RET-001",
            applicable=True,
            relevant_conditions=["Special circumstances require human supervisor review"],
            supporting_evidence=["Within 30-day window"],
            contradicting_evidence=[],
            eligibility_interpretation=PolicyEligibilityInterpretation.UNDETERMINED,
            explanation=(
                "Customer request mentions potential special circumstances (damaged). "
                "Under POL-RET-001 Section 3 (Exceptions), supervisor review is required."
            ),
            citations=[ret_cit],
        )
    ]
    supporting: list[PolicyCitation] = [ret_cit]

    if include_zero_balance:
        assessments.append(
            PolicyAssessment(
                policy_id="POL-REF-001",
                applicable=True,
                relevant_conditions=["Refund must not exceed remaining refundable balance"],
                supporting_evidence=[],
                contradicting_evidence=[
                    "Order has zero remaining refundable balance across captured or partially refunded payments."
                ],
                eligibility_interpretation=PolicyEligibilityInterpretation.INELIGIBLE,
                explanation=(
                    "Order has zero remaining refundable balance across captured or partially refunded payments."
                ),
                citations=[ref_cit],
            )
        )
        supporting.append(ref_cit)

    if include_dmg_assessment:
        assessments.append(
            PolicyAssessment(
                policy_id="POL-DMG-001",
                applicable=True,
                relevant_conditions=[
                    "Damaged or dead-on-arrival items require damaged_item review and inspection/human approval"
                ],
                supporting_evidence=["Request cites damaged product."],
                contradicting_evidence=[],
                eligibility_interpretation=dmg_interpretation,
                explanation=(
                    "Under POL-DMG-001, damaged-item claims require inspection verification "
                    "or human supervisor approval and cannot be auto-approved."
                ),
                citations=[dmg_cit] if include_dmg_citation else [],
            )
        )
    if include_dmg_citation:
        supporting.append(dmg_cit)

    return PolicyAgentResult(
        status=status,
        assessments=assessments,
        supporting_citations=supporting,
        missing_information=[
            "Human supervisor review required under Section 3 for special circumstances."
        ],
        conflicting_evidence=list(conflicting_evidence or []),
        uncertainty_explanation=(
            "Customer request mentions potential special circumstances (damaged). "
            "Under POL-RET-001 Section 3 (Exceptions), requests involving special circumstances "
            "require human supervisor review and are never auto-approved or auto-rejected."
        ),
        human_review_recommended=True,
    )


@pytest.mark.anyio
@pytest.mark.parametrize("llm_includes_zero_balance", [False, True])
async def test_verified_damaged_item_undetermined_invokes_llm_and_preserves_zero_balance(
    llm_includes_zero_balance: bool,
) -> None:
    req_text = "My order #12975 arrived damaged and I want a refund."
    inv = _make_investigation(19, 12975, req_text)
    pol = _make_damaged_undetermined_policy(include_zero_balance=True)

    base_explanation = (
        "Under POL-DMG-001, open a damaged_item support ticket for order #12975 and "
        "route to supervisor review under POL-RET-001 Section 3."
    )
    if llm_includes_zero_balance:
        base_explanation += (
            " Note that order #12975 has zero remaining refundable balance under POL-REF-001."
        )

    llm = _RecordingLLM(
        _LLMResolutionPayload(
            resolution_type=ResolutionType.ESCALATION,
            proposed_action="Open a damaged_item support ticket for order #12975 and escalate for supervisor review.",
            explanation=base_explanation,
            supporting_facts=[inv.verified_facts[0], inv.verified_facts[1]],
            citation_chunk_ids=[536, 545, 542],
            required_conditions=["Inspection verification required under POL-DMG-001."],
            missing_information=[],
            human_review_recommended=False,  # Agent must override to True
            rejection_or_escalation_reason="Damaged item requires damaged_item ticket and supervisor review.",
        )
    )
    agent = ResolutionAgent(llm)
    res = await agent.run(
        ResolutionAgentRequest(
            customer_request=req_text,
            investigation_result=inv,
            policy_result=pol,
            order_id=12975,
        ),
        context=_ctx(19),
    )

    assert llm.calls == 1
    assert "PERMITTED RESOLUTION TYPES: escalation" in llm.prompts[0]
    assert "damaged_item" in llm.prompts[0]
    assert "zero remaining refundable balance" in llm.prompts[0].lower()

    assert res.status == ResolutionStatus.REQUIRES_HUMAN_REVIEW
    assert res.error is None
    assert res.human_review_recommended is True
    assert res.audit_metadata["path"] == "damaged_item_escalation"
    assert res.proposal is not None
    assert res.proposal.resolution_type == ResolutionType.ESCALATION
    assert res.proposal.approved is False
    assert res.proposal.executed is False
    assert res.proposal.estimated_refund_minor is None
    assert res.proposal.currency is None
    assert res.proposal.human_review_recommended is True
    assert "damaged_item" in res.proposal.proposed_action
    assert "zero remaining refundable balance" in res.proposal.explanation.lower()
    assert res.proposal.explanation.lower().count("zero remaining refundable balance") == 1
    assert {c.policy_id for c in res.proposal.supporting_citations} == {
        "POL-DMG-001",
        "POL-RET-001",
        "POL-REF-001",
    }
    assert any(
        "supervisor review" in cond.lower() for cond in res.proposal.required_conditions
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    "case_name,inv_facts,policy_kwargs,req_text",
    [
        (
            "missing_dmg_assessment",
            None,
            {"include_dmg_assessment": False, "include_dmg_citation": True},
            "My order #12975 arrived damaged.",
        ),
        (
            "missing_dmg_citation",
            None,
            {"include_dmg_assessment": True, "include_dmg_citation": False},
            "My order #12975 arrived damaged.",
        ),
        (
            "empty_verified_facts",
            [],
            {},
            "My order #12975 arrived damaged.",
        ),
        (
            "conflicting_evidence",
            None,
            {"conflicting_evidence": ["Conflicting policy versions detected."]},
            "My order #12975 arrived damaged.",
        ),
        (
            "contradictory_dmg_eligible",
            None,
            {"dmg_interpretation": PolicyEligibilityInterpretation.ELIGIBLE},
            "My order #12975 arrived damaged.",
        ),
        (
            "cross_order_mismatch",
            None,
            {},
            "My order #99999 arrived damaged.",
        ),
        (
            "no_relevant_evidence",
            None,
            {"status": PolicyAgentStatus.NO_RELEVANT_EVIDENCE},
            "My order #12975 arrived damaged.",
        ),
    ],
)
async def test_missing_or_contradictory_evidence_fails_closed_without_llm(
    case_name: str,
    inv_facts: list[str] | None,
    policy_kwargs: dict[str, Any],
    req_text: str,
) -> None:
    inv = _make_investigation(19, 12975, req_text, verified_facts=inv_facts)
    pol = _make_damaged_undetermined_policy(**policy_kwargs)
    llm = _RecordingLLM(None)
    agent = ResolutionAgent(llm)

    res = await agent.run(
        ResolutionAgentRequest(
            customer_request=req_text,
            investigation_result=inv,
            policy_result=pol,
            order_id=12975,
        ),
        context=_ctx(19),
    )

    assert res.status == ResolutionStatus.UNDETERMINED, case_name
    assert res.proposal is None, case_name
    assert res.human_review_recommended is True, case_name
    assert res.error is not None and res.error.code == ResolutionErrorCode.INSUFFICIENT_EVIDENCE
    assert llm.calls == 0, case_name


@pytest.mark.anyio
@pytest.mark.parametrize(
    "outcome,expected_code",
    [
        (
            _LLMResolutionPayload(
                resolution_type=ResolutionType.REFUND,
                proposed_action="Refund order #12975.",
                explanation="Customer asked for a refund.",
                supporting_facts=["Order #12975: status=delivered, delivered_at=2026-12-01."],
                citation_chunk_ids=[536],
            ),
            ResolutionErrorCode.UNSUPPORTED_RESOLUTION,
        ),
        (
            _LLMResolutionPayload(
                resolution_type=ResolutionType.REPLACEMENT,
                proposed_action="Replace order #12975.",
                explanation="Customer asked for a replacement.",
                supporting_facts=["Order #12975: status=delivered, delivered_at=2026-12-01."],
                citation_chunk_ids=[536],
            ),
            ResolutionErrorCode.UNSUPPORTED_RESOLUTION,
        ),
        (
            _LLMResolutionPayload(
                resolution_type=ResolutionType.ESCALATION,
                proposed_action="Open damaged_item ticket.",
                explanation="Escalated.",
                supporting_facts=["Invented fact not in investigation."],
                citation_chunk_ids=[536],
            ),
            ResolutionErrorCode.INVALID_FACT,
        ),
        (
            _LLMResolutionPayload(
                resolution_type=ResolutionType.ESCALATION,
                proposed_action="Open damaged_item ticket.",
                explanation="Escalated.",
                supporting_facts=[],
                citation_chunk_ids=[536],
            ),
            ResolutionErrorCode.INVALID_FACT,
        ),
        (
            _LLMResolutionPayload(
                resolution_type=ResolutionType.ESCALATION,
                proposed_action="Open damaged_item ticket.",
                explanation="Escalated.",
                supporting_facts=["Order #12975: status=delivered, delivered_at=2026-12-01."],
                citation_chunk_ids=[9999],
            ),
            ResolutionErrorCode.INVALID_CITATION,
        ),
        (
            _LLMResolutionPayload(
                resolution_type=ResolutionType.ESCALATION,
                proposed_action="Open damaged_item ticket.",
                explanation="Escalated.",
                supporting_facts=["Order #12975: status=delivered, delivered_at=2026-12-01."],
                citation_chunk_ids=[545],  # Omits POL-DMG-001 (536)
            ),
            ResolutionErrorCode.INVALID_CITATION,
        ),
        (
            LLMTimeoutError("Provider timeout"),
            ResolutionErrorCode.PROVIDER_UNAVAILABLE,
        ),
        (
            LLMStructuredOutputError("Invalid JSON"),
            ResolutionErrorCode.MALFORMED_STRUCTURED_OUTPUT,
        ),
    ],
)
async def test_damaged_item_llm_invalid_outputs_and_errors_fail_closed(
    outcome: Any,
    expected_code: ResolutionErrorCode,
) -> None:
    req_text = "My order #12975 arrived damaged and I want a refund."
    inv = _make_investigation(19, 12975, req_text)
    pol = _make_damaged_undetermined_policy()
    llm = _RecordingLLM(outcome)
    agent = ResolutionAgent(llm)

    res = await agent.run(
        ResolutionAgentRequest(
            customer_request=req_text,
            investigation_result=inv,
            policy_result=pol,
            order_id=12975,
        ),
        context=_ctx(19),
    )

    assert llm.calls == 1
    assert res.status == ResolutionStatus.UNDETERMINED
    assert res.proposal is None
    assert res.human_review_recommended is True
    assert res.error is not None
    assert res.error.code == expected_code


def test_route_after_resolution_always_routes_escalation_proposal_to_escalation_node() -> None:
    assert (
        route_after_resolution(
            {
                "workflow_status": WorkflowStatus.ESCALATED.value,
                "resolution_result": {
                    "status": ResolutionStatus.REQUIRES_HUMAN_REVIEW.value,
                    "proposal": {"resolution_type": ResolutionType.ESCALATION.value},
                },
            },
            enable_t8=True,
        )
        == WorkflowRoute.ESCALATE.value
    )
    assert (
        route_after_resolution(
            {
                "workflow_status": WorkflowStatus.RUNNING.value,
                "resolution_result": {
                    "status": ResolutionStatus.VALIDATED.value,
                    "proposal": {"resolution_type": ResolutionType.ESCALATION.value},
                },
            },
            enable_t8=True,
        )
        == WorkflowRoute.ESCALATE.value
    )
    for res_type in (
        ResolutionType.REFUND,
        ResolutionType.REPLACEMENT,
        ResolutionType.NO_ACTION,
        ResolutionType.REQUEST_INFORMATION,
    ):
        assert (
            route_after_resolution(
                {
                    "workflow_status": WorkflowStatus.RUNNING.value,
                    "resolution_result": {
                        "status": ResolutionStatus.VALIDATED.value,
                        "proposal": {"resolution_type": res_type.value},
                    },
                },
                enable_t8=True,
            )
            == WorkflowRoute.RISK_ASSESSMENT.value
        )


@pytest.mark.anyio
async def test_damaged_item_escalation_end_to_end_persists_recommendation_without_execution(
    db_session: Session,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cust = Customer(
        name="Dmg Test",
        email=f"dmg.{datetime.now(UTC).timestamp()}@example.com",
    )
    db_session.add(cust)
    db_session.flush()

    order = Order(
        customer_id=cust.id,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=150000,
        delivered_at=datetime.now(UTC) - timedelta(days=5),
    )
    db_session.add(order)
    db_session.flush()

    item = OrderItem(
        order_id=order.id,
        product_id="SKU-DMG-1",
        product_name="USB Hub",
        quantity=1,
        unit_price_minor=150000,
    )
    payment = Payment(
        order_id=order.id,
        amount_minor=150000,
        refunded_amount_minor=150000,
        currency="INR",
        status=PaymentStatus.REFUNDED,
        provider_reference="pay_dmg_refunded_1",
    )
    db_session.add_all([item, payment])
    db_session.flush()

    req_text = f"My order #{order.id} arrived damaged and I want a refund."
    inv_result = _make_investigation(cust.id, order.id, req_text)
    pol_result = _make_damaged_undetermined_policy(include_zero_balance=True)

    llm = _RecordingLLM(
        _LLMResolutionPayload(
            resolution_type=ResolutionType.ESCALATION,
            proposed_action=(
                f"Open a damaged_item support ticket for order #{order.id} "
                "and escalate for supervisor review."
            ),
            explanation=(
                "Under POL-DMG-001, transit damage requires a damaged_item ticket and inspection "
                "verification. Under POL-RET-001 Section 3, supervisor review is required."
            ),
            supporting_facts=list(inv_result.verified_facts),
            citation_chunk_ids=[536, 545, 542],
            required_conditions=["Human supervisor review required before any exception decision."],
            missing_information=[],
            human_review_recommended=True,
            rejection_or_escalation_reason=(
                "Damaged item claim requires damaged_item ticket and human supervisor review."
            ),
        )
    )

    class _StubInv(InvestigationAgent):
        def __init__(self) -> None:
            pass

        async def run(self, request: Any, *, context: Any = None) -> InvestigationAgentResult:
            return inv_result

    class _StubPol(PolicyAgent):
        def __init__(self) -> None:
            pass

        async def run(self, request: Any, **_kwargs: Any) -> PolicyAgentResult:
            return pol_result

    called_payment = False
    called_exec_service = False
    called_issue_auth = False

    gateway = PaymentIntegrationGateway(MockPaymentProvider())
    orig_gateway_refund = gateway.execute_authorized_refund

    def _spy_gateway(*args: Any, **kwargs: Any) -> Any:
        nonlocal called_payment
        called_payment = True
        return orig_gateway_refund(*args, **kwargs)

    gateway.execute_authorized_refund = _spy_gateway  # type: ignore[method-assign]

    import app.workflows.nodes as nodes_mod

    orig_issue_auth = nodes_mod.issue_execution_authorization

    def _spy_issue_auth(*args: Any, **kwargs: Any) -> Any:
        nonlocal called_issue_auth
        called_issue_auth = True
        return orig_issue_auth(*args, **kwargs)

    monkeypatch.setattr(nodes_mod, "issue_execution_authorization", _spy_issue_auth)

    repos = create_repository_bundle(db_session)
    audit_svc = AuditService(db_session)
    approval_svc = HumanApprovalService(db_session, audit_service=audit_svc)
    refund_svc = RefundCalculationService(repos)
    exec_svc = SafeExecutionService(
        payment_gateway=gateway,
        shipping_gateway=ShippingIntegrationGateway(MockShippingProvider()),
        refund_service=refund_svc,
        audit_service=audit_svc,
    )
    orig_exec = exec_svc.execute_refund

    def _spy_exec(*args: Any, **kwargs: Any) -> Any:
        nonlocal called_exec_service
        called_exec_service = True
        return orig_exec(*args, **kwargs)

    exec_svc.execute_refund = _spy_exec  # type: ignore[method-assign]

    esc_svc = EscalationService(db_session, audit_service=audit_svc)
    wf_ref_repo = WorkflowReferenceRepository(db_session)
    res_agent = ResolutionAgent(llm)

    db_path = tmp_path / "damaged_item_escalation.db"
    async with open_sqlite_checkpointer(db_path) as saver:
        svc = SupportWorkflowService(
            investigation_agent=_StubInv(),
            policy_agent=_StubPol(),
            resolution_agent=res_agent,
            checkpointer=saver,
            config=WorkflowConfig(),
            risk_service=RiskAssessmentService(),
            approval_service=approval_svc,
            execution_service=exec_svc,
            audit_service=audit_svc,
            escalation_service=esc_svc,
            workflow_ref_repo=wf_ref_repo,
        )
        out = await svc.start_workflow(
            WorkflowStartRequest(
                customer_request=req_text,
                order_id=order.id,
                selected_refund_items=[{"order_item_id": item.id, "quantity": 1}],
            ),
            context=_ctx(cust.id),
        )

        assert llm.calls == 1
        assert out.workflow_status == WorkflowStatus.ESCALATED
        assert out.current_stage == WorkflowStage.ESCALATION
        assert out.node_sequence == [
            "investigation_node",
            "policy_node",
            "resolution_node",
            "escalation_node",
        ]
        assert out.resolution_result is not None
        assert out.resolution_result.status == ResolutionStatus.REQUIRES_HUMAN_REVIEW
        assert out.resolution_result.proposal is not None
        assert out.resolution_result.proposal.resolution_type == ResolutionType.ESCALATION
        assert out.resolution_result.proposal.approved is False
        assert out.resolution_result.proposal.executed is False
        assert out.resolution_result.proposal.estimated_refund_minor is None
        assert out.resolution_result.proposal.currency is None
        assert out.resolution_result.proposal.human_review_recommended is True
        assert (
            "zero remaining refundable balance"
            in out.resolution_result.proposal.explanation.lower()
        )
        assert {c.policy_id for c in out.resolution_result.proposal.supporting_citations} == {
            "POL-DMG-001",
            "POL-RET-001",
            "POL-REF-001",
        }

        # Reload from SQLite checkpoint in a fresh read
        reloaded = await svc.get_workflow_state(out.thread_id, context=_ctx(cust.id))
        assert reloaded.workflow_status == WorkflowStatus.ESCALATED
        assert reloaded.resolution_result is not None
        assert reloaded.resolution_result.proposal is not None
        assert reloaded.resolution_result.proposal.resolution_type == ResolutionType.ESCALATION
        assert reloaded.resolution_result.proposal.approved is False
        assert reloaded.resolution_result.proposal.executed is False
        assert reloaded.resolution_result.proposal.estimated_refund_minor is None
        assert (
            reloaded.resolution_result.proposal.proposed_action
            == out.resolution_result.proposal.proposed_action
        )
        assert (
            "zero remaining refundable balance"
            in reloaded.resolution_result.proposal.explanation.lower()
        )

    assert called_payment is False
    assert called_exec_service is False
    assert called_issue_auth is False

    esc_cases = db_session.scalars(
        select(EscalationCase).where(EscalationCase.workflow_id == out.thread_id)
    ).all()
    assert len(esc_cases) == 1
    assert set(esc_cases[0].policy_references_json) == {
        "POL-DMG-001",
        "POL-REF-001",
        "POL-RET-001",
    }

    approvals = db_session.scalars(
        select(ApprovalRequest).where(ApprovalRequest.workflow_id == out.thread_id)
    ).all()
    assert approvals == []

    audits = db_session.scalars(
        select(AuditEvent).where(AuditEvent.workflow_id == out.thread_id)
    ).all()
    assert any(a.event_type == "workflow_escalated" for a in audits)
    assert not any(
        "execution" in a.event_type or "approval" in a.event_type for a in audits
    )


def test_policy_infer_categories_appends_damaged_product_when_damage_reported() -> None:
    from app.agents.policy_agent_schemas import PolicyAgentRequest
    from app.db.models.enums import PolicyCategory

    req_damaged = PolicyAgentRequest(
        customer_request=(
            "I received my product in a damaged condition during transit. "
            "Please arrange a return and refund if eligible."
        ),
        investigation_summary="Order delivered 5 days ago.",
        requested_categories=[PolicyCategory.RETURN, PolicyCategory.REFUND],
    )
    assert PolicyAgent._infer_categories(req_damaged, []) == [
        PolicyCategory.RETURN,
        PolicyCategory.REFUND,
        PolicyCategory.DAMAGED_PRODUCT,
    ]

    req_doa = PolicyAgentRequest(
        customer_request="Item arrived dead on arrival; please check refund options.",
        investigation_summary="Order delivered 5 days ago.",
        requested_categories=[PolicyCategory.RETURN, PolicyCategory.REFUND],
    )
    assert PolicyAgent._infer_categories(req_doa, []) == [
        PolicyCategory.RETURN,
        PolicyCategory.REFUND,
        PolicyCategory.DAMAGED_PRODUCT,
    ]

    req_already_included = PolicyAgentRequest(
        customer_request="Item arrived damaged.",
        investigation_summary="Order delivered 5 days ago.",
        requested_categories=[
            PolicyCategory.RETURN,
            PolicyCategory.REFUND,
            PolicyCategory.DAMAGED_PRODUCT,
        ],
    )
    assert PolicyAgent._infer_categories(req_already_included, []) == [
        PolicyCategory.RETURN,
        PolicyCategory.REFUND,
        PolicyCategory.DAMAGED_PRODUCT,
    ]

    req_normal = PolicyAgentRequest(
        customer_request="I changed my mind and want to return my order for a refund.",
        investigation_summary="Order delivered 5 days ago.",
        requested_categories=[PolicyCategory.RETURN, PolicyCategory.REFUND],
    )
    assert PolicyAgent._infer_categories(req_normal, []) == [
        PolicyCategory.RETURN,
        PolicyCategory.REFUND,
    ]


def test_evaluate_damaged_item_guard_reports_exact_first_failed_reason() -> None:
    req_text = "My order #12975 arrived damaged."
    inv = _make_investigation(19, 12975, req_text)

    ok_req = ResolutionAgentRequest(
        customer_request=req_text,
        investigation_result=inv,
        policy_result=_make_damaged_undetermined_policy(),
        order_id=12975,
    )
    assert ResolutionAgent._evaluate_damaged_item_escalation_evidence(ok_req, 12975) == (
        True,
        "ok",
    )

    no_dmg_cit = ResolutionAgentRequest(
        customer_request=req_text,
        investigation_result=inv,
        policy_result=_make_damaged_undetermined_policy(
            include_dmg_assessment=False, include_dmg_citation=False
        ),
        order_id=12975,
    )
    assert ResolutionAgent._evaluate_damaged_item_escalation_evidence(
        no_dmg_cit, 12975
    ) == (False, "missing_pol_dmg_001_citation")

    conflict_req = ResolutionAgentRequest(
        customer_request=req_text,
        investigation_result=inv,
        policy_result=_make_damaged_undetermined_policy(
            conflicting_evidence=["Conflicting policy guidance."]
        ),
        order_id=12975,
    )
    assert ResolutionAgent._evaluate_damaged_item_escalation_evidence(
        conflict_req, 12975
    ) == (False, "conflicting_evidence_present")


@pytest.mark.anyio
async def test_wf_001974_shape_return_refund_categories_still_retrieves_pol_dmg_and_invokes_resolution_llm(
    db_session: Session,
    tmp_path: Path,
) -> None:
    """Reproduce WF-001974: requested_policy_categories=['return', 'refund'] with damaged text."""
    from app.db.models.enums import PolicyCategory, PolicyStatus
    from app.schemas.policy import PolicyRetrievalStatus
    from app.tools import ToolDefinition, ToolRegistry
    from app.tools.schemas import (
        PolicyEvidenceItem,
        RetrievePolicyEvidenceInput,
        RetrievePolicyEvidenceOutput,
        ToolResult,
    )

    cust = Customer(
        name="WF1974 Repro",
        email=f"wf1974.{datetime.now(UTC).timestamp()}@example.com",
    )
    db_session.add(cust)
    db_session.flush()

    order = Order(
        customer_id=cust.id,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=150000,
        delivered_at=datetime.now(UTC) - timedelta(days=15),
    )
    db_session.add(order)
    db_session.flush()

    item = OrderItem(
        order_id=order.id,
        product_id="SKU-1974-1",
        product_name="Wireless Mouse",
        quantity=1,
        unit_price_minor=150000,
    )
    payment = Payment(
        order_id=order.id,
        amount_minor=150000,
        refunded_amount_minor=150000,
        currency="INR",
        status=PaymentStatus.REFUNDED,
        provider_reference="pay_1974_refunded",
    )
    db_session.add_all([item, payment])
    db_session.flush()

    req_text = (
        "I received my product in a damaged condition. The item appears to have been "
        "damaged during transit and is not usable in its current condition. Please arrange "
        "a return and refund if eligible. If the refund is not permitted under the "
        "applicable policy, please escalate the case for support inspection and supervisor review."
    )
    now = datetime.now(UTC)
    evidence_items = [
        PolicyEvidenceItem(
            chunk_id=545,
            document_id=1,
            policy_id="POL-RET-001",
            title="Standard Electronics Return Policy",
            category=PolicyCategory.RETURN,
            version="1.0.0",
            source_path="data/policies/return_policy.md",
            section="3. Exceptions",
            chunk_index=2,
            content=(
                "Return requests submitted outside the 30-day window or involving special "
                "circumstances require human supervisor review and are never auto-approved."
            ),
            cosine_distance=0.1,
            similarity_score=0.9,
            effective_from=now - timedelta(days=30),
            status=PolicyStatus.PUBLISHED,
        ),
        PolicyEvidenceItem(
            chunk_id=542,
            document_id=2,
            policy_id="POL-REF-001",
            title="Payment Verification and Refund Calculation Policy",
            category=PolicyCategory.REFUND,
            version="1.0.0",
            source_path="data/policies/refund_policy.md",
            section="3. Allocation & Approval",
            chunk_index=2,
            content=(
                "Refunds are allocated chronologically (FIFO) across verified captured payments. "
                "All refund proposals require explicit human approval before external payment execution."
            ),
            cosine_distance=0.1,
            similarity_score=0.9,
            effective_from=now - timedelta(days=30),
            status=PolicyStatus.PUBLISHED,
        ),
        PolicyEvidenceItem(
            chunk_id=536,
            document_id=3,
            policy_id="POL-DMG-001",
            title="Damaged or Defective on Arrival Product Policy",
            category=PolicyCategory.DAMAGED_PRODUCT,
            version="1.0.0",
            source_path="data/policies/damaged_product_policy.md",
            section="1. Reporting Transit Damage",
            chunk_index=0,
            content=(
                "Customers receiving physically damaged or dead-on-arrival electronics within the "
                "30-day return window should open a `damaged_item` support ticket referencing the "
                "affected order."
            ),
            cosine_distance=0.1,
            similarity_score=0.9,
            effective_from=now - timedelta(days=30),
            status=PolicyStatus.PUBLISHED,
        ),
    ]

    reg = ToolRegistry(require_trusted_context=False)

    def _retrieve_handler(payload: RetrievePolicyEvidenceInput) -> ToolResult[RetrievePolicyEvidenceOutput]:
        cat = payload.category
        matched = [ev for ev in evidence_items if cat is None or ev.category == cat]
        return ToolResult(
            tool_name="retrieve_policy_evidence",
            status=ToolStatus.SUCCESS,
            data=RetrievePolicyEvidenceOutput(
                query=payload.query,
                retrieved_at=now,
                retrieval_status=(
                    PolicyRetrievalStatus.EVIDENCE_FOUND
                    if matched
                    else PolicyRetrievalStatus.NO_RELEVANT_EVIDENCE
                ),
                evidence=matched,
                total_evidence_count=len(matched),
            ),
        )

    reg.register(
        ToolDefinition(
            name="retrieve_policy_evidence",
            description="stub",
            input_schema=RetrievePolicyEvidenceInput,
            output_schema=RetrievePolicyEvidenceOutput,
            handler=_retrieve_handler,
            read_only=True,
            requires_customer_context=False,
        )
    )

    inv_result = _make_investigation(cust.id, order.id, req_text)

    class _StubInv(InvestigationAgent):
        def __init__(self) -> None:
            pass

        async def run(self, request: Any, *, context: Any = None) -> InvestigationAgentResult:
            return inv_result

    class _ForbiddenPolLLM:
        async def generate(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("PolicyAgent must stay deterministic")

        async def generate_structured(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("PolicyAgent must stay deterministic")

    res_llm = _RecordingLLM(
        _LLMResolutionPayload(
            resolution_type=ResolutionType.ESCALATION,
            proposed_action=(
                f"Open a damaged_item inspection ticket for order #{order.id} "
                "and escalate for supervisor review."
            ),
            explanation=(
                "Under POL-DMG-001 and POL-RET-001 Section 3, transit damage requires "
                "inspection and supervisor review."
            ),
            supporting_facts=list(inv_result.verified_facts),
            citation_chunk_ids=[536, 545, 542],
            required_conditions=["Human supervisor review required."],
            human_review_recommended=True,
            rejection_or_escalation_reason=(
                "Damaged item claim requires damaged_item ticket and human supervisor review."
            ),
        )
    )

    repos = create_repository_bundle(db_session)
    audit_svc = AuditService(db_session)
    from app.services.return_eligibility_service import ReturnEligibilityService

    elig_svc = ReturnEligibilityService(repos)
    refund_svc = RefundCalculationService(repos)
    approval_svc = HumanApprovalService(db_session, audit_service=audit_svc)
    exec_svc = SafeExecutionService(
        payment_gateway=PaymentIntegrationGateway(MockPaymentProvider()),
        shipping_gateway=ShippingIntegrationGateway(MockShippingProvider()),
        refund_service=refund_svc,
        audit_service=audit_svc,
    )
    esc_svc = EscalationService(db_session, audit_service=audit_svc)
    wf_ref_repo = WorkflowReferenceRepository(db_session)

    async with open_sqlite_checkpointer(tmp_path / "wf1974_repro.db") as saver:
        svc = SupportWorkflowService(
            investigation_agent=_StubInv(),
            policy_agent=PolicyAgent(_ForbiddenPolLLM(), reg),  # type: ignore[arg-type]
            resolution_agent=ResolutionAgent(res_llm),
            checkpointer=saver,
            config=WorkflowConfig(),
            risk_service=RiskAssessmentService(),
            approval_service=approval_svc,
            execution_service=exec_svc,
            audit_service=audit_svc,
            eligibility_service=elig_svc,
            refund_service=refund_svc,
            escalation_service=esc_svc,
            workflow_ref_repo=wf_ref_repo,
        )
        out = await svc.start_workflow(
            WorkflowStartRequest(
                customer_request=req_text,
                order_id=order.id,
                requested_policy_categories=[PolicyCategory.RETURN, PolicyCategory.REFUND],
                selected_refund_items=[{"order_item_id": item.id, "quantity": 1}],
            ),
            context=_ctx(cust.id),
        )

    assert res_llm.calls == 1
    assert out.workflow_status == WorkflowStatus.ESCALATED
    assert out.current_stage == WorkflowStage.ESCALATION
    assert out.node_sequence == [
        "investigation_node",
        "policy_node",
        "resolution_node",
        "escalation_node",
    ]
    assert out.policy_result is not None
    assert out.policy_result.status == PolicyAgentStatus.UNDETERMINED
    assert {a.policy_id for a in out.policy_result.assessments} == {
        "POL-RET-001",
        "POL-REF-001",
        "POL-DMG-001",
    }
    assert out.resolution_result is not None
    assert out.resolution_result.status == ResolutionStatus.REQUIRES_HUMAN_REVIEW
    assert out.resolution_result.proposal is not None
    assert out.resolution_result.proposal.resolution_type == ResolutionType.ESCALATION
    assert out.resolution_result.proposal.approved is False
    assert out.resolution_result.proposal.executed is False
    assert out.resolution_result.proposal.estimated_refund_minor is None
    assert (
        "zero remaining refundable balance"
        in out.resolution_result.proposal.explanation.lower()
    )
    assert db_session.scalars(
        select(ApprovalRequest).where(ApprovalRequest.workflow_id == out.thread_id)
    ).all() == []
    esc_case = db_session.scalar(
        select(EscalationCase).where(EscalationCase.workflow_id == out.thread_id)
    )
    assert esc_case is not None
    assert set(esc_case.policy_references_json) == {
        "POL-DMG-001",
        "POL-REF-001",
        "POL-RET-001",
    }
