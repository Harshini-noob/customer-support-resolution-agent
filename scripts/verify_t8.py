"""Optional verification script for T8 Risk-Based Approval & Safe Execution.

Uses rolled-back synthetic customer/order data and mock providers.

Run manually with:
    .\\venv\\Scripts\\python.exe scripts/verify_t8.py
"""

from __future__ import annotations

import asyncio
import sys
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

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
    Customer,
    Order,
    OrderItem,
    OrderStatus,
    Payment,
    PaymentStatus,
)
from app.db.session import SessionLocal, engine
from app.integrations import MockPaymentProvider, PaymentIntegrationGateway
from app.schemas import RefundItemRequest
from app.schemas.risk_approval import (
    ApprovalPolicyConfig,
    create_trusted_reviewer_context,
)
from app.services import (
    ApprovalPolicyService,
    AuditService,
    HumanApprovalService,
    OutcomeVerificationService,
    RefundCalculationService,
    RiskAssessmentService,
    SafeExecutionService,
    create_repository_bundle,
)
from app.tools import create_trusted_customer_context
from app.workflows import (
    SupportWorkflowService,
    WorkflowStartRequest,
    open_sqlite_checkpointer,
)


class _FakeInv:
    def __init__(self, cid: int) -> None:
        self._cid = cid

    async def run(self, request, *, context=None):
        return InvestigationAgentResult(
            customer_id=self._cid,
            original_request=request.customer_request,
            status=AgentStatus.COMPLETED,
            investigation_summary="Delivered 4 days ago.",
            verified_facts=["Delivered 4 days ago."],
            tools_invoked=["get_order_details"],
            evidence_references=[],
            customer_facing_response="Verified.",
        )


class _FakePol:
    async def run(self, request):
        cit = PolicyCitation(
            policy_id="POL-RET-001",
            policy_title="Return Policy",
            policy_version="1.0.0",
            chunk_id=1,
            section="Eligibility",
            supporting_text="30 calendar days.",
        )
        return PolicyAgentResult(
            status=PolicyAgentStatus.ASSESSED,
            assessments=[
                PolicyAssessment(
                    policy_id="POL-RET-001",
                    applicable=True,
                    relevant_conditions=["30 days"],
                    supporting_evidence=["4 days ago"],
                    eligibility_interpretation=PolicyEligibilityInterpretation.ELIGIBLE,
                    explanation="Eligible.",
                    citations=[cit],
                )
            ],
            supporting_citations=[cit],
        )


class _FakeRes:
    def __init__(self, cid: int, oid: int, amount: int) -> None:
        self._cid = cid
        self._oid = oid
        self._amount = amount

    async def run(self, request, *, context=None):
        return ResolutionAgentResult(
            customer_id=self._cid,
            order_id=self._oid,
            status=ResolutionStatus.VALIDATED,
            proposal=ResolutionProposal(
                resolution_type=ResolutionType.REFUND,
                proposed_action="Propose refund",
                explanation="Within 30-day window.",
                estimated_refund_minor=self._amount,
                currency="INR",
                validation_status=ResolutionStatus.VALIDATED,
                human_review_recommended=False,
            ),
            deterministic_validations=[
                DeterministicValidationRecord(
                    validator_name="RefundCalculationService",
                    passed=True,
                    reason_code="proposed",
                    message="OK",
                )
            ],
        )


async def main() -> int:
    connection = engine.connect()
    transaction = connection.begin()
    session = SessionLocal(bind=connection, join_transaction_mode="create_savepoint")
    try:
        now = datetime.now(UTC)
        c1 = Customer(name="T8 Low Risk", email="t8.low@example.com")
        o_low = Order(
            customer=c1,
            status=OrderStatus.DELIVERED,
            currency="INR",
            total_amount_minor=30000,
            delivered_at=now - timedelta(days=4),
        )
        i_low = OrderItem(
            order=o_low,
            product_id="SKU-L1",
            product_name="Cable",
            quantity=1,
            unit_price_minor=30000,
        )
        p_low = Payment(
            order=o_low,
            provider_reference="pay_t8_verify_low",
            status=PaymentStatus.CAPTURED,
            amount_minor=30000,
            currency="INR",
        )

        c2 = Customer(name="T8 High Risk", email="t8.high@example.com")
        o_high = Order(
            customer=c2,
            status=OrderStatus.DELIVERED,
            currency="INR",
            total_amount_minor=250000,
            delivered_at=now - timedelta(days=4),
        )
        i_high = OrderItem(
            order=o_high,
            product_id="SKU-H1",
            product_name="Monitor",
            quantity=1,
            unit_price_minor=250000,
        )
        p_high = Payment(
            order=o_high,
            provider_reference="pay_t8_verify_high",
            status=PaymentStatus.CAPTURED,
            amount_minor=250000,
            currency="INR",
        )
        session.add_all([c1, o_low, i_low, p_low, c2, o_high, i_high, p_high])
        session.flush()

        repos = create_repository_bundle(session)
        pay_gw = PaymentIntegrationGateway(MockPaymentProvider())
        audit = AuditService(session)
        risk_svc = RiskAssessmentService(
            ApprovalPolicyService(
                ApprovalPolicyConfig(
                    auto_refund_max_minor=50000,
                    mandatory_approval_refund_minor=200000,
                    allowed_auto_resolution_types=[ResolutionType.REFUND],
                )
            )
        )
        approval_svc = HumanApprovalService(session, audit_service=audit)
        exec_svc = SafeExecutionService(
            payment_gateway=pay_gw,
            refund_service=RefundCalculationService(repos),
            audit_service=audit,
        )
        ver_svc = OutcomeVerificationService(payment_gateway=pay_gw)

        with tempfile.TemporaryDirectory() as tmpdir:
            async with open_sqlite_checkpointer(Path(tmpdir) / "t8.db") as saver:
                # 1. Low-risk auto execution
                wf_low = SupportWorkflowService(
                    investigation_agent=_FakeInv(c1.id),  # type: ignore[arg-type]
                    policy_agent=_FakePol(),  # type: ignore[arg-type]
                    resolution_agent=_FakeRes(c1.id, o_low.id, 30000),  # type: ignore[arg-type]
                    checkpointer=saver,
                    risk_service=risk_svc,
                    approval_service=approval_svc,
                    execution_service=exec_svc,
                    verification_service=ver_svc,
                    audit_service=audit,
                )
                low_res = await wf_low.start_workflow(
                    WorkflowStartRequest(
                        customer_request="Refund my cable",
                        order_id=o_low.id,
                        selected_refund_items=[
                            RefundItemRequest(order_item_id=i_low.id, quantity=1)
                        ],
                    ),
                    context=create_trusted_customer_context(
                        c1.id, auth_source="verify", authenticated=True
                    ),
                )
                print(
                    f"[LOW RISK] status={low_res.workflow_status.value}, "
                    f"executed={low_res.execution_result.executed if low_res.execution_result else None}, "
                    f"verified={low_res.verification_result.status.value if low_res.verification_result else None}"
                )

                # 2. High-risk approval -> approve -> execute -> verify
                wf_high = SupportWorkflowService(
                    investigation_agent=_FakeInv(c2.id),  # type: ignore[arg-type]
                    policy_agent=_FakePol(),  # type: ignore[arg-type]
                    resolution_agent=_FakeRes(c2.id, o_high.id, 250000),  # type: ignore[arg-type]
                    checkpointer=saver,
                    risk_service=risk_svc,
                    approval_service=approval_svc,
                    execution_service=exec_svc,
                    verification_service=ver_svc,
                    audit_service=audit,
                )
                ctx2 = create_trusted_customer_context(
                    c2.id, auth_source="verify", authenticated=True
                )
                paused = await wf_high.start_workflow(
                    WorkflowStartRequest(
                        customer_request="Refund my monitor",
                        order_id=o_high.id,
                        selected_refund_items=[
                            RefundItemRequest(order_item_id=i_high.id, quantity=1)
                        ],
                    ),
                    context=ctx2,
                )
                print(
                    f"[HIGH RISK PAUSED] status={paused.workflow_status.value}, "
                    f"approval_id={paused.approval_id}"
                )
                resumed = await wf_high.approve_workflow_and_resume(
                    paused.thread_id,
                    reviewer=create_trusted_reviewer_context(
                        "sup_verify", auth_source="sso", authenticated=True
                    ),
                    context=ctx2,
                    comments="Approved for monitor refund.",
                )
                print(
                    f"[HIGH RISK RESUMED] status={resumed.workflow_status.value}, "
                    f"executed={resumed.execution_result.executed if resumed.execution_result else None}, "
                    f"verified={resumed.verification_result.status.value if resumed.verification_result else None}"
                )
                events = audit.list_events_for_workflow(paused.thread_id, c2.id)
                print(f"[AUDIT SEQUENCE] {[e.event_type for e in events]}")
        return 0
    finally:
        session.close()
        transaction.rollback()
        connection.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
