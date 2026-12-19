from __future__ import annotations

from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver
from pydantic import SecretStr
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
from app.api.dependencies.workflows import get_support_workflow_service
from app.auth import AuthService, create_access_token
from app.core.config import settings
from app.db.models import (
    AccountRole,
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
from app.db.session import get_db
from app.integrations import MockPaymentProvider, PaymentIntegrationGateway
from app.main import app
from app.schemas.refund import RefundItemRequest
from app.schemas.risk_approval import create_trusted_reviewer_context
from app.services import (
    AuditService,
    EscalationService,
    HumanApprovalService,
    OutcomeVerificationService,
    OwnershipError,
    RefundCalculationService,
    RiskAssessmentService,
    SafeExecutionService,
    create_repository_bundle,
)
from app.services.audit_service import (
    WORKFLOW_RESUMED_EVENT,
    WORKFLOW_RESUME_FAILED_EVENT,
)
from app.services.exceptions import ResumeAuditPersistenceError
from app.tools import create_trusted_customer_context
from app.workflows import (
    SupportWorkflowService,
    WorkflowStage,
    WorkflowStartRequest,
    WorkflowStatus,
    open_sqlite_checkpointer,
)

_TEST_JWT_SECRET = "test-workflow-resumed-jwt-secret-32-plus!"


@pytest.fixture(autouse=True)
def configure_jwt(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "AUTH_JWT_SECRET", SecretStr(_TEST_JWT_SECRET))


def _ctx(cid: int):
    return create_trusted_customer_context(cid, auth_source="test", authenticated=True)


def _reviewer(rid: str = "rev_resumed_01"):
    return create_trusted_reviewer_context(
        rid, auth_source="sso_reviewer", authenticated=True
    )


def _seed_order(session: Session, *, ref: str, amount_minor: int = 150000):
    now = datetime.now(UTC)
    c = Customer(name="Resumed User", email=f"{ref}@example.com")
    o = Order(
        customer=c,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=amount_minor,
        delivered_at=now - timedelta(days=3),
    )
    item = OrderItem(
        order=o,
        product_id="SKU-RES-1",
        product_name="Test Item",
        quantity=1,
        unit_price_minor=amount_minor,
    )
    pay = Payment(
        order=o,
        provider_reference=ref,
        status=PaymentStatus.CAPTURED,
        amount_minor=amount_minor,
        currency="INR",
    )
    session.add_all([c, o, item, pay])
    session.flush()
    return c, o, item, pay


class _StubInv:
    async def run(self, request, *, context=None) -> InvestigationAgentResult:
        return InvestigationAgentResult(
            customer_id=context.customer_id,
            original_request=request.customer_request,
            status=AgentStatus.COMPLETED,
            investigation_summary="Order delivered.",
            verified_facts=["Order delivered."],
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
            supporting_text="30 days from delivery.",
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
                    explanation="Assessed.",
                    citations=[cit],
                )
            ],
            supporting_citations=[cit],
        )


class _StubRes:
    def __init__(self, order_id: int, res_type: ResolutionType, *, amount_minor: int = 150000) -> None:
        self._order_id = order_id
        self._res_type = res_type
        self._amount_minor = amount_minor

    async def run(self, request, *, context=None) -> ResolutionAgentResult:
        is_refund = self._res_type == ResolutionType.REFUND
        return ResolutionAgentResult(
            customer_id=context.customer_id,
            order_id=self._order_id,
            status=ResolutionStatus.VALIDATED,
            proposal=ResolutionProposal(
                resolution_type=self._res_type,
                proposed_action=f"Action {self._res_type.value}",
                explanation=f"Explanation {self._res_type.value}",
                estimated_refund_minor=self._amount_minor if is_refund else None,
                currency="INR" if is_refund else None,
                applicable_policy_ids=["POL-RET-001"],
                applicable_policy_versions=["1.0.0"],
                validation_status=ResolutionStatus.VALIDATED,
                human_review_recommended=self._res_type not in (
                    ResolutionType.NO_ACTION,
                    ResolutionType.REQUEST_INFORMATION,
                ),
            ),
            deterministic_validations=[
                DeterministicValidationRecord(
                    validator_name="Stub",
                    passed=True,
                    reason_code="ok",
                    message="OK",
                )
            ],
            human_review_recommended=self._res_type not in (
                ResolutionType.NO_ACTION,
                ResolutionType.REQUEST_INFORMATION,
            ),
        )


class _FlipResAfterInfo:
    """First call asks for info; second call completes with NO_ACTION."""

    def __init__(self, order_id: int) -> None:
        self._order_id = order_id
        self.calls = 0

    async def run(self, request, *, context=None) -> ResolutionAgentResult:
        self.calls += 1
        res_type = (
            ResolutionType.REQUEST_INFORMATION
            if self.calls == 1
            else ResolutionType.NO_ACTION
        )
        return ResolutionAgentResult(
            customer_id=context.customer_id,
            order_id=self._order_id,
            status=(
                ResolutionStatus.NEEDS_INFORMATION
                if self.calls == 1
                else ResolutionStatus.VALIDATED
            ),
            proposal=ResolutionProposal(
                resolution_type=res_type,
                proposed_action=f"Action {res_type.value}",
                explanation=f"Step {self.calls}",
                validation_status=ResolutionStatus.VALIDATED,
                human_review_recommended=False,
            ),
            human_review_recommended=False,
        )


def _make_wf(
    session: Session,
    *,
    order_id: int,
    res_agent,
    saver,
    interrupt_before: list[str] | None = None,
) -> tuple[SupportWorkflowService, AuditService]:
    repos = create_repository_bundle(session)
    gw = PaymentIntegrationGateway(MockPaymentProvider())
    audit = AuditService(session)
    wf = SupportWorkflowService(
        investigation_agent=_StubInv(),  # type: ignore[arg-type]
        policy_agent=_StubPol(),  # type: ignore[arg-type]
        resolution_agent=res_agent,
        checkpointer=saver,
        interrupt_before=interrupt_before,
        risk_service=RiskAssessmentService(),
        approval_service=HumanApprovalService(session, audit_service=audit),
        execution_service=SafeExecutionService(
            payment_gateway=gw,
            refund_service=RefundCalculationService(repos),
            audit_service=audit,
        ),
        verification_service=OutcomeVerificationService(payment_gateway=gw),
        audit_service=audit,
        escalation_service=EscalationService(session, audit_service=audit),
    )
    return wf, audit


@pytest.mark.anyio
async def test_production_wiring_always_injects_audit_service(
    isolated_db_session: Session,
) -> None:
    async for svc in get_support_workflow_service(isolated_db_session):
        assert isinstance(svc._audit_service, AuditService)


@pytest.mark.anyio
async def test_never_resumed_and_approved_without_resume_report_false(
    isolated_db_session: Session, tmp_path: Path
) -> None:
    c, o, item, _p = _seed_order(isolated_db_session, ref="pay_never_res")
    async with open_sqlite_checkpointer(tmp_path / "never.db") as saver:
        wf, _audit = _make_wf(
            isolated_db_session,
            order_id=o.id,
            res_agent=_StubRes(o.id, ResolutionType.REFUND),
            saver=saver,
        )
        paused = await wf.start_workflow(
            WorkflowStartRequest(
                customer_request="Refund my order",
                order_id=o.id,
                selected_refund_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
            ),
            context=_ctx(c.id),
        )
        assert paused.resumed is False
        assert (await wf.get_workflow_state(paused.thread_id, context=_ctx(c.id))).resumed is False

        # Even if DB approval is APPROVED without a workflow_resumed event, GET must stay False
        apr = isolated_db_session.scalar(
            select(ApprovalRequest).where(ApprovalRequest.approval_id == paused.approval_id)
        )
        assert apr is not None
        apr.status = ApprovalStatus.APPROVED
        isolated_db_session.flush()

        state = await wf.get_workflow_state(paused.thread_id, context=_ctx(c.id))
        assert state.resumed is False


@pytest.mark.anyio
async def test_approval_resume_completed_and_escalated_both_report_true(
    isolated_db_session: Session, tmp_path: Path
) -> None:
    c1, o1, item1, _p1 = _seed_order(isolated_db_session, ref="pay_res_ok")
    c2, o2, item2, _p2 = _seed_order(isolated_db_session, ref="pay_res_esc")

    async with open_sqlite_checkpointer(tmp_path / "res_both.db") as saver:
        wf_ok, audit = _make_wf(
            isolated_db_session,
            order_id=o1.id,
            res_agent=_StubRes(o1.id, ResolutionType.REFUND),
            saver=saver,
        )
        paused_ok = await wf_ok.start_workflow(
            WorkflowStartRequest(
                customer_request="Refund order",
                order_id=o1.id,
                selected_refund_items=[RefundItemRequest(order_item_id=item1.id, quantity=1)],
            ),
            context=_ctx(c1.id),
        )
        await wf_ok.approve_workflow_and_resume(
            paused_ok.thread_id, reviewer=_reviewer(), context=_ctx(c1.id)
        )
        got_ok = await wf_ok.get_workflow_state(paused_ok.thread_id, context=_ctx(c1.id))
        assert got_ok.workflow_status == WorkflowStatus.COMPLETED
        assert got_ok.resumed is True
        ev_ok = [
            e for e in audit.list_events_for_workflow(paused_ok.thread_id, c1.id)
            if e.event_type == WORKFLOW_RESUMED_EVENT
        ]
        assert len(ev_ok) == 1
        assert ev_ok[0].metadata_json["resume_source"] == "approval_granted"
        assert ev_ok[0].metadata_json["resulting_status"] == "completed"

        wf_esc, _ = _make_wf(
            isolated_db_session,
            order_id=o2.id,
            res_agent=_StubRes(o2.id, ResolutionType.REPLACEMENT),  # still escalates after approval
            saver=saver,
        )
        paused_esc = await wf_esc.start_workflow(
            WorkflowStartRequest(
                customer_request="Return order",
                order_id=o2.id,
                selected_refund_items=[RefundItemRequest(order_item_id=item2.id, quantity=1)],
            ),
            context=_ctx(c2.id),
        )
        await wf_esc.approve_workflow_and_resume(
            paused_esc.thread_id, reviewer=_reviewer(), context=_ctx(c2.id)
        )
        got_esc = await wf_esc.get_workflow_state(paused_esc.thread_id, context=_ctx(c2.id))
        assert got_esc.workflow_status == WorkflowStatus.ESCALATED
        assert got_esc.resumed is True
        got_esc_rev = await wf_esc.get_workflow_state_for_reviewer(
            paused_esc.thread_id, reviewer=_reviewer()
        )
        assert got_esc_rev.resumed is True
        ev_esc = [
            e for e in audit.list_events_for_workflow(paused_esc.thread_id, c2.id)
            if e.event_type == WORKFLOW_RESUMED_EVENT
        ]
        assert len(ev_esc) == 1
        assert ev_esc[0].metadata_json["resume_source"] == "approval_granted"
        assert ev_esc[0].metadata_json["resulting_status"] == "escalated"


@pytest.mark.anyio
async def test_customer_information_and_interrupt_resumes_report_true(
    isolated_db_session: Session, tmp_path: Path
) -> None:
    c, o, _item, _p = _seed_order(isolated_db_session, ref="pay_info_res")
    async with open_sqlite_checkpointer(tmp_path / "info_int.db") as saver:
        wf_info, audit = _make_wf(
            isolated_db_session,
            order_id=o.id,
            res_agent=_FlipResAfterInfo(o.id),
            saver=saver,
        )
        started = await wf_info.start_workflow(
            WorkflowStartRequest(customer_request="Help with my order", order_id=o.id),
            context=_ctx(c.id),
        )
        assert started.workflow_status == WorkflowStatus.NEEDS_INFORMATION
        assert (await wf_info.get_workflow_state(started.thread_id, context=_ctx(c.id))).resumed is False

        await wf_info.respond_to_information_request(
            started.thread_id,
            response_text="Just checking delivery status.",
            context=_ctx(c.id),
        )
        after_info = await wf_info.get_workflow_state(started.thread_id, context=_ctx(c.id))
        assert after_info.resumed is True
        ev_info = [
            e for e in audit.list_events_for_workflow(started.thread_id, c.id)
            if e.event_type == WORKFLOW_RESUMED_EVENT
        ]
        assert len(ev_info) == 1
        assert ev_info[0].metadata_json["resume_source"] == "customer_information_provided"

        # Generic interrupt resume path
        wf_int, _ = _make_wf(
            isolated_db_session,
            order_id=o.id,
            res_agent=_StubRes(o.id, ResolutionType.NO_ACTION),
            saver=saver,
            interrupt_before=["policy_node"],
        )
        interrupted = await wf_int.start_workflow(
            WorkflowStartRequest(customer_request="Status check", order_id=o.id),
            context=_ctx(c.id),
        )
        assert interrupted.workflow_status == WorkflowStatus.INTERRUPTED
        assert (await wf_int.get_workflow_state(interrupted.thread_id, context=_ctx(c.id))).resumed is False

        await wf_int.resume_workflow(interrupted.thread_id, context=_ctx(c.id))
        after_int = await wf_int.get_workflow_state(interrupted.thread_id, context=_ctx(c.id))
        assert after_int.resumed is True
        ev_int = [
            e for e in audit.list_events_for_workflow(interrupted.thread_id, c.id)
            if e.event_type == WORKFLOW_RESUMED_EVENT
        ]
        assert len(ev_int) == 1
        assert ev_int[0].metadata_json["resume_source"] == "checkpoint_interrupt"


@pytest.mark.anyio
async def test_failed_resume_emits_failure_event_stays_false_and_preserves_exception(
    isolated_db_session: Session, test_db_engine, tmp_path: Path
) -> None:
    from sqlalchemy import delete

    c, o, item, _p = _seed_order(isolated_db_session, ref="pay_fail_res")
    created_wf_ids: list[str] = []
    try:
        async with open_sqlite_checkpointer(tmp_path / "fail_res.db") as saver:
            wf_apr, audit = _make_wf(
                isolated_db_session,
                order_id=o.id,
                res_agent=_StubRes(o.id, ResolutionType.REFUND),
                saver=saver,
            )
            paused = await wf_apr.start_workflow(
                WorkflowStartRequest(
                    customer_request="Refund order",
                    order_id=o.id,
                    selected_refund_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
                ),
                context=_ctx(c.id),
            )
            created_wf_ids.append(paused.thread_id)

            async def _boom(*args, **kwargs):
                raise RuntimeError("graph_boom")

            with patch.object(wf_apr._graph, "ainvoke", side_effect=_boom):
                with pytest.raises(RuntimeError, match="graph_boom"):
                    await wf_apr.approve_workflow_and_resume(
                        paused.thread_id, reviewer=_reviewer(), context=_ctx(c.id)
                    )

            events = audit.list_events_for_workflow(paused.thread_id, c.id)
            assert WORKFLOW_RESUME_FAILED_EVENT in [e.event_type for e in events]
            assert WORKFLOW_RESUMED_EVENT not in [e.event_type for e in events]
            assert (await wf_apr.get_workflow_state(paused.thread_id, context=_ctx(c.id))).resumed is False

            # Even if independent failure-audit write crashes, original graph exception is never masked
            wf_info, _ = _make_wf(
                isolated_db_session,
                order_id=o.id,
                res_agent=_FlipResAfterInfo(o.id),
                saver=saver,
            )
            info_wf = await wf_info.start_workflow(
                WorkflowStartRequest(customer_request="Help", order_id=o.id),
                context=_ctx(c.id),
            )
            created_wf_ids.append(info_wf.thread_id)
            with (
                patch.object(wf_info._graph, "ainvoke", side_effect=_boom),
                patch.object(
                    AuditService,
                    "record_workflow_resume_failed",
                    side_effect=RuntimeError("audit_down"),
                ),
            ):
                with pytest.raises(RuntimeError, match="graph_boom"):
                    await wf_info.respond_to_information_request(
                        info_wf.thread_id,
                        response_text="More details",
                        context=_ctx(c.id),
                    )
            assert (await wf_info.get_workflow_state(info_wf.thread_id, context=_ctx(c.id))).resumed is False
    finally:
        if created_wf_ids:
            with Session(test_db_engine) as cleanup:
                cleanup.execute(
                    delete(AuditEvent).where(
                        AuditEvent.workflow_id.in_(created_wf_ids),
                        AuditEvent.event_type == WORKFLOW_RESUME_FAILED_EVENT,
                    )
                )
                cleanup.commit()


@pytest.mark.anyio
async def test_partial_failure_does_not_rerun_graph_or_report_silent_success(
    isolated_db_session: Session, tmp_path: Path
) -> None:
    c, o, item, _p = _seed_order(isolated_db_session, ref="pay_partial_fail")
    async with open_sqlite_checkpointer(tmp_path / "partial.db") as saver:
        wf, audit = _make_wf(
            isolated_db_session,
            order_id=o.id,
            res_agent=_StubRes(o.id, ResolutionType.REFUND),
            saver=saver,
        )
        paused = await wf.start_workflow(
            WorkflowStartRequest(
                customer_request="Refund order",
                order_id=o.id,
                selected_refund_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
            ),
            context=_ctx(c.id),
        )
        invoke_count = 0
        orig_ainvoke = wf._graph.ainvoke

        async def _counting_ainvoke(*args, **kwargs):
            nonlocal invoke_count
            invoke_count += 1
            return await orig_ainvoke(*args, **kwargs)

        with (
            patch.object(wf._graph, "ainvoke", side_effect=_counting_ainvoke),
            patch.object(
                audit,
                "record_workflow_resumed",
                side_effect=RuntimeError("db_commit_failed"),
            ),
        ):
            with pytest.raises(ResumeAuditPersistenceError) as exc_info:
                await wf.approve_workflow_and_resume(
                    paused.thread_id, reviewer=_reviewer(), context=_ctx(c.id)
                )

        assert invoke_count == 1
        assert exc_info.value.resulting_status == WorkflowStatus.COMPLETED.value
        assert exc_info.value.resume_source == "approval_granted"
        events = [e.event_type for e in audit.list_events_for_workflow(paused.thread_id, c.id)]
        assert WORKFLOW_RESUMED_EVENT not in events
        assert WORKFLOW_RESUME_FAILED_EVENT not in events
        assert (await wf.get_workflow_state(paused.thread_id, context=_ctx(c.id))).resumed is False


def test_record_workflow_resumed_is_idempotent(isolated_db_session: Session) -> None:
    c = Customer(name="Idem User", email="idem.resumed@example.com")
    isolated_db_session.add(c)
    isolated_db_session.flush()
    audit = AuditService(isolated_db_session)

    first = audit.record_workflow_resumed(
        workflow_id="wf_idem_01",
        customer_id=c.id,
        resume_source="approval_granted",
        resume_key="approval_granted:apr_01",
        actor_type="reviewer",
        actor_id="rev_01",
        resulting_status="completed",
        resulting_stage="completed",
    )
    second = audit.record_workflow_resumed(
        workflow_id="wf_idem_01",
        customer_id=c.id,
        resume_source="approval_granted",
        resume_key="approval_granted:apr_01",
        actor_type="reviewer",
        actor_id="rev_01",
        resulting_status="completed",
        resulting_stage="completed",
    )
    assert first.event_id == second.event_id
    rows = list(
        isolated_db_session.scalars(
            select(AuditEvent).where(
                AuditEvent.workflow_id == "wf_idem_01",
                AuditEvent.event_type == WORKFLOW_RESUMED_EVENT,
            )
        ).all()
    )
    assert len(rows) == 1


@pytest.mark.anyio
async def test_historical_without_event_stays_false_and_list_uses_single_batched_query(
    isolated_db_session: Session, tmp_path: Path
) -> None:
    c1, o1, item1, _p1 = _seed_order(isolated_db_session, ref="pay_batch_1")
    c2, _o2, _item2, _p2 = _seed_order(isolated_db_session, ref="pay_batch_2")
    async with open_sqlite_checkpointer(tmp_path / "batch.db") as saver:
        wf, audit = _make_wf(
            isolated_db_session,
            order_id=o1.id,
            res_agent=_StubRes(o1.id, ResolutionType.REFUND),
            saver=saver,
        )
        # Historical WF-000697 shape: indirect execution evidence in checkpoint + PG APPROVED, NO workflow_resumed event
        hist = await wf.start_workflow(
            WorkflowStartRequest(
                customer_request="Return order",
                order_id=o1.id,
                selected_refund_items=[RefundItemRequest(order_item_id=item1.id, quantity=1)],
            ),
            context=_ctx(c1.id),
            thread_id="wf_hist_indirect",
        )
        apr = isolated_db_session.scalar(
            select(ApprovalRequest).where(ApprovalRequest.approval_id == hist.approval_id)
        )
        assert apr is not None
        apr.status = ApprovalStatus.APPROVED
        apr.consumed_at = datetime.now(UTC)
        ref_row = isolated_db_session.scalar(
            select(WorkflowReference).where(WorkflowReference.thread_id == hist.thread_id)
        )
        assert ref_row is not None
        ref_row.reference_number = "WF-880697"
        isolated_db_session.flush()
        await wf._graph.aupdate_state(
            {"configurable": {"thread_id": hist.thread_id}},
            {
                "workflow_status": WorkflowStatus.ESCALATED.value,
                "current_stage": WorkflowStage.ESCALATION.value,
                "node_sequence": [
                    "investigation_node",
                    "policy_node",
                    "resolution_node",
                    "risk_assessment_node",
                    "approval_request_node",
                    "execution_node",
                    "escalation_node",
                ],
            },
            as_node="escalation_node",
        )
        assert (await wf.get_workflow_state(hist.thread_id, context=_ctx(c1.id))).resumed is False

        # Second workflow actually resumed through approval_granted
        resumed_wf = await wf.start_workflow(
            WorkflowStartRequest(
                customer_request="Refund order",
                order_id=o1.id,
                selected_refund_items=[RefundItemRequest(order_item_id=item1.id, quantity=1)],
            ),
            context=_ctx(c1.id),
            thread_id="wf_actual_resumed",
        )
        await wf.approve_workflow_and_resume(
            resumed_wf.thread_id, reviewer=_reviewer(), context=_ctx(c1.id)
        )

        # Cross-customer ownership checks remain intact
        with pytest.raises(OwnershipError):
            await wf.get_workflow_state(resumed_wf.thread_id, context=_ctx(c2.id))
        with pytest.raises(OwnershipError):
            await wf.resume_workflow(resumed_wf.thread_id, context=_ctx(c2.id))

        # Batched lookup must run exactly once for the whole list
        batch_calls = 0
        orig_batch = audit.get_workflow_ids_with_event_type

        def _spy_batch(*args, **kwargs):
            nonlocal batch_calls
            batch_calls += 1
            return orig_batch(*args, **kwargs)

        with patch.object(audit, "get_workflow_ids_with_event_type", side_effect=_spy_batch):
            listed = await wf.list_workflows_for_customer(context=_ctx(c1.id))

        assert batch_calls == 1
        by_id = {w.thread_id: w.resumed for w in listed}
        assert by_id[hist.thread_id] is False
        assert by_id[resumed_wf.thread_id] is True
        assert all(w.customer_id == c1.id for w in listed)


@pytest.mark.anyio
async def test_api_auth_boundaries_preserved_for_resumed_reads(
    isolated_db_session: Session,
) -> None:
    auth_svc = AuthService(isolated_db_session)
    c = Customer(name="API Auth User", email="api.resumed@example.com")
    isolated_db_session.add(c)
    isolated_db_session.flush()
    cust_acc = auth_svc.provision_customer_account(
        email="api.resumed@example.com", password="CustPassword!123", customer_id=c.id
    )
    cust_token = create_access_token(
        account_id=cust_acc.id, role=AccountRole.CUSTOMER
    ).access_token

    wf = SupportWorkflowService(
        investigation_agent=_StubInv(),  # type: ignore[arg-type]
        policy_agent=_StubPol(),  # type: ignore[arg-type]
        resolution_agent=_StubRes(1, ResolutionType.NO_ACTION),  # type: ignore[arg-type]
        checkpointer=MemorySaver(),
        audit_service=AuditService(isolated_db_session),
    )

    def _override_db() -> Generator[Session, None, None]:
        yield isolated_db_session

    async def _override_wf() -> SupportWorkflowService:
        return wf

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_support_workflow_service] = _override_wf
    try:
        with TestClient(app) as client:
            assert client.get("/api/v1/reviewer/workflows/wf_x").status_code == 401
            assert (
                client.get(
                    "/api/v1/reviewer/workflows/wf_x",
                    headers={"Authorization": f"Bearer {cust_token}"},
                ).status_code
                == 403
            )
            assert client.get("/api/v1/customer/workflows").status_code == 401
    finally:
        app.dependency_overrides.pop(get_db, None)
        app.dependency_overrides.pop(get_support_workflow_service, None)
