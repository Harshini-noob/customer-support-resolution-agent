from __future__ import annotations

import uuid
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from langchain_core.runnables import RunnableConfig
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agents import (
    AgentStatus,
    InvestigationAgent,
    InvestigationAgentResult,
    PolicyAgent,
    PolicyAgentResult,
    PolicyAgentStatus,
    PolicyAssessment,
    PolicyCitation,
    PolicyEligibilityInterpretation,
    ResolutionAgent,
    ResolutionAgentResult,
    ResolutionProposal,
    ResolutionStatus,
    ResolutionType,
    ToolInvocationAudit,
)
from app.db.models import AuditEvent, Customer, EscalationCase, EscalationStatus
from app.repositories.workflow_reference_repository import WorkflowReferenceRepository
from app.services.audit_service import AuditService
from app.services.escalation_service import EscalationService
from app.services.exceptions import ValidationError
from app.tools import ToolStatus, create_trusted_customer_context
from app.workflows import (
    SupportWorkflowService,
    WorkflowConfig,
    WorkflowStage,
    WorkflowStartRequest,
    WorkflowStatus,
    open_sqlite_checkpointer,
)
from app.workflows.nodes import SupportWorkflowNodes

pytestmark = pytest.mark.anyio


def _create_customer(session: Session) -> Customer:
    cust = Customer(
        name="Escalation Persistence Customer",
        email=f"esc-persist-{uuid.uuid4().hex[:12]}@example.com",
    )
    session.add(cust)
    session.flush()
    return cust


def _trusted_config(customer_id: int, thread_id: str) -> RunnableConfig:
    ctx = create_trusted_customer_context(
        customer_id, auth_source="test_server_auth", authenticated=True
    )
    return {"configurable": {"thread_id": thread_id, "trusted_customer_context": ctx}}


def _inv_completed(customer_id: int) -> InvestigationAgentResult:
    return InvestigationAgentResult(
        customer_id=customer_id,
        original_request="I need help with a special order issue.",
        status=AgentStatus.COMPLETED,
        investigation_summary="Order #101 found; special circumstances noted.",
        verified_facts=["Order #101 delivered 12 days ago."],
        tools_invoked=["get_order_details"],
        evidence_references=[
            ToolInvocationAudit(
                round_number=1,
                tool_name="get_order_details",
                arguments={"customer_id": customer_id, "order_id": 101},
                status=ToolStatus.SUCCESS,
                summary="Succeeded",
            )
        ],
        customer_facing_response="Order details verified.",
    )


def _pol_conflicting() -> PolicyAgentResult:
    citation = PolicyCitation(
        policy_id="POL-RET-001",
        policy_title="Standard Return Window",
        policy_version="1.0.0",
        chunk_id=10,
        section="Eligibility",
        supporting_text="Returns are accepted within 30 days of delivery.",
        source_path="data/policies/return_policy.md",
    )
    return PolicyAgentResult(
        status=PolicyAgentStatus.CONFLICTING_EVIDENCE,
        assessments=[
            PolicyAssessment(
                policy_id="POL-RET-001",
                applicable=True,
                relevant_conditions=["Conflicting clauses"],
                supporting_evidence=["Order delivered 12 days ago"],
                eligibility_interpretation=PolicyEligibilityInterpretation.UNDETERMINED,
                explanation="Conflicting policy rules apply to this item category.",
                citations=[citation],
            )
        ],
        supporting_citations=[citation],
        human_review_recommended=True,
        uncertainty_explanation="Conflicting return window and final-sale clauses apply.",
    )


def _pol_eligible() -> PolicyAgentResult:
    citation = PolicyCitation(
        policy_id="POL-INFO-001",
        policy_title="General Support Policy",
        policy_version="1.0.0",
        chunk_id=11,
        section="Overview",
        supporting_text="Provide accurate order status information.",
        source_path="data/policies/general_policy.md",
    )
    return PolicyAgentResult(
        status=PolicyAgentStatus.ASSESSED,
        assessments=[
            PolicyAssessment(
                policy_id="POL-INFO-001",
                applicable=True,
                relevant_conditions=["Informational request"],
                supporting_evidence=["Order #101 in transit"],
                eligibility_interpretation=PolicyEligibilityInterpretation.ELIGIBLE,
                explanation="General informational inquiry.",
                citations=[citation],
            )
        ],
        supporting_citations=[citation],
        human_review_recommended=False,
    )


def _res_informational(customer_id: int) -> ResolutionAgentResult:
    return ResolutionAgentResult(
        customer_id=customer_id,
        order_id=101,
        status=ResolutionStatus.VALIDATED,
        proposal=ResolutionProposal(
            resolution_type=ResolutionType.NO_ACTION,
            proposed_action="Provide order status",
            explanation="Order #101 is in transit and expected tomorrow.",
            supporting_facts=["Order #101 delivered/in transit."],
            supporting_citations=_pol_eligible().supporting_citations,
            applicable_policy_ids=["POL-INFO-001"],
            applicable_policy_versions=["1.0.0"],
            estimated_refund_minor=None,
            currency=None,
            validation_status=ResolutionStatus.VALIDATED,
            human_review_recommended=False,
            executed=False,
            approved=False,
        ),
        human_review_recommended=False,
    )


class _ScriptedInvestigationAgent:
    def __init__(self, result: InvestigationAgentResult) -> None:
        self._result = result

    async def run(self, request, *, context=None) -> InvestigationAgentResult:
        return self._result


class _ScriptedPolicyAgent:
    def __init__(self, result: PolicyAgentResult) -> None:
        self._result = result

    async def run(self, request) -> PolicyAgentResult:
        return self._result


class _ScriptedResolutionAgent:
    def __init__(self, result: ResolutionAgentResult | None = None) -> None:
        self._result = result

    async def run(self, request, *, context=None) -> ResolutionAgentResult:
        assert self._result is not None
        return self._result


def _mock_agents(
    *,
    inv: InvestigationAgentResult,
    pol: PolicyAgentResult,
    res: ResolutionAgentResult | None = None,
) -> tuple[InvestigationAgent, PolicyAgent, ResolutionAgent]:
    return (
        _ScriptedInvestigationAgent(inv),  # type: ignore[return-value]
        _ScriptedPolicyAgent(pol),  # type: ignore[return-value]
        _ScriptedResolutionAgent(res),  # type: ignore[return-value]
    )


async def test_normal_escalation_creates_single_case_and_audit_event(
    isolated_db_session: Session,
    tmp_path: Path,
) -> None:
    customer = _create_customer(isolated_db_session)
    audit_service = AuditService(isolated_db_session)
    escalation_service = EscalationService(isolated_db_session, audit_service=audit_service)
    workflow_ref_repo = WorkflowReferenceRepository(isolated_db_session)

    inv_agent, pol_agent, res_agent = _mock_agents(
        inv=_inv_completed(customer.id),
        pol=_pol_conflicting(),
    )
    async with open_sqlite_checkpointer(tmp_path / "checkpoints.db") as saver:
        service = SupportWorkflowService(
            investigation_agent=inv_agent,
            policy_agent=pol_agent,
            resolution_agent=res_agent,
            checkpointer=saver,
            config=WorkflowConfig(),
            escalation_service=escalation_service,
            workflow_ref_repo=workflow_ref_repo,
        )

        ctx = create_trusted_customer_context(
            customer.id, auth_source="test_server_auth", authenticated=True
        )
        snapshot = await service.start_workflow(
            WorkflowStartRequest(
                customer_request="I need help with a special order issue.",
            ),
            context=ctx,
        )

    assert snapshot.workflow_status == WorkflowStatus.ESCALATED
    assert snapshot.current_stage == WorkflowStage.ESCALATION
    assert snapshot.workflow_reference is not None
    assert snapshot.workflow_reference.startswith("WF-")

    cases = list(
        isolated_db_session.scalars(
            select(EscalationCase).where(EscalationCase.workflow_id == snapshot.thread_id)
        )
    )
    assert len(cases) == 1
    case = cases[0]
    assert case.workflow_id == snapshot.thread_id
    assert case.workflow_reference == snapshot.workflow_reference
    assert case.customer_id == customer.id
    assert case.escalation_reason == "Conflicting return window and final-sale clauses apply."
    assert case.escalation_category == "conflicting_evidence"
    assert case.source_stage == WorkflowStage.POLICY.value
    assert case.policy_references_json == ["POL-RET-001"]
    assert case.status == EscalationStatus.OPEN

    events = list(
        isolated_db_session.scalars(
            select(AuditEvent).where(
                AuditEvent.workflow_id == snapshot.thread_id,
                AuditEvent.event_type == "workflow_escalated",
            )
        )
    )
    assert len(events) == 1
    event = events[0]
    assert event.customer_id == customer.id
    assert event.actor_type == "system"
    assert event.metadata_json["escalation_id"] == case.escalation_id
    assert event.metadata_json["escalation_category"] == "conflicting_evidence"
    assert event.metadata_json["source_stage"] == WorkflowStage.POLICY.value
    assert event.metadata_json["policy_references"] == ["POL-RET-001"]


async def test_repeated_escalation_node_execution_is_idempotent(
    isolated_db_session: Session,
) -> None:
    customer = _create_customer(isolated_db_session)
    thread_id = f"wf_{uuid.uuid4().hex[:24]}"
    ref_record = WorkflowReferenceRepository(isolated_db_session).get_or_create_reference(thread_id)

    audit_service = AuditService(isolated_db_session)
    escalation_service = EscalationService(isolated_db_session, audit_service=audit_service)
    inv_agent, pol_agent, res_agent = _mock_agents(
        inv=_inv_completed(customer.id),
        pol=_pol_conflicting(),
    )
    nodes = SupportWorkflowNodes(
        inv_agent,
        pol_agent,
        res_agent,
        escalation_service=escalation_service,
    )
    config = _trusted_config(customer.id, thread_id)
    state = {
        "thread_id": thread_id,
        "customer_id": customer.id,
        "current_stage": WorkflowStage.POLICY.value,
        "policy_result": _pol_conflicting().model_dump(mode="json"),
        "node_sequence": ["investigation_node", "policy_node"],
    }

    first_out = await nodes.escalation_node(state, config)
    assert first_out["workflow_status"] == WorkflowStatus.ESCALATED.value

    # Simulate a retry/re-execution with a different escalation_reason in state
    retry_state = {
        **state,
        "escalation_reason": "Modified reason on retry should not overwrite existing case.",
    }
    second_out = await nodes.escalation_node(retry_state, config)
    assert second_out["workflow_status"] == WorkflowStatus.ESCALATED.value

    cases = list(
        isolated_db_session.scalars(
            select(EscalationCase).where(EscalationCase.workflow_id == thread_id)
        )
    )
    assert len(cases) == 1
    assert cases[0].workflow_reference == ref_record.reference_number
    assert cases[0].escalation_reason == "Conflicting return window and final-sale clauses apply."

    events = list(
        isolated_db_session.scalars(
            select(AuditEvent).where(
                AuditEvent.workflow_id == thread_id,
                AuditEvent.event_type == "workflow_escalated",
            )
        )
    )
    assert len(events) == 1


async def test_existing_escalation_status_not_reset_by_retry(
    isolated_db_session: Session,
) -> None:
    customer = _create_customer(isolated_db_session)
    thread_id = f"wf_{uuid.uuid4().hex[:24]}"
    audit_service = AuditService(isolated_db_session)
    escalation_service = EscalationService(isolated_db_session, audit_service=audit_service)
    inv_agent, pol_agent, res_agent = _mock_agents(
        inv=_inv_completed(customer.id),
        pol=_pol_conflicting(),
    )
    nodes = SupportWorkflowNodes(
        inv_agent,
        pol_agent,
        res_agent,
        escalation_service=escalation_service,
    )
    config = _trusted_config(customer.id, thread_id)
    state = {
        "thread_id": thread_id,
        "customer_id": customer.id,
        "current_stage": WorkflowStage.POLICY.value,
        "policy_result": _pol_conflicting().model_dump(mode="json"),
        "node_sequence": ["investigation_node", "policy_node"],
    }

    await nodes.escalation_node(state, config)

    case = isolated_db_session.scalar(
        select(EscalationCase).where(EscalationCase.workflow_id == thread_id)
    )
    assert case is not None
    case.status = EscalationStatus.ACKNOWLEDGED
    case.resolution_notes = "Reviewer is investigating carrier claim."
    isolated_db_session.flush()

    await nodes.escalation_node(state, config)

    isolated_db_session.refresh(case)
    assert case.status == EscalationStatus.ACKNOWLEDGED
    assert case.resolution_notes == "Reviewer is investigating carrier claim."

    events = list(
        isolated_db_session.scalars(
            select(AuditEvent).where(
                AuditEvent.workflow_id == thread_id,
                AuditEvent.event_type == "workflow_escalated",
            )
        )
    )
    assert len(events) == 1


async def test_failed_audit_write_rolls_back_escalation_case(
    isolated_db_session: Session,
) -> None:
    customer = _create_customer(isolated_db_session)
    thread_id = f"wf_{uuid.uuid4().hex[:24]}"
    failing_audit = MagicMock(spec=AuditService)
    failing_audit.record_event.side_effect = ValidationError("Simulated audit write failure")

    escalation_service = EscalationService(isolated_db_session, audit_service=failing_audit)
    inv_agent, pol_agent, res_agent = _mock_agents(
        inv=_inv_completed(customer.id),
        pol=_pol_conflicting(),
    )
    nodes = SupportWorkflowNodes(
        inv_agent,
        pol_agent,
        res_agent,
        escalation_service=escalation_service,
    )
    config = _trusted_config(customer.id, thread_id)
    state = {
        "thread_id": thread_id,
        "customer_id": customer.id,
        "current_stage": WorkflowStage.POLICY.value,
        "policy_result": _pol_conflicting().model_dump(mode="json"),
        "node_sequence": ["investigation_node", "policy_node"],
    }

    out = await nodes.escalation_node(state, config)
    assert out["workflow_status"] == WorkflowStatus.FAILED.value
    assert out["current_stage"] == WorkflowStage.FAILED.value
    assert out["errors"][-1]["stage"] == WorkflowStage.ESCALATION.value

    cases = list(
        isolated_db_session.scalars(
            select(EscalationCase).where(EscalationCase.workflow_id == thread_id)
        )
    )
    assert cases == []


async def test_concurrent_unique_conflict_returns_existing_case_without_duplicate_audit(
    isolated_db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    customer = _create_customer(isolated_db_session)
    thread_id = f"wf_{uuid.uuid4().hex[:24]}"
    audit_service = AuditService(isolated_db_session)
    escalation_service = EscalationService(isolated_db_session, audit_service=audit_service)

    first, created_first = escalation_service.record_escalation(
        workflow_id=thread_id,
        customer_id=customer.id,
        escalation_reason="Initial escalation reason.",
        escalation_category="conflicting_evidence",
        source_stage="policy",
        policy_references=["POL-RET-001"],
    )
    assert created_first is True

    # Simulate a race where the pre-check missed the row created by another worker.
    original_get = escalation_service.get_by_workflow_id
    call_count = 0

    def _racy_get(workflow_id: str) -> EscalationCase | None:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return None
        return original_get(workflow_id)

    monkeypatch.setattr(escalation_service, "get_by_workflow_id", _racy_get)

    second, created_second = escalation_service.record_escalation(
        workflow_id=thread_id,
        customer_id=customer.id,
        escalation_reason="Racing escalation reason.",
        escalation_category="conflicting_evidence",
        source_stage="policy",
        policy_references=["POL-RET-001"],
    )
    assert created_second is False
    assert second.id == first.id
    assert second.escalation_reason == "Initial escalation reason."

    events = list(
        isolated_db_session.scalars(
            select(AuditEvent).where(
                AuditEvent.workflow_id == thread_id,
                AuditEvent.event_type == "workflow_escalated",
            )
        )
    )
    assert len(events) == 1


async def test_non_escalation_workflow_path_creates_no_escalation_case(
    isolated_db_session: Session,
    tmp_path: Path,
) -> None:
    customer = _create_customer(isolated_db_session)
    audit_service = AuditService(isolated_db_session)
    escalation_service = EscalationService(isolated_db_session, audit_service=audit_service)
    workflow_ref_repo = WorkflowReferenceRepository(isolated_db_session)

    inv_agent, pol_agent, res_agent = _mock_agents(
        inv=_inv_completed(customer.id),
        pol=_pol_eligible(),
        res=_res_informational(customer.id),
    )
    async with open_sqlite_checkpointer(tmp_path / "checkpoints.db") as saver:
        service = SupportWorkflowService(
            investigation_agent=inv_agent,
            policy_agent=pol_agent,
            resolution_agent=res_agent,
            checkpointer=saver,
            config=WorkflowConfig(),
            escalation_service=escalation_service,
            workflow_ref_repo=workflow_ref_repo,
        )

        ctx = create_trusted_customer_context(
            customer.id, auth_source="test_server_auth", authenticated=True
        )
        snapshot = await service.start_workflow(
            WorkflowStartRequest(
                customer_request="What is the status of my order?",
            ),
            context=ctx,
        )

    assert snapshot.workflow_status == WorkflowStatus.COMPLETED
    cases = list(
        isolated_db_session.scalars(
            select(EscalationCase).where(EscalationCase.workflow_id == snapshot.thread_id)
        )
    )
    assert cases == []
    events = list(
        isolated_db_session.scalars(
            select(AuditEvent).where(
                AuditEvent.workflow_id == snapshot.thread_id,
                AuditEvent.event_type == "workflow_escalated",
            )
        )
    )
    assert events == []


async def test_escalation_uses_trusted_context_customer_id(
    isolated_db_session: Session,
) -> None:
    customer = _create_customer(isolated_db_session)
    thread_id = f"wf_{uuid.uuid4().hex[:24]}"
    audit_service = AuditService(isolated_db_session)
    escalation_service = EscalationService(isolated_db_session, audit_service=audit_service)
    inv_agent, pol_agent, res_agent = _mock_agents(
        inv=_inv_completed(customer.id),
        pol=_pol_conflicting(),
    )
    nodes = SupportWorkflowNodes(
        inv_agent,
        pol_agent,
        res_agent,
        escalation_service=escalation_service,
    )
    config = _trusted_config(customer.id, thread_id)
    spoofed_inv = _inv_completed(999999).model_dump(mode="json")
    spoofed_pol = _pol_conflicting().model_dump(mode="json")
    state = {
        "thread_id": thread_id,
        "customer_id": customer.id,
        "current_stage": WorkflowStage.POLICY.value,
        "investigation_result": spoofed_inv,
        "policy_result": spoofed_pol,
        "node_sequence": ["investigation_node", "policy_node"],
    }

    out = await nodes.escalation_node(state, config)
    assert out["workflow_status"] == WorkflowStatus.ESCALATED.value

    case = isolated_db_session.scalar(
        select(EscalationCase).where(EscalationCase.workflow_id == thread_id)
    )
    assert case is not None
    assert case.customer_id == customer.id
    assert case.customer_id != 999999
