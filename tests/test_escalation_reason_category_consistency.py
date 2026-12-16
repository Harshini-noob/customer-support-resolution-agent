from __future__ import annotations

import uuid
from collections.abc import Generator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agents import (
    AgentErrorCode,
    AgentStatus,
    InvestigationAgentResult,
    PolicyAgentResult,
    PolicyAgentStatus,
    ResolutionAgentError,
    ResolutionAgentResult,
    ResolutionErrorCode,
    ResolutionProposal,
    ResolutionStatus,
    ResolutionType,
)
from app.auth import AuthService, create_access_token
from app.core.config import settings
from app.db.models import AccountRole, AuditEvent, Customer, EscalationCase, EscalationStatus
from app.db.session import get_db
from app.main import app
from app.repositories.workflow_reference_repository import WorkflowReferenceRepository
from app.services.audit_service import AuditService
from app.services.escalation_service import EscalationService
from app.tools import create_trusted_customer_context
from app.workflows import WorkflowStage, WorkflowStatus
from app.workflows.nodes import SupportWorkflowNodes

_TEST_JWT_SECRET = "test-esc-consistency-jwt-secret-32-bytes!"


@pytest.fixture(autouse=True)
def configure_jwt(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "AUTH_JWT_SECRET", SecretStr(_TEST_JWT_SECRET))


class _DummyInv:
    async def run(self, request, *, context=None) -> InvestigationAgentResult:
        return InvestigationAgentResult(
            customer_id=context.customer_id,
            original_request=request.customer_request,
            status=AgentStatus.COMPLETED,
            investigation_summary="ok",
            verified_facts=["ok"],
            tools_invoked=[],
            evidence_references=[],
            customer_facing_response="ok",
        )


class _DummyPol:
    async def run(self, request) -> PolicyAgentResult:
        return PolicyAgentResult(status=PolicyAgentStatus.ASSESSED)


class _DummyRes:
    def __init__(self, result: ResolutionAgentResult | None = None) -> None:
        self._result = result

    async def run(self, request, *, context=None) -> ResolutionAgentResult:
        assert self._result is not None
        return self._result


def _nodes(
    *,
    escalation_service: EscalationService | None = None,
    res_result: ResolutionAgentResult | None = None,
) -> SupportWorkflowNodes:
    return SupportWorkflowNodes(
        investigation_agent=_DummyInv(),  # type: ignore[arg-type]
        policy_agent=_DummyPol(),  # type: ignore[arg-type]
        resolution_agent=_DummyRes(res_result),  # type: ignore[arg-type]
        escalation_service=escalation_service,
    )


def _ctx_cfg(customer_id: int, thread_id: str) -> dict[str, Any]:
    return {
        "configurable": {
            "thread_id": thread_id,
            "trusted_customer_context": create_trusted_customer_context(
                customer_id, auth_source="test", authenticated=True
            ),
        }
    }


@pytest.mark.parametrize(
    ("state", "expected_category", "expected_substr"),
    [
        # Unsupported automated execution action
        (
            {
                "escalation_reason": "Workflow escalated for human review.",
                "errors": [{"code": "unsupported_execution_action", "message": "x"}],
                "resolution_result": {
                    "status": ResolutionStatus.VALIDATED.value,
                    "proposal": {"resolution_type": ResolutionType.RETURN_REJECTION.value},
                },
            },
            "unsupported_execution_action",
            "Resolution type 'return_rejection' is not supported for automated execution",
        ),
        # Policy triggers
        (
            {
                "policy_result": {
                    "status": PolicyAgentStatus.CONFLICTING_EVIDENCE.value,
                    "uncertainty_explanation": "Two clauses disagree.",
                }
            },
            "conflicting_evidence",
            "Two clauses disagree.",
        ),
        (
            {
                "policy_result": {
                    "status": PolicyAgentStatus.UNDETERMINED.value,
                    "uncertainty_explanation": "Delivery date missing.",
                }
            },
            "undetermined_policy",
            "Delivery date missing.",
        ),
        (
            {
                "policy_result": {
                    "status": PolicyAgentStatus.NO_RELEVANT_EVIDENCE.value,
                    "uncertainty_explanation": "No published policy matched.",
                }
            },
            "no_relevant_evidence",
            "No published policy matched.",
        ),
        (
            {
                "policy_result": {
                    "status": PolicyAgentStatus.RETRIEVAL_UNAVAILABLE.value,
                }
            },
            "policy_unavailable",
            "Policy evaluation could not be completed",
        ),
        # Resolution triggers (previously ignored by _select_escalation_reason!)
        (
            {
                "escalation_reason": None,
                "policy_result": {"status": PolicyAgentStatus.ASSESSED.value},
                "resolution_result": {
                    "status": ResolutionStatus.REQUIRES_HUMAN_REVIEW.value,
                    "proposal": {
                        "resolution_type": ResolutionType.ESCALATION.value,
                        "rejection_or_escalation_reason": "Special circumstance: damaged shipment.",
                    },
                },
            },
            "special_circumstances",
            "Special circumstance: damaged shipment.",
        ),
        (
            {
                "escalation_reason": None,
                "policy_result": {"status": PolicyAgentStatus.ASSESSED.value},
                "resolution_result": {
                    "status": ResolutionStatus.REQUIRES_HUMAN_REVIEW.value,
                    "proposal": {"resolution_type": ResolutionType.ESCALATION.value},
                },
            },
            "resolution_escalated",
            "Resolution requires human specialist review.",
        ),
        (
            {
                "escalation_reason": None,
                "policy_result": {"status": PolicyAgentStatus.ASSESSED.value},
                "resolution_result": {
                    "status": ResolutionStatus.UNDETERMINED.value,
                },
            },
            "undetermined_resolution",
            "Resolution outcome could not be determined",
        ),
        (
            {
                "escalation_reason": None,
                "policy_result": {"status": PolicyAgentStatus.ASSESSED.value},
                "resolution_result": {
                    "status": ResolutionStatus.FAILED.value,
                    "error": {
                        "code": ResolutionErrorCode.INTERNAL_SERVICE_ERROR.value,
                        "message": "SECRET_TRACEBACK postgres://user:pw@host",
                    },
                },
            },
            "resolution_failed",
            "technical issue",
        ),
        # Investigation triggers
        (
            {
                "investigation_result": {
                    "status": AgentStatus.NEEDS_CLARIFICATION.value,
                    "customer_facing_response": "Please share your order number.",
                }
            },
            "investigation_incomplete",
            "Please share your order number.",
        ),
        (
            {
                "investigation_result": {
                    "status": AgentStatus.PARTIAL.value,
                    "error": {"code": AgentErrorCode.TOOL_EXECUTION_FAILURE.value, "message": "SQL_SECRET"},
                }
            },
            "investigation_incomplete",
            "Investigation could not be completed and requires human review.",
        ),
        (
            {
                "investigation_result": {
                    "status": AgentStatus.MAX_ROUNDS_REACHED.value,
                    "customer_facing_response": "Need a specialist to continue.",
                }
            },
            "investigation_incomplete",
            "Need a specialist to continue.",
        ),
        (
            {
                "investigation_result": {
                    "status": AgentStatus.ESCALATED.value,
                    "needs_escalation": True,
                }
            },
            "special_circumstances",
            "Investigation requires human specialist escalation.",
        ),
        # Missing reason and trigger -> safe generic fallback
        ({}, "general", "Workflow escalated for human review."),
    ],
)
def test_escalation_trigger_category_and_reason_mapping(
    state: dict[str, Any],
    expected_category: str,
    expected_substr: str,
) -> None:
    reason = SupportWorkflowNodes._select_escalation_reason(state)  # type: ignore[arg-type]
    category = SupportWorkflowNodes._derive_escalation_category(
        state,  # type: ignore[arg-type]
        resolved_reason=reason,
    )
    assert category == expected_category
    assert expected_substr in reason
    assert "SECRET_TRACEBACK" not in reason
    assert "postgres://" not in reason
    assert "SQL_SECRET" not in reason


@pytest.mark.anyio
async def test_generic_placeholders_do_not_mask_specific_reasons_and_specific_preserved() -> None:
    nodes = _nodes()

    # Generic placeholder from resolution_node must not mask specific policy explanation
    overridden = await nodes.escalation_node(
        {
            "thread_id": "wf_generic_override",
            "node_sequence": [],
            "escalation_reason": "Human review required for resolution.",
            "policy_result": {
                "status": PolicyAgentStatus.UNDETERMINED.value,
                "uncertainty_explanation": "Missing return inspection report.",
            },
        },  # type: ignore[arg-type]
        config={},
    )
    assert overridden["escalation_reason"] == "Missing return inspection report."

    # Specific existing reason is never overwritten
    preserved = await nodes.escalation_node(
        {
            "thread_id": "wf_specific_keep",
            "node_sequence": [],
            "escalation_reason": "Order is past the 30-day eligibility window.",
            "policy_result": {
                "status": PolicyAgentStatus.UNDETERMINED.value,
                "uncertainty_explanation": "Should not replace specific reason.",
            },
        },  # type: ignore[arg-type]
        config={},
    )
    assert preserved["escalation_reason"] == "Order is past the 30-day eligibility window."

    # Non-default generic text is retained only when no more specific source exists
    kept_generic = await nodes.escalation_node(
        {
            "thread_id": "wf_approval_generic",
            "node_sequence": [],
            "escalation_reason": "No proposal available for approval.",
        },  # type: ignore[arg-type]
        config={},
    )
    assert kept_generic["escalation_reason"] == "No proposal available for approval."


@pytest.mark.anyio
async def test_resolution_node_masks_technical_error_messages_but_keeps_domain_messages() -> None:
    tech_res = ResolutionAgentResult(
        customer_id=1,
        order_id=10,
        status=ResolutionStatus.REQUIRES_HUMAN_REVIEW,
        error=ResolutionAgentError(
            code=ResolutionErrorCode.PROVIDER_UNAVAILABLE,
            message="RAW_HTTP_502 http://internal-llm:11434/api/chat secret_token=abc",
        ),
        human_review_recommended=True,
    )
    nodes_tech = _nodes(res_result=tech_res)
    out_tech = await nodes_tech.resolution_node(
        {
            "thread_id": "wf_res_tech",
            "customer_id": 1,
            "customer_request": "Refund please",
            "node_sequence": [],
            "errors": [],
            "investigation_result": _DummyInv_dict(1),
            "policy_result": {"status": PolicyAgentStatus.ASSESSED.value},
        },  # type: ignore[arg-type]
        config=_ctx_cfg(1, "wf_res_tech"),
    )
    assert out_tech["workflow_status"] == WorkflowStatus.ESCALATED.value
    assert "RAW_HTTP_502" not in out_tech["escalation_reason"]
    assert "secret_token" not in out_tech["escalation_reason"]
    assert "technical issue" in out_tech["escalation_reason"]

    domain_res = ResolutionAgentResult(
        customer_id=1,
        order_id=10,
        status=ResolutionStatus.UNDETERMINED,
        error=ResolutionAgentError(
            code=ResolutionErrorCode.INSUFFICIENT_EVIDENCE,
            message="No selected refund items provided for refund verification.",
        ),
        human_review_recommended=True,
    )
    nodes_dom = _nodes(res_result=domain_res)
    out_dom = await nodes_dom.resolution_node(
        {
            "thread_id": "wf_res_dom",
            "customer_id": 1,
            "customer_request": "Refund please",
            "node_sequence": [],
            "errors": [],
            "investigation_result": _DummyInv_dict(1),
            "policy_result": {"status": PolicyAgentStatus.ASSESSED.value},
        },  # type: ignore[arg-type]
        config=_ctx_cfg(1, "wf_res_dom"),
    )
    assert (
        out_dom["escalation_reason"]
        == "No selected refund items provided for refund verification."
    )


def _DummyInv_dict(customer_id: int) -> dict[str, Any]:
    return InvestigationAgentResult(
        customer_id=customer_id,
        original_request="Refund please",
        status=AgentStatus.COMPLETED,
        investigation_summary="ok",
        verified_facts=["ok"],
        tools_invoked=[],
        evidence_references=[],
        customer_facing_response="ok",
    ).model_dump(mode="json")


@pytest.mark.anyio
async def test_persistence_idempotency_and_reviewer_api_consistency(
    isolated_db_session: Session,
) -> None:
    cust = Customer(
        name="Esc Consistency Cust",
        email=f"esc-cons-{uuid.uuid4().hex[:8]}@example.com",
    )
    isolated_db_session.add(cust)
    isolated_db_session.flush()

    audit = AuditService(isolated_db_session)
    esc_svc = EscalationService(isolated_db_session, audit_service=audit)
    nodes = _nodes(escalation_service=esc_svc)

    wf_id = f"wf_esc_unsup_{uuid.uuid4().hex[:12]}"
    state: dict[str, Any] = {
        "thread_id": wf_id,
        "customer_id": cust.id,
        "current_stage": WorkflowStage.ESCALATION.value,
        "node_sequence": ["execution_node"],
        "errors": [{"code": "unsupported_execution_action", "message": "x"}],
        "resolution_result": {
            "status": ResolutionStatus.VALIDATED.value,
            "proposal": {"resolution_type": ResolutionType.RETURN_REJECTION.value},
        },
        "policy_result": {
            "status": PolicyAgentStatus.ASSESSED.value,
            "supporting_citations": [
                {
                    "policy_id": "POL-RET-001",
                    "policy_title": "Return Policy",
                    "policy_version": "1.0.0",
                    "chunk_id": 1,
                    "section": "Rules",
                    "supporting_text": "30 days",
                }
            ],
        },
        "escalation_reason": "Workflow escalated for human review.",
    }
    first = await nodes.escalation_node(
        state,  # type: ignore[arg-type]
        config=_ctx_cfg(cust.id, wf_id),
    )
    assert first["workflow_status"] == WorkflowStatus.ESCALATED.value
    assert (
        first["escalation_reason"]
        == "Resolution type 'return_rejection' is not supported for automated execution and requires specialist review."
    )

    # Repeated persistence call must be idempotent and never overwrite original reason/category
    case_dup, created = esc_svc.record_escalation(
        workflow_id=wf_id,
        customer_id=cust.id,
        escalation_reason="Different overwritten reason",
        escalation_category="general",
        source_stage="escalation",
    )
    assert created is False
    assert case_dup.escalation_category == "unsupported_execution_action"
    assert case_dup.escalation_reason == first["escalation_reason"]
    assert case_dup.status == EscalationStatus.OPEN
    assert (
        len(
            list(
                isolated_db_session.scalars(
                    select(AuditEvent).where(
                        AuditEvent.workflow_id == wf_id,
                        AuditEvent.event_type == "workflow_escalated",
                    )
                ).all()
            )
        )
        == 1
    )

    # Historical general record remains readable alongside new category
    hist_wf = f"wf_esc_hist_{uuid.uuid4().hex[:12]}"
    ref_hist = WorkflowReferenceRepository(isolated_db_session).get_or_create_reference(
        hist_wf, customer_id=cust.id
    )
    hist_case, hist_created = esc_svc.record_escalation(
        workflow_id=hist_wf,
        customer_id=cust.id,
        escalation_reason="Workflow escalated for human review.",
        escalation_category="",
        source_stage="escalation",
        workflow_reference=ref_hist.reference_number,
    )
    assert hist_created is True
    assert hist_case.escalation_category == "general"

    # Reviewer API returns exact persisted values and enforces auth boundaries
    auth = AuthService(isolated_db_session)
    rev_acc = auth.provision_reviewer_account(
        email=f"rev-{uuid.uuid4().hex[:8]}@example.com",
        password="StrongPassword!123",
        reviewer_id=f"rev_{uuid.uuid4().hex[:8]}",
    )
    cust_acc = auth.provision_customer_account(
        email=cust.email,
        password="StrongPassword!123",
        customer_id=cust.id,
    )
    rev_token = create_access_token(account_id=rev_acc.id, role=AccountRole.REVIEWER).access_token
    cust_token = create_access_token(account_id=cust_acc.id, role=AccountRole.CUSTOMER).access_token

    def _override_db() -> Generator[Session, None, None]:
        yield isolated_db_session

    app.dependency_overrides[get_db] = _override_db
    try:
        with TestClient(app) as client:
            assert client.get("/api/v1/reviewer/escalations").status_code == 401
            assert (
                client.get(
                    "/api/v1/reviewer/escalations",
                    headers={"Authorization": f"Bearer {cust_token}"},
                ).status_code
                == 403
            )

            filtered = client.get(
                "/api/v1/reviewer/escalations?category=unsupported_execution_action",
                headers={"Authorization": f"Bearer {rev_token}"},
            )
            assert filtered.status_code == 200
            items = filtered.json()["escalations"]
            matched = [i for i in items if i["escalation_id"] == case_dup.escalation_id]
            assert len(matched) == 1
            assert matched[0]["escalation_category"] == "unsupported_execution_action"
            assert matched[0]["escalation_reason"] == first["escalation_reason"]

            detail = client.get(
                f"/api/v1/reviewer/escalations/{case_dup.escalation_id}",
                headers={"Authorization": f"Bearer {rev_token}"},
            )
            assert detail.status_code == 200
            body = detail.json()
            assert body["escalation_category"] == "unsupported_execution_action"
            assert body["escalation_reason"] == first["escalation_reason"]
            assert body["policy_references"] == ["POL-RET-001"]

            hist_detail = client.get(
                f"/api/v1/reviewer/escalations/{hist_case.escalation_id}",
                headers={"Authorization": f"Bearer {rev_token}"},
            )
            assert hist_detail.status_code == 200
            assert hist_detail.json()["escalation_category"] == "general"
            assert hist_detail.json()["escalation_reason"] == "Workflow escalated for human review."
    finally:
        app.dependency_overrides.pop(get_db, None)
