from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import MagicMock

from fastapi import HTTPException
import pytest

from app.api.routes.reviewer import (
    acknowledge_reviewer_escalation,
    dismiss_reviewer_escalation,
    get_reviewer_workflow,
    list_reviewer_workflows,
    resolve_reviewer_escalation,
)
from app.db.models import ApprovalRequest, EscalationCase
from app.db.models.enums import ApprovalStatus, EscalationStatus
from app.schemas.reviewer_api import (
    ReviewerEscalationDismissRequest,
    ReviewerEscalationResolveRequest,
)
from app.schemas.risk_approval import create_trusted_reviewer_context
from app.services.exceptions import ResourceNotFoundError


def test_escalation_lifecycle_endpoints_resolve_workflow_reference_fallback(
    monkeypatch,
) -> None:
    reviewer = create_trusted_reviewer_context(
        reviewer_id="rev_1",
        role="senior_reviewer",
        auth_source="test",
        authenticated=True,
    )
    now = datetime.now(UTC)
    case = EscalationCase(
        escalation_id="esc_9aae04a39d2f4d688116915830ff0a6a",
        workflow_id="eebdef6c3d614bf790fe0ae41ee2401b",
        workflow_reference=None,
        customer_id=19,
        escalation_reason="Damaged item",
        escalation_category="damaged_item",
        source_stage="resolution",
        policy_references_json=["POL-DMG-001"],
        status=EscalationStatus.ACKNOWLEDGED,
        assigned_reviewer_id="rev_1",
        created_at=now,
        updated_at=now,
    )
    esc_svc = MagicMock()
    esc_svc.get_escalation_detail.return_value = (case, [])

    ref_row = MagicMock()
    ref_row.reference_number = "WF-000028"
    monkeypatch.setattr(
        "app.api.routes.reviewer.WorkflowReferenceRepository.get_by_thread_id",
        lambda self, tid: ref_row if tid == case.workflow_id else None,
    )

    session = MagicMock()
    ack = acknowledge_reviewer_escalation(
        case.escalation_id, reviewer=reviewer, escalation_service=esc_svc, session=session
    )
    assert ack.workflow_reference == "WF-000028"
    assert ack.escalation_id == case.escalation_id
    assert ack.thread_id == case.workflow_id

    res = resolve_reviewer_escalation(
        case.escalation_id,
        ReviewerEscalationResolveRequest(resolution_notes="Handled"),
        reviewer=reviewer,
        escalation_service=esc_svc,
        session=session,
    )
    assert res.workflow_reference == "WF-000028"

    dis = dismiss_reviewer_escalation(
        case.escalation_id,
        ReviewerEscalationDismissRequest(reason="Duplicate"),
        reviewer=reviewer,
        escalation_service=esc_svc,
        session=session,
    )
    assert dis.workflow_reference == "WF-000028"


def test_list_reviewer_workflows_handles_mixed_present_and_missing_references(
    monkeypatch,
) -> None:
    reviewer = create_trusted_reviewer_context(
        reviewer_id="rev_1",
        role="senior_reviewer",
        auth_source="test",
        authenticated=True,
    )
    now = datetime.now(UTC)
    old_rec = ApprovalRequest(
        approval_id="apr_old",
        workflow_id="f682880c8af04f81ab7573a94816ecea",
        customer_id=19,
        resolution_type="refund",
        amount_minor=150000,
        currency="INR",
        risk_level="medium",
        proposal_fingerprint="a" * 64,
        status=ApprovalStatus.APPROVED,
        created_at=now,
        updated_at=now,
        expires_at=now,
    )
    new_rec = ApprovalRequest(
        approval_id="apr_new",
        workflow_id="f28a0febcb194a22984d9156f2adb7d9",
        customer_id=26,
        resolution_type="refund",
        amount_minor=150000,
        currency="INR",
        risk_level="low",
        proposal_fingerprint="b" * 64,
        status=ApprovalStatus.PENDING,
        created_at=now,
        updated_at=now,
        expires_at=now,
    )
    ws_svc = MagicMock()
    ws_svc.list_approval_workflows.return_value = [old_rec, new_rec]
    monkeypatch.setattr(
        "app.api.routes.reviewer.WorkflowReferenceRepository.get_reference_map",
        lambda self, tids: {"f682880c8af04f81ab7573a94816ecea": "WF-000005"},
    )

    resp = list_reviewer_workflows(
        status=None,
        risk_level=None,
        limit=20,
        offset=0,
        reviewer=reviewer,
        workspace_service=ws_svc,
        session=MagicMock(),
    )
    assert resp.workflows[0].workflow_reference == "WF-000005"
    assert resp.workflows[0].thread_id == "f682880c8af04f81ab7573a94816ecea"
    assert resp.workflows[1].workflow_reference is None
    assert resp.workflows[1].thread_id == "f28a0febcb194a22984d9156f2adb7d9"


@pytest.mark.anyio
async def test_get_reviewer_workflow_returns_409_for_orphaned_approval_and_404_when_absent() -> None:
    reviewer = create_trusted_reviewer_context(
        reviewer_id="rev_1",
        role="senior_reviewer",
        auth_source="test",
        authenticated=True,
    )
    wf_svc = MagicMock()

    async def _missing_thread(tid, *, reviewer):
        raise ResourceNotFoundError("WorkflowThread", tid)

    wf_svc.get_workflow_state_for_reviewer = _missing_thread
    ws_svc = MagicMock()

    orphan = ApprovalRequest(
        approval_id="apr_orphan",
        workflow_id="f28a0febcb1940f9a670b501891b13c6",
        customer_id=26,
        resolution_type="refund",
        amount_minor=150000,
        currency="INR",
        risk_level="low",
        proposal_fingerprint="c" * 64,
        status=ApprovalStatus.PENDING,
        created_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
        expires_at=datetime.now(UTC),
    )
    session_with_orphan = MagicMock()
    session_with_orphan.scalar.side_effect = [orphan, MagicMock(reference_number="WF-000042")]

    with pytest.raises(HTTPException) as exc_info:
        await get_reviewer_workflow(
            "f28a0febcb1940f9a670b501891b13c6",
            reviewer=reviewer,
            workflow_service=wf_svc,
            workspace_service=ws_svc,
            session=session_with_orphan,
        )
    assert exc_info.value.status_code == 409
    detail = exc_info.value.detail
    assert isinstance(detail, dict)
    assert detail["code"] == "workflow_checkpoint_unavailable"
    assert detail["workflow_reference"] == "WF-000042"
    assert "apr_orphan" not in detail["message"]
    assert "f28a0febcb1940f9a670b501891b13c6" not in detail["message"]

    session_empty = MagicMock()
    session_empty.scalar.return_value = None
    with pytest.raises(HTTPException) as exc_404:
        await get_reviewer_workflow(
            "nonexistent_thread_id",
            reviewer=reviewer,
            workflow_service=wf_svc,
            workspace_service=ws_svc,
            session=session_empty,
        )
    assert exc_404.value.status_code == 404


def test_workflow_reference_repository_resolve_thread_id(isolated_db_session) -> None:
    from app.repositories.workflow_reference_repository import WorkflowReferenceRepository

    repo = WorkflowReferenceRepository(isolated_db_session)
    ref = repo.get_or_create_reference("thread_resolve_test_1", customer_id=1)
    assert repo.resolve_thread_id(ref.reference_number) == "thread_resolve_test_1"
    assert repo.resolve_thread_id("thread_resolve_test_1") == "thread_resolve_test_1"
