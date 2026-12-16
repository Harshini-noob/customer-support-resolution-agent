from __future__ import annotations

from datetime import UTC, datetime, timedelta
import uuid

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import ApprovalRequest, Customer, EscalationCase, WorkflowReference
from app.db.models.enums import ApprovalStatus, EscalationStatus
from app.repositories.workflow_reference_repository import WorkflowReferenceRepository
from app.services.audit_service import AuditService
from app.services.escalation_service import EscalationService
from app.services.human_approval_service import HumanApprovalService
from app.workflows.service import SupportWorkflowService
from scripts.backfill_workflow_references import run_backfill


def test_sequential_wf_reference_generation_and_non_reuse(
    isolated_db_session: Session,
) -> None:
    repo = WorkflowReferenceRepository(isolated_db_session)
    t1 = uuid.uuid4().hex
    t2 = uuid.uuid4().hex
    r1 = repo.get_or_create_reference(t1, customer_id=1)
    r2 = repo.get_or_create_reference(t2, customer_id=1)

    assert r1.reference_number.startswith("WF-")
    assert len(r1.reference_number) == 9
    assert r2.id > r1.id
    assert r2.reference_number == f"WF-{r2.id:06d}"

    # Idempotent repeat lookup returns exact same reference
    r1_again = repo.get_or_create_reference(t1, customer_id=1)
    assert r1_again.reference_number == r1.reference_number

    # Deleting r2 does not reuse its sequence number for t3
    isolated_db_session.delete(r2)
    isolated_db_session.flush()
    t3 = uuid.uuid4().hex
    r3 = repo.get_or_create_reference(t3, customer_id=1)
    assert r3.id > r2.id
    assert r3.reference_number != r2.reference_number


def test_multiple_approvals_and_escalations_share_single_wf_reference(
    isolated_db_session: Session,
) -> None:
    cust = Customer(name="Ref Test", email=f"ref-{uuid.uuid4().hex[:6]}@example.com")
    isolated_db_session.add(cust)
    isolated_db_session.flush()

    tid = uuid.uuid4().hex
    now = datetime.now(UTC)
    esc_svc = EscalationService(isolated_db_session, audit_service=AuditService(isolated_db_session))
    case, created = esc_svc.record_escalation(
        workflow_id=tid,
        customer_id=cust.id,
        escalation_reason="Needs human review",
        escalation_category="undetermined_policy",
        source_stage="resolution",
        policy_references=["POL-REF-001"],
    )
    assert created is True
    assert case.workflow_reference is not None
    assert case.workflow_reference.startswith("WF-")

    apr = ApprovalRequest(
        approval_id=f"apr_{uuid.uuid4().hex}",
        workflow_id=tid,
        customer_id=cust.id,
        proposal_fingerprint="a" * 64,
        resolution_type="refund",
        amount_minor=10000,
        currency="INR",
        risk_level="medium",
        status=ApprovalStatus.PENDING,
        expires_at=now + timedelta(hours=24),
    )
    isolated_db_session.add(apr)
    isolated_db_session.flush()

    ref_map = WorkflowReferenceRepository(isolated_db_session).get_reference_map([tid])
    assert ref_map[tid] == case.workflow_reference


def test_backfill_is_idempotent_and_preserves_existing_references(
    isolated_db_session: Session,
    tmp_path,
) -> None:
    cust = Customer(name="Backfill Test", email=f"bf-{uuid.uuid4().hex[:6]}@example.com")
    isolated_db_session.add(cust)
    isolated_db_session.flush()

    repo = WorkflowReferenceRepository(isolated_db_session)
    existing_tid = uuid.uuid4().hex
    existing_ref = repo.get_or_create_reference(existing_tid, customer_id=cust.id)

    orphan_tid = uuid.uuid4().hex
    now = datetime.now(UTC)
    isolated_db_session.add(
        ApprovalRequest(
            approval_id=f"apr_{uuid.uuid4().hex}",
            workflow_id=orphan_tid,
            customer_id=cust.id,
            proposal_fingerprint="b" * 64,
            resolution_type="refund",
            amount_minor=10000,
            currency="INR",
            risk_level="low",
            status=ApprovalStatus.PENDING,
            expires_at=now + timedelta(hours=24),
        )
    )
    isolated_db_session.flush()

    empty_cp = tmp_path / "empty_cp.db"
    dry = run_backfill(isolated_db_session, checkpoint_path=empty_cp, apply=False)
    assert dry.workflows_assigned >= 1

    applied = run_backfill(isolated_db_session, checkpoint_path=empty_cp, apply=True)
    assert applied.applied is True
    assert applied.workflows_assigned >= 1

    # Existing reference preserved unchanged
    assert repo.get_by_thread_id(existing_tid).reference_number == existing_ref.reference_number
    # Orphan workflow received a WF-XXXXXX reference
    orphan_ref = repo.get_by_thread_id(orphan_tid)
    assert orphan_ref is not None
    assert orphan_ref.reference_number.startswith("WF-")

    # Second run is a clean no-op
    second = run_backfill(isolated_db_session, checkpoint_path=empty_cp, apply=False)
    assert second.workflows_assigned == 0
    assert second.escalation_cases_updated == 0


def test_support_workflow_service_auto_wires_workflow_ref_repo_from_service_session(
    isolated_db_session: Session,
) -> None:
    apr_svc = HumanApprovalService(isolated_db_session)
    from unittest.mock import MagicMock

    svc = SupportWorkflowService(
        investigation_agent=MagicMock(),
        policy_agent=MagicMock(),
        resolution_agent=MagicMock(),
        checkpointer=MagicMock(),
        approval_service=apr_svc,
        workflow_ref_repo=None,
    )
    assert svc._workflow_ref_repo is not None
    tid = uuid.uuid4().hex
    resolved = svc._resolve_reference(tid, customer_id=1, create_if_missing=True)
    assert resolved is not None and resolved.startswith("WF-")
