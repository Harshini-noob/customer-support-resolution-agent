from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.db.base import Base
from app.db.models import ApprovalRequest, ApprovalStatus, WorkflowReference
from app.db.models.workflow_reference import format_workflow_reference
from app.repositories.workflow_reference_repository import WorkflowReferenceRepository
from app.schemas.customer_api import (
    CustomerWorkflowDetailResponse,
    CustomerWorkflowSummaryResponse,
)
from app.schemas.reviewer_api import (
    ReviewerAuditListResponse,
    ReviewerWorkflowDetailResponse,
    to_reviewer_queue_item,
)
from app.workflows.state import WorkflowExecutionResult, WorkflowStage, WorkflowStatus


def test_format_workflow_reference() -> None:
    assert format_workflow_reference(1) == "WF-000001"
    assert format_workflow_reference(42) == "WF-000042"
    assert format_workflow_reference(123456) == "WF-123456"
    with pytest.raises(ValueError):
        format_workflow_reference(0)


def test_sequential_unique_and_immutable_workflow_references(
    isolated_db_session: Session,
) -> None:
    repo = WorkflowReferenceRepository(isolated_db_session)

    ref1 = repo.get_or_create_reference("a" * 32, customer_id=19)
    ref2 = repo.get_or_create_reference("b" * 32, customer_id=19)
    ref3 = repo.get_or_create_reference("c" * 32, customer_id=20)
    isolated_db_session.flush()

    assert ref1.reference_number.startswith("WF-")
    assert ref2.reference_number.startswith("WF-")
    assert ref3.reference_number.startswith("WF-")
    assert ref1.id < ref2.id < ref3.id
    assert ref2.reference_number == format_workflow_reference(ref2.id)
    assert ref3.reference_number == format_workflow_reference(ref3.id)
    assert len({ref1.reference_number, ref2.reference_number, ref3.reference_number}) == 3

    # Immutability: repeated lookup/creation returns the exact same reference
    ref1_again = repo.get_or_create_reference("a" * 32, customer_id=999)
    assert ref1_again.id == ref1.id
    assert ref1_again.reference_number == ref1.reference_number

    ref_map = repo.get_reference_map(["a" * 32, "c" * 32, "missing"])
    assert ref_map == {
        "a" * 32: ref1.reference_number,
        "c" * 32: ref3.reference_number,
    }


def test_concurrent_workflow_reference_creation_produces_unique_references(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "concurrent_refs.db"
    engine = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"timeout": 15},
    )
    WorkflowReference.__table__.create(engine)
    SessionFactory = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    def _create(idx: int) -> str:
        with SessionFactory() as session:
            repo = WorkflowReferenceRepository(session)
            row = repo.get_or_create_reference(f"thread_{idx:03d}", customer_id=19)
            session.commit()
            return row.reference_number

    with ThreadPoolExecutor(max_workers=4) as pool:
        refs = list(pool.map(_create, range(12)))

    assert len(refs) == 12
    assert len(set(refs)) == 12
    assert all(r.startswith("WF-") and len(r) == 9 for r in refs)


def test_api_schemas_include_workflow_reference_while_preserving_uuid() -> None:
    from datetime import UTC, datetime

    now = datetime.now(UTC)
    uid = "f682880c8af04f81ab7573a94816ecea"

    summary = CustomerWorkflowSummaryResponse(
        thread_id=uid,
        workflow_reference="WF-000005",
        current_stage=WorkflowStage.COMPLETED,
        workflow_status=WorkflowStatus.COMPLETED,
        needs_information=False,
        started_at=now.isoformat(),
        updated_at=now.isoformat(),
    )
    assert summary.thread_id == uid
    assert summary.workflow_reference == "WF-000005"

    detail = CustomerWorkflowDetailResponse(
        thread_id=uid,
        workflow_reference="WF-000005",
        current_stage=WorkflowStage.COMPLETED,
        workflow_status=WorkflowStatus.COMPLETED,
        resumed=False,
        needs_information=False,
        started_at=now.isoformat(),
        updated_at=now.isoformat(),
    )
    assert detail.workflow_reference == "WF-000005"

    approval = ApprovalRequest(
        approval_id="apr_test_1",
        workflow_id=uid,
        customer_id=19,
        resolution_type="refund",
        amount_minor=75000,
        currency="INR",
        risk_level="medium",
        status=ApprovalStatus.PENDING,
        proposal_fingerprint="fp_1",
        created_at=now,
        updated_at=now,
    )
    queue_item = to_reviewer_queue_item(approval, workflow_reference="WF-000005")
    assert queue_item.thread_id == uid
    assert queue_item.workflow_reference == "WF-000005"

    rev_detail = ReviewerWorkflowDetailResponse(
        thread_id=uid,
        workflow_reference="WF-000005",
        customer_id=19,
        current_stage=WorkflowStage.COMPLETED,
        workflow_status=WorkflowStatus.COMPLETED,
        resumed=False,
        started_at=now.isoformat(),
        updated_at=now.isoformat(),
    )
    assert rev_detail.workflow_reference == "WF-000005"

    audit_list = ReviewerAuditListResponse(
        thread_id=uid,
        workflow_reference="WF-000005",
        events=[],
    )
    assert audit_list.workflow_reference == "WF-000005"
