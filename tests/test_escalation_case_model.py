from __future__ import annotations

import uuid
from datetime import UTC, datetime

import pytest
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import inspect
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.models import (
    ApprovalRequest,
    ApprovalStatus,
    AuditEvent,
    Base,
    Customer,
    EscalationCase,
    EscalationStatus,
)


def _create_customer(session: Session) -> Customer:
    cust = Customer(
        name="Escalation Test Customer",
        email=f"esc-test-{uuid.uuid4().hex[:12]}@example.com",
    )
    session.add(cust)
    session.flush()
    return cust


def test_escalation_case_creation_defaults_and_all_statuses(
    isolated_db_session: Session,
) -> None:
    customer = _create_customer(isolated_db_session)

    for status in (
        EscalationStatus.OPEN,
        EscalationStatus.ACKNOWLEDGED,
        EscalationStatus.RESOLVED,
        EscalationStatus.DISMISSED,
    ):
        case = EscalationCase(
            escalation_id=f"esc_{uuid.uuid4().hex[:16]}",
            workflow_id=f"wf_{uuid.uuid4().hex[:24]}",
            workflow_reference=None,
            customer_id=customer.id,
            escalation_reason="Special circumstances require supervisor review.",
            escalation_category="special_circumstances",
            source_stage="resolution",
            policy_references_json=["POL-RET-001"],
            status=status,
        )
        isolated_db_session.add(case)
        isolated_db_session.flush()

        assert case.id is not None
        assert case.status == status
        assert case.assigned_reviewer_id is None
        assert case.resolution_notes is None
        assert case.acknowledged_at is None
        assert case.resolved_at is None
        assert case.workflow_reference is None
        assert case.policy_references_json == ["POL-RET-001"]
        assert case.created_at is not None
        assert case.updated_at is not None


def test_escalation_case_unique_workflow_id_and_customer_fk(
    isolated_db_session: Session,
) -> None:
    customer = _create_customer(isolated_db_session)
    shared_wf = f"wf_{uuid.uuid4().hex[:24]}"

    first = EscalationCase(
        escalation_id=f"esc_{uuid.uuid4().hex[:16]}",
        workflow_id=shared_wf,
        workflow_reference="WF-000099",
        customer_id=customer.id,
        escalation_reason="Conflicting policy evidence.",
        escalation_category="conflicting_evidence",
        source_stage="policy",
        policy_references_json=["POL-RET-001", "POL-REF-001"],
    )
    isolated_db_session.add(first)
    isolated_db_session.flush()
    assert first.status == EscalationStatus.OPEN

    # Duplicate workflow_id must fail via UNIQUE(workflow_id)
    dup = EscalationCase(
        escalation_id=f"esc_{uuid.uuid4().hex[:16]}",
        workflow_id=shared_wf,
        customer_id=customer.id,
        escalation_reason="Duplicate attempt.",
        escalation_category="conflicting_evidence",
        source_stage="policy",
        policy_references_json=[],
    )
    with pytest.raises(IntegrityError):
        with isolated_db_session.begin_nested():
            isolated_db_session.add(dup)
            isolated_db_session.flush()

    # Non-existent customer_id must fail via FK constraint
    bad_fk = EscalationCase(
        escalation_id=f"esc_{uuid.uuid4().hex[:16]}",
        workflow_id=f"wf_{uuid.uuid4().hex[:24]}",
        customer_id=999_999_999,
        escalation_reason="Invalid customer FK.",
        escalation_category="general",
        source_stage="investigation",
        policy_references_json=[],
    )
    with pytest.raises(IntegrityError):
        with isolated_db_session.begin_nested():
            isolated_db_session.add(bad_fk)
            isolated_db_session.flush()


def test_escalation_case_metadata_indexes_migration_and_existing_models(
    isolated_db_session: Session,
) -> None:
    # 1. Verify SQLAlchemy metadata discovery & indexes
    assert "escalation_cases" in Base.metadata.tables
    table = Base.metadata.tables["escalation_cases"]
    index_names = {idx.name for idx in table.indexes}
    assert "ix_escalation_cases_status_created_at" in index_names

    inspector = inspect(isolated_db_session.bind)
    db_indexes = {idx["name"] for idx in inspector.get_indexes("escalation_cases")}
    assert "ix_escalation_cases_status_created_at" in db_indexes

    fks = inspector.get_foreign_keys("escalation_cases")
    assert any(
        fk["referred_table"] == "customers" and fk["constrained_columns"] == ["customer_id"]
        for fk in fks
    )

    # 2. Verify Alembic migration chain (a7c4e9b1d2f6 -> b8e2f4a6c9d1 -> c4d7a1e9f2b3 head)
    script = ScriptDirectory.from_config(Config("alembic.ini"))
    head = script.get_current_head()
    assert head == "c4d7a1e9f2b3"
    head_rev = script.get_revision(head)
    assert head_rev is not None and head_rev.down_revision == "b8e2f4a6c9d1"
    prev_rev = script.get_revision("b8e2f4a6c9d1")
    assert prev_rev is not None and prev_rev.down_revision == "a7c4e9b1d2f6"
    rev = script.get_revision("a7c4e9b1d2f6")
    assert rev is not None and rev.down_revision == "f3b8c9d2e1a4"

    # 3. Verify ApprovalRequest and AuditEvent remain unaffected
    customer = _create_customer(isolated_db_session)
    wf_id = f"wf_{uuid.uuid4().hex[:24]}"
    apr = ApprovalRequest(
        approval_id=f"apr_{uuid.uuid4().hex[:16]}",
        workflow_id=wf_id,
        customer_id=customer.id,
        proposal_fingerprint="f" * 64,
        resolution_type="refund",
        amount_minor=10000,
        currency="INR",
        risk_level="medium",
        risk_assessment_json={"risk_level": "medium"},
        status=ApprovalStatus.PENDING,
        expires_at=datetime.now(UTC),
    )
    evt = AuditEvent(
        event_id=f"evt_{uuid.uuid4().hex[:16]}",
        workflow_id=wf_id,
        customer_id=customer.id,
        event_type="risk_assessed",
        actor_type="system",
        metadata_json={"ok": True},
    )
    isolated_db_session.add_all([apr, evt])
    isolated_db_session.flush()
    assert apr.id is not None and evt.id is not None
