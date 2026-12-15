from __future__ import annotations

import hashlib
import sqlite3
import uuid
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import (
    AuditEvent,
    Customer,
    EscalationCase,
    EscalationStatus,
    WorkflowReference,
)
from app.repositories.workflow_reference_repository import WorkflowReferenceRepository
from app.services.audit_service import AuditService
from app.services.exceptions import ValidationError
import scripts.backfill_historical_escalations as backfill_mod
from scripts.backfill_historical_escalations import (
    deterministic_escalation_id,
    main,
    run_backfill,
)


def _create_customer(session: Session) -> Customer:
    cust = Customer(
        name="Historical Backfill Customer",
        email=f"hist-esc-{uuid.uuid4().hex[:10]}@example.com",
    )
    session.add(cust)
    session.flush()
    return cust


def _write_sqlite_checkpoints(
    db_path: Path,
    entries: list[tuple[str, str, dict]],
) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE checkpoints (
                thread_id TEXT NOT NULL,
                checkpoint_ns TEXT NOT NULL DEFAULT '',
                checkpoint_id TEXT NOT NULL,
                parent_checkpoint_id TEXT,
                type TEXT,
                checkpoint BLOB,
                metadata BLOB,
                PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
            )
            """
        )
        serde = JsonPlusSerializer()
        for thread_id, checkpoint_id, channel_values in entries:
            ctype, blob = serde.dumps_typed({"channel_values": channel_values})
            conn.execute(
                """
                INSERT INTO checkpoints (
                    thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata
                ) VALUES (?, '', ?, NULL, ?, ?, NULL)
                """,
                (thread_id, checkpoint_id, ctype, blob),
            )
        conn.commit()
    finally:
        conn.close()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _wf28_like_payload(thread_id: str, customer_id: int) -> dict:
    return {
        "thread_id": thread_id,
        "customer_id": customer_id,
        "workflow_status": "escalated",
        "current_stage": "escalation",
        "node_sequence": [
            "investigation_node",
            "policy_node",
            "resolution_node",
            "escalation_node",
        ],
        "escalation_reason": (
            "Customer request mentions potential special circumstances (damaged). "
            "Under POL-RET-001 Section 3 (Exceptions), requests involving special "
            "circumstances require human supervisor review."
        ),
        "investigation_result": {
            "status": "completed",
            "needs_escalation": False,
        },
        "policy_result": {
            "status": "assessed",
            "assessments": [
                {
                    "policy_id": "POL-RET-001",
                    "citations": [{"policy_id": "POL-RET-001"}],
                }
            ],
            "supporting_citations": [{"policy_id": "POL-RET-001"}],
        },
        "resolution_result": {
            "status": "requires_human_review",
            "proposal": {"resolution_type": "escalation"},
        },
    }


def test_discovery_dry_run_and_sqlite_unchanged(
    isolated_db_session: Session,
    tmp_path: Path,
) -> None:
    customer = _create_customer(isolated_db_session)
    wf_esc = f"wf_{uuid.uuid4().hex[:24]}"
    wf_done = f"wf_{uuid.uuid4().hex[:24]}"
    ref_esc = WorkflowReferenceRepository(isolated_db_session).get_or_create_reference(
        wf_esc, customer_id=customer.id
    )
    WorkflowReferenceRepository(isolated_db_session).get_or_create_reference(
        wf_done, customer_id=customer.id
    )

    sqlite_path = tmp_path / "checkpoints.db"
    _write_sqlite_checkpoints(
        sqlite_path,
        [
            (wf_esc, "0001", _wf28_like_payload(wf_esc, customer.id)),
            (
                wf_done,
                "0001",
                {
                    "thread_id": wf_done,
                    "customer_id": customer.id,
                    "workflow_status": "completed",
                    "current_stage": "completed",
                },
            ),
        ],
    )
    before_hash = _sha256_file(sqlite_path)

    report = run_backfill(
        session=isolated_db_session,
        checkpoint_db_path=sqlite_path,
        apply=False,
    )

    assert report.dry_run is True
    assert report.total_latest_threads == 2
    assert report.candidates_found == 1
    assert report.eligible_for_import == 1
    assert report.expected_case_insertions == 1
    assert report.expected_audit_insertions == 1
    assert report.cases_inserted == 0
    assert report.audit_events_inserted == 0
    assert report.decisions[0].workflow_reference == ref_esc.reference_number

    # Dry-run made no PostgreSQL writes and did not modify SQLite
    assert (
        isolated_db_session.scalar(
            select(EscalationCase).where(EscalationCase.workflow_id == wf_esc)
        )
        is None
    )
    assert _sha256_file(sqlite_path) == before_hash


def test_apply_backfills_wf28_style_and_is_idempotent(
    isolated_db_session: Session,
    tmp_path: Path,
) -> None:
    customer = _create_customer(isolated_db_session)
    wf_id = f"wf_{uuid.uuid4().hex[:24]}"
    ref_row = WorkflowReferenceRepository(isolated_db_session).get_or_create_reference(
        wf_id, customer_id=customer.id
    )

    sqlite_path = tmp_path / "checkpoints.db"
    _write_sqlite_checkpoints(
        sqlite_path,
        [(wf_id, "0001", _wf28_like_payload(wf_id, customer.id))],
    )
    before_hash = _sha256_file(sqlite_path)

    first = run_backfill(
        session=isolated_db_session,
        checkpoint_db_path=sqlite_path,
        apply=True,
    )
    assert first.dry_run is False
    assert first.cases_inserted == 1
    assert first.audit_events_inserted == 1

    case = isolated_db_session.scalar(
        select(EscalationCase).where(EscalationCase.workflow_id == wf_id)
    )
    assert case is not None
    assert case.escalation_id == deterministic_escalation_id(wf_id)
    assert case.workflow_reference == ref_row.reference_number
    assert case.customer_id == customer.id
    assert case.status == EscalationStatus.OPEN
    assert case.source_stage == "resolution"
    assert case.escalation_category == "special_circumstances"
    assert case.policy_references_json == ["POL-RET-001"]

    events = list(
        isolated_db_session.scalars(
            select(AuditEvent).where(
                AuditEvent.workflow_id == wf_id,
                AuditEvent.event_type == "workflow_escalated",
            )
        )
    )
    assert len(events) == 1
    assert events[0].actor_id == "historical_backfill"
    assert events[0].metadata_json["backfill"] is True
    assert events[0].metadata_json["source"] == "sqlite_checkpoint"
    assert events[0].metadata_json["checkpoint_id"] == "0001"

    # Modify case status to ACKNOWLEDGED and rerun --apply: must skip without resetting status
    case.status = EscalationStatus.ACKNOWLEDGED
    case.resolution_notes = "Reviewer triaging."
    isolated_db_session.flush()

    second = run_backfill(
        session=isolated_db_session,
        checkpoint_db_path=sqlite_path,
        apply=True,
    )
    assert second.already_imported == 1
    assert second.cases_inserted == 0
    assert second.audit_events_inserted == 0

    isolated_db_session.refresh(case)
    assert case.status == EscalationStatus.ACKNOWLEDGED
    assert case.resolution_notes == "Reviewer triaging."
    assert (
        len(
            list(
                isolated_db_session.scalars(
                    select(AuditEvent).where(
                        AuditEvent.workflow_id == wf_id,
                        AuditEvent.event_type == "workflow_escalated",
                    )
                )
            )
        )
        == 1
    )
    assert _sha256_file(sqlite_path) == before_hash


def test_existing_audit_event_is_not_duplicated(
    isolated_db_session: Session,
    tmp_path: Path,
) -> None:
    customer = _create_customer(isolated_db_session)
    wf_id = f"wf_{uuid.uuid4().hex[:24]}"
    WorkflowReferenceRepository(isolated_db_session).get_or_create_reference(
        wf_id, customer_id=customer.id
    )
    AuditService(isolated_db_session).record_event(
        workflow_id=wf_id,
        customer_id=customer.id,
        event_type="workflow_escalated",
        actor_type="system",
        metadata={"preexisting": True},
    )
    isolated_db_session.flush()

    sqlite_path = tmp_path / "checkpoints.db"
    _write_sqlite_checkpoints(
        sqlite_path,
        [(wf_id, "0001", _wf28_like_payload(wf_id, customer.id))],
    )

    report = run_backfill(
        session=isolated_db_session,
        checkpoint_db_path=sqlite_path,
        apply=True,
    )
    assert report.cases_inserted == 1
    assert report.audit_events_inserted == 0

    events = list(
        isolated_db_session.scalars(
            select(AuditEvent).where(
                AuditEvent.workflow_id == wf_id,
                AuditEvent.event_type == "workflow_escalated",
            )
        )
    )
    assert len(events) == 1


def test_skips_missing_or_invalid_references_and_reasons(
    isolated_db_session: Session,
    tmp_path: Path,
) -> None:
    customer = _create_customer(isolated_db_session)
    other_customer = _create_customer(isolated_db_session)

    wf_no_ref = f"wf_{uuid.uuid4().hex[:24]}"
    wf_bad_cust = f"wf_{uuid.uuid4().hex[:24]}"
    wf_mismatch = f"wf_{uuid.uuid4().hex[:24]}"
    wf_no_reason = f"wf_{uuid.uuid4().hex[:24]}"

    repo = WorkflowReferenceRepository(isolated_db_session)
    repo.get_or_create_reference(wf_bad_cust, customer_id=None)
    repo.get_or_create_reference(wf_mismatch, customer_id=other_customer.id)
    repo.get_or_create_reference(wf_no_reason, customer_id=customer.id)

    sqlite_path = tmp_path / "checkpoints.db"
    _write_sqlite_checkpoints(
        sqlite_path,
        [
            (wf_no_ref, "0001", _wf28_like_payload(wf_no_ref, customer.id)),
            (wf_bad_cust, "0001", _wf28_like_payload(wf_bad_cust, 999999999)),
            (wf_mismatch, "0001", _wf28_like_payload(wf_mismatch, customer.id)),
            (
                wf_no_reason,
                "0001",
                {
                    "thread_id": wf_no_reason,
                    "customer_id": customer.id,
                    "workflow_status": "escalated",
                    "escalation_reason": "   ",
                },
            ),
        ],
    )

    report = run_backfill(
        session=isolated_db_session,
        checkpoint_db_path=sqlite_path,
        apply=True,
    )
    assert report.candidates_found == 4
    assert report.eligible_for_import == 0
    assert report.skipped == 4
    assert report.cases_inserted == 0
    reasons = {d.thread_id: d.reason for d in report.decisions}
    assert reasons[wf_no_ref] == "missing_workflow_reference"
    assert reasons[wf_bad_cust] == "missing_customer_record"
    assert reasons[wf_mismatch] == "customer_id_mismatch_with_workflow_reference"
    assert reasons[wf_no_reason] == "missing_escalation_reason"


def test_audit_failure_rolls_back_escalation_case(
    isolated_db_session: Session,
    tmp_path: Path,
) -> None:
    customer = _create_customer(isolated_db_session)
    wf_id = f"wf_{uuid.uuid4().hex[:24]}"
    WorkflowReferenceRepository(isolated_db_session).get_or_create_reference(
        wf_id, customer_id=customer.id
    )

    sqlite_path = tmp_path / "checkpoints.db"
    _write_sqlite_checkpoints(
        sqlite_path,
        [(wf_id, "0001", _wf28_like_payload(wf_id, customer.id))],
    )

    failing_audit = MagicMock(spec=AuditService)
    failing_audit.record_event.side_effect = ValidationError("Simulated audit write failure")

    with pytest.raises(ValidationError):
        run_backfill(
            session=isolated_db_session,
            checkpoint_db_path=sqlite_path,
            apply=True,
            audit_service=failing_audit,
        )

    assert (
        isolated_db_session.scalar(
            select(EscalationCase).where(EscalationCase.workflow_id == wf_id)
        )
        is None
    )


def test_main_apply_commits_durably_across_sessions_and_preserves_terminal_states(
    test_db_engine: Engine,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    TestSessionLocal = sessionmaker(
        bind=test_db_engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )
    monkeypatch.setattr(backfill_mod, "SessionLocal", TestSessionLocal)

    wf_id = f"wf_{uuid.uuid4().hex[:24]}"
    customer_id: int | None = None

    with TestSessionLocal.begin() as setup_s:
        cust = _create_customer(setup_s)
        customer_id = cust.id
        WorkflowReferenceRepository(setup_s).get_or_create_reference(
            wf_id, customer_id=cust.id
        )

    assert customer_id is not None
    sqlite_path = tmp_path / "checkpoints.db"
    _write_sqlite_checkpoints(
        sqlite_path,
        [(wf_id, "0001", _wf28_like_payload(wf_id, customer_id))],
    )

    try:
        # 1. Dry-run writes nothing
        assert main(["--checkpoint-db", str(sqlite_path)]) == 0
        dry_out = capsys.readouterr().out
        assert "Expected case insertions: 1" in dry_out
        with TestSessionLocal() as verify_s:
            assert (
                verify_s.scalar(
                    select(EscalationCase).where(EscalationCase.workflow_id == wf_id)
                )
                is None
            )

        # 2. Apply commits durably and survives session close
        assert main(["--apply", "--checkpoint-db", str(sqlite_path)]) == 0
        apply_out = capsys.readouterr().out
        assert "Cases inserted: 1" in apply_out
        assert "Audit events inserted: 1" in apply_out

        with TestSessionLocal() as verify_s:
            case = verify_s.scalar(
                select(EscalationCase).where(EscalationCase.workflow_id == wf_id)
            )
            assert case is not None
            assert case.status == EscalationStatus.OPEN
            events = list(
                verify_s.scalars(
                    select(AuditEvent).where(
                        AuditEvent.workflow_id == wf_id,
                        AuditEvent.event_type == "workflow_escalated",
                    )
                )
            )
            assert len(events) == 1

        # 3. Terminal status RESOLVED is preserved on repeated --apply
        with TestSessionLocal.begin() as mut_s:
            case = mut_s.scalar(
                select(EscalationCase).where(EscalationCase.workflow_id == wf_id)
            )
            assert case is not None
            case.status = EscalationStatus.RESOLVED
            case.resolution_notes = "Resolved in test."

        assert main(["--apply", "--checkpoint-db", str(sqlite_path)]) == 0
        rerun_out = capsys.readouterr().out
        assert "Already imported: 1" in rerun_out
        assert "Cases inserted: 0" in rerun_out

        with TestSessionLocal() as verify_s:
            case = verify_s.scalar(
                select(EscalationCase).where(EscalationCase.workflow_id == wf_id)
            )
            assert case is not None
            assert case.status == EscalationStatus.RESOLVED
            assert case.resolution_notes == "Resolved in test."
    finally:
        with TestSessionLocal.begin() as cleanup_s:
            cleanup_s.query(AuditEvent).filter(AuditEvent.workflow_id == wf_id).delete()
            cleanup_s.query(EscalationCase).filter(
                EscalationCase.workflow_id == wf_id
            ).delete()
            cleanup_s.query(WorkflowReference).filter(
                WorkflowReference.thread_id == wf_id
            ).delete()
            if customer_id is not None:
                cleanup_s.query(Customer).filter(Customer.id == customer_id).delete()


def test_main_apply_outer_transaction_failure_reports_no_success_and_rolls_back(
    test_db_engine: Engine,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    TestSessionLocal = sessionmaker(
        bind=test_db_engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )
    monkeypatch.setattr(backfill_mod, "SessionLocal", TestSessionLocal)

    wf_id = f"wf_{uuid.uuid4().hex[:24]}"
    customer_id: int | None = None

    with TestSessionLocal.begin() as setup_s:
        cust = _create_customer(setup_s)
        customer_id = cust.id
        WorkflowReferenceRepository(setup_s).get_or_create_reference(
            wf_id, customer_id=cust.id
        )

    assert customer_id is not None
    sqlite_path = tmp_path / "checkpoints.db"
    _write_sqlite_checkpoints(
        sqlite_path,
        [(wf_id, "0001", _wf28_like_payload(wf_id, customer_id))],
    )

    def _fail_record_event(self, *args, **kwargs):
        raise ValidationError("Simulated outer transaction failure")

    monkeypatch.setattr(AuditService, "record_event", _fail_record_event)

    try:
        with pytest.raises(ValidationError):
            main(["--apply", "--checkpoint-db", str(sqlite_path)])

        out = capsys.readouterr().out
        assert "Cases inserted:" not in out

        with TestSessionLocal() as verify_s:
            assert (
                verify_s.scalar(
                    select(EscalationCase).where(EscalationCase.workflow_id == wf_id)
                )
                is None
            )
    finally:
        with TestSessionLocal.begin() as cleanup_s:
            cleanup_s.query(WorkflowReference).filter(
                WorkflowReference.thread_id == wf_id
            ).delete()
            if customer_id is not None:
                cleanup_s.query(Customer).filter(Customer.id == customer_id).delete()
