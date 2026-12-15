"""Safe, idempotent backfill of historical escalated LangGraph SQLite checkpoints into PostgreSQL."""

from __future__ import annotations

import argparse
import hashlib
import sqlite3
import sys
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

# Ensure repository root is importable when invoked as `python scripts/backfill_historical_escalations.py`.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.core.config import settings
from app.db.models import AuditEvent, Customer, EscalationCase, EscalationStatus
from app.db.session import SessionLocal
from app.repositories.workflow_reference_repository import WorkflowReferenceRepository
from app.services.audit_service import AuditService
from app.workflows.nodes import SupportWorkflowNodes

_NODE_TO_STAGE: dict[str, str] = {
    "investigation_node": "investigation",
    "policy_node": "policy",
    "resolution_node": "resolution",
    "risk_assessment_node": "risk_assessment",
    "approval_request_node": "approval",
    "execution_node": "execution",
    "verification_node": "verification",
    "clarification_node": "clarification",
}


@dataclass(frozen=True)
class HistoricalEscalationCandidate:
    thread_id: str
    checkpoint_id: str
    channel_values: dict[str, Any]


@dataclass(frozen=True)
class CandidateDecision:
    thread_id: str
    checkpoint_id: str
    workflow_reference: str | None
    customer_id: int | None
    action: str  # "import" | "already_imported" | "skipped"
    reason: str
    escalation_id: str | None = None
    escalation_category: str | None = None
    source_stage: str | None = None
    policy_references: list[str] = field(default_factory=list)
    escalation_reason: str | None = None
    needs_audit_event: bool = False


@dataclass
class BackfillReport:
    dry_run: bool
    checkpoint_db_path: str
    total_latest_threads: int = 0
    candidates_found: int = 0
    eligible_for_import: int = 0
    already_imported: int = 0
    skipped: int = 0
    cases_inserted: int = 0
    audit_events_inserted: int = 0
    expected_case_insertions: int = 0
    expected_audit_insertions: int = 0
    decisions: list[CandidateDecision] = field(default_factory=list)


def deterministic_escalation_id(workflow_id: str) -> str:
    """Return a deterministic escalation_id for a historical workflow_id."""
    digest = hashlib.sha256(
        f"historical_escalation:{workflow_id}".encode("utf-8")
    ).hexdigest()
    return f"esc_{digest[:24]}"


def derive_historical_source_stage(channel_values: dict[str, Any]) -> str:
    """Derive the stage that preceded escalation from node_sequence or current_stage."""
    node_seq = channel_values.get("node_sequence")
    if isinstance(node_seq, list):
        for node_name in reversed(node_seq):
            if isinstance(node_name, str) and node_name != "escalation_node":
                if node_name in _NODE_TO_STAGE:
                    return _NODE_TO_STAGE[node_name]
                return node_name
    stage = channel_values.get("current_stage")
    if isinstance(stage, str) and stage.strip():
        return stage.strip()
    return "escalation"


def load_escalated_checkpoints(
    checkpoint_db_path: Path,
) -> tuple[int, list[HistoricalEscalationCandidate]]:
    """Read latest SQLite checkpoints in strict read-only mode and return escalated candidates."""
    if not checkpoint_db_path.exists():
        raise FileNotFoundError(
            f"SQLite checkpoint database not found: {checkpoint_db_path}"
        )

    uri = f"file:{checkpoint_db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        rows = conn.execute(
            """
            SELECT c.thread_id, c.checkpoint_ns, c.checkpoint_id, c.type, c.checkpoint
            FROM checkpoints c
            INNER JOIN (
                SELECT thread_id, checkpoint_ns, MAX(checkpoint_id) AS max_id
                FROM checkpoints
                GROUP BY thread_id, checkpoint_ns
            ) latest
              ON c.thread_id = latest.thread_id
             AND c.checkpoint_ns = latest.checkpoint_ns
             AND c.checkpoint_id = latest.max_id
            ORDER BY c.thread_id ASC
            """
        ).fetchall()
    finally:
        conn.close()

    serde = JsonPlusSerializer()
    candidates: list[HistoricalEscalationCandidate] = []
    for thread_id, _ns, checkpoint_id, ctype, blob in rows:
        if not ctype or blob is None:
            continue
        payload = serde.loads_typed((ctype, blob))
        if not isinstance(payload, dict):
            continue
        channel_values = payload.get("channel_values")
        if not isinstance(channel_values, dict):
            continue
        if channel_values.get("workflow_status") == "escalated":
            candidates.append(
                HistoricalEscalationCandidate(
                    thread_id=str(thread_id),
                    checkpoint_id=str(checkpoint_id),
                    channel_values=channel_values,
                )
            )
    return len(rows), candidates


def evaluate_candidate(
    session: Session,
    candidate: HistoricalEscalationCandidate,
) -> CandidateDecision:
    """Validate and map a historical escalated checkpoint without mutating PostgreSQL."""
    thread_id = candidate.thread_id.strip()
    cv = candidate.channel_values

    if not thread_id:
        return CandidateDecision(
            thread_id=candidate.thread_id,
            checkpoint_id=candidate.checkpoint_id,
            workflow_reference=None,
            customer_id=None,
            action="skipped",
            reason="missing_thread_id",
        )

    ref_row = WorkflowReferenceRepository(session).get_by_thread_id(thread_id)
    if ref_row is None:
        return CandidateDecision(
            thread_id=thread_id,
            checkpoint_id=candidate.checkpoint_id,
            workflow_reference=None,
            customer_id=None,
            action="skipped",
            reason="missing_workflow_reference",
        )

    raw_customer_id = cv.get("customer_id")
    if (
        isinstance(raw_customer_id, bool)
        or not isinstance(raw_customer_id, int)
        or raw_customer_id <= 0
    ):
        return CandidateDecision(
            thread_id=thread_id,
            checkpoint_id=candidate.checkpoint_id,
            workflow_reference=ref_row.reference_number,
            customer_id=None,
            action="skipped",
            reason="invalid_or_missing_customer_id",
        )

    if ref_row.customer_id is not None and ref_row.customer_id != raw_customer_id:
        return CandidateDecision(
            thread_id=thread_id,
            checkpoint_id=candidate.checkpoint_id,
            workflow_reference=ref_row.reference_number,
            customer_id=raw_customer_id,
            action="skipped",
            reason="customer_id_mismatch_with_workflow_reference",
        )

    customer = session.get(Customer, raw_customer_id)
    if customer is None:
        return CandidateDecision(
            thread_id=thread_id,
            checkpoint_id=candidate.checkpoint_id,
            workflow_reference=ref_row.reference_number,
            customer_id=raw_customer_id,
            action="skipped",
            reason="missing_customer_record",
        )

    raw_reason = cv.get("escalation_reason")
    cleaned_reason = raw_reason.strip() if isinstance(raw_reason, str) else ""
    if not cleaned_reason:
        return CandidateDecision(
            thread_id=thread_id,
            checkpoint_id=candidate.checkpoint_id,
            workflow_reference=ref_row.reference_number,
            customer_id=raw_customer_id,
            action="skipped",
            reason="missing_escalation_reason",
        )

    existing_case = session.scalar(
        select(EscalationCase).where(EscalationCase.workflow_id == thread_id)
    )
    if existing_case is not None:
        return CandidateDecision(
            thread_id=thread_id,
            checkpoint_id=candidate.checkpoint_id,
            workflow_reference=ref_row.reference_number,
            customer_id=raw_customer_id,
            action="already_imported",
            reason="escalation_case_already_exists",
            escalation_id=existing_case.escalation_id,
        )

    existing_audit = session.scalar(
        select(AuditEvent).where(
            AuditEvent.workflow_id == thread_id,
            AuditEvent.event_type == "workflow_escalated",
        )
    )

    category = SupportWorkflowNodes._derive_escalation_category(cv)  # noqa: SLF001
    source_stage = derive_historical_source_stage(cv)
    policy_refs = SupportWorkflowNodes._extract_policy_references(cv)  # noqa: SLF001

    return CandidateDecision(
        thread_id=thread_id,
        checkpoint_id=candidate.checkpoint_id,
        workflow_reference=ref_row.reference_number,
        customer_id=raw_customer_id,
        action="import",
        reason="eligible",
        escalation_id=deterministic_escalation_id(thread_id),
        escalation_category=category,
        source_stage=source_stage,
        policy_references=policy_refs,
        escalation_reason=cleaned_reason,
        needs_audit_event=(existing_audit is None),
    )


def run_backfill(
    *,
    session: Session,
    checkpoint_db_path: Path,
    apply: bool = False,
    audit_service: AuditService | None = None,
) -> BackfillReport:
    """Execute dry-run or apply backfill of historical escalated checkpoints."""
    total_threads, candidates = load_escalated_checkpoints(checkpoint_db_path)
    report = BackfillReport(
        dry_run=not apply,
        checkpoint_db_path=str(checkpoint_db_path),
        total_latest_threads=total_threads,
        candidates_found=len(candidates),
    )

    audit = audit_service or AuditService(session)
    cases_staged = 0
    audit_events_staged = 0

    outer_tx = (
        session.begin()
        if apply and not session.in_transaction()
        else nullcontext()
    )
    with outer_tx:
        for candidate in candidates:
            decision = evaluate_candidate(session, candidate)
            if decision.action == "already_imported":
                report.already_imported += 1
                report.decisions.append(decision)
                continue
            if decision.action == "skipped":
                report.skipped += 1
                report.decisions.append(decision)
                continue

            report.eligible_for_import += 1
            report.expected_case_insertions += 1
            if decision.needs_audit_event:
                report.expected_audit_insertions += 1

            if not apply:
                report.decisions.append(decision)
                continue

            assert decision.escalation_id is not None
            assert decision.customer_id is not None
            assert decision.escalation_reason is not None
            assert decision.escalation_category is not None
            assert decision.source_stage is not None

            case = EscalationCase(
                escalation_id=decision.escalation_id,
                workflow_id=decision.thread_id,
                workflow_reference=decision.workflow_reference,
                customer_id=decision.customer_id,
                escalation_reason=decision.escalation_reason,
                escalation_category=decision.escalation_category,
                source_stage=decision.source_stage,
                policy_references_json=decision.policy_references,
                status=EscalationStatus.OPEN,
            )

            try:
                # Per-candidate savepoint inside the caller-owned outer transaction.
                with session.begin_nested():
                    session.add(case)
                    session.flush()
                    if decision.needs_audit_event:
                        audit.record_event(
                            workflow_id=case.workflow_id,
                            customer_id=case.customer_id,
                            event_type="workflow_escalated",
                            actor_type="system",
                            actor_id="historical_backfill",
                            metadata={
                                "escalation_id": case.escalation_id,
                                "escalation_category": case.escalation_category,
                                "source_stage": case.source_stage,
                                "policy_references": list(
                                    case.policy_references_json or []
                                ),
                                "workflow_reference": case.workflow_reference,
                                "backfill": True,
                                "source": "sqlite_checkpoint",
                                "checkpoint_id": decision.checkpoint_id,
                            },
                        )
            except IntegrityError:
                report.already_imported += 1
                report.eligible_for_import -= 1
                report.expected_case_insertions -= 1
                if decision.needs_audit_event:
                    report.expected_audit_insertions -= 1
                report.decisions.append(
                    CandidateDecision(
                        thread_id=decision.thread_id,
                        checkpoint_id=decision.checkpoint_id,
                        workflow_reference=decision.workflow_reference,
                        customer_id=decision.customer_id,
                        action="already_imported",
                        reason="unique_constraint_conflict",
                        escalation_id=decision.escalation_id,
                    )
                )
                continue

            cases_staged += 1
            if decision.needs_audit_event:
                audit_events_staged += 1
            report.decisions.append(decision)

    if apply:
        report.cases_inserted = cases_staged
        report.audit_events_inserted = audit_events_staged

    return report


def format_report(report: BackfillReport) -> str:
    mode = "DRY RUN (no PostgreSQL writes)" if report.dry_run else "APPLY"
    lines = [
        f"=== Historical Escalation Backfill ({mode}) ===",
        f"Checkpoint DB: {report.checkpoint_db_path}",
        f"Total latest threads inspected: {report.total_latest_threads}",
        f"Historical escalated candidates: {report.candidates_found}",
        f"Eligible for import: {report.eligible_for_import}",
        f"Already imported: {report.already_imported}",
        f"Skipped: {report.skipped}",
        f"Expected case insertions: {report.expected_case_insertions}",
        f"Expected audit insertions: {report.expected_audit_insertions}",
    ]
    if not report.dry_run:
        lines.append(f"Cases inserted: {report.cases_inserted}")
        lines.append(f"Audit events inserted: {report.audit_events_inserted}")
    lines.append("--- Candidate Details ---")
    for dec in report.decisions:
        ref = dec.workflow_reference or "NO-REF"
        lines.append(
            f"  [{dec.action.upper()}] {ref} (thread={dec.thread_id}, "
            f"customer_id={dec.customer_id}, stage={dec.source_stage}, "
            f"category={dec.escalation_category}, reason={dec.reason})"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Backfill historical escalated LangGraph SQLite checkpoints into PostgreSQL."
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write eligible EscalationCase and AuditEvent records to PostgreSQL. Defaults to dry-run.",
    )
    parser.add_argument(
        "--checkpoint-db",
        type=Path,
        default=Path(settings.WORKFLOW_CHECKPOINT_DB_PATH),
        help="Path to the LangGraph SQLite checkpoint database.",
    )
    args = parser.parse_args(argv)

    if args.apply:
        with SessionLocal.begin() as session:
            report = run_backfill(
                session=session,
                checkpoint_db_path=args.checkpoint_db,
                apply=True,
            )
    else:
        with SessionLocal() as session:
            report = run_backfill(
                session=session,
                checkpoint_db_path=args.checkpoint_db,
                apply=False,
            )
            session.rollback()
    print(format_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
