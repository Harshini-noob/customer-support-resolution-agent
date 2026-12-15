from __future__ import annotations

import uuid
from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.auth import AuthService, create_access_token
from app.core.config import settings
from app.db.models import (
    AccountRole,
    ApprovalRequest,
    AuditEvent,
    Customer,
    EscalationCase,
    EscalationStatus,
    Payment,
)
from app.db.session import get_db
from app.main import app
from app.repositories.workflow_reference_repository import WorkflowReferenceRepository
from app.services.audit_service import AuditService
from app.services.escalation_service import EscalationService
from app.services.exceptions import BusinessRuleViolationError

_TEST_JWT_SECRET = "test-reviewer-escalation-api-jwt-secret-32-bytes!"


@pytest.fixture(autouse=True)
def configure_test_jwt_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "AUTH_JWT_SECRET", SecretStr(_TEST_JWT_SECRET))


@pytest.fixture()
def api_client(isolated_db_session: Session) -> Generator[TestClient, None, None]:
    def _override_get_db() -> Generator[Session, None, None]:
        yield isolated_db_session

    app.dependency_overrides[get_db] = _override_get_db
    try:
        with TestClient(app) as client:
            yield client
    finally:
        app.dependency_overrides.clear()


def _create_customer(session: Session) -> Customer:
    cust = Customer(
        name="Escalation API Customer",
        email=f"esc-api-{uuid.uuid4().hex[:10]}@example.com",
    )
    session.add(cust)
    session.flush()
    return cust


def _issue_token(
    session: Session,
    *,
    role: AccountRole,
    customer_id: int | None = None,
    reviewer_id: str | None = None,
) -> tuple[str, str]:
    auth = AuthService(session)
    email = f"{role.value}-{uuid.uuid4().hex[:10]}@example.com"
    if role == AccountRole.CUSTOMER:
        assert customer_id is not None
        account = auth.provision_customer_account(
            email=email,
            password="StrongPassword!123",
            customer_id=customer_id,
        )
    else:
        assert reviewer_id is not None
        account = auth.provision_reviewer_account(
            email=email,
            password="StrongPassword!123",
            reviewer_id=reviewer_id,
        )
    token_pair = create_access_token(account_id=account.id, role=role)
    return token_pair.access_token, (account.reviewer_id or "")


def _headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _seed_escalation(
    session: Session,
    *,
    customer_id: int,
    category: str = "conflicting_evidence",
    reason: str = "Conflicting policy evidence requires human review.",
    source_stage: str = "policy",
    policy_refs: list[str] | None = None,
) -> EscalationCase:
    wf_id = f"wf_{uuid.uuid4().hex[:24]}"
    ref_row = WorkflowReferenceRepository(session).get_or_create_reference(
        wf_id, customer_id=customer_id
    )
    service = EscalationService(session, audit_service=AuditService(session))
    case, _ = service.record_escalation(
        workflow_id=wf_id,
        customer_id=customer_id,
        escalation_reason=reason,
        escalation_category=category,
        source_stage=source_stage,
        policy_references=policy_refs or ["POL-RET-001"],
        workflow_reference=ref_row.reference_number,
    )
    return case


def test_reviewer_can_list_and_filter_escalations(
    api_client: TestClient,
    isolated_db_session: Session,
) -> None:
    customer = _create_customer(isolated_db_session)
    reviewer_token, _ = _issue_token(
        isolated_db_session, role=AccountRole.REVIEWER, reviewer_id="rev-list-1"
    )

    first = _seed_escalation(
        isolated_db_session,
        customer_id=customer.id,
        category="conflicting_evidence",
        reason="First escalation",
    )
    second = _seed_escalation(
        isolated_db_session,
        customer_id=customer.id,
        category="policy_unavailable",
        reason="Second escalation",
    )

    resp = api_client.get(
        "/api/v1/reviewer/escalations",
        headers=_headers(reviewer_token),
    )
    assert resp.status_code == 200
    body = resp.json()
    ids = [item["escalation_id"] for item in body["escalations"]]
    assert second.escalation_id in ids
    assert first.escalation_id in ids
    assert ids.index(second.escalation_id) < ids.index(first.escalation_id)

    filtered = api_client.get(
        "/api/v1/reviewer/escalations",
        params={"status": "open", "category": "policy_unavailable"},
        headers=_headers(reviewer_token),
    )
    assert filtered.status_code == 200
    filtered_ids = [item["escalation_id"] for item in filtered.json()["escalations"]]
    assert filtered_ids == [second.escalation_id]


def test_reviewer_can_retrieve_escalation_detail_and_audit_history(
    api_client: TestClient,
    isolated_db_session: Session,
) -> None:
    customer = _create_customer(isolated_db_session)
    reviewer_token, _ = _issue_token(
        isolated_db_session, role=AccountRole.REVIEWER, reviewer_id="rev-detail-1"
    )
    case = _seed_escalation(
        isolated_db_session,
        customer_id=customer.id,
        policy_refs=["POL-RET-001", "POL-EXC-002"],
    )

    resp = api_client.get(
        f"/api/v1/reviewer/escalations/{case.escalation_id}",
        headers=_headers(reviewer_token),
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["escalation_id"] == case.escalation_id
    assert data["thread_id"] == case.workflow_id
    assert data["workflow_reference"] == case.workflow_reference
    assert data["escalation_category"] == "conflicting_evidence"
    assert data["policy_references"] == ["POL-EXC-002", "POL-RET-001"]
    assert data["status"] == "open"
    assert len(data["audit_events"]) == 1
    assert data["audit_events"][0]["event_type"] == "workflow_escalated"


def test_customer_cannot_access_reviewer_escalation_endpoints(
    api_client: TestClient,
    isolated_db_session: Session,
) -> None:
    customer = _create_customer(isolated_db_session)
    cust_token, _ = _issue_token(
        isolated_db_session, role=AccountRole.CUSTOMER, customer_id=customer.id
    )
    case = _seed_escalation(isolated_db_session, customer_id=customer.id)

    assert (
        api_client.get("/api/v1/reviewer/escalations", headers=_headers(cust_token)).status_code
        == 403
    )
    assert (
        api_client.get(
            f"/api/v1/reviewer/escalations/{case.escalation_id}",
            headers=_headers(cust_token),
        ).status_code
        == 403
    )
    assert (
        api_client.post(
            f"/api/v1/reviewer/escalations/{case.escalation_id}/acknowledge",
            headers=_headers(cust_token),
        ).status_code
        == 403
    )
    assert (
        api_client.post(
            f"/api/v1/reviewer/escalations/{case.escalation_id}/resolve",
            json={"resolution_notes": "Attempted override"},
            headers=_headers(cust_token),
        ).status_code
        == 403
    )
    assert (
        api_client.post(
            f"/api/v1/reviewer/escalations/{case.escalation_id}/dismiss",
            json={"reason": "Attempted override"},
            headers=_headers(cust_token),
        ).status_code
        == 403
    )


def test_unauthenticated_access_rejected(
    api_client: TestClient,
    isolated_db_session: Session,
) -> None:
    customer = _create_customer(isolated_db_session)
    case = _seed_escalation(isolated_db_session, customer_id=customer.id)

    assert api_client.get("/api/v1/reviewer/escalations").status_code == 401
    assert (
        api_client.get(f"/api/v1/reviewer/escalations/{case.escalation_id}").status_code
        == 401
    )
    assert (
        api_client.post(
            f"/api/v1/reviewer/escalations/{case.escalation_id}/acknowledge"
        ).status_code
        == 401
    )
    assert (
        api_client.post(
            f"/api/v1/reviewer/escalations/{case.escalation_id}/resolve",
            json={"resolution_notes": "Test"},
        ).status_code
        == 401
    )
    assert (
        api_client.post(
            f"/api/v1/reviewer/escalations/{case.escalation_id}/dismiss",
            json={"reason": "Test"},
        ).status_code
        == 401
    )


def test_open_to_acknowledged_and_acknowledged_to_resolved_lifecycle(
    api_client: TestClient,
    isolated_db_session: Session,
) -> None:
    customer = _create_customer(isolated_db_session)
    reviewer_token, reviewer_id = _issue_token(
        isolated_db_session, role=AccountRole.REVIEWER, reviewer_id="rev-life-1"
    )
    case = _seed_escalation(isolated_db_session, customer_id=customer.id)

    ack_resp = api_client.post(
        f"/api/v1/reviewer/escalations/{case.escalation_id}/acknowledge",
        headers=_headers(reviewer_token),
    )
    assert ack_resp.status_code == 200
    ack_data = ack_resp.json()
    assert ack_data["status"] == "acknowledged"
    assert ack_data["assigned_reviewer_id"] == reviewer_id
    assert ack_data["acknowledged_at"] is not None
    assert [e["event_type"] for e in ack_data["audit_events"]] == [
        "workflow_escalated",
        "escalation_acknowledged",
    ]
    assert ack_data["audit_events"][1]["actor_id"] == reviewer_id

    res_resp = api_client.post(
        f"/api/v1/reviewer/escalations/{case.escalation_id}/resolve",
        json={"resolution_notes": "Contacted customer via support channel; resolved manually."},
        headers=_headers(reviewer_token),
    )
    assert res_resp.status_code == 200
    res_data = res_resp.json()
    assert res_data["status"] == "resolved"
    assert res_data["assigned_reviewer_id"] == reviewer_id
    assert res_data["resolved_at"] is not None
    assert (
        res_data["resolution_notes"]
        == "Contacted customer via support channel; resolved manually."
    )
    assert [e["event_type"] for e in res_data["audit_events"]] == [
        "workflow_escalated",
        "escalation_acknowledged",
        "escalation_resolved",
    ]


def test_open_to_dismissed_lifecycle(
    api_client: TestClient,
    isolated_db_session: Session,
) -> None:
    customer = _create_customer(isolated_db_session)
    reviewer_token, reviewer_id = _issue_token(
        isolated_db_session, role=AccountRole.REVIEWER, reviewer_id="rev-dismiss-1"
    )
    case = _seed_escalation(isolated_db_session, customer_id=customer.id)

    resp = api_client.post(
        f"/api/v1/reviewer/escalations/{case.escalation_id}/dismiss",
        json={"reason": "Duplicate inquiry already handled in prior ticket."},
        headers=_headers(reviewer_token),
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "dismissed"
    assert data["assigned_reviewer_id"] == reviewer_id
    assert data["resolved_at"] is not None
    assert data["resolution_notes"] == "Duplicate inquiry already handled in prior ticket."
    assert [e["event_type"] for e in data["audit_events"]] == [
        "workflow_escalated",
        "escalation_dismissed",
    ]


def test_invalid_transitions_and_mandatory_notes_rejected(
    api_client: TestClient,
    isolated_db_session: Session,
) -> None:
    customer = _create_customer(isolated_db_session)
    reviewer_token, _ = _issue_token(
        isolated_db_session, role=AccountRole.REVIEWER, reviewer_id="rev-invalid-1"
    )
    other_token, _ = _issue_token(
        isolated_db_session, role=AccountRole.REVIEWER, reviewer_id="rev-invalid-2"
    )
    case = _seed_escalation(isolated_db_session, customer_id=customer.id)

    # Empty / whitespace-only notes rejected (422)
    assert (
        api_client.post(
            f"/api/v1/reviewer/escalations/{case.escalation_id}/resolve",
            json={"resolution_notes": "   "},
            headers=_headers(reviewer_token),
        ).status_code
        == 422
    )
    assert (
        api_client.post(
            f"/api/v1/reviewer/escalations/{case.escalation_id}/dismiss",
            json={"reason": ""},
            headers=_headers(reviewer_token),
        ).status_code
        == 422
    )

    # Acknowledge by reviewer 1, then reviewer 2 cannot steal acknowledgement (409)
    assert (
        api_client.post(
            f"/api/v1/reviewer/escalations/{case.escalation_id}/acknowledge",
            headers=_headers(reviewer_token),
        ).status_code
        == 200
    )
    assert (
        api_client.post(
            f"/api/v1/reviewer/escalations/{case.escalation_id}/acknowledge",
            headers=_headers(other_token),
        ).status_code
        == 409
    )

    # Resolve, then cannot dismiss or acknowledge (409)
    assert (
        api_client.post(
            f"/api/v1/reviewer/escalations/{case.escalation_id}/resolve",
            json={"resolution_notes": "Resolved cleanly."},
            headers=_headers(reviewer_token),
        ).status_code
        == 200
    )
    assert (
        api_client.post(
            f"/api/v1/reviewer/escalations/{case.escalation_id}/dismiss",
            json={"reason": "Too late"},
            headers=_headers(reviewer_token),
        ).status_code
        == 409
    )
    assert (
        api_client.post(
            f"/api/v1/reviewer/escalations/{case.escalation_id}/acknowledge",
            headers=_headers(reviewer_token),
        ).status_code
        == 409
    )


def test_reviewer_identity_server_derived_and_extra_fields_forbidden(
    api_client: TestClient,
    isolated_db_session: Session,
) -> None:
    customer = _create_customer(isolated_db_session)
    reviewer_token, reviewer_id = _issue_token(
        isolated_db_session, role=AccountRole.REVIEWER, reviewer_id="rev-server-1"
    )
    case = _seed_escalation(isolated_db_session, customer_id=customer.id)

    bad_payload = api_client.post(
        f"/api/v1/reviewer/escalations/{case.escalation_id}/resolve",
        json={
            "resolution_notes": "Resolved.",
            "assigned_reviewer_id": "spoofed-reviewer",
        },
        headers=_headers(reviewer_token),
    )
    assert bad_payload.status_code == 422

    ok_resp = api_client.post(
        f"/api/v1/reviewer/escalations/{case.escalation_id}/resolve",
        json={"resolution_notes": "Resolved."},
        headers=_headers(reviewer_token),
    )
    assert ok_resp.status_code == 200
    assert ok_resp.json()["assigned_reviewer_id"] == reviewer_id


def test_duplicate_requests_do_not_produce_duplicate_audit_events(
    api_client: TestClient,
    isolated_db_session: Session,
) -> None:
    customer = _create_customer(isolated_db_session)
    reviewer_token, _ = _issue_token(
        isolated_db_session, role=AccountRole.REVIEWER, reviewer_id="rev-dup-1"
    )
    case = _seed_escalation(isolated_db_session, customer_id=customer.id)

    for _ in range(2):
        assert (
            api_client.post(
                f"/api/v1/reviewer/escalations/{case.escalation_id}/acknowledge",
                headers=_headers(reviewer_token),
            ).status_code
            == 200
        )

    for _ in range(2):
        assert (
            api_client.post(
                f"/api/v1/reviewer/escalations/{case.escalation_id}/resolve",
                json={"resolution_notes": "Same resolution note."},
                headers=_headers(reviewer_token),
            ).status_code
            == 200
        )

    events = list(
        isolated_db_session.scalars(
            select(AuditEvent).where(AuditEvent.workflow_id == case.workflow_id)
        )
    )
    assert [e.event_type for e in events] == [
        "workflow_escalated",
        "escalation_acknowledged",
        "escalation_resolved",
    ]


def test_conflicting_terminal_transition_after_dismiss_is_blocked(
    isolated_db_session: Session,
) -> None:
    customer = _create_customer(isolated_db_session)
    case = _seed_escalation(isolated_db_session, customer_id=customer.id)
    service = EscalationService(isolated_db_session)

    from app.schemas.risk_approval import create_trusted_reviewer_context

    rev_a = create_trusted_reviewer_context("rev-a", auth_source="test", authenticated=True)
    rev_b = create_trusted_reviewer_context("rev-b", auth_source="test", authenticated=True)

    dismissed, changed = service.dismiss_escalation(
        escalation_id=case.escalation_id,
        reviewer=rev_a,
        reason="Dismissed first.",
    )
    assert changed is True
    assert dismissed.status == EscalationStatus.DISMISSED

    with pytest.raises(BusinessRuleViolationError):
        service.resolve_escalation(
            escalation_id=case.escalation_id,
            reviewer=rev_b,
            resolution_notes="Conflicting resolve attempt.",
        )

    isolated_db_session.refresh(case)
    assert case.status == EscalationStatus.DISMISSED
    assert case.assigned_reviewer_id == "rev-a"


def test_escalation_resolution_does_not_mutate_approvals_or_refunds_and_queue_unaffected(
    api_client: TestClient,
    isolated_db_session: Session,
) -> None:
    customer = _create_customer(isolated_db_session)
    reviewer_token, _ = _issue_token(
        isolated_db_session, role=AccountRole.REVIEWER, reviewer_id="rev-sep-1"
    )
    case = _seed_escalation(isolated_db_session, customer_id=customer.id)

    before_approvals = len(
        list(isolated_db_session.scalars(select(ApprovalRequest)).all())
    )
    before_payments = len(
        list(isolated_db_session.scalars(select(Payment)).all())
    )

    res_resp = api_client.post(
        f"/api/v1/reviewer/escalations/{case.escalation_id}/resolve",
        json={"resolution_notes": "Handled via manual escalation review."},
        headers=_headers(reviewer_token),
    )
    assert res_resp.status_code == 200

    after_approvals = len(
        list(isolated_db_session.scalars(select(ApprovalRequest)).all())
    )
    after_payments = len(
        list(isolated_db_session.scalars(select(Payment)).all())
    )
    assert after_approvals == before_approvals
    assert after_payments == before_payments

    # Existing reviewer approval queue API remains unaffected
    queue_resp = api_client.get(
        "/api/v1/reviewer/workflows",
        headers=_headers(reviewer_token),
    )
    assert queue_resp.status_code == 200
    assert "workflows" in queue_resp.json()
