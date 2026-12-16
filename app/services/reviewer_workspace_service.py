from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import ApprovalRequest, ApprovalStatus, Customer
from app.repositories import CustomerRepository
from app.schemas.risk_approval import AuditEventRecord, TrustedReviewerContext
from app.services.audit_service import AuditService
from app.services.base import BaseService
from app.services.exceptions import OwnershipError, ValidationError


def _require_reviewer(
    reviewer: TrustedReviewerContext | None,
) -> TrustedReviewerContext:
    if (
        reviewer is None
        or not isinstance(reviewer, TrustedReviewerContext)
        or not reviewer.is_authenticated
    ):
        raise OwnershipError("ReviewerWorkspace", "unauthenticated_reviewer")
    return reviewer


class ReviewerWorkspaceService(BaseService):
    """Reviewer-scoped read service for approval queues, customer refs, and audit trails."""

    def __init__(self, session: Session) -> None:
        super().__init__(session)
        self._customers = CustomerRepository(session)
        self._audit = AuditService(session)

    def list_approval_workflows(
        self,
        *,
        reviewer: TrustedReviewerContext | None,
        status: ApprovalStatus | None = None,
        risk_level: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> list[ApprovalRequest]:
        """List bounded approval-gated workflows from PostgreSQL without scanning checkpoints."""
        _require_reviewer(reviewer)
        if offset < 0:
            raise ValidationError("offset must be non-negative.")
        if limit < 1 or limit > 100:
            raise ValidationError("limit must be between 1 and 100.")

        stmt = select(ApprovalRequest)
        if status is not None:
            stmt = stmt.where(ApprovalRequest.status == status)
        if risk_level is not None and risk_level.strip():
            stmt = stmt.where(ApprovalRequest.risk_level == risk_level.strip().lower())

        stmt = (
            stmt.order_by(ApprovalRequest.created_at.desc(), ApprovalRequest.id.desc())
            .offset(offset)
            .limit(limit)
        )
        return list(self.session.scalars(stmt).all())

    def get_latest_approval_for_workflow(
        self,
        *,
        reviewer: TrustedReviewerContext | None,
        workflow_id: str,
        customer_id: int,
        approval_id: str | None = None,
    ) -> ApprovalRequest | None:
        """Return the authoritative PostgreSQL ApprovalRequest for a workflow without mutating state."""
        _require_reviewer(reviewer)
        if approval_id:
            return self.session.scalar(
                select(ApprovalRequest).where(
                    ApprovalRequest.approval_id == approval_id,
                    ApprovalRequest.workflow_id == workflow_id,
                    ApprovalRequest.customer_id == customer_id,
                )
            )
        return self.session.scalar(
            select(ApprovalRequest)
            .where(
                ApprovalRequest.workflow_id == workflow_id,
                ApprovalRequest.customer_id == customer_id,
            )
            .order_by(ApprovalRequest.id.desc())
            .limit(1)
        )

    def get_customer_summary(
        self,
        customer_id: int,
        *,
        reviewer: TrustedReviewerContext | None,
    ) -> Customer | None:
        """Return minimal customer record for reviewer inspection."""
        _require_reviewer(reviewer)
        return self._customers.get_by_id(customer_id)

    def list_audit_events(
        self,
        *,
        reviewer: TrustedReviewerContext | None,
        workflow_id: str,
        customer_id: int,
    ) -> list[AuditEventRecord]:
        """Return chronological audit events for a workflow."""
        _require_reviewer(reviewer)
        return self._audit.list_events_for_workflow(workflow_id, customer_id)
