from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status as http_status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.dependencies.workflows import get_support_workflow_service
from app.auth.dependencies import get_trusted_reviewer_context
from app.db.models import ApprovalRequest
from app.db.models.enums import ApprovalStatus, EscalationStatus
from app.db.session import get_db
from app.repositories.workflow_reference_repository import WorkflowReferenceRepository
from app.schemas.reviewer_api import (
    ReviewerApproveRequest,
    ReviewerAuditListResponse,
    ReviewerEscalationDetailResponse,
    ReviewerEscalationDismissRequest,
    ReviewerEscalationListResponse,
    ReviewerEscalationResolveRequest,
    ReviewerRejectRequest,
    ReviewerWorkflowDetailResponse,
    ReviewerWorkflowListResponse,
    to_reviewer_audit_event,
    to_reviewer_escalation_detail,
    to_reviewer_escalation_item,
    to_reviewer_queue_item,
    to_reviewer_workflow_detail,
)
from app.schemas.risk_approval import TrustedReviewerContext
from app.services.escalation_service import EscalationService
from app.services.exceptions import (
    BusinessRuleViolationError,
    OwnershipError,
    ResourceNotFoundError,
    ServiceError,
    ValidationError,
)
from app.services.reviewer_workspace_service import ReviewerWorkspaceService
from app.workflows.service import SupportWorkflowService

router = APIRouter(prefix="/api/v1/reviewer", tags=["reviewer"])


def _get_reviewer_workspace_service(
    session: Session = Depends(get_db),
) -> ReviewerWorkspaceService:
    return ReviewerWorkspaceService(session)


def _get_escalation_service(
    session: Session = Depends(get_db),
) -> EscalationService:
    return EscalationService(session)


def _http_error_from_service(exc: ServiceError) -> HTTPException:
    if isinstance(exc, OwnershipError):
        return HTTPException(
            status_code=http_status.HTTP_403_FORBIDDEN, detail=exc.message
        )
    if isinstance(exc, ResourceNotFoundError):
        return HTTPException(
            status_code=http_status.HTTP_404_NOT_FOUND, detail=exc.message
        )
    if isinstance(exc, ValidationError):
        return HTTPException(
            status_code=http_status.HTTP_422_UNPROCESSABLE_ENTITY, detail=exc.message
        )
    if isinstance(exc, BusinessRuleViolationError):
        return HTTPException(
            status_code=http_status.HTTP_409_CONFLICT, detail=exc.message
        )
    return HTTPException(
        status_code=http_status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail="An internal service error occurred.",
    )


@router.get("/workflows", response_model=ReviewerWorkflowListResponse)
def list_reviewer_workflows(
    status: ApprovalStatus | None = Query(default=None),
    risk_level: str | None = Query(default=None, max_length=16),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    reviewer: TrustedReviewerContext = Depends(get_trusted_reviewer_context),
    workspace_service: ReviewerWorkspaceService = Depends(
        _get_reviewer_workspace_service
    ),
    session: Session = Depends(get_db),
) -> ReviewerWorkflowListResponse:
    """List bounded approval-gated workflows for reviewer assessment."""
    try:
        records = workspace_service.list_approval_workflows(
            reviewer=reviewer,
            status=status,
            risk_level=risk_level,
            limit=limit,
            offset=offset,
        )
        ref_map = WorkflowReferenceRepository(session).get_reference_map(
            [r.workflow_id for r in records]
        )
    except ServiceError as exc:
        raise _http_error_from_service(exc) from exc

    return ReviewerWorkflowListResponse(
        workflows=[
            to_reviewer_queue_item(r, workflow_reference=ref_map.get(r.workflow_id))
            for r in records
        ],
        limit=limit,
        offset=offset,
    )


@router.get(
    "/workflows/{thread_id}", response_model=ReviewerWorkflowDetailResponse
)
async def get_reviewer_workflow(
    thread_id: str,
    reviewer: TrustedReviewerContext = Depends(get_trusted_reviewer_context),
    workflow_service: SupportWorkflowService = Depends(get_support_workflow_service),
    workspace_service: ReviewerWorkspaceService = Depends(
        _get_reviewer_workspace_service
    ),
    session: Session = Depends(get_db),
) -> ReviewerWorkflowDetailResponse:
    """Return reviewer-safe details for a support workflow."""
    resolved_tid = WorkflowReferenceRepository(session).resolve_thread_id(thread_id)
    try:
        result = await workflow_service.get_workflow_state_for_reviewer(
            resolved_tid, reviewer=reviewer
        )
        customer = workspace_service.get_customer_summary(
            result.customer_id, reviewer=reviewer
        )
        approval_record = workspace_service.get_latest_approval_for_workflow(
            reviewer=reviewer,
            workflow_id=resolved_tid,
            customer_id=result.customer_id,
            approval_id=result.approval_id,
        )
    except ResourceNotFoundError as exc:
        orphan = session.scalar(
            select(ApprovalRequest).where(
                ApprovalRequest.workflow_id == resolved_tid
            )
        )
        if orphan is not None:
            ref_row = WorkflowReferenceRepository(session).get_by_thread_id(
                orphan.workflow_id
            )
            wf_ref = ref_row.reference_number if ref_row is not None else None
            raise HTTPException(
                status_code=http_status.HTTP_409_CONFLICT,
                detail={
                    "code": "workflow_checkpoint_unavailable",
                    "workflow_reference": wf_ref,
                    "message": (
                        "This workflow's approval record exists, but its execution "
                        "checkpoint is missing. It cannot be inspected, approved, or executed."
                    ),
                },
            ) from exc
        raise _http_error_from_service(exc) from exc
    except ServiceError as exc:
        raise _http_error_from_service(exc) from exc

    return to_reviewer_workflow_detail(
        result,
        customer_name=customer.name if customer is not None else None,
        approval_status_override=(
            approval_record.status if approval_record is not None else None
        ),
    )


@router.post(
    "/workflows/{thread_id}/approve",
    response_model=ReviewerWorkflowDetailResponse,
)
async def approve_reviewer_workflow(
    thread_id: str,
    payload: ReviewerApproveRequest,
    reviewer: TrustedReviewerContext = Depends(get_trusted_reviewer_context),
    workflow_service: SupportWorkflowService = Depends(get_support_workflow_service),
    workspace_service: ReviewerWorkspaceService = Depends(
        _get_reviewer_workspace_service
    ),
    session: Session = Depends(get_db),
) -> ReviewerWorkflowDetailResponse:
    """Approve a pending workflow and resume execution through existing services."""
    resolved_tid = WorkflowReferenceRepository(session).resolve_thread_id(thread_id)
    try:
        result = await workflow_service.approve_workflow_for_reviewer(
            resolved_tid,
            reviewer=reviewer,
            comments=payload.comments,
        )
        session.commit()
        customer = workspace_service.get_customer_summary(
            result.customer_id, reviewer=reviewer
        )
    except ServiceError as exc:
        raise _http_error_from_service(exc) from exc

    return to_reviewer_workflow_detail(
        result,
        customer_name=customer.name if customer is not None else None,
    )


@router.post(
    "/workflows/{thread_id}/reject",
    response_model=ReviewerWorkflowDetailResponse,
)
async def reject_reviewer_workflow(
    thread_id: str,
    payload: ReviewerRejectRequest,
    reviewer: TrustedReviewerContext = Depends(get_trusted_reviewer_context),
    workflow_service: SupportWorkflowService = Depends(get_support_workflow_service),
    workspace_service: ReviewerWorkspaceService = Depends(
        _get_reviewer_workspace_service
    ),
    session: Session = Depends(get_db),
) -> ReviewerWorkflowDetailResponse:
    """Reject a pending workflow without executing financial actions."""
    resolved_tid = WorkflowReferenceRepository(session).resolve_thread_id(thread_id)
    try:
        result = await workflow_service.reject_workflow_for_reviewer(
            resolved_tid,
            reviewer=reviewer,
            comments=payload.reason,
        )
        session.commit()
        customer = workspace_service.get_customer_summary(
            result.customer_id, reviewer=reviewer
        )
    except ServiceError as exc:
        raise _http_error_from_service(exc) from exc

    return to_reviewer_workflow_detail(
        result,
        customer_name=customer.name if customer is not None else None,
    )


@router.get(
    "/workflows/{thread_id}/audit", response_model=ReviewerAuditListResponse
)
async def get_reviewer_workflow_audit(
    thread_id: str,
    reviewer: TrustedReviewerContext = Depends(get_trusted_reviewer_context),
    workflow_service: SupportWorkflowService = Depends(get_support_workflow_service),
    workspace_service: ReviewerWorkspaceService = Depends(
        _get_reviewer_workspace_service
    ),
    session: Session = Depends(get_db),
) -> ReviewerAuditListResponse:
    """Return chronological, sanitized audit events for a workflow."""
    resolved_tid = WorkflowReferenceRepository(session).resolve_thread_id(thread_id)
    try:
        result = await workflow_service.get_workflow_state_for_reviewer(
            resolved_tid, reviewer=reviewer
        )
        events = workspace_service.list_audit_events(
            reviewer=reviewer,
            workflow_id=result.thread_id,
            customer_id=result.customer_id,
        )
    except ServiceError as exc:
        raise _http_error_from_service(exc) from exc

    return ReviewerAuditListResponse(
        thread_id=result.thread_id,
        workflow_reference=result.workflow_reference,
        events=[to_reviewer_audit_event(e) for e in events],
    )


@router.get("/escalations", response_model=ReviewerEscalationListResponse)
def list_reviewer_escalations(
    status: EscalationStatus | None = Query(default=None),
    category: str | None = Query(default=None, max_length=64),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    reviewer: TrustedReviewerContext = Depends(get_trusted_reviewer_context),
    escalation_service: EscalationService = Depends(_get_escalation_service),
    session: Session = Depends(get_db),
) -> ReviewerEscalationListResponse:
    """List persisted EscalationCase records for authenticated reviewers (newest first)."""
    try:
        records = escalation_service.list_escalations(
            reviewer=reviewer,
            status=status,
            category=category,
            limit=limit,
            offset=offset,
        )
        ref_map = WorkflowReferenceRepository(session).get_reference_map(
            [r.workflow_id for r in records]
        )
    except ServiceError as exc:
        raise _http_error_from_service(exc) from exc

    return ReviewerEscalationListResponse(
        escalations=[
            to_reviewer_escalation_item(
                r, workflow_reference=ref_map.get(r.workflow_id)
            )
            for r in records
        ],
        limit=limit,
        offset=offset,
    )


def _escalation_detail_response(
    session: Session,
    case: Any,
    events: list[Any],
) -> ReviewerEscalationDetailResponse:
    ref_row = (
        WorkflowReferenceRepository(session).get_by_thread_id(case.workflow_id)
        if case.workflow_reference is None
        else None
    )
    return to_reviewer_escalation_detail(
        case,
        audit_events=events,
        workflow_reference=ref_row.reference_number if ref_row is not None else None,
    )


@router.get(
    "/escalations/{escalation_id}",
    response_model=ReviewerEscalationDetailResponse,
)
def get_reviewer_escalation(
    escalation_id: str,
    reviewer: TrustedReviewerContext = Depends(get_trusted_reviewer_context),
    escalation_service: EscalationService = Depends(_get_escalation_service),
    session: Session = Depends(get_db),
) -> ReviewerEscalationDetailResponse:
    """Return reviewer-safe details and audit history for an escalation case."""
    try:
        case, events = escalation_service.get_escalation_detail(
            reviewer=reviewer, escalation_id=escalation_id
        )
    except ServiceError as exc:
        raise _http_error_from_service(exc) from exc

    return _escalation_detail_response(session, case, events)


@router.post(
    "/escalations/{escalation_id}/acknowledge",
    response_model=ReviewerEscalationDetailResponse,
)
def acknowledge_reviewer_escalation(
    escalation_id: str,
    reviewer: TrustedReviewerContext = Depends(get_trusted_reviewer_context),
    escalation_service: EscalationService = Depends(_get_escalation_service),
    session: Session = Depends(get_db),
) -> ReviewerEscalationDetailResponse:
    """Acknowledge an OPEN escalation case using server-derived reviewer identity."""
    try:
        escalation_service.acknowledge_escalation(
            escalation_id=escalation_id,
            reviewer=reviewer,
        )
        case, events = escalation_service.get_escalation_detail(
            reviewer=reviewer,
            escalation_id=escalation_id,
        )
    except ServiceError as exc:
        raise _http_error_from_service(exc) from exc

    return _escalation_detail_response(session, case, events)


@router.post(
    "/escalations/{escalation_id}/resolve",
    response_model=ReviewerEscalationDetailResponse,
)
def resolve_reviewer_escalation(
    escalation_id: str,
    payload: ReviewerEscalationResolveRequest,
    reviewer: TrustedReviewerContext = Depends(get_trusted_reviewer_context),
    escalation_service: EscalationService = Depends(_get_escalation_service),
    session: Session = Depends(get_db),
) -> ReviewerEscalationDetailResponse:
    """Resolve an active escalation case without triggering approvals or financial execution."""
    try:
        escalation_service.resolve_escalation(
            escalation_id=escalation_id,
            reviewer=reviewer,
            resolution_notes=payload.resolution_notes,
        )
        case, events = escalation_service.get_escalation_detail(
            reviewer=reviewer,
            escalation_id=escalation_id,
        )
    except ServiceError as exc:
        raise _http_error_from_service(exc) from exc

    return _escalation_detail_response(session, case, events)


@router.post(
    "/escalations/{escalation_id}/dismiss",
    response_model=ReviewerEscalationDetailResponse,
)
def dismiss_reviewer_escalation(
    escalation_id: str,
    payload: ReviewerEscalationDismissRequest,
    reviewer: TrustedReviewerContext = Depends(get_trusted_reviewer_context),
    escalation_service: EscalationService = Depends(_get_escalation_service),
    session: Session = Depends(get_db),
) -> ReviewerEscalationDetailResponse:
    """Dismiss an active escalation case without triggering approvals or financial execution."""
    try:
        escalation_service.dismiss_escalation(
            escalation_id=escalation_id,
            reviewer=reviewer,
            reason=payload.reason,
        )
        case, events = escalation_service.get_escalation_detail(
            reviewer=reviewer,
            escalation_id=escalation_id,
        )
    except ServiceError as exc:
        raise _http_error_from_service(exc) from exc

    return _escalation_detail_response(session, case, events)
