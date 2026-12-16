from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.db.models import ApprovalRequest, EscalationCase
from app.db.models.enums import ApprovalStatus, EscalationStatus, ResolutionType
from app.observability.redaction import sanitize_log_attributes
from app.schemas.customer_api import (
    CustomerPolicyCitationResponse,
    CustomerProposedResolutionResponse,
)
from app.schemas.risk_approval import AuditEventRecord
from app.workflows.state import (
    WorkflowExecutionResult,
    WorkflowStage,
    WorkflowStatus,
)


class ReviewerApproveRequest(BaseModel):
    """Reviewer approval payload (forbids amount, fingerprint, or identity overrides)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    comments: str | None = Field(default=None, max_length=1000)


class ReviewerRejectRequest(BaseModel):
    """Reviewer rejection payload requiring a bounded rejection reason."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    reason: str = Field(..., min_length=1, max_length=1000)

    @field_validator("reason")
    @classmethod
    def _clean_reason(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("reason must not be empty.")
        return cleaned


class ReviewerWorkflowQueueItem(BaseModel):
    """Bounded reviewer queue item backed by ApprovalRequest."""

    model_config = ConfigDict(frozen=True)

    thread_id: str
    workflow_reference: str | None = None
    approval_id: str
    customer_id: int
    resolution_type: str
    amount_minor: int | None = None
    currency: str | None = None
    risk_level: str
    approval_status: ApprovalStatus
    requester_id: str | None = None
    reviewer_id: str | None = None
    created_at: datetime
    updated_at: datetime


class ReviewerWorkflowListResponse(BaseModel):
    """Paginated reviewer workflow queue."""

    model_config = ConfigDict(frozen=True)

    workflows: list[ReviewerWorkflowQueueItem]
    limit: int
    offset: int


class ReviewerRiskSummaryResponse(BaseModel):
    """Deterministic risk assessment summary for reviewer inspection."""

    model_config = ConfigDict(frozen=True)

    risk_level: str
    automatic_execution_allowed: bool
    human_approval_required: bool
    reason_codes: list[str] = Field(default_factory=list)
    risk_factors: list[str] = Field(default_factory=list)
    explanation: str = ""


class ReviewerExecutionSummaryResponse(BaseModel):
    """Safe execution outcome summary (excludes idempotency keys and provider refs)."""

    model_config = ConfigDict(frozen=True)

    executed: bool
    verification_status: str
    action_type: ResolutionType
    amount_minor: int | None = None
    currency: str | None = None
    idempotent_replay: bool = False
    message: str


class ReviewerWorkflowDetailResponse(BaseModel):
    """Reviewer-safe workflow inspection payload."""

    model_config = ConfigDict(frozen=True)

    thread_id: str
    workflow_reference: str | None = None
    customer_id: int
    customer_name: str | None = None
    customer_request: str | None = None
    current_stage: WorkflowStage
    workflow_status: WorkflowStatus
    resumed: bool
    started_at: str
    updated_at: str
    investigation_summary: str | None = None
    verified_facts: list[str] = Field(default_factory=list)
    policy_citations: list[CustomerPolicyCitationResponse] = Field(default_factory=list)
    proposed_resolution: CustomerProposedResolutionResponse | None = None
    risk_assessment: ReviewerRiskSummaryResponse | None = None
    approval_id: str | None = None
    approval_status: ApprovalStatus | None = None
    execution_status: ReviewerExecutionSummaryResponse | None = None
    verification_status: str | None = None
    escalation_reason: str | None = None


class ReviewerAuditEventResponse(BaseModel):
    """Sanitized audit trail entry for reviewer inspection."""

    model_config = ConfigDict(frozen=True)

    event_id: str
    event_type: str
    actor_type: str
    actor_id: str | None = None
    created_at: datetime
    metadata: dict[str, Any] = Field(default_factory=dict)


class ReviewerAuditListResponse(BaseModel):
    """Chronological audit events for a workflow."""

    model_config = ConfigDict(frozen=True)

    thread_id: str
    workflow_reference: str | None = None
    events: list[ReviewerAuditEventResponse]


def to_reviewer_queue_item(
    record: ApprovalRequest,
    *,
    workflow_reference: str | None = None,
) -> ReviewerWorkflowQueueItem:
    return ReviewerWorkflowQueueItem(
        thread_id=record.workflow_id,
        workflow_reference=workflow_reference,
        approval_id=record.approval_id,
        customer_id=record.customer_id,
        resolution_type=record.resolution_type,
        amount_minor=record.amount_minor,
        currency=record.currency,
        risk_level=record.risk_level,
        approval_status=record.status,
        requester_id=record.requester_id,
        reviewer_id=record.reviewer_id,
        created_at=record.created_at,
        updated_at=record.updated_at,
    )


def to_reviewer_workflow_detail(
    result: WorkflowExecutionResult,
    *,
    customer_name: str | None = None,
    approval_status_override: ApprovalStatus | None = None,
) -> ReviewerWorkflowDetailResponse:
    investigation_summary: str | None = None
    verified_facts: list[str] = []
    if result.investigation_result is not None:
        investigation_summary = result.investigation_result.investigation_summary
        verified_facts = list(result.investigation_result.verified_facts)

    policy_citations: list[CustomerPolicyCitationResponse] = []
    if result.policy_result is not None:
        policy_citations = [
            CustomerPolicyCitationResponse(
                policy_id=c.policy_id,
                policy_title=c.policy_title,
                section_title=c.section,
                version=c.policy_version,
            )
            for c in result.policy_result.supporting_citations
        ]

    proposed: CustomerProposedResolutionResponse | None = None
    if result.resolution_result is not None and result.resolution_result.proposal is not None:
        prop = result.resolution_result.proposal
        proposed = CustomerProposedResolutionResponse(
            resolution_type=prop.resolution_type,
            proposed_action=prop.proposed_action,
            explanation=prop.explanation,
            estimated_refund_minor=prop.estimated_refund_minor,
            currency=prop.currency,
            missing_information=list(prop.missing_information),
            supporting_citations=[
                CustomerPolicyCitationResponse(
                    policy_id=c.policy_id,
                    policy_title=c.policy_title,
                    section_title=c.section,
                    version=c.policy_version,
                )
                for c in prop.supporting_citations
            ],
        )

    risk_summary: ReviewerRiskSummaryResponse | None = None
    if result.risk_assessment is not None:
        ra = result.risk_assessment
        risk_summary = ReviewerRiskSummaryResponse(
            risk_level=ra.risk_level.value,
            automatic_execution_allowed=ra.automatic_execution_allowed,
            human_approval_required=ra.human_approval_required,
            reason_codes=[c.value for c in ra.reason_codes],
            risk_factors=list(ra.risk_factors),
            explanation=ra.explanation,
        )

    exec_summary: ReviewerExecutionSummaryResponse | None = None
    if result.execution_result is not None:
        ex = result.execution_result
        exec_summary = ReviewerExecutionSummaryResponse(
            executed=ex.executed,
            verification_status=ex.verification_status.value,
            action_type=ex.action_type,
            amount_minor=ex.amount_minor,
            currency=ex.currency,
            idempotent_replay=ex.idempotent_replay,
            message=ex.message,
        )

    verification_status: str | None = None
    if result.verification_result is not None:
        verification_status = str(result.verification_result.status.value)

    return ReviewerWorkflowDetailResponse(
        thread_id=result.thread_id,
        workflow_reference=result.workflow_reference,
        customer_id=result.customer_id,
        customer_name=customer_name,
        customer_request=result.customer_request,
        current_stage=result.current_stage,
        workflow_status=result.workflow_status,
        resumed=result.resumed,
        started_at=result.started_at,
        updated_at=result.updated_at,
        investigation_summary=investigation_summary,
        verified_facts=verified_facts,
        policy_citations=policy_citations,
        proposed_resolution=proposed,
        risk_assessment=risk_summary,
        approval_id=result.approval_id,
        approval_status=(
            approval_status_override
            if approval_status_override is not None
            else result.approval_status
        ),
        execution_status=exec_summary,
        verification_status=verification_status,
        escalation_reason=result.escalation_reason,
    )


def to_reviewer_audit_event(record: AuditEventRecord) -> ReviewerAuditEventResponse:
    return ReviewerAuditEventResponse(
        event_id=record.event_id,
        event_type=record.event_type,
        actor_type=record.actor_type,
        actor_id=record.actor_id,
        created_at=record.created_at,
        metadata=sanitize_log_attributes(record.metadata_json),
    )


class ReviewerEscalationResolveRequest(BaseModel):
    """Reviewer escalation resolution payload requiring a non-empty resolution note."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    resolution_notes: str = Field(..., min_length=1, max_length=2000)

    @field_validator("resolution_notes")
    @classmethod
    def _clean_notes(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("resolution_notes must not be empty.")
        return cleaned


class ReviewerEscalationDismissRequest(BaseModel):
    """Reviewer escalation dismissal payload requiring a non-empty reason."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    reason: str = Field(..., min_length=1, max_length=2000)

    @field_validator("reason")
    @classmethod
    def _clean_reason(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("reason must not be empty.")
        return cleaned


class ReviewerEscalationItem(BaseModel):
    """Summary item for the reviewer escalation inbox."""

    model_config = ConfigDict(frozen=True)

    escalation_id: str
    thread_id: str
    workflow_reference: str | None = None
    customer_id: int
    escalation_category: str
    escalation_reason: str
    source_stage: str
    status: EscalationStatus
    assigned_reviewer_id: str | None = None
    created_at: datetime
    updated_at: datetime
    acknowledged_at: datetime | None = None
    resolved_at: datetime | None = None


class ReviewerEscalationListResponse(BaseModel):
    """Paginated reviewer escalation inbox."""

    model_config = ConfigDict(frozen=True)

    escalations: list[ReviewerEscalationItem]
    limit: int
    offset: int


class ReviewerEscalationDetailResponse(BaseModel):
    """Reviewer-safe escalation detail including workflow reference and audit history."""

    model_config = ConfigDict(frozen=True)

    escalation_id: str
    thread_id: str
    workflow_reference: str | None = None
    customer_id: int
    escalation_category: str
    escalation_reason: str
    source_stage: str
    policy_references: list[str] = Field(default_factory=list)
    status: EscalationStatus
    assigned_reviewer_id: str | None = None
    resolution_notes: str | None = None
    created_at: datetime
    updated_at: datetime
    acknowledged_at: datetime | None = None
    resolved_at: datetime | None = None
    audit_events: list[ReviewerAuditEventResponse] = Field(default_factory=list)


def to_reviewer_escalation_item(
    record: EscalationCase,
    *,
    workflow_reference: str | None = None,
) -> ReviewerEscalationItem:
    return ReviewerEscalationItem(
        escalation_id=record.escalation_id,
        thread_id=record.workflow_id,
        workflow_reference=record.workflow_reference or workflow_reference,
        customer_id=record.customer_id,
        escalation_category=record.escalation_category,
        escalation_reason=record.escalation_reason,
        source_stage=record.source_stage,
        status=record.status,
        assigned_reviewer_id=record.assigned_reviewer_id,
        created_at=record.created_at,
        updated_at=record.updated_at,
        acknowledged_at=record.acknowledged_at,
        resolved_at=record.resolved_at,
    )


def to_reviewer_escalation_detail(
    record: EscalationCase,
    *,
    audit_events: list[AuditEventRecord] | None = None,
    workflow_reference: str | None = None,
) -> ReviewerEscalationDetailResponse:
    return ReviewerEscalationDetailResponse(
        escalation_id=record.escalation_id,
        thread_id=record.workflow_id,
        workflow_reference=record.workflow_reference or workflow_reference,
        customer_id=record.customer_id,
        escalation_category=record.escalation_category,
        escalation_reason=record.escalation_reason,
        source_stage=record.source_stage,
        policy_references=list(record.policy_references_json or []),
        status=record.status,
        assigned_reviewer_id=record.assigned_reviewer_id,
        resolution_notes=record.resolution_notes,
        created_at=record.created_at,
        updated_at=record.updated_at,
        acknowledged_at=record.acknowledged_at,
        resolved_at=record.resolved_at,
        audit_events=[to_reviewer_audit_event(e) for e in (audit_events or [])],
    )
