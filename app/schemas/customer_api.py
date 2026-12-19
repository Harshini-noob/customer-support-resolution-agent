from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.agents.schemas import AgentStatus
from app.db.models.enums import OrderStatus, ResolutionType
from app.tools.schemas import ToolStatus
from app.workflows.state import (
    WorkflowExecutionResult,
    WorkflowStage,
    WorkflowStatus,
)


_CUSTOMER_VISIBLE_OUTCOMES: frozenset[str] = frozenset({"return_rejection_finalized"})

class CustomerProfileResponse(BaseModel):
    """Customer-safe profile representation."""

    model_config = ConfigDict(frozen=True)

    customer_id: int
    name: str
    email: str
    created_at: datetime


class CustomerOrderItemResponse(BaseModel):
    """Customer-safe order item summary for refund item selection."""

    model_config = ConfigDict(frozen=True)

    order_item_id: int
    product_name: str
    quantity: int
    unit_price_minor: int


class CustomerOrderSummaryResponse(BaseModel):
    """Customer-safe order summary."""

    model_config = ConfigDict(frozen=True)

    order_id: int
    status: OrderStatus
    currency: str
    total_amount_minor: int
    delivered_at: datetime | None = None
    created_at: datetime
    items: list[CustomerOrderItemResponse] = Field(default_factory=list)


class CustomerOrdersListResponse(BaseModel):
    """Paginated list of customer-owned orders."""

    model_config = ConfigDict(frozen=True)

    orders: list[CustomerOrderSummaryResponse]
    limit: int
    offset: int


class CustomerPolicyCitationResponse(BaseModel):
    """Customer-safe policy evidence citation."""

    model_config = ConfigDict(frozen=True)

    policy_id: str
    policy_title: str
    section_title: str | None = None
    version: str | None = None
    supporting_text: str | None = None


class CustomerEvidenceReferenceResponse(BaseModel):
    """Customer-safe reference to a verified read-only tool check."""

    model_config = ConfigDict(frozen=True)

    tool_name: str
    summary: str


class CustomerProposedResolutionResponse(BaseModel):
    """Customer-safe view of a proposed resolution (no internal auth/risk flags)."""

    model_config = ConfigDict(frozen=True)

    resolution_type: ResolutionType
    proposed_action: str
    explanation: str
    estimated_refund_minor: int | None = None
    currency: str | None = None
    missing_information: list[str] = Field(default_factory=list)
    supporting_citations: list[CustomerPolicyCitationResponse] = Field(
        default_factory=list
    )


class CustomerWorkflowSummaryResponse(BaseModel):
    """Customer-safe workflow list item."""

    model_config = ConfigDict(frozen=True)

    thread_id: str
    workflow_reference: str | None = None
    current_stage: WorkflowStage
    workflow_status: WorkflowStatus
    needs_information: bool
    started_at: str
    updated_at: str


class CustomerWorkflowListResponse(BaseModel):
    """Paginated list of customer-owned workflows."""

    model_config = ConfigDict(frozen=True)

    workflows: list[CustomerWorkflowSummaryResponse]
    limit: int
    offset: int


class CustomerWorkflowDetailResponse(BaseModel):
    """Customer-safe workflow state representation."""

    model_config = ConfigDict(frozen=True)

    thread_id: str
    workflow_reference: str | None = None
    customer_request: str | None = None
    current_stage: WorkflowStage
    workflow_status: WorkflowStatus
    resumed: bool
    needs_information: bool
    started_at: str
    updated_at: str
    investigation_summary: str | None = None
    verified_facts: list[str] = Field(default_factory=list)
    evidence_references: list[CustomerEvidenceReferenceResponse] = Field(
        default_factory=list
    )
    supporting_citations: list[CustomerPolicyCitationResponse] = Field(
        default_factory=list
    )
    proposed_resolution: CustomerProposedResolutionResponse | None = None
    verification_status: str | None = None
    escalation_reason: str | None = None
    # Allowlisted final business decision (e.g. "return_rejection_finalized") and its
    # customer-readable explanation; internal completion metadata is never exposed.
    final_outcome: str | None = None
    final_outcome_explanation: str | None = None


class CustomerWorkflowRespondRequest(BaseModel):
    """Customer follow-up response for a workflow in NEEDS_INFORMATION status."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    response_text: str = Field(..., min_length=1, max_length=2000)

    @field_validator("response_text")
    @classmethod
    def _clean_response_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("response_text must not be empty.")
        return cleaned


def to_customer_workflow_summary(
    result: WorkflowExecutionResult,
) -> CustomerWorkflowSummaryResponse:
    """Project WorkflowExecutionResult into a customer-safe list item."""
    return CustomerWorkflowSummaryResponse(
        thread_id=result.thread_id,
        workflow_reference=result.workflow_reference,
        current_stage=result.current_stage,
        workflow_status=result.workflow_status,
        needs_information=result.workflow_status == WorkflowStatus.NEEDS_INFORMATION,
        started_at=result.started_at,
        updated_at=result.updated_at,
    )


def to_customer_workflow_detail(
    result: WorkflowExecutionResult,
) -> CustomerWorkflowDetailResponse:
    """Project WorkflowExecutionResult into a customer-safe detail response.

    Strips internal workflow fields (approval_id, proposal_fingerprint,
    risk_assessment, execution_result provider references, node_sequence,
    origin_traceparent, and internal tool arguments).
    """
    investigation_summary: str | None = None
    verified_facts: list[str] = []
    evidence_references: list[CustomerEvidenceReferenceResponse] = []
    inv = result.investigation_result
    if inv is not None and inv.status == AgentStatus.COMPLETED:
        successful_refs = [
            ref for ref in inv.evidence_references if ref.status == ToolStatus.SUCCESS
        ]
        if successful_refs:
            summary_clean = inv.investigation_summary.strip()
            investigation_summary = summary_clean if summary_clean else None
            verified_facts = [
                fact.strip()
                for fact in inv.verified_facts
                if isinstance(fact, str) and fact.strip()
            ]
            evidence_references = [
                CustomerEvidenceReferenceResponse(
                    tool_name=ref.tool_name,
                    summary=ref.summary,
                )
                for ref in successful_refs
            ]

    grounded_citations_by_key: dict[tuple[str, int], str] = {}
    top_level_citations: list[CustomerPolicyCitationResponse] = []
    if result.policy_result is not None:
        seen_keys: set[tuple[str, int]] = set()
        all_policy_citations = list(result.policy_result.supporting_citations)
        for assessment in result.policy_result.assessments:
            all_policy_citations.extend(assessment.citations)
        for c in all_policy_citations:
            key = (c.policy_id, c.chunk_id)
            text = c.supporting_text.strip() if isinstance(c.supporting_text, str) else ""
            if text and key not in grounded_citations_by_key:
                grounded_citations_by_key[key] = text
            if key not in seen_keys:
                seen_keys.add(key)
                top_level_citations.append(
                    CustomerPolicyCitationResponse(
                        policy_id=c.policy_id,
                        policy_title=c.policy_title,
                        section_title=c.section,
                        version=c.policy_version,
                        supporting_text=text or None,
                    )
                )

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
                    supporting_text=grounded_citations_by_key.get(
                        (c.policy_id, c.chunk_id)
                    ),
                )
                for c in prop.supporting_citations
            ],
        )

    verification_status: str | None = None
    if result.verification_result is not None:
        verification_status = str(result.verification_result.status.value)

    final_outcome: str | None = None
    final_outcome_explanation: str | None = None
    completion = result.completion_metadata or {}
    if completion.get("outcome") in _CUSTOMER_VISIBLE_OUTCOMES:
        final_outcome = str(completion["outcome"])
        raw_expl = completion.get("customer_explanation")
        final_outcome_explanation = (
            raw_expl.strip() if isinstance(raw_expl, str) and raw_expl.strip() else None
        )

    return CustomerWorkflowDetailResponse(
        thread_id=result.thread_id,
        workflow_reference=result.workflow_reference,
        customer_request=result.customer_request,
        current_stage=result.current_stage,
        workflow_status=result.workflow_status,
        resumed=result.resumed,
        needs_information=result.workflow_status == WorkflowStatus.NEEDS_INFORMATION,
        started_at=result.started_at,
        updated_at=result.updated_at,
        investigation_summary=investigation_summary,
        verified_facts=verified_facts,
        evidence_references=evidence_references,
        supporting_citations=top_level_citations,
        proposed_resolution=proposed,
        verification_status=verification_status,
        escalation_reason=result.escalation_reason,
        final_outcome=final_outcome,
        final_outcome_explanation=final_outcome_explanation,
    )
