from __future__ import annotations

import logging
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.agents.policy_agent_schemas import (
    PolicyAgentResult,
    PolicyAgentStatus,
    PolicyCitation,
    PolicyEligibilityInterpretation,
)
from app.agents.resolution_agent_schemas import (
    DeterministicValidationRecord,
    ResolutionAgentConfig,
    ResolutionAgentError,
    ResolutionAgentRequest,
    ResolutionAgentResult,
    ResolutionErrorCode,
    ResolutionProposal,
    ResolutionStatus,
    ResolutionType,
)
from app.agents.schemas import AgentStatus, InvestigationAgentResult, ToolInvocationAudit
from app.llm.base import LLMProvider
from app.llm.exceptions import (
    LLMInvalidResponseError,
    LLMModelNotFoundError,
    LLMProviderError,
    LLMProviderUnavailableError,
    LLMStructuredOutputError,
    LLMTimeoutError,
)
from app.llm.schemas import LLMGenerationConfig, LLMMessage, LLMMessageRole
from app.observability import log_event
from app.services.exceptions import (
    BusinessRuleViolationError,
    DatabaseOperationError,
    ResourceNotFoundError,
    ServiceError,
    ValidationError,
)
from app.schemas.refund import RefundProposalStatus
from app.schemas.return_eligibility import ReturnEligibilityReasonCode
from app.services.refund_calculation_service import RefundCalculationService
from app.services.return_eligibility_service import ReturnEligibilityService
from app.tools.context import TrustedCustomerContext

logger = logging.getLogger(__name__)
from app.agents.resolution_constants import (
    _AMBIGUOUS_OR_NON_REFUND_INTENT_RE,
    _EXPLICIT_REFUND_INTENT_RE,
    _INFORMATIONAL_STATUS_INTENT_RE,
    _ITEM_REF_RE,
    _NO_ACTION_DISQUALIFIER_RE,
    _ORDER_REF_RE,
    _RETURN_OR_REFUND_INTENT_RE,
    _SPECIAL_CIRCUMSTANCES_RE,
    is_informational_status_inquiry,
    latest_customer_intent_text,
)


_RETURN_STATUS_REJECTION_REASONS = frozenset(
    {
        ReturnEligibilityReasonCode.RETURN_ALREADY_COMPLETED.value,
        ReturnEligibilityReasonCode.EXISTING_ACTIVE_RETURN.value,
    }
)

class ResolutionFastPathMixin:
    """Guarded deterministic fast paths for refund, no-action, and zero-balance rejections."""

    def _try_deterministic_refund_fast_path(
        self,
        *,
        request: ResolutionAgentRequest,
        customer_id: int,
        order_id: int | None,
        permitted: set[ResolutionType],
        evidence_refs: list[ToolInvocationAudit],
    ) -> ResolutionAgentResult | None:
        """Build a proposal-only deterministic refund without invoking the LLM when safe."""
        if not self._can_use_deterministic_refund_fast_path(request, permitted, order_id):
            return None

        assert order_id is not None
        (
            det_status,
            det_records,
            refund_minor,
            refund_currency,
            human_review,
            det_err,
        ) = self._run_deterministic_validation(
            resolution_type=ResolutionType.REFUND,
            customer_id=customer_id,
            order_id=order_id,
            request=request,
        )

        if det_status in (
            ResolutionStatus.REJECTED,
            ResolutionStatus.FAILED,
            ResolutionStatus.NEEDS_INFORMATION,
        ):
            return ResolutionAgentResult(
                customer_id=customer_id,
                order_id=order_id,
                status=det_status,
                proposal=None,
                deterministic_validations=det_records,
                supporting_evidence_references=evidence_refs,
                human_review_recommended=True,
                error=det_err,
                audit_metadata={"fast_path": "deterministic_refund", "llm_skipped": True},
            )

        if (
            det_status != ResolutionStatus.VALIDATED
            or refund_minor is None
            or refund_minor <= 0
            or not refund_currency
        ):
            return None

        facts = list(dict.fromkeys(request.investigation_result.verified_facts))
        citations = list(request.policy_result.supporting_citations)
        policy_ids = sorted({a.policy_id for a in request.policy_result.assessments})
        policy_versions = sorted({c.policy_version for c in citations})

        proposal = ResolutionProposal(
            resolution_type=ResolutionType.REFUND,
            proposed_action=(
                f"Issue a verified refund of {refund_minor} {refund_currency} "
                f"minor units for order #{order_id}."
            ),
            explanation=(
                f"Order #{order_id} is eligible for return and verified for a deterministic "
                f"refund of {refund_minor} {refund_currency} minor units; subject to human "
                "reviewer approval before external execution."
            ),
            supporting_facts=facts,
            supporting_citations=citations,
            applicable_policy_ids=policy_ids,
            applicable_policy_versions=policy_versions,
            required_conditions=[
                "Explicit human reviewer approval required before external payment execution."
            ],
            missing_information=[],
            estimated_refund_minor=refund_minor,
            currency=refund_currency,
            validation_status=ResolutionStatus.VALIDATED,
            human_review_recommended=human_review,
            rejection_or_escalation_reason=None,
            executed=False,
            approved=False,
        )

        return ResolutionAgentResult(
            customer_id=customer_id,
            order_id=order_id,
            status=ResolutionStatus.VALIDATED,
            proposal=proposal,
            deterministic_validations=det_records,
            supporting_evidence_references=evidence_refs,
            human_review_recommended=True,
            error=None,
            audit_metadata={"fast_path": "deterministic_refund", "llm_skipped": True},
        )

    def _can_use_deterministic_refund_fast_path(
        self,
        request: ResolutionAgentRequest,
        permitted: set[ResolutionType],
        order_id: int | None,
    ) -> bool:
        """Return True only when a straightforward refund can be proposed safely without LLM."""
        return self._check_fast_path_eligibility(request, permitted, order_id)

    def _check_fast_path_eligibility(
        self,
        request: ResolutionAgentRequest,
        permitted: set[ResolutionType],
        order_id: int | None,
    ) -> bool:
        if (
            self._refund_service is None
            or order_id is None
            or order_id <= 0
            or not request.selected_refund_items
        ):
            return False
        if ResolutionType.REFUND not in permitted:
            return False
        req_text = request.customer_request
        if not _EXPLICIT_REFUND_INTENT_RE.search(req_text):
            return False
        if _AMBIGUOUS_OR_NON_REFUND_INTENT_RE.search(req_text):
            return False
        if _SPECIAL_CIRCUMSTANCES_RE.search(req_text):
            return False
        mentioned_orders = _ORDER_REF_RE.findall(req_text)
        if any(int(oid) != order_id for oid in mentioned_orders):
            return False
        selected_item_ids = {item.order_item_id for item in request.selected_refund_items}
        mentioned_items = _ITEM_REF_RE.findall(req_text)
        if any(int(iid) not in selected_item_ids for iid in mentioned_items):
            return False
        facts_text = " ".join(request.investigation_result.verified_facts)
        if not re.search(rf"\b(?:target\s+)?order\s*#?\s*{order_id}\b", facts_text, re.IGNORECASE):
            return False
        pol = request.policy_result
        if (
            pol.status != PolicyAgentStatus.ASSESSED
            or pol.human_review_recommended
            or pol.conflicting_evidence
            or pol.missing_information
            or not pol.supporting_citations
            or not pol.assessments
        ):
            return False
        applicable_assessments = [a for a in pol.assessments if a.applicable]
        if not applicable_assessments:
            return False
        for assessment in applicable_assessments:
            if not assessment.citations:
                return False
            if assessment.eligibility_interpretation not in (
                PolicyEligibilityInterpretation.ELIGIBLE,
                PolicyEligibilityInterpretation.CONDITIONAL,
            ):
                return False
        return any(
            a.policy_id == "POL-REF-001"
            or "refund" in a.policy_id.lower()
            or "refund" in a.explanation.lower()
            for a in applicable_assessments
        )

    def _check_no_action_fast_path_eligibility(
        self,
        request: ResolutionAgentRequest,
        permitted: set[ResolutionType],
        order_id: int | None,
    ) -> bool:
        """Return True only for unambiguous, verified informational/order-status inquiries."""
        if order_id is None or order_id <= 0:
            return False
        if request.selected_refund_items:
            return False
        if ResolutionType.NO_ACTION not in permitted:
            return False

        inv = request.investigation_result
        if (
            inv.status != AgentStatus.COMPLETED
            or inv.needs_escalation
            or not inv.verified_facts
            or not inv.evidence_references
        ):
            return False

        req_text = request.customer_request
        if not is_informational_status_inquiry(req_text):
            return False

        mentioned_orders = _ORDER_REF_RE.findall(req_text)
        if any(int(oid) != order_id for oid in mentioned_orders):
            return False

        facts_text = " ".join(inv.verified_facts)
        if not re.search(rf"\b(?:target\s+)?order\s*#?\s*{order_id}\b", facts_text, re.IGNORECASE):
            return False

        pol = request.policy_result
        if (
            pol.status != PolicyAgentStatus.ASSESSED
            or pol.human_review_recommended
            or pol.conflicting_evidence
            or pol.missing_information
        ):
            return False
        if any(
            a.applicable
            and a.eligibility_interpretation
            in (
                PolicyEligibilityInterpretation.INELIGIBLE,
                PolicyEligibilityInterpretation.UNDETERMINED,
            )
            for a in pol.assessments
        ):
            return False
        return True

    def _try_deterministic_no_action_fast_path(
        self,
        *,
        request: ResolutionAgentRequest,
        customer_id: int,
        order_id: int | None,
        permitted: set[ResolutionType],
        evidence_refs: list[ToolInvocationAudit],
    ) -> ResolutionAgentResult | None:
        """Build a proposal-only NO_ACTION result for verified informational inquiries."""
        if not self._check_no_action_fast_path_eligibility(request, permitted, order_id):
            return None

        assert order_id is not None
        (
            det_status,
            det_records,
            _refund_minor,
            _refund_currency,
            human_review,
            det_err,
        ) = self._run_deterministic_validation(
            resolution_type=ResolutionType.NO_ACTION,
            customer_id=customer_id,
            order_id=order_id,
            request=request,
        )

        if det_status != ResolutionStatus.PROPOSED or det_err is not None:
            return None

        inv = request.investigation_result
        facts = list(dict.fromkeys(inv.verified_facts))
        citations = list(request.policy_result.supporting_citations)
        policy_ids = sorted({a.policy_id for a in request.policy_result.assessments})
        policy_versions = sorted({c.policy_version for c in citations})
        base_summary = (
            inv.customer_facing_response.strip()
            or inv.investigation_summary.strip()
            or f"Verified status information for order #{order_id}."
        )
        explanation = (
            f"{base_summary} No financial or external action was executed."
        )

        proposal = ResolutionProposal(
            resolution_type=ResolutionType.NO_ACTION,
            proposed_action=(
                f"Provide verified order status information for order #{order_id} "
                "with no financial or external action."
            ),
            explanation=explanation,
            supporting_facts=facts,
            supporting_citations=citations,
            applicable_policy_ids=policy_ids,
            applicable_policy_versions=policy_versions,
            required_conditions=[],
            missing_information=[],
            estimated_refund_minor=None,
            currency=None,
            validation_status=det_status,
            human_review_recommended=human_review,
            rejection_or_escalation_reason=None,
            executed=False,
            approved=False,
        )

        return ResolutionAgentResult(
            customer_id=customer_id,
            order_id=order_id,
            status=det_status,
            proposal=proposal,
            deterministic_validations=det_records,
            supporting_evidence_references=evidence_refs,
            human_review_recommended=human_review,
            error=None,
            audit_metadata={
                "fast_path": "deterministic_no_action",
                "llm_skipped": True,
            },
        )

    def _check_zero_balance_rejection_fast_path_eligibility(
        self,
        request: ResolutionAgentRequest,
        permitted: set[ResolutionType],
        order_id: int | None,
    ) -> bool:
        """Return True when a verified ineligible POL-REF-001 rejection can bypass the LLM."""
        if (
            self._eligibility_service is None
            or self._refund_service is None
            or order_id is None
            or order_id <= 0
        ):
            return False
        if ResolutionType.RETURN_REJECTION not in permitted:
            return False

        inv = request.investigation_result
        if (
            inv.status != AgentStatus.COMPLETED
            or inv.needs_escalation
            or not inv.verified_facts
            or not inv.evidence_references
        ):
            return False

        req_text = request.customer_request
        # After a clarification round, judge intent/ambiguity on the customer's answer: the
        # original ambiguity is what prompted the question. Safety checks use the full text.
        intent_text = latest_customer_intent_text(req_text)
        if not request.selected_refund_items and not _RETURN_OR_REFUND_INTENT_RE.search(
            intent_text
        ):
            return False
        if _AMBIGUOUS_OR_NON_REFUND_INTENT_RE.search(intent_text):
            return False
        if _SPECIAL_CIRCUMSTANCES_RE.search(req_text):
            return False
        mentioned_orders = _ORDER_REF_RE.findall(req_text)
        if any(int(oid) != order_id for oid in mentioned_orders):
            return False
        if request.selected_refund_items:
            selected_item_ids = {
                item.order_item_id for item in request.selected_refund_items
            }
            mentioned_items = _ITEM_REF_RE.findall(req_text)
            if any(int(iid) not in selected_item_ids for iid in mentioned_items):
                return False

        facts_text = " ".join(inv.verified_facts)
        if not re.search(
            rf"\b(?:target\s+)?order\s*#?\s*{order_id}\b", facts_text, re.IGNORECASE
        ):
            return False

        pol = request.policy_result
        if (
            pol.status != PolicyAgentStatus.ASSESSED
            or pol.human_review_recommended
            or pol.conflicting_evidence
            or pol.missing_information
            or not pol.supporting_citations
            or not pol.assessments
        ):
            return False
        if any(
            a.applicable
            and a.eligibility_interpretation == PolicyEligibilityInterpretation.UNDETERMINED
            for a in pol.assessments
        ):
            return False
        return any(
            a.applicable
            and a.policy_id == "POL-REF-001"
            and a.eligibility_interpretation == PolicyEligibilityInterpretation.INELIGIBLE
            for a in pol.assessments
        )

    def _try_deterministic_zero_balance_rejection_fast_path(
        self,
        *,
        request: ResolutionAgentRequest,
        customer_id: int,
        order_id: int | None,
        permitted: set[ResolutionType],
        evidence_refs: list[ToolInvocationAudit],
    ) -> ResolutionAgentResult | None:
        """Build a grounded, non-executable RETURN_REJECTION when zero balance is verified."""
        if not self._check_zero_balance_rejection_fast_path_eligibility(
            request, permitted, order_id
        ):
            return None

        assert order_id is not None
        (
            det_status,
            det_records,
            _refund_minor,
            _refund_currency,
            human_review,
            det_err,
        ) = self._run_deterministic_validation(
            resolution_type=ResolutionType.RETURN_REJECTION,
            customer_id=customer_id,
            order_id=order_id,
            request=request,
        )
        if det_status != ResolutionStatus.VALIDATED or det_err is not None:
            return None

        zero_balance_record = next(
            (
                r
                for r in det_records
                if r.passed and r.reason_code == "no_remaining_refundable_balance"
            ),
            None,
        )
        item_refunded_record = next(
            (
                r
                for r in det_records
                if r.passed and r.reason_code == "item_already_refunded"
            ),
            None,
        )
        elig_record = next(
            (r for r in det_records if r.validator_name == "ReturnEligibilityService"),
            None,
        )
        # An order whose return is already completed or still in progress is deterministically
        # ineligible for another refund (POL-RET-001 / ReturnEligibilityService). An expired
        # return window is intentionally excluded: policy routes it to supervisor review.
        return_status_record = (
            elig_record
            if elig_record is not None
            and elig_record.passed
            and elig_record.reason_code in _RETURN_STATUS_REJECTION_REASONS
            else None
        )
        if (
            zero_balance_record is None
            and item_refunded_record is None
            and return_status_record is None
        ):
            return None

        fast_path_name = "deterministic_zero_balance_rejection"
        if zero_balance_record is not None:
            reason_msg = zero_balance_record.message
            proposed_action = (
                f"Reject refund request for order #{order_id} "
                "(no remaining refundable balance)."
            )
            tail = (
                "Because no refundable balance remains, this refund request is ineligible "
                "and no payment action will be executed."
            )
        elif item_refunded_record is not None:
            reason_msg = item_refunded_record.message
            proposed_action = (
                f"Reject repeat refund request for order #{order_id} "
                "(selected item already refunded)."
            )
            tail = (
                "Because the selected item quantity has already been refunded, this repeat "
                "refund request is ineligible and no payment action will be executed."
            )
        else:
            assert return_status_record is not None
            reason_msg = return_status_record.message
            fast_path_name = "deterministic_return_status_rejection"
            proposed_action = (
                f"Reject refund request for order #{order_id} "
                "(order already has an active or completed return)."
            )
            tail = (
                "Because this order already has an active or completed return, this refund "
                "request is ineligible and no payment action will be executed."
            )

        explanation_parts = []
        if elig_record is not None and elig_record is not return_status_record:
            explanation_parts.append(elig_record.message)
        explanation_parts.append(reason_msg)
        explanation_parts.append(tail)
        explanation = " ".join(explanation_parts)

        facts = list(dict.fromkeys(request.investigation_result.verified_facts))
        citations = list(request.policy_result.supporting_citations)
        policy_ids = sorted({a.policy_id for a in request.policy_result.assessments})
        policy_versions = sorted({c.policy_version for c in citations})

        proposal = ResolutionProposal(
            resolution_type=ResolutionType.RETURN_REJECTION,
            proposed_action=proposed_action,
            explanation=explanation,
            supporting_facts=facts,
            supporting_citations=citations,
            applicable_policy_ids=policy_ids,
            applicable_policy_versions=policy_versions,
            required_conditions=[
                "Non-executable rejection proposal; no external payment action will be performed."
            ],
            missing_information=[],
            estimated_refund_minor=None,
            currency=None,
            validation_status=ResolutionStatus.VALIDATED,
            human_review_recommended=human_review,
            rejection_or_escalation_reason=reason_msg,
            executed=False,
            approved=False,
        )

        return ResolutionAgentResult(
            customer_id=customer_id,
            order_id=order_id,
            status=ResolutionStatus.VALIDATED,
            proposal=proposal,
            deterministic_validations=det_records,
            supporting_evidence_references=evidence_refs,
            human_review_recommended=human_review,
            error=None,
            audit_metadata={
                "fast_path": fast_path_name,
                "llm_skipped": True,
            },
        )
