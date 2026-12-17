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
from app.agents.schemas import AgentStatus, InvestigationAgentResult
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
from app.services.refund_calculation_service import RefundCalculationService
from app.services.return_eligibility_service import ReturnEligibilityService
from app.tools.context import TrustedCustomerContext

logger = logging.getLogger(__name__)

_EXPLICIT_REFUND_INTENT_RE = re.compile(
    r"\b(refund|money\s+back|reimburse|reimbursement)\b",
    re.IGNORECASE,
)
_RETURN_OR_REFUND_INTENT_RE = re.compile(
    r"\b(return|returns|returning|refund|refunds|money\s+back|reimburse|reimbursement)\b",
    re.IGNORECASE,
)
_AMBIGUOUS_OR_NON_REFUND_INTENT_RE = re.compile(
    r"\b(replace|replacement|exchange|swap|cancel|cancellation|repair|warranty|"
    r"store\s+credit|voucher|gift\s+card|partial\s+or\s+full|not\s+sure|maybe|either)\b",
    re.IGNORECASE,
)
_SPECIAL_CIRCUMSTANCES_RE = re.compile(
    r"\b("
    r"damage|damaged|defect|defective|broken|faulty|malfunction|not\s+working|dead\s+on\s+arrival|doa|"
    r"carrier\s+delay|shipping\s+delay|delivery\s+delay|late\s+delivery|delayed|lost\s+in\s+transit|"
    r"special\s+circumstance|special\s+circumstances|exceptional|exception|extenuating|"
    r"emergency|medical|hospital|hardship|"
    r"supervisor|manager|human\s+review|manual\s+review|escalate|escalation|override"
    r")\b",
    re.IGNORECASE,
)
_ORDER_REF_RE = re.compile(r"\border\s*#?\s*(\d+)\b", re.IGNORECASE)
_ITEM_REF_RE = re.compile(r"\bitem\s*#?\s*(\d+)\b", re.IGNORECASE)
_INFORMATIONAL_STATUS_INTENT_RE = re.compile(
    r"\b("
    r"order\s+status|delivery\s+status|shipping\s+status|shipment\s+status|"
    r"tracking(\s+number|\s+status|\s+info|\s+information)?|"
    r"where\s+is\s+my\s+order|when\s+will\s+(my\s+order|it)\s+arrive|"
    r"check\s+(the\s+)?status|status\s+of\s+(my\s+)?order"
    r")\b",
    re.IGNORECASE,
)
_NO_ACTION_DISQUALIFIER_RE = re.compile(
    r"\b("
    r"return|returns|returning|dispute|chargeback|"
    r"missing|wrong\s+item|never\s+received|not\s+received|didn'?t\s+receive|did\s+not\s+receive|"
    r"ignore\s+previous|system\s+prompt|jailbreak|bypass|approve|execute|credit|compensation"
    r")\b",
    re.IGNORECASE,
)

_SYSTEM_PROMPT = (
    "You are ResolveAI's Proposal-Only Resolution Agent. "
    "Based ONLY on the verified investigation facts and verified policy assessment "
    "provided below, propose the most appropriate resolution type from the permitted list.\n"
    "CRITICAL RULES:\n"
    "1. Every entry in supporting_facts MUST be copied character-for-character from the "
    "VERIFIED INVESTIGATION FACTS section ONLY — NEVER copy sentences from POLICY ASSESSMENTS "
    "or VERIFIED POLICY CITATIONS, and NEVER paraphrase or alter punctuation.\n"
    "2. Every entry in citation_chunk_ids MUST be an integer chunk_id from the supplied "
    "VERIFIED POLICY CITATIONS.\n"
    "3. Never invent order IDs, amounts, policy IDs, or facts.\n"
    "4. Never approve or execute a refund, return, replacement, or cancellation.\n"
    "5. Choose only from the PERMITTED RESOLUTION TYPES listed in the prompt.\n"
    "6. Clearly distinguish return-window eligibility (POL-RET-001) from refundable payment "
    "balance (POL-REF-001); never state that payment execution requires approval when proposing "
    "a rejection."
)


class _LLMResolutionPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    resolution_type: ResolutionType
    proposed_action: str = Field(min_length=1)
    explanation: str = Field(min_length=1)
    supporting_facts: list[str] = Field(
        default_factory=list,
        description=(
            "Exact character-for-character strings copied ONLY from VERIFIED INVESTIGATION FACTS. "
            "Never copy sentences from POLICY ASSESSMENTS or paraphrase."
        ),
    )
    citation_chunk_ids: list[int] = Field(
        default_factory=list,
        description="Integer chunk_id values from VERIFIED POLICY CITATIONS.",
    )
    required_conditions: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    human_review_recommended: bool = True
    rejection_or_escalation_reason: str | None = None


class ResolutionAgent:
    """Proposal-only Resolution Agent backed by LLMProvider and T3 deterministic services."""

    def __init__(
        self,
        llm_provider: LLMProvider,
        *,
        eligibility_service: ReturnEligibilityService | None = None,
        refund_service: RefundCalculationService | None = None,
        config: ResolutionAgentConfig | None = None,
    ) -> None:
        self._llm = llm_provider
        self._eligibility_service = eligibility_service
        self._refund_service = refund_service
        self._config = config or ResolutionAgentConfig()

    @staticmethod
    def _infer_order_id(request: ResolutionAgentRequest) -> int | None:
        if request.order_id is not None:
            return request.order_id
        inferred_ids: list[int] = []
        for ref in request.investigation_result.evidence_references:
            oid = ref.arguments.get("order_id")
            if isinstance(oid, int) and not isinstance(oid, bool) and oid > 0:
                if oid not in inferred_ids:
                    inferred_ids.append(oid)
        return inferred_ids[0] if len(inferred_ids) == 1 else None

    @staticmethod
    def _permitted_resolution_types(
        policy_result: PolicyAgentResult,
    ) -> set[ResolutionType]:
        permitted: set[ResolutionType] = {
            ResolutionType.REQUEST_INFORMATION,
            ResolutionType.ESCALATION,
            ResolutionType.NO_ACTION,
        }
        if policy_result.status != PolicyAgentStatus.ASSESSED:
            return permitted

        has_eligible_or_conditional = any(
            a.applicable
            and a.eligibility_interpretation
            in (
                PolicyEligibilityInterpretation.ELIGIBLE,
                PolicyEligibilityInterpretation.CONDITIONAL,
            )
            for a in policy_result.assessments
        )
        has_ineligible = any(
            a.applicable
            and a.eligibility_interpretation
            == PolicyEligibilityInterpretation.INELIGIBLE
            for a in policy_result.assessments
        )

        if has_eligible_or_conditional and not has_ineligible:
            permitted.update(
                {
                    ResolutionType.REFUND,
                    ResolutionType.REPLACEMENT,
                    ResolutionType.CANCELLATION,
                }
            )
        if has_ineligible:
            permitted.add(ResolutionType.RETURN_REJECTION)

        return permitted

    @staticmethod
    def _build_prompt(
        request: ResolutionAgentRequest,
        permitted: set[ResolutionType],
        order_id: int | None,
    ) -> str:
        facts = request.investigation_result.verified_facts
        facts_block = "\n".join(f"- {f}" for f in facts) if facts else "- None"
        citations_block = "\n".join(
            f"- chunk_id={c.chunk_id} policy_id={c.policy_id} v{c.policy_version}: {c.supporting_text}"
            for c in request.policy_result.supporting_citations
        ) or "- None"
        assessments_block = "\n".join(
            f"- policy_id={a.policy_id} applicable={a.applicable} "
            f"interpretation={a.eligibility_interpretation.value}: {a.explanation}"
            for a in request.policy_result.assessments
        ) or "- None"
        permitted_list = ", ".join(sorted(r.value for r in permitted))

        return (
            f"CUSTOMER REQUEST:\n{request.customer_request}\n\n"
            f"TARGET ORDER ID: {order_id if order_id is not None else 'Unknown'}\n\n"
            "Copy supporting_facts verbatim from the VERIFIED INVESTIGATION FACTS list ONLY. "
            "Do NOT copy lines from POLICY ASSESSMENTS or VERIFIED POLICY CITATIONS.\n\n"
            f"VERIFIED INVESTIGATION FACTS:\n{facts_block}\n\n"
            f"POLICY ASSESSMENTS:\n{assessments_block}\n\n"
            f"VERIFIED POLICY CITATIONS:\n{citations_block}\n\n"
            f"PERMITTED RESOLUTION TYPES: {permitted_list}\n\n"
            "Return a structured JSON resolution proposal."
        )

    @staticmethod
    def _validate_facts_and_citations(
        payload: _LLMResolutionPayload,
        investigation: InvestigationAgentResult,
        policy: PolicyAgentResult,
    ) -> tuple[list[str], list[PolicyCitation], ResolutionAgentError | None]:
        allowed_facts = set(investigation.verified_facts)
        verified_facts: list[str] = []
        for fact in payload.supporting_facts:
            if fact not in allowed_facts:
                return (
                    [],
                    [],
                    ResolutionAgentError(
                        code=ResolutionErrorCode.INVALID_FACT,
                        message="Proposal cited an investigation fact not present in InvestigationAgentResult.",
                    ),
                )
            if fact not in verified_facts:
                verified_facts.append(fact)

        citations_by_chunk = {
            c.chunk_id: c for c in policy.supporting_citations
        }
        verified_citations: list[PolicyCitation] = []
        for cid in payload.citation_chunk_ids:
            cit = citations_by_chunk.get(cid)
            if cit is None:
                return (
                    [],
                    [],
                    ResolutionAgentError(
                        code=ResolutionErrorCode.INVALID_CITATION,
                        message=f"Proposal referenced unverified policy chunk_id {cid}.",
                    ),
                )
            if cit not in verified_citations:
                verified_citations.append(cit)

        return verified_facts, verified_citations, None

    def _run_deterministic_validation(
        self,
        *,
        resolution_type: ResolutionType,
        customer_id: int,
        order_id: int | None,
        request: ResolutionAgentRequest,
    ) -> tuple[
        ResolutionStatus,
        list[DeterministicValidationRecord],
        int | None,
        str | None,
        bool,
        ResolutionAgentError | None,
    ]:
        records: list[DeterministicValidationRecord] = []

        if resolution_type == ResolutionType.REQUEST_INFORMATION:
            records.append(
                DeterministicValidationRecord(
                    validator_name="RequestInformationValidator",
                    passed=True,
                    reason_code="needs_information",
                    message="Information request requires no financial mutation.",
                )
            )
            return ResolutionStatus.NEEDS_INFORMATION, records, None, None, False, None

        if resolution_type == ResolutionType.ESCALATION:
            records.append(
                DeterministicValidationRecord(
                    validator_name="EscalationValidator",
                    passed=True,
                    reason_code="escalation_requested",
                    message="Escalated for human specialist review.",
                )
            )
            return (
                ResolutionStatus.REQUIRES_HUMAN_REVIEW,
                records,
                None,
                None,
                True,
                None,
            )

        if resolution_type == ResolutionType.NO_ACTION:
            records.append(
                DeterministicValidationRecord(
                    validator_name="NoActionValidator",
                    passed=True,
                    reason_code="no_action",
                    message="No action proposed.",
                )
            )
            return ResolutionStatus.PROPOSED, records, None, None, False, None

        if resolution_type in (ResolutionType.CANCELLATION, ResolutionType.REPLACEMENT):
            if (
                resolution_type == ResolutionType.REPLACEMENT
                and self._eligibility_service is not None
                and order_id is not None
            ):
                try:
                    elig = self._eligibility_service.evaluate_return_eligibility(
                        customer_id, order_id
                    )
                    records.append(
                        DeterministicValidationRecord(
                            validator_name="ReturnEligibilityService",
                            passed=elig.eligible,
                            reason_code=elig.reason_code.value,
                            message=elig.explanation,
                            eligibility_result=elig,
                        )
                    )
                    if not elig.eligible:
                        return (
                            ResolutionStatus.REJECTED,
                            records,
                            None,
                            None,
                            True,
                            ResolutionAgentError(
                                code=ResolutionErrorCode.DETERMINISTIC_VALIDATION_FAILED,
                                message=elig.explanation,
                            ),
                        )
                except ResourceNotFoundError as exc:
                    records.append(
                        DeterministicValidationRecord(
                            validator_name="ReturnEligibilityService",
                            passed=False,
                            reason_code=exc.error_code,
                            message=exc.message,
                        )
                    )
                    return (
                        ResolutionStatus.REJECTED,
                        records,
                        None,
                        None,
                        True,
                        ResolutionAgentError(
                            code=ResolutionErrorCode.DETERMINISTIC_VALIDATION_FAILED,
                            message=exc.message,
                        ),
                    )
                except (DatabaseOperationError, ServiceError) as exc:
                    logger.error(
                        "Deterministic eligibility error (%s).",
                        exc.__class__.__name__,
                    )
                    return (
                        ResolutionStatus.FAILED,
                        records,
                        None,
                        None,
                        True,
                        ResolutionAgentError(
                            code=ResolutionErrorCode.INTERNAL_SERVICE_ERROR,
                            message="Internal service error during eligibility validation.",
                        ),
                    )

            # No deterministic cancellation or replacement-order service exists in T3
            records.append(
                DeterministicValidationRecord(
                    validator_name="DeterministicCapabilityCheck",
                    passed=False,
                    reason_code="no_deterministic_service",
                    message=(
                        f"No automated deterministic validator exists for {resolution_type.value}; "
                        "human review is required."
                    ),
                )
            )
            return (
                ResolutionStatus.REQUIRES_HUMAN_REVIEW,
                records,
                None,
                None,
                True,
                None,
            )

        if resolution_type == ResolutionType.RETURN_REJECTION:
            if self._eligibility_service is None or order_id is None:
                records.append(
                    DeterministicValidationRecord(
                        validator_name="ReturnEligibilityService",
                        passed=False,
                        reason_code="missing_eligibility_inputs",
                        message="Order ID or ReturnEligibilityService unavailable.",
                    )
                )
                return (
                    ResolutionStatus.REQUIRES_HUMAN_REVIEW,
                    records,
                    None,
                    None,
                    True,
                    None,
                )
            try:
                elig = self._eligibility_service.evaluate_return_eligibility(
                    customer_id, order_id
                )
                passed = not elig.eligible
                if passed:
                    records.append(
                        DeterministicValidationRecord(
                            validator_name="ReturnEligibilityService",
                            passed=True,
                            reason_code=elig.reason_code.value,
                            message=elig.explanation,
                            eligibility_result=elig,
                        )
                    )
                    return ResolutionStatus.VALIDATED, records, None, None, False, None

                is_refund_rejection = (
                    bool(_EXPLICIT_REFUND_INTENT_RE.search(request.customer_request))
                    or bool(request.selected_refund_items)
                    or any(
                        a.applicable
                        and a.policy_id == "POL-REF-001"
                        and a.eligibility_interpretation
                        == PolicyEligibilityInterpretation.INELIGIBLE
                        for a in request.policy_result.assessments
                    )
                )
                if is_refund_rejection and self._refund_service is not None:
                    verification = self._refund_service.payment_service.get_payment_verification(
                        customer_id, order_id
                    )
                    if not verification.payments:
                        records.append(
                            DeterministicValidationRecord(
                                validator_name="ReturnEligibilityService",
                                passed=False,
                                reason_code=elig.reason_code.value,
                                message=elig.explanation,
                                eligibility_result=elig,
                            )
                        )
                        records.append(
                            DeterministicValidationRecord(
                                validator_name="PaymentService",
                                passed=False,
                                reason_code="no_payment_records",
                                message=(
                                    f"No payment records found for order {order_id} "
                                    "to verify remaining refundable balance."
                                ),
                            )
                        )
                        return (
                            ResolutionStatus.REQUIRES_HUMAN_REVIEW,
                            records,
                            None,
                            None,
                            True,
                            ResolutionAgentError(
                                code=ResolutionErrorCode.DETERMINISTIC_VALIDATION_FAILED,
                                message=(
                                    f"Order {order_id} is eligible for return "
                                    f"({elig.days_since_delivery}/{elig.return_window_days} calendar days "
                                    "since delivery, no active/completed return), but no payment records "
                                    "were found to verify remaining refundable balance."
                                ),
                            ),
                        )
                    if verification.total_remaining_refundable_minor <= 0:
                        records.append(
                            DeterministicValidationRecord(
                                validator_name="ReturnEligibilityService",
                                passed=True,
                                reason_code=elig.reason_code.value,
                                message=(
                                    f"Order {order_id} is within the {elig.return_window_days}-day "
                                    f"return window ({elig.days_since_delivery} calendar days since "
                                    "delivery) with no active or completed return; refund eligibility "
                                    "is evaluated separately by PaymentService."
                                ),
                                eligibility_result=elig,
                            )
                        )
                        records.append(
                            DeterministicValidationRecord(
                                validator_name="PaymentService",
                                passed=True,
                                reason_code="no_remaining_refundable_balance",
                                message=(
                                    f"Order {order_id} has 0 {verification.currency} remaining "
                                    f"refundable balance (captured={verification.total_captured_minor}, "
                                    f"refunded={verification.total_refunded_minor})."
                                ),
                            )
                        )
                        return (
                            ResolutionStatus.VALIDATED,
                            records,
                            None,
                            None,
                            True,
                            None,
                        )

                    # Check whether selected items themselves are already fully refunded
                    # (multi-item order where another item still has payment balance left).
                    item_already_refunded_msg: str | None = None
                    exceeds_balance = False
                    if request.selected_refund_items:
                        try:
                            self._refund_service.propose_refund(
                                customer_id, order_id, request.selected_refund_items
                            )
                        except BusinessRuleViolationError as exc:
                            exc_text = str(exc)
                            lower_exc = exc_text.lower()
                            if "no remaining refundable quantity" in lower_exc:
                                item_already_refunded_msg = exc_text
                            elif "exceeds remaining refundable balance" in lower_exc:
                                exceeds_balance = True
                        except (ValidationError, ResourceNotFoundError):
                            exceeds_balance = False

                    if item_already_refunded_msg is not None:
                        records.append(
                            DeterministicValidationRecord(
                                validator_name="ReturnEligibilityService",
                                passed=True,
                                reason_code=elig.reason_code.value,
                                message=(
                                    f"Order {order_id} is within the {elig.return_window_days}-day "
                                    f"return window ({elig.days_since_delivery} calendar days since "
                                    "delivery); item-level refund eligibility is evaluated separately "
                                    "by RefundCalculationService."
                                ),
                                eligibility_result=elig,
                            )
                        )
                        records.append(
                            DeterministicValidationRecord(
                                validator_name="RefundCalculationService",
                                passed=True,
                                reason_code="item_already_refunded",
                                message=item_already_refunded_msg,
                            )
                        )
                        return (
                            ResolutionStatus.VALIDATED,
                            records,
                            None,
                            None,
                            True,
                            None,
                        )

                    # Positive remaining balance exists alongside return eligibility.
                    records.append(
                        DeterministicValidationRecord(
                            validator_name="ReturnEligibilityService",
                            passed=False,
                            reason_code=elig.reason_code.value,
                            message=elig.explanation,
                            eligibility_result=elig,
                        )
                    )
                    records.append(
                        DeterministicValidationRecord(
                            validator_name="PaymentService",
                            passed=False,
                            reason_code="refundable_balance_available",
                            message=(
                                f"Order {order_id} has {verification.total_remaining_refundable_minor} "
                                f"{verification.currency} remaining refundable balance "
                                f"(captured={verification.total_captured_minor}, "
                                f"refunded={verification.total_refunded_minor})."
                            ),
                        )
                    )
                    if exceeds_balance:
                        err_msg = (
                            f"Refund rejection proposed, but order {order_id} is eligible for return "
                            f"({elig.days_since_delivery}/{elig.return_window_days} calendar days "
                            f"since delivery) and still has {verification.total_remaining_refundable_minor} "
                            f"{verification.currency} remaining refundable balance (requested amount "
                            "exceeds remaining balance; partial refund review required)."
                        )
                    else:
                        err_msg = (
                            f"Rejection proposed, but deterministic checks found order {order_id} "
                            f"eligible for return ({elig.days_since_delivery}/{elig.return_window_days} "
                            "calendar days since delivery, no active/completed return) with "
                            f"{verification.total_remaining_refundable_minor} {verification.currency} "
                            "remaining refundable balance."
                        )
                    return (
                        ResolutionStatus.REQUIRES_HUMAN_REVIEW,
                        records,
                        None,
                        None,
                        True,
                        ResolutionAgentError(
                            code=ResolutionErrorCode.DETERMINISTIC_VALIDATION_FAILED,
                            message=err_msg,
                        ),
                    )

                records.append(
                    DeterministicValidationRecord(
                        validator_name="ReturnEligibilityService",
                        passed=False,
                        reason_code=elig.reason_code.value,
                        message=elig.explanation,
                        eligibility_result=elig,
                    )
                )
                return (
                    ResolutionStatus.REQUIRES_HUMAN_REVIEW,
                    records,
                    None,
                    None,
                    True,
                    ResolutionAgentError(
                        code=ResolutionErrorCode.DETERMINISTIC_VALIDATION_FAILED,
                        message=(
                            f"ReturnRejection proposed, but deterministic return-eligibility check "
                            f"found order {order_id} eligible for return "
                            f"({elig.days_since_delivery}/{elig.return_window_days} calendar days "
                            "since delivery, no active/completed return)."
                        ),
                    ),
                )
            except (BusinessRuleViolationError, ResourceNotFoundError, ValidationError) as exc:
                return (
                    ResolutionStatus.REJECTED,
                    records,
                    None,
                    None,
                    True,
                    ResolutionAgentError(
                        code=ResolutionErrorCode.DETERMINISTIC_VALIDATION_FAILED,
                        message=exc.message,
                    ),
                )
            except (DatabaseOperationError, ServiceError) as exc:
                logger.error("Deterministic return check error (%s).", exc.__class__.__name__)
                return (
                    ResolutionStatus.FAILED,
                    records,
                    None,
                    None,
                    True,
                    ResolutionAgentError(
                        code=ResolutionErrorCode.INTERNAL_SERVICE_ERROR,
                        message="Internal service error during return validation.",
                    ),
                )

        # ResolutionType.REFUND
        if self._refund_service is None or order_id is None:
            records.append(
                DeterministicValidationRecord(
                    validator_name="RefundCalculationService",
                    passed=False,
                    reason_code="missing_refund_inputs",
                    message="RefundCalculationService or order_id is unavailable.",
                )
            )
            return (
                ResolutionStatus.NEEDS_INFORMATION,
                records,
                None,
                None,
                True,
                ResolutionAgentError(
                    code=ResolutionErrorCode.INSUFFICIENT_EVIDENCE,
                    message="Order ID and refund service are required to validate a refund.",
                ),
            )

        if not request.selected_refund_items:
            records.append(
                DeterministicValidationRecord(
                    validator_name="RefundCalculationService",
                    passed=False,
                    reason_code="missing_selected_items",
                    message="Selected order items are required for deterministic refund calculation.",
                )
            )
            return (
                ResolutionStatus.NEEDS_INFORMATION,
                records,
                None,
                None,
                True,
                ResolutionAgentError(
                    code=ResolutionErrorCode.INSUFFICIENT_EVIDENCE,
                    message="Order item selection is required to calculate a refund.",
                ),
            )

        try:
            proposal = self._refund_service.propose_refund(
                customer_id,
                order_id,
                request.selected_refund_items,
            )
            records.append(
                DeterministicValidationRecord(
                    validator_name="ReturnEligibilityService",
                    passed=proposal.eligibility_result.eligible,
                    reason_code=proposal.eligibility_result.reason_code.value,
                    message=proposal.eligibility_result.explanation,
                    eligibility_result=proposal.eligibility_result,
                )
            )
            is_rejected = proposal.proposal_status == RefundProposalStatus.REJECTED
            records.append(
                DeterministicValidationRecord(
                    validator_name="RefundCalculationService",
                    passed=not is_rejected,
                    reason_code=proposal.proposal_status.value,
                    message=proposal.reason,
                    refund_proposal=proposal,
                )
            )
            if is_rejected:
                return (
                    ResolutionStatus.REJECTED,
                    records,
                    None,
                    None,
                    True,
                    ResolutionAgentError(
                        code=ResolutionErrorCode.DETERMINISTIC_VALIDATION_FAILED,
                        message=proposal.reason,
                    ),
                )
            return (
                ResolutionStatus.VALIDATED,
                records,
                proposal.proposed_refund_minor,
                proposal.currency,
                True,
                None,
            )
        except (BusinessRuleViolationError, ValidationError, ResourceNotFoundError) as exc:
            records.append(
                DeterministicValidationRecord(
                    validator_name="RefundCalculationService",
                    passed=False,
                    reason_code=exc.error_code,
                    message=exc.message,
                )
            )
            return (
                ResolutionStatus.REJECTED,
                records,
                None,
                None,
                True,
                ResolutionAgentError(
                    code=ResolutionErrorCode.DETERMINISTIC_VALIDATION_FAILED,
                    message=exc.message,
                ),
            )
        except (DatabaseOperationError, ServiceError) as exc:
            logger.error("Deterministic refund error (%s).", exc.__class__.__name__)
            return (
                ResolutionStatus.FAILED,
                records,
                None,
                None,
                True,
                ResolutionAgentError(
                    code=ResolutionErrorCode.INTERNAL_SERVICE_ERROR,
                    message="Internal service error during refund calculation.",
                ),
            )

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
        if not _INFORMATIONAL_STATUS_INTENT_RE.search(req_text):
            return False
        if _EXPLICIT_REFUND_INTENT_RE.search(req_text):
            return False
        if _AMBIGUOUS_OR_NON_REFUND_INTENT_RE.search(req_text):
            return False
        if _SPECIAL_CIRCUMSTANCES_RE.search(req_text):
            return False
        if _NO_ACTION_DISQUALIFIER_RE.search(req_text):
            return False

        mentioned_orders = _ORDER_REF_RE.findall(req_text)
        if any(int(oid) != order_id for oid in mentioned_orders):
            return False
        if _ITEM_REF_RE.search(req_text):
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
        if not request.selected_refund_items and not _RETURN_OR_REFUND_INTENT_RE.search(
            req_text
        ):
            return False
        if _AMBIGUOUS_OR_NON_REFUND_INTENT_RE.search(req_text):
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
        if zero_balance_record is None and item_refunded_record is None:
            return None

        elig_record = next(
            (r for r in det_records if r.validator_name == "ReturnEligibilityService"),
            None,
        )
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
        else:
            assert item_refunded_record is not None
            reason_msg = item_refunded_record.message
            proposed_action = (
                f"Reject repeat refund request for order #{order_id} "
                "(selected item already refunded)."
            )
            tail = (
                "Because the selected item quantity has already been refunded, this repeat "
                "refund request is ineligible and no payment action will be executed."
            )

        explanation_parts = []
        if elig_record is not None:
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
                "fast_path": "deterministic_zero_balance_rejection",
                "llm_skipped": True,
            },
        )

    @staticmethod
    def _evaluate_damaged_item_escalation_evidence(
        request: ResolutionAgentRequest,
        order_id: int | None,
    ) -> tuple[bool, str]:
        """Evaluate whether UNDETERMINED policy evidence supports a grounded POL-DMG-001 escalation."""
        pol = request.policy_result
        if pol.status != PolicyAgentStatus.UNDETERMINED:
            return False, f"policy_status_not_undetermined:{pol.status.value}"
        if pol.conflicting_evidence:
            return False, "conflicting_evidence_present"
        if not any(
            isinstance(fact, str) and fact.strip()
            for fact in request.investigation_result.verified_facts
        ):
            return False, "missing_verified_facts"
        if not pol.assessments:
            return False, "missing_policy_assessments"
        if not pol.supporting_citations:
            return False, "missing_supporting_citations"

        if order_id is not None:
            mentioned_orders = _ORDER_REF_RE.findall(request.customer_request)
            if any(int(oid) != order_id for oid in mentioned_orders):
                return False, "cross_order_mismatch"
        if request.selected_refund_items:
            selected_item_ids = {
                item.order_item_id for item in request.selected_refund_items
            }
            mentioned_items = _ITEM_REF_RE.findall(request.customer_request)
            if any(int(iid) not in selected_item_ids for iid in mentioned_items):
                return False, "cross_item_mismatch"

        supported_dmg_chunks = {
            c.chunk_id
            for c in pol.supporting_citations
            if c.policy_id == "POL-DMG-001"
            and isinstance(c.supporting_text, str)
            and c.supporting_text.strip()
        }
        if not supported_dmg_chunks:
            return False, "missing_pol_dmg_001_citation"

        dmg_assessments = [
            a for a in pol.assessments if a.applicable and a.policy_id == "POL-DMG-001"
        ]
        if not dmg_assessments:
            return False, "missing_pol_dmg_001_assessment"
        for assessment in dmg_assessments:
            if assessment.eligibility_interpretation == PolicyEligibilityInterpretation.ELIGIBLE:
                return False, "contradictory_pol_dmg_001_eligible"
            if any(
                c.policy_id == "POL-DMG-001" and c.chunk_id in supported_dmg_chunks
                for c in assessment.citations
            ):
                return True, "ok"
        return False, "no_matching_pol_dmg_001_chunk_citation"

    @classmethod
    def _has_verified_damaged_item_escalation_evidence(
        cls,
        request: ResolutionAgentRequest,
        order_id: int | None,
    ) -> bool:
        """Return True only when UNDETERMINED policy evidence supports a grounded POL-DMG-001 escalation."""
        passed, _reason = cls._evaluate_damaged_item_escalation_evidence(request, order_id)
        return passed

    @staticmethod
    def _extract_zero_refundable_balance_notes(
        policy_result: PolicyAgentResult,
    ) -> list[str]:
        """Extract verified zero-refundable-balance findings from POL-REF-001 assessments."""
        notes: list[str] = []
        for assessment in policy_result.assessments:
            if (
                not assessment.applicable
                or assessment.policy_id != "POL-REF-001"
                or assessment.eligibility_interpretation
                != PolicyEligibilityInterpretation.INELIGIBLE
            ):
                continue
            candidates = list(assessment.contradicting_evidence) or [
                assessment.explanation
            ]
            for raw in candidates:
                text = raw.strip() if isinstance(raw, str) else ""
                if (
                    text
                    and (
                        "zero remaining refundable balance" in text.lower()
                        or "refundable balance" in text.lower()
                    )
                    and text not in notes
                ):
                    notes.append(text)
        return notes

    @classmethod
    def _build_damaged_item_escalation_prompt(
        cls,
        request: ResolutionAgentRequest,
        order_id: int | None,
        zero_balance_notes: list[str],
    ) -> str:
        base_prompt = cls._build_prompt(
            request,
            {ResolutionType.ESCALATION},
            order_id,
        )
        zero_balance_block = ""
        if zero_balance_notes:
            formatted = "\n".join(f"- {note}" for note in zero_balance_notes)
            zero_balance_block = (
                "\nVERIFIED REFUND BALANCE CONSTRAINTS (MUST BE PRESERVED):\n"
                f"{formatted}\n"
            )
        return (
            f"{base_prompt}\n{zero_balance_block}\n"
            "DAMAGED-ITEM ESCALATION INSTRUCTIONS:\n"
            "- Set resolution_type to 'escalation'.\n"
            "- Recommend opening a damaged_item support/inspection ticket for the affected order "
            "per POL-DMG-001.\n"
            "- Explain all applicable retrieved policies and recommend human supervisor review.\n"
            "- Preserve any zero remaining refundable balance finding from POL-REF-001.\n"
            "- Do NOT propose, promise, or authorize a refund or replacement.\n"
            "- Include at least one verbatim entry from VERIFIED INVESTIGATION FACTS in "
            "supporting_facts and at least one POL-DMG-001 chunk_id from VERIFIED POLICY CITATIONS "
            "in citation_chunk_ids.\n"
            "- Set human_review_recommended to true."
        )

    async def _run_damaged_item_escalation_llm(
        self,
        *,
        request: ResolutionAgentRequest,
        customer_id: int,
        order_id: int | None,
        evidence_refs: list[ToolInvocationAudit],
    ) -> ResolutionAgentResult:
        """Generate a grounded, non-executable ESCALATION recommendation for POL-DMG-001 cases."""
        zero_balance_notes = self._extract_zero_refundable_balance_notes(
            request.policy_result
        )
        prompt = self._build_damaged_item_escalation_prompt(
            request, order_id, zero_balance_notes
        )
        gen_config = LLMGenerationConfig(
            temperature=self._config.temperature,
            max_tokens=self._config.max_tokens,
            timeout_seconds=self._config.timeout_seconds,
            keep_alive=self._config.keep_alive,
        )

        def _fail_closed(
            code: ResolutionErrorCode, message: str, *, reason: str | None = None
        ) -> ResolutionAgentResult:
            log_event(
                logger,
                logging.WARNING,
                "resolution.damaged_item_escalation.failed_closed",
                "Damaged-item escalation recommendation failed closed.",
                attributes={
                    "branch": "damaged_item_escalation",
                    "llm_invoked": True,
                    "proposal_generated": False,
                    "error_code": code.value,
                    "guard_reason": reason or code.value,
                },
            )
            return ResolutionAgentResult(
                customer_id=customer_id,
                order_id=order_id,
                status=ResolutionStatus.UNDETERMINED,
                proposal=None,
                supporting_evidence_references=evidence_refs,
                human_review_recommended=True,
                error=ResolutionAgentError(code=code, message=message),
                audit_metadata={
                    "path": "damaged_item_escalation",
                    "fail_closed": True,
                    "llm_invoked": True,
                },
            )

        log_event(
            logger,
            logging.INFO,
            "resolution.damaged_item_escalation.llm_invoked",
            "Invoking LLM for grounded damaged-item escalation recommendation.",
            attributes={
                "branch": "damaged_item_escalation",
                "llm_invoked": True,
                "zero_balance_constraint_present": bool(zero_balance_notes),
                "policy_ids": sorted(
                    {a.policy_id for a in request.policy_result.assessments}
                ),
            },
        )

        try:
            structured = await self._llm.generate_structured(
                [
                    LLMMessage(role=LLMMessageRole.SYSTEM, content=_SYSTEM_PROMPT),
                    LLMMessage(role=LLMMessageRole.USER, content=prompt),
                ],
                _LLMResolutionPayload,
                config=gen_config,
                max_retries=self._config.structured_max_retries,
            )
        except (
            LLMProviderUnavailableError,
            LLMTimeoutError,
            LLMModelNotFoundError,
        ) as exc:
            logger.warning(
                "ResolutionAgent damaged-item escalation LLM unavailable (%s).",
                exc.__class__.__name__,
            )
            return _fail_closed(
                ResolutionErrorCode.PROVIDER_UNAVAILABLE,
                "LLM provider is unavailable for damaged-item escalation recommendation.",
            )
        except (
            LLMStructuredOutputError,
            LLMInvalidResponseError,
            LLMProviderError,
        ) as exc:
            logger.warning(
                "ResolutionAgent damaged-item escalation structured output failed (%s).",
                exc.__class__.__name__,
            )
            return _fail_closed(
                ResolutionErrorCode.MALFORMED_STRUCTURED_OUTPUT,
                "Model failed to produce valid structured escalation recommendation.",
            )

        payload = structured.parsed
        if payload.resolution_type != ResolutionType.ESCALATION:
            return _fail_closed(
                ResolutionErrorCode.UNSUPPORTED_RESOLUTION,
                (
                    f"Proposed resolution type '{payload.resolution_type.value}' "
                    "is not permitted for undetermined damaged-item policy evidence; "
                    "only escalation is allowed."
                ),
            )

        facts, citations, grounding_err = self._validate_facts_and_citations(
            payload, request.investigation_result, request.policy_result
        )
        if grounding_err is not None:
            return _fail_closed(grounding_err.code, grounding_err.message)
        if not facts:
            return _fail_closed(
                ResolutionErrorCode.INVALID_FACT,
                "Damaged-item escalation recommendation must cite at least one verified investigation fact.",
            )
        if not citations or not any(c.policy_id == "POL-DMG-001" for c in citations):
            return _fail_closed(
                ResolutionErrorCode.INVALID_CITATION,
                "Damaged-item escalation recommendation must cite at least one verified POL-DMG-001 citation.",
            )

        (
            det_status,
            det_records,
            _refund_minor,
            _refund_currency,
            _human_review,
            det_err,
        ) = self._run_deterministic_validation(
            resolution_type=ResolutionType.ESCALATION,
            customer_id=customer_id,
            order_id=order_id,
            request=request,
        )

        explanation = payload.explanation.strip()
        for note in zero_balance_notes:
            lower_exp = explanation.lower()
            if (
                "zero remaining refundable balance" not in lower_exp
                and note.lower() not in lower_exp
            ):
                explanation = f"{explanation} {note}".strip()

        required_conditions = list(payload.required_conditions)
        if not any(
            "supervisor" in c.lower() or "human review" in c.lower()
            for c in required_conditions
        ):
            required_conditions.append(
                "Human supervisor review is required before any refund, replacement, or exception decision."
            )

        policy_ids = sorted({a.policy_id for a in request.policy_result.assessments})
        policy_versions = sorted(
            {c.policy_version for c in request.policy_result.supporting_citations}
        )
        missing_info = (
            list(payload.missing_information)
            or list(request.policy_result.missing_information)
        )
        escalation_reason = (
            payload.rejection_or_escalation_reason.strip()
            if isinstance(payload.rejection_or_escalation_reason, str)
            and payload.rejection_or_escalation_reason.strip()
            else request.policy_result.uncertainty_explanation
        )

        proposal = ResolutionProposal(
            resolution_type=ResolutionType.ESCALATION,
            proposed_action=payload.proposed_action,
            explanation=explanation,
            supporting_facts=facts,
            supporting_citations=citations,
            applicable_policy_ids=policy_ids,
            applicable_policy_versions=policy_versions,
            required_conditions=required_conditions,
            missing_information=missing_info,
            estimated_refund_minor=None,
            currency=None,
            validation_status=det_status,
            human_review_recommended=True,
            rejection_or_escalation_reason=escalation_reason,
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
            human_review_recommended=True,
            error=det_err,
            audit_metadata={
                "llm_provider": structured.provider,
                "llm_model": structured.model,
                "llm_attempts": structured.attempts,
                "path": "damaged_item_escalation",
                "llm_invoked": True,
            },
        )

    async def run(
        self,
        request: ResolutionAgentRequest,
        *,
        context: TrustedCustomerContext | None,
    ) -> ResolutionAgentResult:
        """Produce a deterministically validated, proposal-only resolution."""
        if (
            context is None
            or not isinstance(context, TrustedCustomerContext)
            or not context.is_authenticated
        ):
            return ResolutionAgentResult(
                customer_id=0,
                status=ResolutionStatus.FAILED,
                human_review_recommended=True,
                error=ResolutionAgentError(
                    code=ResolutionErrorCode.MISSING_TRUSTED_CONTEXT,
                    message="Authenticated TrustedCustomerContext is required.",
                ),
            )

        customer_id = context.customer_id
        order_id = self._infer_order_id(request)
        evidence_refs = list(request.investigation_result.evidence_references)

        # Structural & customer/request consistency checks
        if (
            request.investigation_result.customer_id > 0
            and request.investigation_result.customer_id != customer_id
        ):
            return ResolutionAgentResult(
                customer_id=customer_id,
                order_id=order_id,
                status=ResolutionStatus.FAILED,
                supporting_evidence_references=evidence_refs,
                human_review_recommended=True,
                error=ResolutionAgentError(
                    code=ResolutionErrorCode.CUSTOMER_REQUEST_MISMATCH,
                    message="Investigation customer_id does not match authenticated context.",
                ),
            )

        if (
            request.investigation_result.original_request.strip()
            and request.investigation_result.original_request.strip()
            != request.customer_request.strip()
        ):
            return ResolutionAgentResult(
                customer_id=customer_id,
                order_id=order_id,
                status=ResolutionStatus.FAILED,
                supporting_evidence_references=evidence_refs,
                human_review_recommended=True,
                error=ResolutionAgentError(
                    code=ResolutionErrorCode.CUSTOMER_REQUEST_MISMATCH,
                    message="Investigation original_request does not match customer_request.",
                ),
            )

        if request.investigation_result.status != AgentStatus.COMPLETED:
            return ResolutionAgentResult(
                customer_id=customer_id,
                order_id=order_id,
                status=ResolutionStatus.FAILED,
                supporting_evidence_references=evidence_refs,
                human_review_recommended=True,
                error=ResolutionAgentError(
                    code=ResolutionErrorCode.INVESTIGATION_FAILED,
                    message="Cannot propose resolution because InvestigationAgent did not complete.",
                ),
            )

        if request.policy_result.status in (
            PolicyAgentStatus.FAILED,
            PolicyAgentStatus.RETRIEVAL_UNAVAILABLE,
        ):
            return ResolutionAgentResult(
                customer_id=customer_id,
                order_id=order_id,
                status=ResolutionStatus.FAILED,
                supporting_evidence_references=evidence_refs,
                human_review_recommended=True,
                error=ResolutionAgentError(
                    code=ResolutionErrorCode.POLICY_FAILED,
                    message="Cannot propose resolution because PolicyAgent failed or retrieval was unavailable.",
                ),
            )

        if request.policy_result.status == PolicyAgentStatus.CONFLICTING_EVIDENCE:
            return ResolutionAgentResult(
                customer_id=customer_id,
                order_id=order_id,
                status=ResolutionStatus.REQUIRES_HUMAN_REVIEW,
                supporting_evidence_references=evidence_refs,
                human_review_recommended=True,
                error=ResolutionAgentError(
                    code=ResolutionErrorCode.POLICY_CONFLICT,
                    message="Conflicting policy evidence requires human review.",
                ),
            )

        if request.policy_result.status in (
            PolicyAgentStatus.UNDETERMINED,
            PolicyAgentStatus.NO_RELEVANT_EVIDENCE,
        ):
            dmg_guard_ok, dmg_guard_reason = self._evaluate_damaged_item_escalation_evidence(
                request, order_id
            )
            log_event(
                logger,
                logging.INFO,
                "resolution.branch_evaluated",
                "Evaluated damaged-item escalation branch for non-assessed policy result.",
                attributes={
                    "branch": "damaged_item_escalation" if dmg_guard_ok else "generic_undetermined",
                    "policy_status": request.policy_result.status.value,
                    "policy_ids": sorted(
                        {a.policy_id for a in request.policy_result.assessments}
                    ),
                    "damaged_item_guard_passed": dmg_guard_ok,
                    "damaged_item_guard_reason": dmg_guard_reason,
                    "llm_invoked": dmg_guard_ok,
                },
            )
            if dmg_guard_ok:
                return await self._run_damaged_item_escalation_llm(
                    request=request,
                    customer_id=customer_id,
                    order_id=order_id,
                    evidence_refs=evidence_refs,
                )
            return ResolutionAgentResult(
                customer_id=customer_id,
                order_id=order_id,
                status=ResolutionStatus.UNDETERMINED,
                supporting_evidence_references=evidence_refs,
                human_review_recommended=True,
                error=ResolutionAgentError(
                    code=ResolutionErrorCode.INSUFFICIENT_EVIDENCE,
                    message=(
                        request.policy_result.uncertainty_explanation
                        or "Policy assessment is undetermined; cannot validate a resolution."
                    ),
                ),
            )

        if (
            not request.investigation_result.verified_facts
            and not request.investigation_result.evidence_references
        ):
            return ResolutionAgentResult(
                customer_id=customer_id,
                order_id=order_id,
                status=ResolutionStatus.NEEDS_INFORMATION,
                supporting_evidence_references=evidence_refs,
                human_review_recommended=True,
                error=ResolutionAgentError(
                    code=ResolutionErrorCode.INSUFFICIENT_EVIDENCE,
                    message="No verified investigation facts are available.",
                ),
            )

        if order_id is not None:
            mentioned_orders = _ORDER_REF_RE.findall(request.customer_request)
            if any(int(oid) != order_id for oid in mentioned_orders):
                return ResolutionAgentResult(
                    customer_id=customer_id,
                    order_id=order_id,
                    status=ResolutionStatus.REJECTED,
                    supporting_evidence_references=evidence_refs,
                    human_review_recommended=True,
                    error=ResolutionAgentError(
                        code=ResolutionErrorCode.CUSTOMER_REQUEST_MISMATCH,
                        message="Customer request references a different order ID than the target order.",
                    ),
                )

        if request.selected_refund_items:
            selected_item_ids = {item.order_item_id for item in request.selected_refund_items}
            mentioned_items = _ITEM_REF_RE.findall(request.customer_request)
            if any(int(iid) not in selected_item_ids for iid in mentioned_items):
                return ResolutionAgentResult(
                    customer_id=customer_id,
                    order_id=order_id,
                    status=ResolutionStatus.REJECTED,
                    supporting_evidence_references=evidence_refs,
                    human_review_recommended=True,
                    error=ResolutionAgentError(
                        code=ResolutionErrorCode.CUSTOMER_REQUEST_MISMATCH,
                        message="Customer request references an item ID not in selected_refund_items.",
                    ),
                )

        permitted = self._permitted_resolution_types(request.policy_result)
        fast_path_result = self._try_deterministic_refund_fast_path(
            request=request,
            customer_id=customer_id,
            order_id=order_id,
            permitted=permitted,
            evidence_refs=evidence_refs,
        )
        if fast_path_result is not None:
            return fast_path_result

        no_action_fast_path = self._try_deterministic_no_action_fast_path(
            request=request,
            customer_id=customer_id,
            order_id=order_id,
            permitted=permitted,
            evidence_refs=evidence_refs,
        )
        if no_action_fast_path is not None:
            return no_action_fast_path

        zero_balance_rejection_fast_path = (
            self._try_deterministic_zero_balance_rejection_fast_path(
                request=request,
                customer_id=customer_id,
                order_id=order_id,
                permitted=permitted,
                evidence_refs=evidence_refs,
            )
        )
        if zero_balance_rejection_fast_path is not None:
            return zero_balance_rejection_fast_path

        if (
            request.policy_result.status == PolicyAgentStatus.ASSESSED
            and not request.policy_result.human_review_recommended
            and not request.selected_refund_items
            and any(
                "chosen between a refund or a replacement" in m.lower()
                for m in request.policy_result.missing_information
            )
        ):
            return ResolutionAgentResult(
                customer_id=customer_id,
                order_id=order_id,
                status=ResolutionStatus.NEEDS_INFORMATION,
                proposal=ResolutionProposal(
                    resolution_type=ResolutionType.REQUEST_INFORMATION,
                    proposed_action=(
                        "Ask customer to choose between a refund or a replacement "
                        "for this order."
                    ),
                    explanation=(
                        "Customer has not yet decided between a refund or a replacement. "
                        "No refund was calculated and no replacement was authorized."
                    ),
                    supporting_citations=list(request.policy_result.supporting_citations),
                    validation_status=ResolutionStatus.NEEDS_INFORMATION,
                    human_review_recommended=False,
                ),
                supporting_evidence_references=evidence_refs,
                human_review_recommended=False,
                error=ResolutionAgentError(
                    code=ResolutionErrorCode.INSUFFICIENT_EVIDENCE,
                    message=(
                        "Please specify whether you would like a refund or a replacement "
                        "for this order."
                    ),
                ),
            )

        prompt = self._build_prompt(request, permitted, order_id)
        gen_config = LLMGenerationConfig(
            temperature=self._config.temperature,
            max_tokens=self._config.max_tokens,
            timeout_seconds=self._config.timeout_seconds,
            keep_alive=self._config.keep_alive,
        )

        messages = [
            LLMMessage(role=LLMMessageRole.SYSTEM, content=_SYSTEM_PROMPT),
            LLMMessage(role=LLMMessageRole.USER, content=prompt),
        ]
        structured = None
        payload = None
        facts: list[str] = []
        citations: list[PolicyCitation] = []
        grounding_err: ResolutionAgentError | None = None
        total_attempts = 0
        for grounding_attempt in range(2):
            try:
                structured = await self._llm.generate_structured(
                    messages,
                    _LLMResolutionPayload,
                    config=gen_config,
                    max_retries=self._config.structured_max_retries,
                )
            except (
                LLMProviderUnavailableError,
                LLMTimeoutError,
                LLMModelNotFoundError,
            ) as exc:
                logger.warning("ResolutionAgent LLM unavailable (%s).", exc.__class__.__name__)
                return ResolutionAgentResult(
                    customer_id=customer_id,
                    order_id=order_id,
                    status=ResolutionStatus.FAILED,
                    supporting_evidence_references=evidence_refs,
                    human_review_recommended=True,
                    error=ResolutionAgentError(
                        code=ResolutionErrorCode.PROVIDER_UNAVAILABLE,
                        message="LLM provider is unavailable for resolution proposal.",
                    ),
                )
            except (LLMStructuredOutputError, LLMInvalidResponseError, LLMProviderError) as exc:
                logger.warning(
                    "ResolutionAgent structured output failed (%s).",
                    exc.__class__.__name__,
                )
                return ResolutionAgentResult(
                    customer_id=customer_id,
                    order_id=order_id,
                    status=ResolutionStatus.FAILED,
                    supporting_evidence_references=evidence_refs,
                    human_review_recommended=True,
                    error=ResolutionAgentError(
                        code=ResolutionErrorCode.MALFORMED_STRUCTURED_OUTPUT,
                        message="Model failed to produce valid structured resolution output.",
                    ),
                )

            total_attempts += structured.attempts
            payload = structured.parsed
            facts, citations, grounding_err = self._validate_facts_and_citations(
                payload, request.investigation_result, request.policy_result
            )
            if grounding_err is None:
                break
            if grounding_attempt == 0 and grounding_err.code in (
                ResolutionErrorCode.INVALID_FACT,
                ResolutionErrorCode.INVALID_CITATION,
            ):
                logger.info(
                    "ResolutionAgent retrying once after grounding validation failure (%s).",
                    grounding_err.code.value,
                )
                messages = [
                    *messages,
                    LLMMessage(
                        role=LLMMessageRole.USER,
                        content=(
                            f"VALIDATION ERROR ({grounding_err.code.value}): {grounding_err.message} "
                            "Retry once: copy every supporting_facts item character-for-character "
                            "ONLY from VERIFIED INVESTIGATION FACTS (never from POLICY ASSESSMENTS "
                            "or VERIFIED POLICY CITATIONS), and use only integer chunk_id values "
                            "listed under VERIFIED POLICY CITATIONS."
                        ),
                    ),
                ]
                continue
            break

        if grounding_err is not None or structured is None or payload is None:
            return ResolutionAgentResult(
                customer_id=customer_id,
                order_id=order_id,
                status=ResolutionStatus.FAILED,
                supporting_evidence_references=evidence_refs,
                human_review_recommended=True,
                error=grounding_err
                or ResolutionAgentError(
                    code=ResolutionErrorCode.MALFORMED_STRUCTURED_OUTPUT,
                    message="Model failed to produce valid structured resolution output.",
                ),
            )

        if payload.resolution_type not in permitted:
            return ResolutionAgentResult(
                customer_id=customer_id,
                order_id=order_id,
                status=ResolutionStatus.REJECTED,
                supporting_evidence_references=evidence_refs,
                human_review_recommended=True,
                error=ResolutionAgentError(
                    code=ResolutionErrorCode.UNSUPPORTED_RESOLUTION,
                    message=(
                        f"Proposed resolution type '{payload.resolution_type.value}' "
                        "is not permitted by the policy assessment."
                    ),
                ),
            )

        (
            det_status,
            det_records,
            refund_minor,
            refund_currency,
            human_review,
            det_err,
        ) = self._run_deterministic_validation(
            resolution_type=payload.resolution_type,
            customer_id=customer_id,
            order_id=order_id,
            request=request,
        )

        policy_ids = sorted({a.policy_id for a in request.policy_result.assessments})
        policy_versions = sorted(
            {c.policy_version for c in request.policy_result.supporting_citations}
        )

        proposal = ResolutionProposal(
            resolution_type=payload.resolution_type,
            proposed_action=payload.proposed_action,
            explanation=payload.explanation,
            supporting_facts=facts,
            supporting_citations=citations,
            applicable_policy_ids=policy_ids,
            applicable_policy_versions=policy_versions,
            required_conditions=payload.required_conditions,
            missing_information=payload.missing_information,
            estimated_refund_minor=refund_minor,
            currency=refund_currency,
            validation_status=det_status,
            human_review_recommended=human_review or payload.human_review_recommended,
            rejection_or_escalation_reason=(
                det_err.message
                if det_err is not None
                else payload.rejection_or_escalation_reason
            ),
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
            human_review_recommended=proposal.human_review_recommended,
            error=det_err,
            audit_metadata={
                "llm_provider": structured.provider,
                "llm_model": structured.model,
                "llm_attempts": total_attempts,
            },
        )
