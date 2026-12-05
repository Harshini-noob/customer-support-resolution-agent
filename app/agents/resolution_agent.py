from __future__ import annotations

import logging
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

_SYSTEM_PROMPT = (
    "You are ResolveAI's Proposal-Only Resolution Agent. "
    "Based ONLY on the verified investigation facts and verified policy assessment "
    "provided below, propose the most appropriate resolution type from the permitted list.\n"
    "CRITICAL RULES:\n"
    "1. Every entry in supporting_facts MUST be copied verbatim from the supplied "
    "VERIFIED INVESTIGATION FACTS.\n"
    "2. Every entry in citation_chunk_ids MUST be an integer chunk_id from the supplied "
    "VERIFIED POLICY CITATIONS.\n"
    "3. Never invent order IDs, amounts, policy IDs, or facts.\n"
    "4. Never approve or execute a refund, return, replacement, or cancellation.\n"
    "5. Choose only from the PERMITTED RESOLUTION TYPES listed in the prompt."
)


class _LLMResolutionPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    resolution_type: ResolutionType
    proposed_action: str = Field(min_length=1)
    explanation: str = Field(min_length=1)
    supporting_facts: list[str] = Field(default_factory=list)
    citation_chunk_ids: list[int] = Field(default_factory=list)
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
                records.append(
                    DeterministicValidationRecord(
                        validator_name="ReturnEligibilityService",
                        passed=passed,
                        reason_code=elig.reason_code.value,
                        message=elig.explanation,
                        eligibility_result=elig,
                    )
                )
                if passed:
                    return ResolutionStatus.VALIDATED, records, None, None, False, None
                return (
                    ResolutionStatus.REQUIRES_HUMAN_REVIEW,
                    records,
                    None,
                    None,
                    True,
                    ResolutionAgentError(
                        code=ResolutionErrorCode.DETERMINISTIC_VALIDATION_FAILED,
                        message="ReturnRejection proposed, but deterministic check found order eligible.",
                    ),
                )
            except (ResourceNotFoundError, ValidationError) as exc:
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

        permitted = self._permitted_resolution_types(request.policy_result)
        prompt = self._build_prompt(request, permitted, order_id)
        gen_config = LLMGenerationConfig(
            temperature=self._config.temperature,
            max_tokens=self._config.max_tokens,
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
            logger.warning("ResolutionAgent structured output failed (%s).", exc.__class__.__name__)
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

        payload = structured.parsed
        facts, citations, grounding_err = self._validate_facts_and_citations(
            payload, request.investigation_result, request.policy_result
        )
        if grounding_err is not None:
            return ResolutionAgentResult(
                customer_id=customer_id,
                order_id=order_id,
                status=ResolutionStatus.FAILED,
                supporting_evidence_references=evidence_refs,
                human_review_recommended=True,
                error=grounding_err,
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
                "llm_attempts": structured.attempts,
            },
        )
