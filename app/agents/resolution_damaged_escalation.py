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
from app.services.refund_calculation_service import RefundCalculationService
from app.services.return_eligibility_service import ReturnEligibilityService
from app.tools.context import TrustedCustomerContext

logger = logging.getLogger(__name__)
from app.agents.resolution_constants import (
    _ITEM_REF_RE,
    _LLMResolutionPayload,
    _ORDER_REF_RE,
    _SYSTEM_PROMPT,
)

logger = logging.getLogger(__name__)


class ResolutionDamagedEscalationMixin:
    """Guarded POL-DMG-001 escalation recommendation builder and LLM runner."""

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
