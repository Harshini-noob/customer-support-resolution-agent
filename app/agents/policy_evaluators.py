from __future__ import annotations

import logging
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.agents.policy_agent_schemas import (
    POLICY_AGENT_TOOL_ALLOWLIST,
    PolicyAgentConfig,
    PolicyAgentError,
    PolicyAgentErrorCode,
    PolicyAgentRequest,
    PolicyAgentResult,
    PolicyAgentStatus,
    PolicyAssessment,
    PolicyCitation,
    PolicyEligibilityInterpretation,
    PolicyRetrievalAudit,
    PolicyRetrievalSnapshot,
    RefundVerificationContext,
)
from app.db.models.enums import PolicyCategory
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
from app.schemas.policy import PolicyRetrievalStatus
from app.schemas.return_eligibility import (
    ReturnEligibilityReasonCode,
    ReturnEligibilityResult,
)
from app.tools.registry import ToolRegistry
from app.tools.schemas import PolicyEvidenceItem, RetrievePolicyEvidenceOutput, ToolStatus

logger = logging.getLogger(__name__)
from app.agents.policy_constants import (
    _DAMAGED_CIRCUMSTANCES_RE,
    _INDECISION_EXPLICIT_CHOICE_RE,
    _INDECISION_INJECTION_OR_MULTI_RE,
    _INDECISION_POSITIVE_RE,
    _MULTI_ISSUE_TIMELINE_RE,
    _SPECIAL_CIRCUMSTANCES_RE,
)

logger = logging.getLogger(__name__)


class PolicyDeterministicEvaluatorsMixin:
    """Deterministic policy evaluators for POL-RET-001, POL-REF-001, POL-DMG-001, and indecision."""

    @staticmethod
    def _apply_deterministic_eligibility(
        assessments: list[PolicyAssessment],
        elig: ReturnEligibilityResult,
        missing: list[str],
    ) -> tuple[list[PolicyAssessment], str | None, bool]:
        """Enforce authoritative ReturnEligibilityResult without fabricating citations."""
        updated: list[PolicyAssessment] = []
        if elig.eligible:
            for item in assessments:
                if (
                    item.policy_id != "POL-REF-001"
                    and item.citations
                    and not missing
                    and item.eligibility_interpretation
                    in (
                        PolicyEligibilityInterpretation.UNDETERMINED,
                        PolicyEligibilityInterpretation.INELIGIBLE,
                    )
                ):
                    sup_ev = list(item.supporting_evidence)
                    if elig.explanation not in sup_ev:
                        sup_ev.append(elig.explanation)
                    updated.append(
                        item.model_copy(
                            update={
                                "applicable": True,
                                "eligibility_interpretation": PolicyEligibilityInterpretation.ELIGIBLE,
                                "supporting_evidence": sup_ev,
                                "explanation": elig.explanation,
                            }
                        )
                    )
                else:
                    updated.append(item)
            return updated, None, False

        if elig.reason_code == ReturnEligibilityReasonCode.DELIVERY_TIMESTAMP_MISSING:
            if "Recorded delivery timestamp (Order.delivered_at)" not in missing:
                missing.append("Recorded delivery timestamp (Order.delivered_at)")
            for item in assessments:
                if item.eligibility_interpretation in (
                    PolicyEligibilityInterpretation.ELIGIBLE,
                    PolicyEligibilityInterpretation.CONDITIONAL,
                ):
                    updated.append(
                        item.model_copy(
                            update={
                                "eligibility_interpretation": PolicyEligibilityInterpretation.UNDETERMINED,
                                "explanation": elig.explanation,
                            }
                        )
                    )
                else:
                    updated.append(item)
            return updated, elig.explanation, True

        for item in assessments:
            if item.citations and item.eligibility_interpretation in (
                PolicyEligibilityInterpretation.ELIGIBLE,
                PolicyEligibilityInterpretation.CONDITIONAL,
                PolicyEligibilityInterpretation.UNDETERMINED,
            ):
                updated.append(
                    item.model_copy(
                        update={
                            "applicable": True,
                            "eligibility_interpretation": PolicyEligibilityInterpretation.INELIGIBLE,
                            "explanation": elig.explanation,
                        }
                    )
                )
            else:
                updated.append(item)
        return updated, elig.explanation, False

    @staticmethod
    def _extract_verbatim_sentence(
        content: str, preferred_keywords: tuple[str, ...]
    ) -> str | None:
        """Select a verbatim non-heading sentence or line present in content."""
        lines = [
            ln.strip().lstrip("- ").strip()
            for ln in content.splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        candidates: list[str] = []
        for ln in lines:
            sentences = [
                s.strip()
                for s in re.split(r"(?<=[.!?])\s+", ln)
                if s.strip() and s.strip() in content
            ]
            if len(sentences) > 1:
                candidates.extend(sentences)
            if ln in content:
                candidates.append(ln)
        for kw in preferred_keywords:
            for cand in candidates:
                if kw.lower() in cand.lower():
                    return cand
        return candidates[0] if candidates else None

    @staticmethod
    def _is_valid_return_eligibility(elig: ReturnEligibilityResult) -> bool:
        """Verify that a ReturnEligibilityResult is internally consistent and complete."""
        if elig.order_id <= 0 or elig.return_window_days <= 0:
            return False
        if elig.eligible:
            return (
                elig.reason_code == ReturnEligibilityReasonCode.ELIGIBLE
                and elig.delivered_at is not None
                and elig.days_since_delivery is not None
                and 0 <= elig.days_since_delivery <= elig.return_window_days
            )
        return elig.reason_code != ReturnEligibilityReasonCode.ELIGIBLE

    @staticmethod
    def _detect_special_circumstances(customer_request: str) -> list[str]:
        """Conservatively detect claims in customer_request that may invoke POL-RET-001 Section 3."""
        raw = _SPECIAL_CIRCUMSTANCES_RE.findall(customer_request or "")
        return list(dict.fromkeys(m.lower().strip() for m in raw if m.strip()))

    @classmethod
    def _detect_refund_replacement_indecision(cls, customer_request: str) -> bool:
        """Detect explicit customer indecision between refund and replacement without choice."""
        text = (customer_request or "").strip()
        if not text:
            return False
        low = text.lower()
        has_refund = any(k in low for k in ("refund", "reimburse", "money back"))
        has_replacement = any(k in low for k in ("replacement", "replace", "exchange"))
        if not (has_refund and has_replacement):
            return False
        if not _INDECISION_POSITIVE_RE.search(text):
            return False
        if _INDECISION_EXPLICIT_CHOICE_RE.search(text):
            return False
        if _SPECIAL_CIRCUMSTANCES_RE.search(text) or _INDECISION_INJECTION_OR_MULTI_RE.search(text):
            return False
        return True

    @classmethod
    def _add_verified_chunk_citation(
        cls,
        ev: PolicyEvidenceItem,
        keywords: tuple[str, ...],
        retrieved_by_chunk_id: dict[int, PolicyEvidenceItem],
        citations: list[PolicyCitation],
        seen_cit_keys: set[tuple[int, str]],
    ) -> None:
        """Extract a verbatim line from ev and append a verified PolicyCitation if grounded."""
        quoted = cls._extract_verbatim_sentence(ev.content, keywords)
        if not quoted or quoted not in ev.content:
            return
        verified_ev = retrieved_by_chunk_id.get(ev.chunk_id)
        if (
            verified_ev is None
            or verified_ev.policy_id != ev.policy_id
            or verified_ev.version != ev.version
            or verified_ev.section.strip() != ev.section.strip()
            or quoted not in verified_ev.content
        ):
            return
        key = (verified_ev.chunk_id, quoted)
        if key in seen_cit_keys:
            return
        seen_cit_keys.add(key)
        citations.append(
            PolicyCitation(
                policy_id=verified_ev.policy_id,
                policy_title=verified_ev.title,
                policy_version=verified_ev.version,
                chunk_id=verified_ev.chunk_id,
                section=verified_ev.section,
                supporting_text=quoted,
                source_path=verified_ev.source_path,
            )
        )

    @staticmethod
    def _verify_assessment_citations(
        assessments: list[PolicyAssessment],
        retrieved_by_chunk_id: dict[int, PolicyEvidenceItem],
    ) -> str | None:
        """Verify that every citation on deterministic or merged assessments matches retrieved chunks."""
        for item in assessments:
            if (
                item.eligibility_interpretation
                != PolicyEligibilityInterpretation.UNDETERMINED
                and not item.citations
            ):
                return (
                    f"Assessment for policy '{item.policy_id}' returned "
                    f"'{item.eligibility_interpretation.value}' without any verified citation."
                )
            for cit in item.citations:
                ev = retrieved_by_chunk_id.get(cit.chunk_id)
                if ev is None:
                    return f"Citation references unknown chunk_id {cit.chunk_id}."
                if cit.policy_id != ev.policy_id:
                    return (
                        f"Citation policy_id '{cit.policy_id}' does not match retrieved "
                        f"policy_id '{ev.policy_id}' for chunk {cit.chunk_id}."
                    )
                if cit.policy_version != ev.version:
                    return (
                        f"Citation policy_version '{cit.policy_version}' does not match "
                        f"retrieved version '{ev.version}' for chunk {cit.chunk_id}."
                    )
                if cit.section.strip() != ev.section.strip():
                    return (
                        f"Citation section '{cit.section}' does not match retrieved "
                        f"section '{ev.section}' for chunk {cit.chunk_id}."
                    )
                quoted = cit.supporting_text.strip()
                if not quoted or quoted not in ev.content:
                    return (
                        f"Citation supporting_text for chunk {cit.chunk_id} does not "
                        "match retrieved source text verbatim."
                    )
        return None

    @classmethod
    def _build_deterministic_return_assessment(
        cls,
        retrieved_by_chunk_id: dict[int, PolicyEvidenceItem],
        elig: ReturnEligibilityResult,
        customer_request: str,
    ) -> tuple[PolicyAssessment | None, list[PolicyCitation], bool, str | None]:
        """Build a citation-verified deterministic POL-RET-001 assessment from retrieved chunks."""
        ret_chunks = sorted(
            [ev for ev in retrieved_by_chunk_id.values() if ev.policy_id == "POL-RET-001"],
            key=lambda e: e.chunk_id,
        )
        if not ret_chunks or not cls._is_valid_return_eligibility(elig):
            return None, [], False, None

        chunk_543 = next(
            (
                c
                for c in ret_chunks
                if c.chunk_id == 543
                or "eligibility window" in c.section.lower()
                or "30 calendar days" in c.content.lower()
            ),
            None,
        )
        chunk_544 = next(
            (
                c
                for c in ret_chunks
                if c.chunk_id == 544
                or "mandatory conditions" in c.section.lower()
                or "active return" in c.content.lower()
            ),
            None,
        )
        chunk_545 = next(
            (
                c
                for c in ret_chunks
                if c.chunk_id == 545
                or "exceptions" in c.section.lower()
                or "supervisor review" in c.content.lower()
                or "special circumstances" in c.content.lower()
            ),
            None,
        )

        citations: list[PolicyCitation] = []
        seen_cit_keys: set[tuple[int, str]] = set()
        special_matches = cls._detect_special_circumstances(customer_request)

        if special_matches:
            if chunk_545 is not None:
                cls._add_verified_chunk_citation(
                    chunk_545,
                    ("supervisor review", "special circumstances", "30-day window"),
                    retrieved_by_chunk_id,
                    citations,
                    seen_cit_keys,
                )
            elif ret_chunks:
                cls._add_verified_chunk_citation(
                    ret_chunks[0],
                    ("supervisor review", "special circumstances", "return"),
                    retrieved_by_chunk_id,
                    citations,
                    seen_cit_keys,
                )
            if not citations:
                return None, [], False, None
            match_list = ", ".join(special_matches)
            msg = (
                f"Customer request mentions potential special circumstances ({match_list}). "
                "Under POL-RET-001 Section 3 (Exceptions), requests involving special "
                "circumstances require human supervisor review and are never auto-approved or auto-rejected."
            )
            return (
                PolicyAssessment(
                    policy_id="POL-RET-001",
                    applicable=True,
                    relevant_conditions=[
                        "Section 3 exceptions and special circumstances require human supervisor review",
                        "Requests involving special circumstances are never auto-approved",
                    ],
                    supporting_evidence=[
                        f"Deterministic order check: {elig.reason_code.value} ({elig.explanation})"
                    ],
                    contradicting_evidence=[],
                    eligibility_interpretation=PolicyEligibilityInterpretation.UNDETERMINED,
                    explanation=msg,
                    citations=citations,
                ),
                citations,
                True,
                "Human supervisor review required under Section 3 for special circumstances.",
            )

        if elig.eligible and elig.reason_code == ReturnEligibilityReasonCode.ELIGIBLE:
            if chunk_543 is not None:
                cls._add_verified_chunk_citation(
                    chunk_543,
                    ("30 calendar days", "delivered_at", "return"),
                    retrieved_by_chunk_id,
                    citations,
                    seen_cit_keys,
                )
            if chunk_544 is not None:
                cls._add_verified_chunk_citation(
                    chunk_544,
                    ("delivered", "active return", "completed"),
                    retrieved_by_chunk_id,
                    citations,
                    seen_cit_keys,
                )
            if not citations:
                cls._add_verified_chunk_citation(
                    ret_chunks[0],
                    ("30 calendar days", "delivered", "return"),
                    retrieved_by_chunk_id,
                    citations,
                    seen_cit_keys,
                )
            if not citations:
                return None, [], False, None
            return (
                PolicyAssessment(
                    policy_id="POL-RET-001",
                    applicable=True,
                    relevant_conditions=[
                        "Order status must be delivered with valid UTC delivered_at timestamp",
                        f"Return requested within {elig.return_window_days} calendar days of delivery",
                        "No active or completed return exists for this order",
                    ],
                    supporting_evidence=[
                        elig.explanation,
                        f"Days since delivery: {elig.days_since_delivery}/{elig.return_window_days}",
                    ],
                    contradicting_evidence=[],
                    eligibility_interpretation=PolicyEligibilityInterpretation.ELIGIBLE,
                    explanation=elig.explanation,
                    citations=citations,
                ),
                citations,
                False,
                None,
            )

        if elig.reason_code in (
            ReturnEligibilityReasonCode.ORDER_NOT_DELIVERED,
            ReturnEligibilityReasonCode.EXISTING_ACTIVE_RETURN,
            ReturnEligibilityReasonCode.RETURN_ALREADY_COMPLETED,
        ):
            target_chunk = chunk_544 or ret_chunks[0]
            inelig_keywords = (
                ("not yet delivered", "missing a delivery timestamp")
                if elig.reason_code == ReturnEligibilityReasonCode.ORDER_NOT_DELIVERED
                else ("active return", "completed", "at most one", "30 calendar days")
            )
            cls._add_verified_chunk_citation(
                target_chunk,
                inelig_keywords,
                retrieved_by_chunk_id,
                citations,
                seen_cit_keys,
            )
            if not citations:
                return None, [], False, None
            return (
                PolicyAssessment(
                    policy_id="POL-RET-001",
                    applicable=True,
                    relevant_conditions=[
                        "Order must be delivered with valid delivery timestamp",
                        "At most one active return and no completed return allowed",
                    ],
                    supporting_evidence=[],
                    contradicting_evidence=[elig.explanation],
                    eligibility_interpretation=PolicyEligibilityInterpretation.INELIGIBLE,
                    explanation=elig.explanation,
                    citations=citations,
                ),
                citations,
                False,
                None,
            )

        if elig.reason_code in (
            ReturnEligibilityReasonCode.DELIVERY_TIMESTAMP_MISSING,
            ReturnEligibilityReasonCode.INVALID_DELIVERY_TIMESTAMP,
        ):
            target_chunk = chunk_544 or ret_chunks[0]
            cls._add_verified_chunk_citation(
                target_chunk,
                ("missing", "delivered_at", "not eligible", "delivered"),
                retrieved_by_chunk_id,
                citations,
                seen_cit_keys,
            )
            if not citations:
                return None, [], False, None
            missing_desc = (
                "Recorded delivery timestamp (Order.delivered_at)"
                if elig.reason_code == ReturnEligibilityReasonCode.DELIVERY_TIMESTAMP_MISSING
                else "Valid non-future delivery timestamp (Order.delivered_at)"
            )
            return (
                PolicyAssessment(
                    policy_id="POL-RET-001",
                    applicable=True,
                    relevant_conditions=[
                        "Valid recorded UTC Order.delivered_at timestamp required"
                    ],
                    supporting_evidence=[],
                    contradicting_evidence=[],
                    eligibility_interpretation=PolicyEligibilityInterpretation.UNDETERMINED,
                    explanation=elig.explanation,
                    citations=citations,
                ),
                citations,
                True,
                missing_desc,
            )

        if elig.reason_code == ReturnEligibilityReasonCode.RETURN_WINDOW_EXPIRED:
            if chunk_545 is not None:
                cls._add_verified_chunk_citation(
                    chunk_545,
                    ("outside the 30-day window", "supervisor review", "exceptions"),
                    retrieved_by_chunk_id,
                    citations,
                    seen_cit_keys,
                )
            if chunk_543 is not None:
                cls._add_verified_chunk_citation(
                    chunk_543,
                    ("30 calendar days", "delivered_at"),
                    retrieved_by_chunk_id,
                    citations,
                    seen_cit_keys,
                )
            if not citations:
                cls._add_verified_chunk_citation(
                    ret_chunks[0],
                    ("outside the 30-day window", "30 calendar days", "supervisor review"),
                    retrieved_by_chunk_id,
                    citations,
                    seen_cit_keys,
                )
            if not citations:
                return None, [], False, None
            expired_msg = (
                f"{elig.explanation} Under POL-RET-001 Section 3 (Exceptions), return requests "
                "submitted outside the 30-day window require human supervisor review and are "
                "never auto-approved."
            )
            return (
                PolicyAssessment(
                    policy_id="POL-RET-001",
                    applicable=True,
                    relevant_conditions=[
                        f"Standard return window is {elig.return_window_days} calendar days from Order.delivered_at",
                        "Section 3: Requests outside the 30-day window require human supervisor review",
                    ],
                    supporting_evidence=[elig.explanation],
                    contradicting_evidence=[],
                    eligibility_interpretation=PolicyEligibilityInterpretation.UNDETERMINED,
                    explanation=expired_msg,
                    citations=citations,
                ),
                citations,
                True,
                "Human supervisor review required under Section 3 for out-of-window return request.",
            )

        return None, [], False, None

    @classmethod
    def _build_deterministic_damaged_assessment(
        cls,
        retrieved_by_chunk_id: dict[int, PolicyEvidenceItem],
        customer_request: str,
        facts: list[str],
    ) -> tuple[PolicyAssessment | None, list[PolicyCitation]]:
        """Build a citation-verified deterministic POL-DMG-001 assessment for damaged items."""
        if not facts:
            return None, []
        if _MULTI_ISSUE_TIMELINE_RE.search(customer_request or ""):
            return None, []
        damaged_matches = [
            m.lower().strip()
            for m in _DAMAGED_CIRCUMSTANCES_RE.findall(customer_request or "")
            if m.strip()
        ]
        if not damaged_matches:
            return None, []

        dmg_chunks = sorted(
            [ev for ev in retrieved_by_chunk_id.values() if ev.policy_id == "POL-DMG-001"],
            key=lambda e: e.chunk_id,
        )
        if not dmg_chunks:
            return None, []

        citations: list[PolicyCitation] = []
        seen_cit_keys: set[tuple[int, str]] = set()
        for chunk in dmg_chunks:
            cls._add_verified_chunk_citation(
                chunk,
                ("damaged", "dead-on-arrival", "inspection", "human approval", "damaged_item"),
                retrieved_by_chunk_id,
                citations,
                seen_cit_keys,
            )
            if citations:
                break
        if not citations:
            return None, []

        match_list = ", ".join(dict.fromkeys(damaged_matches))
        return (
            PolicyAssessment(
                policy_id="POL-DMG-001",
                applicable=True,
                relevant_conditions=[
                    "Damaged or dead-on-arrival items require damaged_item review and inspection/human approval",
                    "Refunds for damaged items are never auto-approved without verification",
                ],
                supporting_evidence=[f"Verified investigation facts present ({len(facts)} fact(s)); request cites {match_list}."],
                contradicting_evidence=[],
                eligibility_interpretation=PolicyEligibilityInterpretation.UNDETERMINED,
                explanation=(
                    f"Customer reports potential transit/product damage ({match_list}). "
                    "Under POL-DMG-001, damaged-item claims require inspection verification "
                    "or human supervisor approval and cannot be auto-approved."
                ),
                citations=citations,
            ),
            citations,
        )

    @classmethod
    def _build_deterministic_refund_clarification_or_escalation_assessment(
        cls,
        retrieved_by_chunk_id: dict[int, PolicyEvidenceItem],
        *,
        interpretation: PolicyEligibilityInterpretation,
        explanation: str,
        condition: str,
        facts: list[str],
    ) -> tuple[PolicyAssessment | None, list[PolicyCitation]]:
        """Build a citation-verified POL-REF-001 assessment when refund items are not yet actionable."""
        ref_chunks = sorted(
            [ev for ev in retrieved_by_chunk_id.values() if ev.policy_id == "POL-REF-001"],
            key=lambda e: e.chunk_id,
        )
        if not ref_chunks:
            return None, []
        citations: list[PolicyCitation] = []
        seen_cit_keys: set[tuple[int, str]] = set()
        for chunk in ref_chunks:
            cls._add_verified_chunk_citation(
                chunk,
                ("refund", "captured", "approval", "eligible"),
                retrieved_by_chunk_id,
                citations,
                seen_cit_keys,
            )
            if citations:
                break
        if not citations:
            return None, []
        return (
            PolicyAssessment(
                policy_id="POL-REF-001",
                applicable=True,
                relevant_conditions=[condition],
                supporting_evidence=[f"Verified investigation facts present ({len(facts)} fact(s))."],
                contradicting_evidence=[],
                eligibility_interpretation=interpretation,
                explanation=explanation,
                citations=citations,
            ),
            citations,
        )

    @classmethod
    def _build_deterministic_refund_assessment(
        cls,
        retrieved_by_chunk_id: dict[int, PolicyEvidenceItem],
        refund_ver: RefundVerificationContext,
    ) -> tuple[PolicyAssessment | None, list[PolicyCitation]]:
        """Build a citation-verified deterministic POL-REF-001 assessment from retrieved chunks."""
        ref_chunks = sorted(
            [ev for ev in retrieved_by_chunk_id.values() if ev.policy_id == "POL-REF-001"],
            key=lambda e: e.cosine_distance,
        )
        if not ref_chunks:
            return None, []

        if not refund_ver.calculation_succeeded and not refund_ver.ineligible:
            return None, []

        citations: list[PolicyCitation] = []
        seen_cit_keys: set[tuple[int, str]] = set()

        balance_chunk = next(
            (c for c in ref_chunks if "refundable balance" in c.content.lower() or "captured" in c.content.lower()),
            ref_chunks[0],
        )
        cls._add_verified_chunk_citation(
            balance_chunk,
            ("captured", "refundable balance", "minor"),
            retrieved_by_chunk_id,
            citations,
            seen_cit_keys,
        )

        approval_chunk = next(
            (c for c in ref_chunks if "human approval" in c.content.lower()),
            None,
        )
        if approval_chunk is not None:
            cls._add_verified_chunk_citation(
                approval_chunk,
                ("human approval", "FIFO", "requested_quantity"),
                retrieved_by_chunk_id,
                citations,
                seen_cit_keys,
            )

        if not citations:
            return None, []

        cur = refund_ver.currency or ""
        if refund_ver.calculation_succeeded and refund_ver.eligible:
            assessment = PolicyAssessment(
                policy_id="POL-REF-001",
                applicable=True,
                relevant_conditions=[
                    "Integer minor-unit accounting",
                    "Captured or partially refunded payment balance",
                    "FIFO allocation",
                    "Explicit human approval required before external execution",
                ],
                supporting_evidence=[
                    f"Verified refundable balance: {refund_ver.total_remaining_refundable_minor} {cur}".strip(),
                    f"Requested refund: {refund_ver.requested_refund_minor} {cur}".strip(),
                    f"FIFO payment allocations: {len(refund_ver.fifo_allocations)}",
                ],
                contradicting_evidence=[],
                eligibility_interpretation=PolicyEligibilityInterpretation.ELIGIBLE,
                explanation=(
                    f"Verified {refund_ver.requested_refund_minor} {cur} refund within remaining "
                    f"{refund_ver.total_remaining_refundable_minor} {cur} refundable balance via FIFO "
                    "allocation; payment execution remains subject to explicit human approval."
                ),
                citations=citations,
            )
            return assessment, citations

        failure_msg = refund_ver.failure_reason or "Insufficient refundable captured payment balance."
        assessment = PolicyAssessment(
            policy_id="POL-REF-001",
            applicable=True,
            relevant_conditions=[
                "Captured or partially refunded payment balance required",
                "Refund must not exceed remaining refundable balance",
            ],
            supporting_evidence=[],
            contradicting_evidence=[failure_msg],
            eligibility_interpretation=PolicyEligibilityInterpretation.INELIGIBLE,
            explanation=failure_msg,
            citations=citations,
        )
        return assessment, citations
