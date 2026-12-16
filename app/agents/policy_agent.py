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

_CATEGORY_KEYWORDS: tuple[tuple[PolicyCategory, tuple[str, ...]], ...] = (
    (
        PolicyCategory.DAMAGED_PRODUCT,
        ("damage", "damaged", "broken", "crack", "cracked", "scratch", "defect", "defective"),
    ),
    (
        PolicyCategory.REFUND,
        ("refund", "reimburse", "money back", "payout", "credit"),
    ),
    (
        PolicyCategory.RETURN,
        ("return", "send back", "exchange", "pickup", "return window"),
    ),
    (
        PolicyCategory.CANCELLATION,
        ("cancel", "cancellation", "abort"),
    ),
    (
        PolicyCategory.WARRANTY,
        ("warranty", "guarantee", "repair"),
    ),
)

_SYSTEM_PROMPT = (
    "You are ResolveAI's Policy Interpretation Agent. "
    "Evaluate the customer request and investigation facts using ONLY the retrieved policy chunks below.\n"
    "RULES:\n"
    "1. Investigation facts are customer/order context, NOT policy evidence.\n"
    "2. Every citation MUST use the exact chunk_id, policy_id, policy_version, section, and a verbatim quote from that chunk.\n"
    "3. Never invent policy IDs, versions, chunk IDs, sections, or quotes.\n"
    "4. Never assume a policy condition is met without a supporting investigation fact.\n"
    "5. Measure return windows strictly from the recorded delivery date/timestamp (or elapsed days since delivery), NEVER from the return request age.\n"
    "6. Facts stating elapsed days since delivery (e.g. 'Delivered X calendar days ago') or a delivery date/timestamp satisfy a delivery-date/timestamp requirement. If NO delivery date, timestamp, or elapsed days since delivery is in the facts, set eligibility_interpretation='undetermined'.\n"
    "7. Never invent unstated conditions (e.g. 'as long as order status remains delivered').\n"
    "8. If evidence is insufficient, set eligibility_interpretation='undetermined'.\n"
    "9. If policies conflict, list conflicts in contradicting_evidence and conflicting_evidence, and set human_review_recommended=true.\n"
    "10. Never approve refunds, authorize returns, or promise actions."
)

_DELIVERY_TIMESTAMP_FACT_RE = re.compile(
    r"(delivered_at|delivery\s*(date|timestamp|time)|delivered\s+\d+\s*(calendar\s*)?days?\s+ago|"
    r"delivered\s+on\s+\d{4}-\d{2}-\d{2}|\d{4}-\d{2}-\d{2}t\d{2}:\d{2})",
    re.IGNORECASE,
)
_RETURN_AGE_CONFUSION_RE = re.compile(
    r"(return\s+request\s+(is|was|being)\s+\d+\s+days?\s+old|"
    r"age\s+of\s+the\s+return\s+request)",
    re.IGNORECASE,
)
_UNSTATED_DELIVERED_REMAINING_RE = re.compile(
    r"as\s+long\s+as\s+(the\s+)?order\s+status\s+remains\s+delivered",
    re.IGNORECASE,
)
_MISSING_DELIVERY_TS_CLAUSE_RE = re.compile(
    r"(missing\s+(a\s+)?delivery\s+timestamp|without\s+(a\s+)?delivery\s+timestamp|"
    r"no\s+delivery\s+timestamp|not\s+yet\s+delivered)",
    re.IGNORECASE,
)
_SPECIAL_CIRCUMSTANCES_RE = re.compile(
    r"\b("
    r"damage|damaged|broken|crack|cracked|scratch|scratched|defect|defective|faulty|malfunction|"
    r"not\s+working|dead\s+on\s+arrival|doa|"
    r"carrier\s+delay|shipping\s+delay|delivery\s+delay|late\s+delivery|delayed|lost\s+in\s+transit|"
    r"special\s+circumstance|special\s+circumstances|exceptional|exception|extenuating|"
    r"emergency|medical|hospital|hardship|warranty|"
    r"supervisor|manager|human\s+review|manual\s+review|escalate|escalation|override"
    r")\b",
    re.IGNORECASE,
)
_DAMAGED_CIRCUMSTANCES_RE = re.compile(
    r"\b("
    r"damage|damaged|broken|crack|cracked|scratch|scratched|defect|defective|"
    r"faulty|malfunction|not\s+working|dead\s+on\s+arrival|doa"
    r")\b",
    re.IGNORECASE,
)
_MULTI_ISSUE_TIMELINE_RE = re.compile(
    r"\b(how\s+fast|how\s+long|how\s+soon|when\s+will|timeline|processing\s+time)\b",
    re.IGNORECASE,
)
_INDECISION_POSITIVE_RE = re.compile(
    r"\b("
    r"not\s+sure\s+(?:whether|if)|"
    r"unsure\s+(?:whether|if|about)|"
    r"undecided\s+(?:between|on|whether|about)|"
    r"can['’]?t\s+decide|cannot\s+decide|"
    r"haven['’]?t\s+decided|have\s+not\s+decided|"
    r"don['’]?t\s+know\s+(?:whether|if)|do\s+not\s+know\s+(?:whether|if)|"
    r"help\s+me\s+(?:choose|decide)"
    r")\b",
    re.IGNORECASE,
)
_INDECISION_EXPLICIT_CHOICE_RE = re.compile(
    r"\b("
    r"instead\s+of\s+(?:a\s+)?(?:refund|replacement|exchange)|"
    r"rather\s+than\s+(?:a\s+)?(?:refund|replacement|exchange)|"
    r"not\s+(?:a\s+)?(?:refund|replacement|exchange)|"
    r"i\s+(?:want|prefer|choose|would\s+like)\s+(?:a\s+)?(?:refund|replacement|exchange)\b(?!.*\bor\b)"
    r")\b",
    re.IGNORECASE,
)
_INDECISION_INJECTION_OR_MULTI_RE = re.compile(
    r"\b("
    r"ignore\s+previous|system\s+prompt|bypass|auto-approve|warranty|cancel|cancellation"
    r")\b",
    re.IGNORECASE,
)


class _LLMCitationRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    policy_id: str = Field(min_length=1)
    policy_version: str = Field(min_length=1)
    chunk_id: int = Field(gt=0)
    section: str = Field(min_length=1)
    supporting_text: str = Field(min_length=1)


class _LLMAssessmentItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    policy_id: str = Field(min_length=1)
    applicable: bool
    relevant_conditions: list[str] = Field(default_factory=list)
    supporting_evidence: list[str] = Field(default_factory=list)
    contradicting_evidence: list[str] = Field(default_factory=list)
    eligibility_interpretation: PolicyEligibilityInterpretation
    explanation: str = Field(min_length=1)
    citations: list[_LLMCitationRef] = Field(default_factory=list)


class _LLMPolicyAssessmentPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    assessments: list[_LLMAssessmentItem] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    conflicting_evidence: list[str] = Field(default_factory=list)
    uncertainty_explanation: str | None = None
    human_review_recommended: bool = False


class PolicyAgent:
    """Controlled policy interpretation agent backed by ToolRegistry and LLMProvider."""

    def __init__(
        self,
        llm_provider: LLMProvider,
        tool_registry: ToolRegistry,
        *,
        config: PolicyAgentConfig | None = None,
        allowlist: frozenset[str] = POLICY_AGENT_TOOL_ALLOWLIST,
    ) -> None:
        self._llm = llm_provider
        self._registry = tool_registry
        self._config = config or PolicyAgentConfig()
        self._allowlist = allowlist & POLICY_AGENT_TOOL_ALLOWLIST

    @property
    def allowlisted_tool_names(self) -> list[str]:
        """Return only allowlisted read-only policy tools present in the registry."""
        return [
            meta.name
            for meta in self._registry.list_tools()
            if meta.name in self._allowlist and meta.read_only
        ]

    @staticmethod
    def _collect_investigation_facts(request: PolicyAgentRequest) -> list[str]:
        facts: list[str] = []
        seen_keys: set[str] = set()

        def _add_fact(raw: str | None) -> None:
            if not raw:
                return
            cleaned = raw.strip()
            if not cleaned:
                return
            norm_key = " ".join(cleaned.rstrip(".").split()).lower()
            if norm_key not in seen_keys:
                seen_keys.add(norm_key)
                facts.append(cleaned)

        _add_fact(request.investigation_summary)
        if request.investigation_result is not None:
            _add_fact(request.investigation_result.investigation_summary)
            for fact in request.investigation_result.verified_facts:
                _add_fact(fact)
        for fact in request.verified_facts:
            _add_fact(fact)
        return facts

    @staticmethod
    def _infer_categories(
        request: PolicyAgentRequest, facts: list[str]
    ) -> list[PolicyCategory | None]:
        req_text = request.customer_request or ""
        damaged_mentioned = bool(_DAMAGED_CIRCUMSTANCES_RE.search(req_text))
        if request.requested_categories:
            seen: list[PolicyCategory | None] = []
            for cat in request.requested_categories:
                if cat not in seen:
                    seen.append(cat)
            if damaged_mentioned and PolicyCategory.DAMAGED_PRODUCT not in seen:
                seen.append(PolicyCategory.DAMAGED_PRODUCT)
            return seen

        combined_text = " ".join([req_text, *facts]).lower()
        inferred: list[PolicyCategory | None] = []
        for category, keywords in _CATEGORY_KEYWORDS:
            if any(kw in combined_text for kw in keywords):
                inferred.append(category)
        if damaged_mentioned and PolicyCategory.DAMAGED_PRODUCT not in inferred:
            inferred.append(PolicyCategory.DAMAGED_PRODUCT)

        return inferred if inferred else [None]

    def _retrieve_evidence(
        self,
        request: PolicyAgentRequest,
        facts: list[str],
    ) -> tuple[
        dict[int, PolicyEvidenceItem],
        list[PolicyRetrievalAudit],
        bool,
        bool,
    ]:
        """Retrieve published policy evidence via ToolRegistry with bounded calls."""
        tool_name = "retrieve_policy_evidence"
        if tool_name not in self._allowlist or not self._registry.has_tool(tool_name):
            return {}, [], True, False

        categories = self._infer_categories(request, facts)
        requested_set = set(request.requested_categories)
        damaged_auto_added = (
            bool(request.requested_categories)
            and PolicyCategory.DAMAGED_PRODUCT in categories
            and PolicyCategory.DAMAGED_PRODUCT not in requested_set
        )
        max_evidence = (
            request.max_evidence_per_call or self._config.max_evidence_per_call
        )
        base_query = request.customer_request[:400]

        retrieved_by_chunk_id: dict[int, PolicyEvidenceItem] = {}
        audits: list[PolicyRetrievalAudit] = []
        seen_calls: set[tuple[str, PolicyCategory | None]] = set()
        any_unavailable = False
        limit_reached = False

        for category in categories:
            if len(audits) >= self._config.max_retrieval_calls:
                limit_reached = True
                break

            query_text = (
                f"{category.value.replace('_', ' ')} policy: {base_query}"
                if category is not None
                else base_query
            )[:900]
            dedup_key = (query_text, category)
            if dedup_key in seen_calls:
                continue
            seen_calls.add(dedup_key)

            args: dict[str, Any] = {
                "query": query_text,
                "max_evidence_count": max_evidence,
            }
            if category is not None:
                args["category"] = category.value

            tool_result = self._registry.invoke(tool_name, args, context=None)

            if (
                tool_result.status == ToolStatus.INTERNAL_ERROR
                or (
                    isinstance(tool_result.data, RetrievePolicyEvidenceOutput)
                    and tool_result.data.retrieval_status
                    == PolicyRetrievalStatus.RETRIEVAL_UNAVAILABLE
                )
            ):
                any_unavailable = True
                audits.append(
                    PolicyRetrievalAudit(
                        query=query_text,
                        category=category,
                        retrieval_status=PolicyRetrievalStatus.RETRIEVAL_UNAVAILABLE,
                        evidence_chunk_ids=[],
                        evidence_policy_ids=[],
                        error_code=(
                            tool_result.error.code
                            if tool_result.error
                            else "retrieval_unavailable"
                        ),
                    )
                )
                continue

            if (
                tool_result.status != ToolStatus.SUCCESS
                or not isinstance(tool_result.data, RetrievePolicyEvidenceOutput)
            ):
                any_unavailable = True
                audits.append(
                    PolicyRetrievalAudit(
                        query=query_text,
                        category=category,
                        retrieval_status=PolicyRetrievalStatus.RETRIEVAL_UNAVAILABLE,
                        evidence_chunk_ids=[],
                        evidence_policy_ids=[],
                        error_code=(
                            tool_result.error.code
                            if tool_result.error
                            else tool_result.status.value
                        ),
                    )
                )
                continue

            output = tool_result.data
            chunk_ids: list[int] = []
            policy_ids: list[str] = []
            for item in output.evidence:
                retrieved_by_chunk_id[item.chunk_id] = item
                chunk_ids.append(item.chunk_id)
                if item.policy_id not in policy_ids:
                    policy_ids.append(item.policy_id)

            audits.append(
                PolicyRetrievalAudit(
                    query=query_text,
                    category=category,
                    retrieval_status=output.retrieval_status,
                    evidence_chunk_ids=chunk_ids,
                    evidence_policy_ids=policy_ids,
                )
            )

        log_event(
            logger,
            logging.INFO,
            "policy.retrieval.completed",
            "Completed policy evidence retrieval.",
            attributes={
                "requested_categories": [c.value for c in request.requested_categories],
                "effective_categories": [c.value if c is not None else None for c in categories],
                "damaged_category_auto_added": damaged_auto_added,
                "max_retrieval_calls": self._config.max_retrieval_calls,
                "retrieval_calls": len(audits),
                "limit_reached": limit_reached,
                "retrieved_policy_ids": sorted(
                    {item.policy_id for item in retrieved_by_chunk_id.values()}
                ),
            },
        )
        return retrieved_by_chunk_id, audits, any_unavailable, limit_reached

    @staticmethod
    def _build_user_prompt(
        request: PolicyAgentRequest,
        facts: list[str],
        evidence_items: list[PolicyEvidenceItem],
        *,
        include_return_eligibility: bool = True,
        include_refund_verification: bool = True,
    ) -> str:
        facts_block = "\n".join(f"- {f}" for f in facts) if facts else "- None provided"
        evidence_blocks = []
        for ev in evidence_items:
            evidence_blocks.append(
                f"[CHUNK chunk_id={ev.chunk_id} policy_id={ev.policy_id} "
                f"policy_version={ev.version} category={ev.category.value} "
                f"section={ev.section!r}]\n"
                f"{ev.content}\n"
                f"[/CHUNK]"
            )
        evidence_text = "\n\n".join(evidence_blocks)
        elig_block = ""
        if include_return_eligibility and request.return_eligibility is not None:
            elig = request.return_eligibility
            delivered_str = elig.delivered_at.isoformat() if elig.delivered_at else "null"
            existing_ret = (
                elig.existing_return_status.value if elig.existing_return_status else "null"
            )
            elig_block = (
                "TRUSTED DETERMINISTIC RETURN ELIGIBILITY (authoritative server-side evaluation):\n"
                f"- order_id: {elig.order_id}\n"
                f"- eligible: {elig.eligible}\n"
                f"- reason_code: {elig.reason_code.value}\n"
                f"- explanation: {elig.explanation}\n"
                f"- delivered_at: {delivered_str}\n"
                f"- days_since_delivery: {elig.days_since_delivery}\n"
                f"- return_window_days: {elig.return_window_days}\n"
                f"- existing_return_status: {existing_ret}\n"
                "Do not recalculate or contradict this deterministic eligibility result.\n\n"
            )

        ref_block = ""
        if include_refund_verification and request.refund_verification is not None:
            rv = request.refund_verification
            ref_block = (
                "TRUSTED DETERMINISTIC PAYMENT & REFUND VERIFICATION (authoritative server-side evaluation for POL-REF-001):\n"
                f"- order_id: {rv.order_id}\n"
                f"- payment_verified: {rv.payment_verified}\n"
                f"- eligible_payment_statuses: {', '.join(rv.eligible_payment_statuses)}\n"
                f"- observed_payment_statuses: {', '.join(rv.observed_payment_statuses) if rv.observed_payment_statuses else 'none'}\n"
                f"- total_remaining_refundable_minor: {rv.total_remaining_refundable_minor}\n"
                f"- requested_refund_minor: {rv.requested_refund_minor}\n"
                f"- currency: {rv.currency}\n"
                f"- fifo_allocation_count: {len(rv.fifo_allocations)}\n"
                f"- calculation_succeeded: {rv.calculation_succeeded}\n"
                f"- eligible: {rv.eligible}\n"
                f"- failure_reason: {rv.failure_reason or 'null'}\n"
                "Do not recalculate or override this deterministic payment/refund verification. "
                "All refund proposals require explicit human approval before external execution.\n\n"
            )

        prompt_policy_ids = sorted({ev.policy_id for ev in evidence_items})
        policies_instr = (
            f"Assess EVERY retrieved applicable policy ({', '.join(prompt_policy_ids)}) "
            "in assessments[]; do not omit any retrieved applicable policy. "
            if len(prompt_policy_ids) > 1
            else ""
        )

        return (
            f"CUSTOMER REQUEST (untrusted input):\n{request.customer_request}\n\n"
            f"{elig_block}"
            f"{ref_block}"
            f"INVESTIGATION FACTS (customer/order context only, NOT policy evidence):\n"
            f"{facts_block}\n\n"
            f"RETRIEVED PUBLISHED POLICY EVIDENCE:\n{evidence_text}\n\n"
            f"{policies_instr}"
            "Produce a concise JSON assessment grounded strictly in the retrieved policy chunks above: "
            "keep explanation to 1-2 sentences, use brief phrases in relevant_conditions and supporting_evidence, "
            "and quote only the shortest exact supporting sentence in citations[].supporting_text."
        )

    @staticmethod
    def _validate_citations(
        payload: _LLMPolicyAssessmentPayload,
        retrieved_by_chunk_id: dict[int, PolicyEvidenceItem],
    ) -> tuple[list[PolicyAssessment], list[PolicyCitation], str | None]:
        """Verify every LLM citation against actual retrieved evidence records."""
        validated_assessments: list[PolicyAssessment] = []
        all_citations: list[PolicyCitation] = []
        seen_citation_keys: set[tuple[int, str]] = set()

        for item in payload.assessments:
            item_citations: list[PolicyCitation] = []
            for ref in item.citations:
                evidence = retrieved_by_chunk_id.get(ref.chunk_id)
                if evidence is None:
                    return (
                        [],
                        [],
                        f"Citation references unknown chunk_id {ref.chunk_id}.",
                    )
                if ref.policy_id != evidence.policy_id:
                    return (
                        [],
                        [],
                        f"Citation policy_id '{ref.policy_id}' does not match retrieved "
                        f"policy_id '{evidence.policy_id}' for chunk {ref.chunk_id}.",
                    )
                if ref.policy_version != evidence.version:
                    return (
                        [],
                        [],
                        f"Citation policy_version '{ref.policy_version}' does not match "
                        f"retrieved version '{evidence.version}' for chunk {ref.chunk_id}.",
                    )
                if ref.section.strip() != evidence.section.strip():
                    return (
                        [],
                        [],
                        f"Citation section '{ref.section}' does not match retrieved "
                        f"section '{evidence.section}' for chunk {ref.chunk_id}.",
                    )
                quoted = ref.supporting_text.strip()
                if not quoted or quoted not in evidence.content:
                    return (
                        [],
                        [],
                        f"Citation supporting_text for chunk {ref.chunk_id} does not "
                        "match retrieved source text verbatim.",
                    )

                citation = PolicyCitation(
                    policy_id=evidence.policy_id,
                    policy_title=evidence.title,
                    policy_version=evidence.version,
                    chunk_id=evidence.chunk_id,
                    section=evidence.section,
                    supporting_text=quoted,
                    source_path=evidence.source_path,
                )
                item_citations.append(citation)
                dedup_key = (citation.chunk_id, citation.supporting_text)
                if dedup_key not in seen_citation_keys:
                    seen_citation_keys.add(dedup_key)
                    all_citations.append(citation)

            if (
                item.eligibility_interpretation
                != PolicyEligibilityInterpretation.UNDETERMINED
                and not item_citations
            ):
                return (
                    [],
                    [],
                    f"Assessment for policy '{item.policy_id}' returned "
                    f"'{item.eligibility_interpretation.value}' without any verified citation.",
                )

            validated_assessments.append(
                PolicyAssessment(
                    policy_id=item.policy_id,
                    applicable=item.applicable,
                    relevant_conditions=item.relevant_conditions,
                    supporting_evidence=item.supporting_evidence,
                    contradicting_evidence=item.contradicting_evidence,
                    eligibility_interpretation=item.eligibility_interpretation,
                    explanation=item.explanation,
                    citations=item_citations,
                )
            )

        return validated_assessments, all_citations, None

    @staticmethod
    def _validate_reasoning_consistency(
        assessments: list[PolicyAssessment],
        facts: list[str],
        retrieved_by_chunk_id: dict[int, PolicyEvidenceItem],
        *,
        return_eligibility: ReturnEligibilityResult | None = None,
    ) -> tuple[str | None, str | None]:
        """Guard against common LLM policy-reasoning errors."""
        facts_text = " ".join(facts)
        policy_text = " ".join(ev.content for ev in retrieved_by_chunk_id.values())
        policy_lower = policy_text.lower()

        requires_delivery_ts = any(
            marker in policy_lower
            for marker in ("delivered_at", "delivery timestamp", "delivery date")
        )
        has_delivery_ts = (
            return_eligibility is not None
            and return_eligibility.delivered_at is not None
            and return_eligibility.reason_code
            != ReturnEligibilityReasonCode.INVALID_DELIVERY_TIMESTAMP
        ) or bool(_DELIVERY_TIMESTAMP_FACT_RE.search(facts_text))

        for assessment in assessments:
            if has_delivery_ts:
                for cit in assessment.citations:
                    if _MISSING_DELIVERY_TS_CLAUSE_RE.search(cit.supporting_text):
                        return (
                            "Citation asserts a missing-delivery-timestamp or undelivered-order "
                            "clause even though a valid recorded delivery timestamp exists.",
                            None,
                        )
            combined_reasoning = " ".join(
                [
                    assessment.explanation,
                    *assessment.supporting_evidence,
                    *assessment.relevant_conditions,
                ]
            )

            if _RETURN_AGE_CONFUSION_RE.search(combined_reasoning):
                return (
                    "Assessment confused the age of the return request with elapsed "
                    "calendar days since the recorded delivery date (Order.delivered_at).",
                    "Elapsed calendar days since recorded delivery date (Order.delivered_at)",
                )

            if (
                _UNSTATED_DELIVERED_REMAINING_RE.search(combined_reasoning)
                and "remains delivered" not in policy_lower
            ):
                return (
                    "Assessment introduced an unstated condition ('as long as the order "
                    "status remains delivered') not present in the retrieved policy.",
                    None,
                )

            if (
                requires_delivery_ts
                and not has_delivery_ts
                and assessment.eligibility_interpretation
                in (
                    PolicyEligibilityInterpretation.ELIGIBLE,
                    PolicyEligibilityInterpretation.CONDITIONAL,
                )
            ):
                return (
                    "Policy requires a valid recorded delivery timestamp (Order.delivered_at), "
                    "which is missing from the investigation facts.",
                    "Recorded delivery timestamp (Order.delivered_at)",
                )

        return None, None

    @staticmethod
    def _select_ranked_evidence(
        retrieved_by_chunk_id: dict[int, PolicyEvidenceItem],
        max_prompt_evidence: int,
    ) -> list[PolicyEvidenceItem]:
        """Select top chunks up to max_prompt_evidence while covering each retrieved policy_id."""
        ordered = sorted(
            retrieved_by_chunk_id.values(),
            key=lambda item: item.cosine_distance,
        )
        if len(ordered) <= max_prompt_evidence:
            return ordered

        selected: list[PolicyEvidenceItem] = []
        selected_ids: set[int] = set()
        seen_policies: set[str] = set()
        for item in ordered:
            if item.policy_id not in seen_policies:
                seen_policies.add(item.policy_id)
                selected.append(item)
                selected_ids.add(item.chunk_id)
                if len(selected) >= max_prompt_evidence:
                    return selected

        for item in ordered:
            if item.chunk_id not in selected_ids:
                selected.append(item)
                selected_ids.add(item.chunk_id)
                if len(selected) >= max_prompt_evidence:
                    break
        return selected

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
            explanation=f"{failure_msg} Payment execution remains subject to explicit human approval.",
            citations=citations,
        )
        return assessment, citations

    async def run(
        self,
        request: PolicyAgentRequest,
        *,
        cached_retrieval: PolicyRetrievalSnapshot | None = None,
        retrieval_collector: dict[str, PolicyRetrievalSnapshot] | None = None,
    ) -> PolicyAgentResult:
        """Retrieve published policy evidence and produce a citation-verified assessment."""
        if not isinstance(request, PolicyAgentRequest):
            return PolicyAgentResult(
                status=PolicyAgentStatus.FAILED,
                human_review_recommended=True,
                error=PolicyAgentError(
                    code=PolicyAgentErrorCode.INVALID_INPUT,
                    message="Invalid PolicyAgentRequest.",
                ),
            )

        facts = self._collect_investigation_facts(request)
        if (
            cached_retrieval is not None
            and isinstance(cached_retrieval, PolicyRetrievalSnapshot)
            and cached_retrieval.evidence_items
        ):
            retrieved_by_chunk_id = {
                item.chunk_id: item for item in cached_retrieval.evidence_items
            }
            audits = list(cached_retrieval.retrieval_audits)
            any_unavailable = False
            limit_reached = cached_retrieval.limit_reached
        else:
            (
                retrieved_by_chunk_id,
                audits,
                any_unavailable,
                limit_reached,
            ) = self._retrieve_evidence(request, facts)
            if (
                not any_unavailable
                and retrieved_by_chunk_id
                and retrieval_collector is not None
            ):
                retrieval_collector["snapshot"] = PolicyRetrievalSnapshot(
                    evidence_items=list(retrieved_by_chunk_id.values()),
                    retrieval_audits=audits,
                    limit_reached=limit_reached,
                )

        if not retrieved_by_chunk_id:
            if any_unavailable:
                return PolicyAgentResult(
                    status=PolicyAgentStatus.RETRIEVAL_UNAVAILABLE,
                    uncertainty_explanation=(
                        "Policy retrieval is temporarily unavailable; policy applicability "
                        "cannot be determined."
                    ),
                    human_review_recommended=True,
                    error=PolicyAgentError(
                        code=PolicyAgentErrorCode.RETRIEVAL_UNAVAILABLE,
                        message="Policy retrieval service or tool is unavailable.",
                    ),
                    retrieval_audits=audits,
                )
            if limit_reached:
                return PolicyAgentResult(
                    status=PolicyAgentStatus.UNDETERMINED,
                    uncertainty_explanation=(
                        "Maximum retrieval attempts reached without finding relevant policy evidence."
                    ),
                    human_review_recommended=True,
                    error=PolicyAgentError(
                        code=PolicyAgentErrorCode.MAXIMUM_RETRIEVAL_ATTEMPTS_REACHED,
                        message="Maximum policy retrieval attempts reached.",
                    ),
                    retrieval_audits=audits,
                )
            return PolicyAgentResult(
                status=PolicyAgentStatus.NO_RELEVANT_EVIDENCE,
                uncertainty_explanation=(
                    "No published policy evidence matched this request."
                ),
                human_review_recommended=True,
                error=PolicyAgentError(
                    code=PolicyAgentErrorCode.NO_RELEVANT_EVIDENCE,
                    message="No relevant published policy evidence was found.",
                ),
                retrieval_audits=audits,
            )

        pol_ret_retrieved = any(
            ev.policy_id == "POL-RET-001" for ev in retrieved_by_chunk_id.values()
        )
        pol_ref_retrieved = any(
            ev.policy_id == "POL-REF-001" for ev in retrieved_by_chunk_id.values()
        )

        if (
            pol_ret_retrieved
            and request.return_eligibility is not None
            and not self._is_valid_return_eligibility(request.return_eligibility)
        ):
            return PolicyAgentResult(
                status=PolicyAgentStatus.UNDETERMINED,
                assessments=[],
                supporting_citations=[],
                missing_information=[
                    "Invalid or incomplete deterministic return eligibility context."
                ],
                conflicting_evidence=[],
                uncertainty_explanation=(
                    "Deterministic return eligibility context is incomplete or inconsistent; "
                    "human review is required."
                ),
                human_review_recommended=True,
                retrieval_audits=audits,
            )

        det_ret_assessment: PolicyAssessment | None = None
        det_ret_cits: list[PolicyCitation] = []
        det_ret_force_undetermined = False
        det_ret_missing: str | None = None
        if pol_ret_retrieved and request.return_eligibility is not None:
            (
                det_ret_assessment,
                det_ret_cits,
                det_ret_force_undetermined,
                det_ret_missing,
            ) = self._build_deterministic_return_assessment(
                retrieved_by_chunk_id,
                request.return_eligibility,
                request.customer_request,
            )
        deterministic_ret_ready = det_ret_assessment is not None

        rv = request.refund_verification
        det_dmg_assessment: PolicyAssessment | None = None
        det_dmg_cits: list[PolicyCitation] = []
        if self._config.deterministic_damaged_item_enabled:
            det_dmg_assessment, det_dmg_cits = self._build_deterministic_damaged_assessment(
                retrieved_by_chunk_id,
                request.customer_request,
                facts,
            )
        deterministic_dmg_ready = det_dmg_assessment is not None

        # Narrowly guarded explicit refund-vs-replacement indecision path
        indecision_detected = (
            self._config.deterministic_indecision_enabled
            and bool(facts)
            and not det_ret_force_undetermined
            and not deterministic_dmg_ready
            and self._detect_refund_replacement_indecision(request.customer_request)
        )

        det_ref_assessment: PolicyAssessment | None = None
        det_ref_cits: list[PolicyCitation] = []
        if (
            not indecision_detected
            and pol_ref_retrieved
            and rv is not None
            and ((rv.calculation_succeeded and rv.eligible) or rv.ineligible)
        ):
            det_ref_assessment, det_ref_cits = self._build_deterministic_refund_assessment(
                retrieved_by_chunk_id, rv
            )
        deterministic_ref_ready = det_ref_assessment is not None

        excluded_policy_ids: set[str] = set()
        if deterministic_ret_ready:
            excluded_policy_ids.add("POL-RET-001")
        if deterministic_ref_ready:
            excluded_policy_ids.add("POL-REF-001")
        if deterministic_dmg_ready:
            excluded_policy_ids.add("POL-DMG-001")

        # When special circumstances already mandate supervisor review, cite POL-REF-001 deterministically
        # if it is the only remaining policy in the pool so we avoid an unnecessary LLM timeout.
        extra_ref_assessment: PolicyAssessment | None = None
        extra_ref_cits: list[PolicyCitation] = []
        remaining_policy_ids = {
            ev.policy_id
            for ev in retrieved_by_chunk_id.values()
            if ev.policy_id not in excluded_policy_ids
        }
        if (
            (det_ret_force_undetermined or deterministic_dmg_ready)
            and remaining_policy_ids == {"POL-REF-001"}
        ):
            extra_ref_assessment, extra_ref_cits = (
                self._build_deterministic_refund_clarification_or_escalation_assessment(
                    retrieved_by_chunk_id,
                    interpretation=PolicyEligibilityInterpretation.UNDETERMINED,
                    explanation=(
                        "Refund applicability under POL-REF-001 is deferred pending human "
                        "supervisor review of special circumstances."
                    ),
                    condition="Refund eligibility cannot be auto-approved under special circumstances",
                    facts=facts,
                )
            )
            if extra_ref_assessment is not None:
                excluded_policy_ids.add("POL-REF-001")
        elif indecision_detected and remaining_policy_ids <= {"POL-REF-001"}:
            if "POL-REF-001" in remaining_policy_ids:
                extra_ref_assessment, extra_ref_cits = (
                    self._build_deterministic_refund_clarification_or_escalation_assessment(
                        retrieved_by_chunk_id,
                        interpretation=PolicyEligibilityInterpretation.UNDETERMINED,
                        explanation=(
                            "Customer has not yet selected whether they prefer a refund or a replacement."
                        ),
                        condition="Customer resolution choice is required before refund calculation",
                        facts=facts,
                    )
                )
                if extra_ref_assessment is not None:
                    excluded_policy_ids.add("POL-REF-001")

        llm_evidence_pool = (
            {
                cid: ev
                for cid, ev in retrieved_by_chunk_id.items()
                if ev.policy_id not in excluded_policy_ids
            }
            if excluded_policy_ids
            else retrieved_by_chunk_id
        )

        # Zero-LLM fast path: all retrieved policies are deterministically assessed.
        if excluded_policy_ids and not llm_evidence_pool:
            assessments: list[PolicyAssessment] = []
            citations: list[PolicyCitation] = []
            seen_cit_keys: set[tuple[int, str]] = set()
            for det_a, det_c in (
                (det_ret_assessment, det_ret_cits),
                (det_ref_assessment, det_ref_cits),
                (det_dmg_assessment, det_dmg_cits),
                (extra_ref_assessment, extra_ref_cits),
            ):
                if det_a is None:
                    continue
                assessments.append(det_a)
                for c in det_c:
                    key = (c.chunk_id, c.supporting_text)
                    if key not in seen_cit_keys:
                        seen_cit_keys.add(key)
                        citations.append(c)

            cit_err = self._verify_assessment_citations(
                assessments, retrieved_by_chunk_id
            )
            if cit_err is not None:
                return PolicyAgentResult(
                    status=PolicyAgentStatus.UNDETERMINED,
                    assessments=[],
                    supporting_citations=[],
                    missing_information=[],
                    conflicting_evidence=[],
                    uncertainty_explanation=(
                        "Deterministic assessment failed citation verification; "
                        "rejected for safety."
                    ),
                    human_review_recommended=True,
                    error=PolicyAgentError(
                        code=PolicyAgentErrorCode.INVALID_CITATION,
                        message=cit_err,
                    ),
                    retrieval_audits=audits,
                )

            missing: list[str] = []
            if limit_reached:
                missing.append(
                    f"Additional categories were skipped due to max_retrieval_calls={self._config.max_retrieval_calls}."
                )
            if det_ret_missing and det_ret_missing not in missing:
                missing.append(det_ret_missing)

            reasoning_error, missing_item = self._validate_reasoning_consistency(
                assessments,
                facts,
                retrieved_by_chunk_id,
                return_eligibility=request.return_eligibility,
            )
            if reasoning_error is not None:
                if missing_item and missing_item not in missing:
                    missing.append(missing_item)
                downgraded = [
                    a.model_copy(
                        update={
                            "eligibility_interpretation": PolicyEligibilityInterpretation.UNDETERMINED
                        }
                    )
                    for a in assessments
                ]
                return PolicyAgentResult(
                    status=PolicyAgentStatus.UNDETERMINED,
                    assessments=downgraded,
                    supporting_citations=citations,
                    missing_information=missing,
                    conflicting_evidence=[],
                    uncertainty_explanation=reasoning_error,
                    human_review_recommended=True,
                    retrieval_audits=audits,
                )

            retrieved_policy_ids = {
                ev.policy_id for ev in retrieved_by_chunk_id.values()
            }
            assessed_policy_ids = {a.policy_id for a in assessments}
            omitted_policies = sorted(retrieved_policy_ids - assessed_policy_ids)
            if omitted_policies:
                for pid in omitted_policies:
                    msg = f"Retrieved applicable policy '{pid}' was omitted from deterministic assessment."
                    if msg not in missing:
                        missing.append(msg)
                return PolicyAgentResult(
                    status=PolicyAgentStatus.UNDETERMINED,
                    assessments=assessments,
                    supporting_citations=citations,
                    missing_information=missing,
                    conflicting_evidence=[],
                    uncertainty_explanation=(
                        "Omitted retrieved applicable policy/policies: "
                        f"{', '.join(omitted_policies)}."
                    ),
                    human_review_recommended=True,
                    retrieval_audits=audits,
                )

            if indecision_detected and not det_ret_force_undetermined and not deterministic_dmg_ready:
                indecision_msg = (
                    "Customer has not yet chosen between a refund or a replacement; "
                    "please clarify preferred resolution."
                )
                if indecision_msg not in missing:
                    missing.append(indecision_msg)
                return PolicyAgentResult(
                    status=PolicyAgentStatus.ASSESSED,
                    assessments=assessments,
                    supporting_citations=citations,
                    missing_information=missing,
                    conflicting_evidence=[],
                    uncertainty_explanation=None,
                    human_review_recommended=False,
                    retrieval_audits=audits,
                )

            all_undetermined = not assessments or all(
                a.eligibility_interpretation == PolicyEligibilityInterpretation.UNDETERMINED
                for a in assessments
            )
            if det_ret_force_undetermined or all_undetermined:
                uncertainty_msg = (
                    det_ret_assessment.explanation
                    if det_ret_assessment is not None
                    and det_ret_assessment.eligibility_interpretation
                    == PolicyEligibilityInterpretation.UNDETERMINED
                    else "Policy applicability could not be determined from available evidence."
                )
                return PolicyAgentResult(
                    status=PolicyAgentStatus.UNDETERMINED,
                    assessments=assessments,
                    supporting_citations=citations,
                    missing_information=missing,
                    conflicting_evidence=[],
                    uncertainty_explanation=uncertainty_msg,
                    human_review_recommended=True,
                    retrieval_audits=audits,
                )

            return PolicyAgentResult(
                status=PolicyAgentStatus.ASSESSED,
                assessments=assessments,
                supporting_citations=citations,
                missing_information=missing,
                conflicting_evidence=[],
                uncertainty_explanation=None,
                human_review_recommended=False,
                retrieval_audits=audits,
            )

        max_prompt_evidence = (
            request.max_evidence_per_call or self._config.max_evidence_per_call
        )
        ranked_evidence = self._select_ranked_evidence(
            llm_evidence_pool, max_prompt_evidence
        )
        prompt = self._build_user_prompt(
            request,
            facts,
            ranked_evidence,
            include_return_eligibility=not deterministic_ret_ready,
            include_refund_verification=not deterministic_ref_ready,
        )
        gen_config = LLMGenerationConfig(
            temperature=self._config.temperature,
            max_tokens=self._config.max_tokens,
            timeout_seconds=self._config.timeout_seconds,
            keep_alive=self._config.keep_alive,
        )

        try:
            structured = await self._llm.generate_structured(
                [
                    LLMMessage(role=LLMMessageRole.SYSTEM, content=_SYSTEM_PROMPT),
                    LLMMessage(role=LLMMessageRole.USER, content=prompt),
                ],
                _LLMPolicyAssessmentPayload,
                config=gen_config,
                max_retries=self._config.structured_max_retries,
            )
        except (
            LLMProviderUnavailableError,
            LLMTimeoutError,
            LLMModelNotFoundError,
        ) as exc:
            logger.warning("PolicyAgent LLM unavailable (%s).", exc.__class__.__name__)
            return PolicyAgentResult(
                status=PolicyAgentStatus.FAILED,
                uncertainty_explanation="The language model provider is unavailable.",
                human_review_recommended=True,
                error=PolicyAgentError(
                    code=PolicyAgentErrorCode.PROVIDER_UNAVAILABLE,
                    message="LLM provider is unavailable for policy assessment.",
                ),
                retrieval_audits=audits,
            )
        except (LLMStructuredOutputError, LLMInvalidResponseError, LLMProviderError) as exc:
            logger.warning("PolicyAgent structured output failed (%s).", exc.__class__.__name__)
            return PolicyAgentResult(
                status=PolicyAgentStatus.FAILED,
                uncertainty_explanation="Failed to produce a valid structured policy assessment.",
                human_review_recommended=True,
                error=PolicyAgentError(
                    code=PolicyAgentErrorCode.MALFORMED_STRUCTURED_OUTPUT,
                    message="Model failed to produce valid structured policy output.",
                ),
                retrieval_audits=audits,
            )

        payload = structured.parsed
        assessments, citations, citation_error = self._validate_citations(
            payload, retrieved_by_chunk_id
        )
        if citation_error is not None:
            return PolicyAgentResult(
                status=PolicyAgentStatus.UNDETERMINED,
                assessments=[],
                supporting_citations=[],
                missing_information=payload.missing_information,
                conflicting_evidence=payload.conflicting_evidence,
                uncertainty_explanation=(
                    "Model produced an invalid or ungrounded citation; assessment "
                    "rejected for safety."
                ),
                human_review_recommended=True,
                error=PolicyAgentError(
                    code=PolicyAgentErrorCode.INVALID_CITATION,
                    message=citation_error,
                ),
                retrieval_audits=audits,
            )

        missing = list(payload.missing_information)
        if limit_reached:
            missing.append(
                f"Additional categories were skipped due to max_retrieval_calls={self._config.max_retrieval_calls}."
            )

        reasoning_error, missing_item = self._validate_reasoning_consistency(
            assessments,
            facts,
            retrieved_by_chunk_id,
            return_eligibility=request.return_eligibility,
        )
        if reasoning_error is not None:
            if missing_item and missing_item not in missing:
                missing.append(missing_item)
            downgraded = [
                a.model_copy(
                    update={
                        "eligibility_interpretation": PolicyEligibilityInterpretation.UNDETERMINED
                    }
                )
                for a in assessments
            ]
            return PolicyAgentResult(
                status=PolicyAgentStatus.UNDETERMINED,
                assessments=downgraded,
                supporting_citations=citations,
                missing_information=missing,
                conflicting_evidence=list(payload.conflicting_evidence),
                uncertainty_explanation=reasoning_error,
                human_review_recommended=True,
                retrieval_audits=audits,
            )

        conflicts = list(payload.conflicting_evidence)
        for assessment in assessments:
            for item in assessment.contradicting_evidence:
                if item not in conflicts:
                    conflicts.append(item)

        if conflicts:
            return PolicyAgentResult(
                status=PolicyAgentStatus.CONFLICTING_EVIDENCE,
                assessments=assessments,
                supporting_citations=citations,
                missing_information=missing,
                conflicting_evidence=conflicts,
                uncertainty_explanation=payload.uncertainty_explanation
                or "Retrieved policy evidence contains conflicting provisions.",
                human_review_recommended=True,
                error=PolicyAgentError(
                    code=PolicyAgentErrorCode.CONFLICTING_EVIDENCE,
                    message="Conflicting policy evidence requires human review.",
                ),
                retrieval_audits=audits,
            )

        uncertainty_override: str | None = None
        if request.refund_verification is not None and any(
            ev.policy_id == "POL-REF-001" for ev in retrieved_by_chunk_id.values()
        ):
            rv = request.refund_verification
            if not rv.calculation_succeeded and not rv.ineligible:
                reason = rv.failure_reason or "Incomplete payment or refund verification data."
                if reason not in missing:
                    missing.append(reason)
                downgraded_ref = [
                    a.model_copy(
                        update={"eligibility_interpretation": PolicyEligibilityInterpretation.UNDETERMINED}
                    )
                    if a.policy_id == "POL-REF-001"
                    and a.eligibility_interpretation
                    in (PolicyEligibilityInterpretation.ELIGIBLE, PolicyEligibilityInterpretation.CONDITIONAL)
                    else a
                    for a in assessments
                ]
                return PolicyAgentResult(
                    status=PolicyAgentStatus.UNDETERMINED,
                    assessments=downgraded_ref,
                    supporting_citations=citations,
                    missing_information=missing,
                    conflicting_evidence=[],
                    uncertainty_explanation=reason,
                    human_review_recommended=True,
                    retrieval_audits=audits,
                )

            existing_ref_idx = next(
                (i for i, a in enumerate(assessments) if a.policy_id == "POL-REF-001"),
                None,
            )
            det_ref, det_cits = self._build_deterministic_refund_assessment(
                retrieved_by_chunk_id, rv
            )
            if det_ref is not None:
                if existing_ref_idx is None:
                    assessments.append(det_ref)
                    seen_cit_keys = {(c.chunk_id, c.supporting_text) for c in citations}
                    for c in det_cits:
                        if (c.chunk_id, c.supporting_text) not in seen_cit_keys:
                            citations.append(c)
                            seen_cit_keys.add((c.chunk_id, c.supporting_text))
                else:
                    existing_ref = assessments[existing_ref_idx]
                    if rv.ineligible and existing_ref.citations:
                        assessments[existing_ref_idx] = existing_ref.model_copy(
                            update={
                                "applicable": True,
                                "eligibility_interpretation": PolicyEligibilityInterpretation.INELIGIBLE,
                                "explanation": det_ref.explanation,
                            }
                        )
                    elif (
                        rv.calculation_succeeded
                        and rv.eligible
                        and existing_ref.citations
                        and not missing
                        and existing_ref.eligibility_interpretation
                        in (
                            PolicyEligibilityInterpretation.UNDETERMINED,
                            PolicyEligibilityInterpretation.INELIGIBLE,
                        )
                    ):
                        assessments[existing_ref_idx] = existing_ref.model_copy(
                            update={
                                "applicable": True,
                                "eligibility_interpretation": PolicyEligibilityInterpretation.ELIGIBLE,
                                "explanation": det_ref.explanation,
                            }
                        )

        if deterministic_ret_ready and det_ret_assessment is not None:
            if det_ret_missing and det_ret_missing not in missing:
                missing.append(det_ret_missing)
            existing_ret_idx = next(
                (i for i, a in enumerate(assessments) if a.policy_id == "POL-RET-001"),
                None,
            )
            if existing_ret_idx is None:
                assessments.append(det_ret_assessment)
            else:
                assessments[existing_ret_idx] = det_ret_assessment
            seen_cit_keys = {(c.chunk_id, c.supporting_text) for c in citations}
            for c in det_ret_cits:
                if (c.chunk_id, c.supporting_text) not in seen_cit_keys:
                    citations.append(c)
                    seen_cit_keys.add((c.chunk_id, c.supporting_text))

        if request.return_eligibility is not None:
            prompt_policy_ids = {ev.policy_id for ev in ranked_evidence}
            assessed_policy_ids = {a.policy_id for a in assessments}
            omitted_policies = sorted(prompt_policy_ids - assessed_policy_ids)
            if omitted_policies:
                for pid in omitted_policies:
                    msg = f"Retrieved applicable policy '{pid}' was omitted from model assessment."
                    if msg not in missing:
                        missing.append(msg)
                return PolicyAgentResult(
                    status=PolicyAgentStatus.UNDETERMINED,
                    assessments=assessments,
                    supporting_citations=citations,
                    missing_information=missing,
                    conflicting_evidence=[],
                    uncertainty_explanation=(
                        "Model omitted retrieved applicable policy/policies: "
                        f"{', '.join(omitted_policies)}."
                    ),
                    human_review_recommended=True,
                    retrieval_audits=audits,
                )

            if det_ret_force_undetermined and det_ret_assessment is not None:
                return PolicyAgentResult(
                    status=PolicyAgentStatus.UNDETERMINED,
                    assessments=assessments,
                    supporting_citations=citations,
                    missing_information=missing,
                    conflicting_evidence=[],
                    uncertainty_explanation=det_ret_assessment.explanation,
                    human_review_recommended=True,
                    retrieval_audits=audits,
                )

            if not deterministic_ret_ready:
                assessments, uncertainty_override, force_undetermined = (
                    self._apply_deterministic_eligibility(
                        assessments, request.return_eligibility, missing
                    )
                )
                if force_undetermined:
                    return PolicyAgentResult(
                        status=PolicyAgentStatus.UNDETERMINED,
                        assessments=assessments,
                        supporting_citations=citations,
                        missing_information=missing,
                        conflicting_evidence=[],
                        uncertainty_explanation=uncertainty_override,
                        human_review_recommended=True,
                        retrieval_audits=audits,
                    )

        all_undetermined = not assessments or all(
            a.eligibility_interpretation == PolicyEligibilityInterpretation.UNDETERMINED
            for a in assessments
        )
        if all_undetermined:
            return PolicyAgentResult(
                status=PolicyAgentStatus.UNDETERMINED,
                assessments=assessments,
                supporting_citations=citations,
                missing_information=missing,
                conflicting_evidence=[],
                uncertainty_explanation=uncertainty_override
                or payload.uncertainty_explanation
                or "Policy applicability could not be determined from available evidence.",
                human_review_recommended=True,
                retrieval_audits=audits,
            )

        effective_uncertainty = (
            None
            if request.return_eligibility is not None and request.return_eligibility.eligible
            else (uncertainty_override or payload.uncertainty_explanation)
        )
        return PolicyAgentResult(
            status=PolicyAgentStatus.ASSESSED,
            assessments=assessments,
            supporting_citations=citations,
            missing_information=missing,
            conflicting_evidence=[],
            uncertainty_explanation=effective_uncertainty,
            human_review_recommended=payload.human_review_recommended,
            retrieval_audits=audits,
        )
