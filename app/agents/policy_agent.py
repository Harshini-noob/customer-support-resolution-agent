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
from app.schemas.policy import PolicyRetrievalStatus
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
    "Analyze ONLY the retrieved published policy evidence chunks provided below "
    "against the supplied customer request and investigation facts. "
    "CRITICAL RULES:\n"
    "1. Investigation facts describe the customer/order only; they are NOT policy evidence.\n"
    "2. Every citation MUST use the exact chunk_id, policy_id, policy_version, section, "
    "and a verbatim substring from that chunk's content.\n"
    "3. Never invent policy IDs, versions, chunk IDs, sections, or quotes.\n"
    "4. Distinguish policy conditions from verified customer facts. Never assume a "
    "condition is satisfied without verified facts.\n"
    "5. Measure any return/eligibility window strictly from the policy's anchor event "
    "(e.g. Order.delivered_at / recorded UTC delivery date), NEVER from the age of the "
    "return request or support ticket.\n"
    "6. If a policy requires a valid recorded delivered_at / delivery timestamp and the "
    "investigation facts do not provide a delivery date or timestamp, you MUST set "
    "eligibility_interpretation='undetermined' and list the missing delivery timestamp.\n"
    "7. Do NOT introduce conditions that are not explicitly stated in the retrieved policy "
    "(e.g. do not claim eligibility holds 'as long as the order status remains delivered').\n"
    "8. If evidence is insufficient or missing, set eligibility_interpretation='undetermined'.\n"
    "9. If retrieved policies conflict, list the conflict in contradicting_evidence and "
    "conflicting_evidence, and set human_review_recommended=true.\n"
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
        if request.investigation_summary and request.investigation_summary.strip():
            facts.append(request.investigation_summary.strip())
        if request.investigation_result is not None:
            if request.investigation_result.investigation_summary.strip():
                facts.append(request.investigation_result.investigation_summary.strip())
            for fact in request.investigation_result.verified_facts:
                if fact.strip() and fact not in facts:
                    facts.append(fact.strip())
        for fact in request.verified_facts:
            if fact.strip() and fact not in facts:
                facts.append(fact.strip())
        return facts

    @staticmethod
    def _infer_categories(
        request: PolicyAgentRequest, facts: list[str]
    ) -> list[PolicyCategory | None]:
        if request.requested_categories:
            seen: list[PolicyCategory | None] = []
            for cat in request.requested_categories:
                if cat not in seen:
                    seen.append(cat)
            return seen

        combined_text = " ".join([request.customer_request, *facts]).lower()
        inferred: list[PolicyCategory | None] = []
        for category, keywords in _CATEGORY_KEYWORDS:
            if any(kw in combined_text for kw in keywords):
                inferred.append(category)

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

        return retrieved_by_chunk_id, audits, any_unavailable, limit_reached

    @staticmethod
    def _build_user_prompt(
        request: PolicyAgentRequest,
        facts: list[str],
        evidence_items: list[PolicyEvidenceItem],
    ) -> str:
        facts_block = "\n".join(f"- {f}" for f in facts) if facts else "- None provided"
        evidence_blocks = []
        for ev in evidence_items:
            evidence_blocks.append(
                f"[CHUNK chunk_id={ev.chunk_id} policy_id={ev.policy_id} "
                f"title={ev.title!r} policy_version={ev.version} "
                f"category={ev.category.value} section={ev.section!r} "
                f"source_path={ev.source_path!r}]\n"
                f"{ev.content}\n"
                f"[/CHUNK]"
            )
        evidence_text = "\n\n".join(evidence_blocks)
        return (
            f"CUSTOMER REQUEST (untrusted input):\n{request.customer_request}\n\n"
            f"INVESTIGATION FACTS (customer/order context only, NOT policy evidence):\n"
            f"{facts_block}\n\n"
            f"RETRIEVED PUBLISHED POLICY EVIDENCE:\n{evidence_text}\n\n"
            "Produce a structured JSON assessment grounded strictly in the retrieved "
            "policy chunks above."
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
    ) -> tuple[str | None, str | None]:
        """Guard against common LLM policy-reasoning errors."""
        facts_text = " ".join(facts)
        policy_text = " ".join(ev.content for ev in retrieved_by_chunk_id.values())
        policy_lower = policy_text.lower()

        requires_delivery_ts = any(
            marker in policy_lower
            for marker in ("delivered_at", "delivery timestamp", "delivery date")
        )
        has_delivery_ts = bool(_DELIVERY_TIMESTAMP_FACT_RE.search(facts_text))

        for assessment in assessments:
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

    async def run(self, request: PolicyAgentRequest) -> PolicyAgentResult:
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
        (
            retrieved_by_chunk_id,
            audits,
            any_unavailable,
            limit_reached,
        ) = self._retrieve_evidence(request, facts)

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

        prompt = self._build_user_prompt(
            request, facts, list(retrieved_by_chunk_id.values())
        )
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
            assessments, facts, retrieved_by_chunk_id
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
                uncertainty_explanation=payload.uncertainty_explanation
                or "Policy applicability could not be determined from available evidence.",
                human_review_recommended=True,
                retrieval_audits=audits,
            )

        return PolicyAgentResult(
            status=PolicyAgentStatus.ASSESSED,
            assessments=assessments,
            supporting_citations=citations,
            missing_information=missing,
            conflicting_evidence=[],
            uncertainty_explanation=payload.uncertainty_explanation,
            human_review_recommended=payload.human_review_recommended,
            retrieval_audits=audits,
        )
