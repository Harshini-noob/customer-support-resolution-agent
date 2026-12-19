from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field

from app.agents.resolution_agent_schemas import ResolutionType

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


def is_informational_status_inquiry(customer_request: str) -> bool:
    """True for a plain order-status/tracking question with no action, dispute or
    special-circumstance language. Shared by the policy short-circuit and the resolution
    NO_ACTION fast path so both stages apply exactly the same text rule."""
    text = customer_request or ""
    return bool(
        _INFORMATIONAL_STATUS_INTENT_RE.search(text)
        and not _EXPLICIT_REFUND_INTENT_RE.search(text)
        and not _AMBIGUOUS_OR_NON_REFUND_INTENT_RE.search(text)
        and not _SPECIAL_CIRCUMSTANCES_RE.search(text)
        and not _NO_ACTION_DISQUALIFIER_RE.search(text)
        and not _ITEM_REF_RE.search(text)
    )


# Separator the workflow service places between the original request and the customer's
# answer when a NEEDS_INFORMATION workflow is resumed.
CUSTOMER_FOLLOW_UP_MARKER = "Customer follow-up information:"


def latest_customer_intent_text(customer_request: str) -> str:
    """Return the customer's most recent answer if the request was resumed, else the request.

    Used only to judge *intent and ambiguity* after a clarification question was answered;
    safety checks (special circumstances, order references) must still use the full text.
    """
    text = customer_request or ""
    _, marker, follow_up = text.rpartition(f"\n\n{CUSTOMER_FOLLOW_UP_MARKER}\n")
    if marker and follow_up.strip():
        return follow_up.strip()
    return text
