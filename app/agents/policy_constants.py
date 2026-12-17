from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field

from app.agents.policy_agent_schemas import PolicyEligibilityInterpretation
from app.db.models.enums import PolicyCategory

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
