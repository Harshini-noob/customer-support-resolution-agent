# ResolveAI Policy Agent (T6.3)

## 1. Architecture

`PolicyAgent` (`app/agents/policy_agent.py`) interprets published company policies against customer support requests and investigation findings. It reuses `ToolRegistry` (`retrieve_policy_evidence`) and `LLMProvider.generate_structured()`, without introducing a second retrieval pipeline or LangGraph orchestration.

## 2. Input & Output Contracts

- **Input (`PolicyAgentRequest`, `extra="forbid"`):** `customer_request`, `investigation_summary` / `investigation_result` / `verified_facts` (treated as untrusted context), optional `requested_categories`, and optional `max_evidence_per_call`.
- **Output (`PolicyAgentResult`):** `status` (`assessed`, `undetermined`, `conflicting_evidence`, `no_relevant_evidence`, `retrieval_unavailable`, `failed`), `assessments` (`PolicyAssessment`), `supporting_citations` (`PolicyCitation`), `missing_information`, `conflicting_evidence`, `uncertainty_explanation`, `human_review_recommended`, `error`, and `retrieval_audits`.

## 3. Retrieval Flow & Bounds

1. Determines relevant `PolicyCategory` values (from `requested_categories` or deterministic keyword matching, falling back to an unfiltered query).
2. Deduplicates `(query, category)` pairs and caps total calls at `PolicyAgentConfig.max_retrieval_calls` (default `3`, max `5`).
3. Invokes `retrieve_policy_evidence` (published, effective policies only) and records `PolicyRetrievalAudit`.
4. Distinguishes `NO_RELEVANT_EVIDENCE` from `RETRIEVAL_UNAVAILABLE` (never masking retrieval outages as absent policy).

## 4. Evidence-Grounding & Citation Validation

- Every LLM citation must match a retrieved `PolicyEvidenceItem` on `chunk_id`, `policy_id`, `policy_version`, `section`, and a verbatim `supporting_text` substring in `evidence.content`.
- Non-`undetermined` assessments without verified citations are rejected.
- Any invalid, modified, or fabricated citation (including investigation facts cited as policy) is rejected with `PolicyAgentStatus.UNDETERMINED` and `PolicyAgentErrorCode.INVALID_CITATION`.

## 5. Security Boundaries & Limitations

- Allowlisted exclusively to `POLICY_AGENT_TOOL_ALLOWLIST = frozenset({"retrieve_policy_evidence"})`.
- Never queries SQLAlchemy directly, mutates database records, or approves/executes refunds or returns.
- `qwen2.5:3b` may occasionally struggle with verbatim quoting on long chunks; strict citation validation catches and rejects any paraphrased quotes safely.
