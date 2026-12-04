# ResolveAI Controlled Policy Retrieval Tool (T5.2)

## 1. Overview

`retrieve_policy_evidence` (`app/tools/policy_tools.py`) exposes ResolveAI's T4 `PolicyRetrievalService` through the controlled `ToolRegistry` introduced in T5.1/T5.1.1.

It is a **read-only, internal application capability** that retrieves ranked, source-grounded policy evidence with citations. It does **not** make business decisions, evaluate return eligibility, or authorize/execute refunds.

## 2. Input & Output Contracts

### Input Schema (`RetrievePolicyEvidenceInput`)
- `query`: Required non-empty string (1–1000 characters after trimming).
- `category`: Optional `PolicyCategory` filter (`refund`, `return`, `shipping`, `warranty`, `cancellation`, `general`).
- `policy_id`: Optional exact policy ID (`^[A-Z0-9][A-Z0-9_-]*$`).
- `version`: Optional semantic version (`^\d+\.\d+\.\d+$`).
- `max_evidence_count`: Bounded integer (`1..20`, default `5`, booleans rejected).
- `effective_at`: Optional timestamp for effective-date filtering.

Unexpected fields (`extra="forbid"`), arbitrary SQL filters, and `include_historical=True` (draft/archived access) are rejected.

### Output Schema (`ToolResult[RetrievePolicyEvidenceOutput]`)
- `tool_name`: `"retrieve_policy_evidence"`
- `status`: `ToolStatus.SUCCESS`, `ToolStatus.INVALID_INPUT`, `ToolStatus.ACCESS_DENIED`, or `ToolStatus.INTERNAL_ERROR`
- `data`: `RetrievePolicyEvidenceOutput`:
  - `query`, `retrieved_at`
  - `retrieval_status`: `evidence_found`, `no_relevant_evidence`, or `retrieval_unavailable`
  - `total_evidence_count`
  - `evidence`: List of `PolicyEvidenceItem` preserving `chunk_id`, `document_id`, `policy_id`, `title`, `category`, `version`, `source_path`, `section`, `chunk_index`, exact `content`, `cosine_distance`, `similarity_score`, `effective_from`, `effective_to`, and `status`
  - `diagnostics`: Safe status metadata
- `error`: `ToolError(code, message)` on failure

## 3. Citation Behavior & Failure States

- **Exact Citations:** All evidence fields are mapped 1:1 from `PolicyRetrievalService` (`PolicyEvidence`) without modifying `content` or fabricating citations.
- **Published/Effective Only:** `include_historical` is hardcoded to `False`, ensuring draft or archived policies are never exposed.
- **Failure States:** When the embedding provider or policy store is unavailable (`PolicyRetrievalStatus.RETRIEVAL_UNAVAILABLE`), `ToolResult.status` is `ToolStatus.INTERNAL_ERROR` with `error.code == "retrieval_unavailable"` and `evidence == []`. Retrieval failures are never masked as `ToolStatus.SUCCESS`.

## 4. Context Requirements (Per-Tool Enforcement)

- `ToolRegistry` retains `require_trusted_context=True` by default.
- `ToolDefinition.requires_customer_context` defaults to `True`, so all customer investigation tools (`get_customer_profile`, `get_customer_orders`, `get_order_details`, `investigate_customer`) still strictly require a verified `TrustedCustomerContext`.
- `retrieve_policy_evidence` explicitly sets `requires_customer_context=False` because it queries non-customer-specific, published company policies only.
- If a `TrustedCustomerContext` is still passed to `retrieve_policy_evidence`, it must be valid and authenticated; invalid/unauthenticated contexts are rejected with `ToolStatus.ACCESS_DENIED`.

## 5. Policy Retrieval vs. Deterministic Eligibility Validation

- **Policy Evidence Retrieval (`retrieve_policy_evidence`):** Semantic search returning relevant policy passages and citations. Similarity scores (`cosine_distance`, `similarity_score`) measure text relevance only—they **never** prove a policy applies to a specific order.
- **Deterministic Eligibility Validation (T3 `ReturnEligibilityService` / `RefundCalculationService`):** Authoritative rule engine that evaluates order status, UTC delivery timestamps, return windows, and minor-unit payment balances.

## 6. Example Invocation

```python
from app.policies import OllamaEmbeddingProvider
from app.tools import create_policy_tool_registry

registry = create_policy_tool_registry(db_session, OllamaEmbeddingProvider())
result = registry.invoke(
    "retrieve_policy_evidence",
    {
        "query": "damaged item return window",
        "category": "return",
        "max_evidence_count": 5,
    },
)
```
