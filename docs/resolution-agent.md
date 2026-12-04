# ResolveAI Resolution Agent (T6.4)

## 1. Architecture

`ResolutionAgent` (`app/agents/resolution_agent.py`) synthesizes `InvestigationAgentResult` and `PolicyAgentResult` into a structured, deterministically validated, **proposal-only** `ResolutionAgentResult`.

It coordinates `LLMProvider.generate_structured()` with T3 deterministic services (`ReturnEligibilityService` and `RefundCalculationService`), without LangGraph orchestration or execution gateways.

## 2. Input & Output Contracts

- **Input (`ResolutionAgentRequest`, `extra="forbid"`):** `customer_request`, `investigation_result`, `policy_result`, optional `order_id`, optional `selected_refund_items`, and optional `metadata`. Passed alongside `TrustedCustomerContext`.
- **Output (`ResolutionAgentResult`):** `customer_id`, `order_id`, `status` (`proposed`, `validated`, `needs_information`, `undetermined`, `requires_human_review`, `rejected`, `failed`), `proposal` (`ResolutionProposal` with `executed=False, approved=False`), `deterministic_validations`, `supporting_evidence_references`, `human_review_recommended`, `error`, and `audit_metadata`.

## 3. Evidence & Deterministic Validation

1. **Identity & Consistency:** Verifies `TrustedCustomerContext`, `investigation_result.customer_id == context.customer_id`, and matching `customer_request`.
2. **Upstream Gates:** Aborts if `InvestigationAgent` failed, `PolicyAgent` failed/unavailable, `PolicyAgent` found conflicting evidence (`REQUIRES_HUMAN_REVIEW`), or `PolicyAgent` is `UNDETERMINED` (`UNDETERMINED`).
3. **Fact & Citation Grounding:** Every `supporting_facts` entry must match `investigation_result.verified_facts`, and every `citation_chunk_ids` entry must match `policy_result.supporting_citations`.
4. **Refund Authority:** `RefundCalculationService.propose_refund()` is the sole authority for `estimated_refund_minor` and `currency` in integer minor units. The LLM schema has no amount field and cannot override financial calculations.
5. **Return & Other Types:** `ReturnEligibilityService` validates `RETURN_REJECTION` and `REPLACEMENT` eligibility. `CANCELLATION` and `REPLACEMENT` have no automated T3 execution/creation service and are never marked `VALIDATED` (always `REQUIRES_HUMAN_REVIEW`).

## 4. Proposal-Only Security Boundary & Limitations

- `ResolutionAgent` never executes refunds, approves refunds, creates returns/replacements/pickups, mutates tickets, or accesses `PaymentIntegrationGateway` / `ShippingIntegrationGateway`.
- End-to-end LangGraph orchestration (T7) and human-approval/execution workflows (T8) are not yet implemented.
