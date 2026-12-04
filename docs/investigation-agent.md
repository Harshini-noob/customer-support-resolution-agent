# ResolveAI Investigation Agent (T6.2)

## 1. Architecture

`InvestigationAgent` (`app/agents/investigation_agent.py`) is ResolveAI's first controlled, read-only agent. It coordinates between the provider-neutral `LLMProvider` (`app/llm/`) and the deterministic `ToolRegistry` (`app/tools/`), without LangGraph orchestration.

## 2. Tool Allowlist (Read-Only Only)

`InvestigationAgent` enforces `INVESTIGATION_TOOL_ALLOWLIST` and only exposes:
- `get_customer_profile`
- `get_customer_orders`
- `get_order_details`
- `investigate_customer`

Payment, refund proposal/execution, return creation, ticket mutation, and shipping tools are **never** exposed or callable by the agent.

## 3. Trusted Identity Flow

- `InvestigationAgent.run()` validates `TrustedCustomerContext` **before** calling the LLM. Missing or unauthenticated contexts fail immediately with `AgentErrorCode.MISSING_TRUSTED_CONTEXT`.
- If the LLM supplies a `customer_id` in tool arguments that does not match `context.customer_id`, the tool call is rejected with `ACCESS_DENIED` rather than silently overwritten.
- Server-side `context.customer_id` and `TrustedCustomerContext` are passed into `ToolRegistry.invoke()`.

## 4. Controlled Execution Loop & Limits

- `max_rounds` (default `4`, max `10`) and `max_tool_calls` (default `6`, max `20`).
- Identical `(tool_name, canonical_arguments)` calls within the same run are deduplicated to prevent infinite tool loops.
- Every tool call is recorded in `InvestigationAgentResult.evidence_references` (`ToolInvocationAudit`).

## 5. Grounding & Error Handling

- `verified_facts` are extracted deterministically from `ToolResult` payloads.
- Normalized `AgentErrorCode`s: `missing_trusted_context`, `provider_unavailable`, `malformed_tool_call`, `unknown_tool`, `tool_validation_failure`, `tool_execution_failure`, `maximum_rounds_reached`, `model_response_failure`.
- Internal stack traces, SQL, and credentials are never exposed.

## 6. Local Ollama Verification & `qwen2.5:3b` Limitations

Run optional live verification against synthetic rolled-back data:
```powershell
.\venv\Scripts\python.exe scripts/verify_investigation_agent.py
```
`qwen2.5:3b` is a compact 3B local model; multi-step tool selection is reliable for single/two-step queries, while complex ambiguous prompts may occasionally require escalation (`max_rounds_reached`).
