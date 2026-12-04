from __future__ import annotations

import json
import logging
from typing import Any

from app.agents.schemas import (
    AgentError,
    AgentErrorCode,
    AgentStatus,
    INVESTIGATION_TOOL_ALLOWLIST,
    InvestigationAgentConfig,
    InvestigationAgentRequest,
    InvestigationAgentResult,
    ToolInvocationAudit,
)
from app.llm.base import LLMProvider
from app.llm.exceptions import (
    LLMInvalidResponseError,
    LLMModelNotFoundError,
    LLMProviderError,
    LLMProviderUnavailableError,
    LLMTimeoutError,
)
from app.llm.schemas import (
    LLMGenerationConfig,
    LLMMessage,
    LLMMessageRole,
    LLMRequest,
    LLMToolCall,
    LLMToolDefinition,
)
from app.tools.context import TrustedCustomerContext
from app.tools.registry import ToolRegistry
from app.tools.schemas import ToolResult, ToolStatus

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You are ResolveAI's read-only Customer Investigation Agent. "
    "Use only the provided read-only investigation tools to inspect the "
    "authenticated customer's profile, orders, order details, and support history. "
    "Never invent order statuses, delivery dates, payments, returns, or policies. "
    "Never promise refunds, approve returns, or claim any action has been executed. "
    "If a tool reports missing data or an error, clearly explain what is unavailable "
    "and ask clarifying questions if needed. Base your final response strictly on "
    "verified tool outputs."
)


def _extract_verified_facts(tool_name: str, result: ToolResult[Any]) -> list[str]:
    """Extract concise, deterministic facts from a successful ToolResult."""
    if result.status != ToolStatus.SUCCESS or result.data is None:
        return []

    payload = result.data.model_dump(mode="json")
    facts: list[str] = []

    if tool_name == "get_customer_profile":
        facts.append(
            f"Customer #{payload['customer_id']} ({payload['name']}) profile verified."
        )
    elif tool_name == "get_customer_orders":
        count = payload.get("returned_count", 0)
        facts.append(f"Retrieved {count} order(s) for customer #{payload['customer_id']}.")
        for order in payload.get("orders", [])[:5]:
            facts.append(
                f"Order #{order['order_id']}: status={order['status']}, "
                f"total_minor={order['total_amount_minor']} {order['currency']}."
            )
    elif tool_name == "get_order_details":
        order = payload["order"]
        facts.append(
            f"Order #{order['order_id']}: status={order['status']}, "
            f"delivered={order['is_delivered']}, "
            f"total_minor={order['total_amount_minor']} {order['currency']}."
        )
        facts.append(
            f"Order #{order['order_id']} has {len(payload.get('items', []))} item(s), "
            f"{len(payload.get('payments', []))} payment(s), "
            f"{len(payload.get('returns', []))} return(s), and "
            f"{len(payload.get('tickets', []))} ticket(s)."
        )
    elif tool_name == "investigate_customer":
        summary = payload["summary"]
        facts.append(
            f"Customer investigation summary: recent_orders={summary['recent_orders_count']}, "
            f"tickets={summary['ticket_history_count']} (open={summary['open_tickets_count']})."
        )
        if summary.get("has_target_order"):
            facts.append(
                f"Target Order #{summary['target_order_id']}: "
                f"status={summary['target_order_status']}, "
                f"payments={summary['payments_count']}, "
                f"returns={summary['returns_count']}."
            )
    return facts


class InvestigationAgent:
    """Controlled read-only Investigation Agent backed by LLMProvider and ToolRegistry."""

    def __init__(
        self,
        llm_provider: LLMProvider,
        tool_registry: ToolRegistry,
        *,
        config: InvestigationAgentConfig | None = None,
        allowlist: frozenset[str] = INVESTIGATION_TOOL_ALLOWLIST,
    ) -> None:
        self._llm = llm_provider
        self._registry = tool_registry
        self._config = config or InvestigationAgentConfig()
        # Enforce strict intersection with the read-only investigation allowlist
        self._allowlist = allowlist & INVESTIGATION_TOOL_ALLOWLIST
        self._tool_definitions = self._build_allowlisted_tool_definitions()

    def _build_allowlisted_tool_definitions(self) -> list[LLMToolDefinition]:
        definitions: list[LLMToolDefinition] = []
        for meta in self._registry.list_tools():
            if meta.name in self._allowlist and meta.read_only:
                # Omit customer_id from the LLM-facing schema so the model never
                # has to guess it; server-side context injects it and still
                # rejects any mismatched customer_id the model might supply.
                params = dict(meta.input_json_schema)
                if "properties" in params and isinstance(params["properties"], dict):
                    props = dict(params["properties"])
                    props.pop("customer_id", None)
                    params["properties"] = props
                if "required" in params and isinstance(params["required"], list):
                    params["required"] = [
                        r for r in params["required"] if r != "customer_id"
                    ]
                definitions.append(
                    LLMToolDefinition(
                        name=meta.name,
                        description=meta.description,
                        parameters=params,
                    )
                )
        return definitions

    @property
    def allowlisted_tool_names(self) -> list[str]:
        """Return the exact tool names exposed to the LLM."""
        return [tool.name for tool in self._tool_definitions]

    def _reject_untrusted(self) -> InvestigationAgentResult:
        return InvestigationAgentResult(
            customer_id=0,
            original_request="",
            status=AgentStatus.FAILED,
            investigation_summary="Investigation aborted: missing or unauthenticated customer context.",
            verified_facts=[],
            tools_invoked=[],
            evidence_references=[],
            customer_facing_response=(
                "We could not verify your customer session. Please sign in and try again."
            ),
            needs_escalation=True,
            error=AgentError(
                code=AgentErrorCode.MISSING_TRUSTED_CONTEXT,
                message="Authenticated TrustedCustomerContext is required.",
            ),
        )

    def _map_llm_error(
        self,
        exc: LLMProviderError,
        *,
        customer_id: int,
        original_request: str,
        verified_facts: list[str],
        tools_invoked: list[str],
        evidence_references: list[ToolInvocationAudit],
    ) -> InvestigationAgentResult:
        if isinstance(exc, (LLMProviderUnavailableError, LLMTimeoutError, LLMModelNotFoundError)):
            code = AgentErrorCode.PROVIDER_UNAVAILABLE
        elif isinstance(exc, LLMInvalidResponseError):
            code = AgentErrorCode.MODEL_RESPONSE_FAILURE
        else:
            code = AgentErrorCode.MODEL_RESPONSE_FAILURE

        logger.warning(
            "InvestigationAgent LLM failure (%s) for customer_id=%s.",
            exc.__class__.__name__,
            customer_id,
        )
        return InvestigationAgentResult(
            customer_id=customer_id,
            original_request=original_request,
            status=AgentStatus.FAILED,
            investigation_summary="Investigation failed due to an LLM runtime error.",
            verified_facts=verified_facts,
            tools_invoked=tools_invoked,
            evidence_references=evidence_references,
            customer_facing_response=(
                "We are temporarily unable to complete your request automatically. "
                "A support specialist will assist you shortly."
            ),
            needs_escalation=True,
            error=AgentError(
                code=code,
                message="The language model runtime could not complete the request.",
            ),
        )

    def _execute_tool_call(
        self,
        tc: LLMToolCall,
        *,
        round_number: int,
        context: TrustedCustomerContext,
        seen_calls: set[tuple[str, str]],
    ) -> tuple[str, ToolInvocationAudit | None, list[str], AgentError | None]:
        """Validate allowlist, customer identity, and deduplication before invoking registry."""
        # 1. Explicit allowlist and exact registry lookup
        if tc.name not in self._allowlist or not self._registry.has_tool(tc.name):
            audit = ToolInvocationAudit(
                round_number=round_number,
                tool_name=tc.name,
                arguments={},
                status=ToolStatus.INVALID_INPUT,
                summary=f"Rejected unallowlisted or unknown tool '{tc.name}'.",
                error_code=AgentErrorCode.UNKNOWN_TOOL.value,
            )
            tool_payload = json.dumps(
                {
                    "tool_name": tc.name,
                    "status": "rejected",
                    "error": f"Tool '{tc.name}' is not available.",
                }
            )
            err = AgentError(
                code=AgentErrorCode.UNKNOWN_TOOL,
                message=f"Tool '{tc.name}' is not allowlisted or registered.",
            )
            return tool_payload, audit, [], err

        # 2. Enforce customer identity: reject mismatched model-supplied customer_id
        if "customer_id" in tc.arguments:
            supplied_cid = tc.arguments["customer_id"]
            if isinstance(supplied_cid, bool) or supplied_cid != context.customer_id:
                audit = ToolInvocationAudit(
                    round_number=round_number,
                    tool_name=tc.name,
                    arguments={},
                    status=ToolStatus.ACCESS_DENIED,
                    summary="Rejected tool call with mismatched customer_id.",
                    error_code=AgentErrorCode.TOOL_VALIDATION_FAILURE.value,
                )
                tool_payload = json.dumps(
                    {
                        "tool_name": tc.name,
                        "status": "access_denied",
                        "error": "Requested customer_id does not match authenticated customer.",
                    }
                )
                err = AgentError(
                    code=AgentErrorCode.TOOL_VALIDATION_FAILURE,
                    message="Model supplied a mismatched customer_id.",
                )
                return tool_payload, audit, [], err

        # 3. Server-side injection of trusted customer_id
        safe_args: dict[str, Any] = {
            **tc.arguments,
            "customer_id": context.customer_id,
        }

        # 4. Prevent repeated identical tool calls in the same run
        dedup_key = (tc.name, json.dumps(safe_args, sort_keys=True, default=str))
        if dedup_key in seen_calls:
            tool_payload = json.dumps(
                {
                    "tool_name": tc.name,
                    "status": "duplicate_skipped",
                    "message": (
                        "This exact tool call was already executed in this investigation. "
                        "Use the previous result to answer the customer."
                    ),
                }
            )
            return tool_payload, None, [], None
        seen_calls.add(dedup_key)

        # 5. Invoke controlled ToolRegistry with TrustedCustomerContext
        result = self._registry.invoke(tc.name, safe_args, context=context)
        facts = _extract_verified_facts(tc.name, result)

        if result.status == ToolStatus.SUCCESS:
            summary = f"Succeeded ({len(facts)} verified fact(s))."
            err_code = None
            err = None
        else:
            err_code = result.error.code if result.error else result.status.value
            summary = f"Tool returned {result.status.value}: {err_code}."
            mapped_code = (
                AgentErrorCode.TOOL_VALIDATION_FAILURE
                if result.status == ToolStatus.INVALID_INPUT
                else AgentErrorCode.TOOL_EXECUTION_FAILURE
            )
            err = AgentError(
                code=mapped_code,
                message=result.error.message if result.error else "Tool execution failed.",
            )

        audit = ToolInvocationAudit(
            round_number=round_number,
            tool_name=tc.name,
            arguments=safe_args,
            status=result.status,
            summary=summary,
            error_code=err_code,
        )
        tool_payload = json.dumps(result.model_dump(mode="json"))
        return tool_payload, audit, facts, err

    async def run(
        self,
        request: InvestigationAgentRequest,
        *,
        context: TrustedCustomerContext | None,
    ) -> InvestigationAgentResult:
        """Execute a bounded, read-only customer investigation."""
        if (
            context is None
            or not isinstance(context, TrustedCustomerContext)
            or not context.is_authenticated
        ):
            result = self._reject_untrusted()
            return result.model_copy(
                update={"original_request": request.customer_request}
            )

        customer_id = context.customer_id
        messages: list[LLMMessage] = [
            LLMMessage(role=LLMMessageRole.SYSTEM, content=_SYSTEM_PROMPT),
            *request.conversation_history,
            LLMMessage(role=LLMMessageRole.USER, content=request.customer_request),
        ]

        gen_config = LLMGenerationConfig(
            temperature=self._config.temperature,
            max_tokens=self._config.max_tokens,
        )

        verified_facts: list[str] = []
        tools_invoked: list[str] = []
        evidence_references: list[ToolInvocationAudit] = []
        seen_calls: set[tuple[str, str]] = set()
        total_tool_calls = 0
        last_tool_error: AgentError | None = None

        for round_idx in range(1, self._config.max_rounds + 1):
            try:
                response = await self._llm.generate(
                    LLMRequest(
                        messages=messages,
                        config=gen_config,
                        tools=self._tool_definitions,
                    )
                )
            except LLMProviderError as exc:
                return self._map_llm_error(
                    exc,
                    customer_id=customer_id,
                    original_request=request.customer_request,
                    verified_facts=verified_facts,
                    tools_invoked=tools_invoked,
                    evidence_references=evidence_references,
                )

            if not response.tool_calls:
                final_text = response.content.strip()
                if not final_text:
                    return InvestigationAgentResult(
                        customer_id=customer_id,
                        original_request=request.customer_request,
                        status=AgentStatus.FAILED,
                        investigation_summary="Model returned an empty final response.",
                        verified_facts=verified_facts,
                        tools_invoked=tools_invoked,
                        evidence_references=evidence_references,
                        customer_facing_response=(
                            "We could not generate a complete response. "
                            "A support specialist will follow up shortly."
                        ),
                        needs_escalation=True,
                        error=AgentError(
                            code=AgentErrorCode.MODEL_RESPONSE_FAILURE,
                            message="Model returned an empty response.",
                        ),
                    )

                summary_text = (
                    f"Completed in {round_idx} round(s) using "
                    f"{len(evidence_references)} tool call(s)."
                )
                return InvestigationAgentResult(
                    customer_id=customer_id,
                    original_request=request.customer_request,
                    status=AgentStatus.COMPLETED,
                    investigation_summary=summary_text,
                    verified_facts=verified_facts,
                    tools_invoked=tools_invoked,
                    evidence_references=evidence_references,
                    customer_facing_response=final_text,
                    needs_escalation=False,
                    error=last_tool_error,
                )

            messages.append(
                LLMMessage(
                    role=LLMMessageRole.ASSISTANT,
                    content=response.content,
                    tool_calls=response.tool_calls,
                )
            )

            for tc in response.tool_calls:
                if total_tool_calls >= self._config.max_tool_calls:
                    return InvestigationAgentResult(
                        customer_id=customer_id,
                        original_request=request.customer_request,
                        status=AgentStatus.MAX_ROUNDS_REACHED,
                        investigation_summary=(
                            f"Stopped after reaching maximum tool call limit "
                            f"({self._config.max_tool_calls})."
                        ),
                        verified_facts=verified_facts,
                        tools_invoked=tools_invoked,
                        evidence_references=evidence_references,
                        customer_facing_response=(
                            "Your request requires additional review. "
                            "A support specialist will continue assisting you."
                        ),
                        needs_escalation=True,
                        error=AgentError(
                            code=AgentErrorCode.MAXIMUM_ROUNDS_REACHED,
                            message="Maximum tool calls per request exceeded.",
                        ),
                    )

                total_tool_calls += 1
                tool_payload, audit, facts, err = self._execute_tool_call(
                    tc,
                    round_number=round_idx,
                    context=context,
                    seen_calls=seen_calls,
                )
                if audit is not None:
                    evidence_references.append(audit)
                    if audit.tool_name not in tools_invoked:
                        tools_invoked.append(audit.tool_name)
                if facts:
                    verified_facts.extend(facts)
                if err is not None:
                    last_tool_error = err

                messages.append(
                    LLMMessage(
                        role=LLMMessageRole.TOOL,
                        tool_name=tc.name,
                        tool_call_id=tc.id,
                        content=tool_payload,
                    )
                )

        return InvestigationAgentResult(
            customer_id=customer_id,
            original_request=request.customer_request,
            status=AgentStatus.MAX_ROUNDS_REACHED,
            investigation_summary=(
                f"Stopped after reaching maximum rounds ({self._config.max_rounds})."
            ),
            verified_facts=verified_facts,
            tools_invoked=tools_invoked,
            evidence_references=evidence_references,
            customer_facing_response=(
                "We gathered initial details but could not finish the investigation "
                "within the automated step limit. A support specialist will assist you."
            ),
            needs_escalation=True,
            error=AgentError(
                code=AgentErrorCode.MAXIMUM_ROUNDS_REACHED,
                message="Maximum investigation rounds reached without final response.",
            ),
        )
