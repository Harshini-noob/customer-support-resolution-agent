from __future__ import annotations

import json
import logging
import re
from datetime import datetime
from time import perf_counter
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
from app.observability import log_event, start_span

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You are ResolveAI's read-only Customer Investigation Agent. "
    "Use only the provided read-only investigation tools to inspect the "
    "authenticated customer's profile, orders, order details, and support history. "
    "Never invent order statuses, delivery dates, payments, returns, or policies. "
    "Never guess or invent an order_id; if the customer does not provide an order_id, "
    "call get_customer_orders or investigate_customer without order_id first. "
    "Never promise refunds, approve returns, or claim any action has been executed. "
    "If a tool reports missing data or an error, clearly explain what is unavailable "
    "and ask clarifying questions if needed. Keep your final customer-facing response "
    "concise (1-3 sentences) based strictly on verified tool outputs."
)

_EXPLICIT_ORDER_ID_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\border\b\s*(?:#|id\s*[:=#]?\s*|number\s*[:=#]?\s*|no\.?\s*[:=#]?\s*)?(\d+)\b",
        re.IGNORECASE,
    ),
    re.compile(r"(?<!\w)#(\d+)\b"),
)


def _extract_text_order_ids(texts: list[str]) -> set[int]:
    """Extract explicit positive order IDs referenced in text."""
    order_ids: set[int] = set()
    for text in texts:
        for pattern in _EXPLICIT_ORDER_ID_PATTERNS:
            for match in pattern.finditer(text):
                oid = int(match.group(1))
                if oid > 0:
                    order_ids.add(oid)
    return order_ids


def _extract_customer_order_ids(request: InvestigationAgentRequest) -> set[int]:
    """Extract trusted target order_id if present, otherwise explicit IDs from customer text."""
    if request.order_id is not None:
        return {request.order_id}
    texts = [request.customer_request] + [
        msg.content
        for msg in request.conversation_history
        if msg.role == LLMMessageRole.USER and msg.content
    ]
    return _extract_text_order_ids(texts)


def _build_deterministic_summary(verified_facts: list[str], order_id: int) -> str:
    """Build a concise, strictly fact-grounded customer-facing summary."""
    cleaned = [fact.strip() for fact in verified_facts if fact and fact.strip()]
    if cleaned:
        return " ".join(cleaned)
    return f"Verified investigation facts for order #{order_id}."


def _build_compact_tool_payload(
    tool_name: str,
    result: ToolResult[Any],
    facts: list[str],
) -> str:
    """Serialize a compact, grounded tool summary for subsequent LLM rounds."""
    if result.status != ToolStatus.SUCCESS or result.data is None:
        return json.dumps(
            {
                "tool": tool_name,
                "status": result.status.value,
                "error": result.error.message if result.error else "Tool execution failed.",
            }
        )

    compact: dict[str, Any] = {
        "tool": tool_name,
        "status": "success",
        "verified_facts": facts,
    }
    payload = result.data.model_dump(mode="json")
    if tool_name == "get_customer_orders":
        order_ids = [
            o["order_id"]
            for o in payload.get("orders", [])[:5]
            if isinstance(o, dict) and isinstance(o.get("order_id"), int)
        ]
        if order_ids:
            compact["order_ids"] = order_ids
    elif tool_name == "get_order_details":
        items = [
            {
                "product_name": it.get("product_name"),
                "quantity": it.get("quantity"),
                "unit_price_minor": it.get("unit_price_minor"),
            }
            for it in payload.get("items", [])[:5]
            if isinstance(it, dict)
        ]
        if items:
            compact["items"] = items
    elif tool_name == "investigate_customer":
        target_order = payload.get("target_order")
        if isinstance(target_order, dict):
            items = [
                {
                    "product_name": it.get("product_name"),
                    "quantity": it.get("quantity"),
                    "unit_price_minor": it.get("unit_price_minor"),
                }
                for it in target_order.get("items", [])[:5]
                if isinstance(it, dict)
            ]
            if items:
                compact["target_order_items"] = items

    return json.dumps(compact)


def _collect_grounded_order_ids_from_result(
    tool_name: str, result: ToolResult[Any]
) -> set[int]:
    """Extract trusted order IDs returned by successful investigation tools."""
    if result.status != ToolStatus.SUCCESS or result.data is None:
        return set()
    payload = result.data.model_dump(mode="json")
    grounded: set[int] = set()
    if tool_name == "get_customer_orders":
        for order in payload.get("orders") or []:
            oid = order.get("order_id")
            if isinstance(oid, int) and oid > 0:
                grounded.add(oid)
    elif tool_name == "get_order_details":
        order = payload.get("order") or {}
        oid = order.get("order_id")
        if isinstance(oid, int) and oid > 0:
            grounded.add(oid)
    elif tool_name == "investigate_customer":
        for order in payload.get("recent_orders") or []:
            oid = order.get("order_id")
            if isinstance(oid, int) and oid > 0:
                grounded.add(oid)
        target_order = payload.get("target_order") or {}
        if isinstance(target_order, dict):
            order = target_order.get("order") or {}
            oid = order.get("order_id")
            if isinstance(oid, int) and oid > 0:
                grounded.add(oid)
    return grounded


def _parse_verified_delivery_timestamp(raw_value: Any) -> str | None:
    """Validate a tool-provided delivery_date timestamp without inferring or fabricating."""
    if isinstance(raw_value, datetime):
        return raw_value.isoformat()
    if not isinstance(raw_value, str):
        return None
    cleaned = raw_value.strip()
    if not cleaned:
        return None
    try:
        parsed = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed.isoformat()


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
            if str(order.get("status", "")).lower() == "delivered":
                delivered_iso = _parse_verified_delivery_timestamp(
                    order.get("delivery_date")
                )
                if delivered_iso is not None:
                    facts.append(
                        f"Order #{order['order_id']} delivered_at={delivered_iso}."
                    )
    elif tool_name == "get_order_details":
        order = payload["order"]
        facts.append(
            f"Order #{order['order_id']}: status={order['status']}, "
            f"delivered={order['is_delivered']}, "
            f"total_minor={order['total_amount_minor']} {order['currency']}."
        )
        if str(order.get("status", "")).lower() == "delivered":
            delivered_iso = _parse_verified_delivery_timestamp(
                order.get("delivery_date")
            )
            if delivered_iso is not None:
                facts.append(
                    f"Order #{order['order_id']} delivered_at={delivered_iso}."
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
        seen_delivery_orders: set[int] = set()
        if summary.get("has_target_order"):
            facts.append(
                f"Target Order #{summary['target_order_id']}: "
                f"status={summary['target_order_status']}, "
                f"payments={summary['payments_count']}, "
                f"returns={summary['returns_count']}."
            )
            target_order = payload.get("target_order") or {}
            t_order = target_order.get("order") if isinstance(target_order, dict) else None
            if isinstance(t_order, dict) and str(t_order.get("status", "")).lower() == "delivered":
                delivered_iso = _parse_verified_delivery_timestamp(
                    t_order.get("delivery_date")
                )
                if delivered_iso is not None:
                    facts.append(
                        f"Order #{t_order['order_id']} delivered_at={delivered_iso}."
                    )
                    seen_delivery_orders.add(t_order["order_id"])
        for order in payload.get("recent_orders", [])[:5]:
            oid = order.get("order_id")
            if (
                isinstance(oid, int)
                and oid not in seen_delivery_orders
                and str(order.get("status", "")).lower() == "delivered"
            ):
                delivered_iso = _parse_verified_delivery_timestamp(
                    order.get("delivery_date")
                )
                if delivered_iso is not None:
                    facts.append(f"Order #{oid} delivered_at={delivered_iso}.")
                    seen_delivery_orders.add(oid)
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

    def _recover_customer_orders(
        self,
        *,
        round_number: int,
        context: TrustedCustomerContext,
        seen_calls: set[tuple[str, str]],
        grounded_order_ids: set[int],
    ) -> tuple[list[int], ToolInvocationAudit | None, list[str], AgentError | None]:
        """Deterministically discover customer orders when an ungrounded order_id is proposed."""
        if not self._registry.has_tool("get_customer_orders"):
            return [], None, [], None
        safe_args: dict[str, Any] = {"customer_id": context.customer_id}
        dedup_key = ("get_customer_orders", json.dumps(safe_args, sort_keys=True, default=str))
        if dedup_key in seen_calls:
            return sorted(grounded_order_ids), None, [], None
        seen_calls.add(dedup_key)

        result = self._registry.invoke("get_customer_orders", safe_args, context=context)
        facts = _extract_verified_facts("get_customer_orders", result)
        discovered_ids = sorted(_collect_grounded_order_ids_from_result("get_customer_orders", result))
        grounded_order_ids.update(discovered_ids)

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
            tool_name="get_customer_orders",
            arguments=safe_args,
            status=result.status,
            summary=summary,
            error_code=err_code,
        )
        return discovered_ids, audit, facts, err

    def _execute_tool_call(
        self,
        tc: LLMToolCall,
        *,
        round_number: int,
        context: TrustedCustomerContext,
        seen_calls: set[tuple[str, str]],
        grounded_order_ids: set[int],
        target_order_id: int | None = None,
    ) -> tuple[str, ToolInvocationAudit | None, list[str], AgentError | None, bool]:
        """Validate allowlist, customer identity, grounded order_id, and deduplication."""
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
            return tool_payload, audit, [], err, True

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
                return tool_payload, audit, [], err, True

        # 3. Grounding check for order_id: never allow ungrounded/invented or substituted order IDs
        if tc.name in ("get_order_details", "investigate_customer") and tc.arguments.get("order_id") is not None:
            supplied_oid = tc.arguments["order_id"]
            if (
                isinstance(supplied_oid, bool)
                or not isinstance(supplied_oid, int)
                or supplied_oid <= 0
                or (target_order_id is not None and supplied_oid != target_order_id)
                or (target_order_id is None and supplied_oid not in grounded_order_ids)
            ):
                audit = ToolInvocationAudit(
                    round_number=round_number,
                    tool_name=tc.name,
                    arguments={},
                    status=ToolStatus.INVALID_INPUT,
                    summary=f"Rejected ungrounded or invalid order_id '{supplied_oid}'.",
                    error_code=AgentErrorCode.TOOL_VALIDATION_FAILURE.value,
                )
                tool_payload = json.dumps(
                    {
                        "tool_name": tc.name,
                        "status": "invalid_input",
                        "error": (
                            f"Order ID '{supplied_oid}' is not grounded in the customer's "
                            "request or verified tool outputs. Never guess an order_id."
                        ),
                    }
                )
                err = AgentError(
                    code=AgentErrorCode.TOOL_VALIDATION_FAILURE,
                    message=f"Rejected ungrounded or invalid order_id '{supplied_oid}'.",
                )
                return tool_payload, audit, [], err, True

        # 4. Server-side injection of trusted customer_id
        safe_args: dict[str, Any] = {
            **tc.arguments,
            "customer_id": context.customer_id,
        }

        # 5. Prevent repeated identical tool calls in the same run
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
            return tool_payload, None, [], None, False
        seen_calls.add(dedup_key)

        # 6. Invoke controlled ToolRegistry with TrustedCustomerContext
        result = self._registry.invoke(tc.name, safe_args, context=context)
        grounded_order_ids.update(_collect_grounded_order_ids_from_result(tc.name, result))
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
        tool_payload = _build_compact_tool_payload(tc.name, result, facts)
        return tool_payload, audit, facts, err, False

    def _check_fast_path_eligibility(
        self,
        request: InvestigationAgentRequest,
        context: TrustedCustomerContext,
    ) -> tuple[bool, str]:
        """Determine whether the guarded deterministic investigation fast path is safe."""
        if not self._config.deterministic_fast_path_enabled:
            return False, "fast_path_disabled"
        if not context.is_authenticated or context.customer_id <= 0:
            return False, "invalid_trusted_context"
        if request.order_id is None or request.order_id <= 0:
            return False, "missing_order_id"
        if request.conversation_history:
            return False, "non_empty_history"
        text_order_ids = _extract_text_order_ids([request.customer_request])
        if text_order_ids - {request.order_id}:
            return False, "ambiguous_order_reference"
        if "investigate_customer" not in self._allowlist or not self._registry.has_tool(
            "investigate_customer"
        ):
            return False, "tool_not_allowlisted"
        return True, "eligible"

    @staticmethod
    def _record_fast_path_telemetry(
        *,
        eligible: bool,
        used: bool,
        reason: str,
        llm_calls: int,
        tool_duration_ms: float,
        total_duration_ms: float,
    ) -> None:
        """Record sanitized fast-path observability attributes and structured log event."""
        attrs = {
            "investigation.fast_path.eligible": eligible,
            "investigation.fast_path.used": used,
            "investigation.fast_path.reason": reason,
            "investigation.llm_calls": llm_calls,
            "investigation.tool_duration_ms": tool_duration_ms,
            "investigation.total_duration_ms": total_duration_ms,
        }
        with start_span("investigation.fast_path", attributes=attrs):
            pass
        log_event(
            logger,
            logging.INFO if used or eligible else logging.DEBUG,
            "investigation.fast_path",
            "Evaluated deterministic investigation fast path.",
            attributes=attrs,
        )

    async def run(
        self,
        request: InvestigationAgentRequest,
        *,
        context: TrustedCustomerContext | None,
    ) -> InvestigationAgentResult:
        """Execute a bounded, read-only customer investigation."""
        t_start = perf_counter()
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
        user_content = request.customer_request
        if request.order_id is not None:
            user_content = (
                f"{request.customer_request}\n\n"
                f"Target Order ID: {request.order_id}. "
                "Investigate this order using read-only investigation tools "
                "(e.g. investigate_customer or get_order_details) for the authenticated customer."
            )
        messages: list[LLMMessage] = [
            LLMMessage(role=LLMMessageRole.SYSTEM, content=_SYSTEM_PROMPT),
            *request.conversation_history,
            LLMMessage(role=LLMMessageRole.USER, content=user_content),
        ]

        gen_config = LLMGenerationConfig(
            temperature=self._config.temperature,
            max_tokens=self._config.max_tokens,
            timeout_seconds=self._config.timeout_seconds,
            keep_alive=self._config.keep_alive,
        )

        verified_facts: list[str] = []
        tools_invoked: list[str] = []
        evidence_references: list[ToolInvocationAudit] = []
        seen_calls: set[tuple[str, str]] = set()
        grounded_order_ids = _extract_customer_order_ids(request)
        total_tool_calls = 0
        invalid_tool_calls = 0
        last_tool_error: AgentError | None = None

        fast_path_eligible, fast_path_reason = self._check_fast_path_eligibility(
            request, context
        )
        fast_path_tool_ms = 0.0
        if fast_path_eligible and request.order_id is not None:
            fast_tc = LLMToolCall(
                id="fast_path_investigate_customer",
                name="investigate_customer",
                arguments={"customer_id": customer_id, "order_id": request.order_id},
            )
            t_tool = perf_counter()
            tool_payload, audit, facts, tool_err, is_invalid = self._execute_tool_call(
                fast_tc,
                round_number=0,
                context=context,
                seen_calls=seen_calls,
                grounded_order_ids=grounded_order_ids,
                target_order_id=request.order_id,
            )
            fast_path_tool_ms = round((perf_counter() - t_tool) * 1000.0, 2)
            total_tool_calls += 1
            if audit is not None:
                evidence_references.append(audit)
                if audit.tool_name not in tools_invoked:
                    tools_invoked.append(audit.tool_name)
            for fact in facts:
                if fact not in verified_facts:
                    verified_facts.append(fact)

            valid_fast_path = (
                tool_err is None
                and not is_invalid
                and audit is not None
                and audit.status == ToolStatus.SUCCESS
                and bool(verified_facts)
            )
            if valid_fast_path:
                total_ms = round((perf_counter() - t_start) * 1000.0, 2)
                self._record_fast_path_telemetry(
                    eligible=True,
                    used=True,
                    reason="eligible",
                    llm_calls=0,
                    tool_duration_ms=fast_path_tool_ms,
                    total_duration_ms=total_ms,
                )
                return InvestigationAgentResult(
                    customer_id=customer_id,
                    original_request=request.customer_request,
                    status=AgentStatus.COMPLETED,
                    investigation_summary=(
                        "Completed via deterministic fast path in 0 LLM round(s) "
                        "using 1 tool call."
                    ),
                    verified_facts=verified_facts,
                    tools_invoked=tools_invoked,
                    evidence_references=evidence_references,
                    customer_facing_response=_build_deterministic_summary(
                        verified_facts, request.order_id
                    ),
                    needs_escalation=False,
                    error=None,
                )

            # Fail-closed fallback: preserve tool outcome and prevent duplicate execution.
            if tool_err is not None:
                last_tool_error = tool_err
            if is_invalid:
                invalid_tool_calls += 1
            fallback_reason = (
                "tool_execution_failed"
                if tool_err is not None or audit is None or audit.status != ToolStatus.SUCCESS
                else "empty_verified_facts"
            )
            messages.append(
                LLMMessage(
                    role=LLMMessageRole.ASSISTANT,
                    content="",
                    tool_calls=[fast_tc],
                )
            )
            messages.append(
                LLMMessage(
                    role=LLMMessageRole.TOOL,
                    tool_name=fast_tc.name,
                    tool_call_id=fast_tc.id,
                    content=tool_payload,
                )
            )
            self._record_fast_path_telemetry(
                eligible=True,
                used=False,
                reason=fallback_reason,
                llm_calls=0,
                tool_duration_ms=fast_path_tool_ms,
                total_duration_ms=round((perf_counter() - t_start) * 1000.0, 2),
            )
        else:
            self._record_fast_path_telemetry(
                eligible=False,
                used=False,
                reason=fast_path_reason,
                llm_calls=0,
                tool_duration_ms=0.0,
                total_duration_ms=round((perf_counter() - t_start) * 1000.0, 2),
            )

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

                if verified_facts and last_tool_error is None:
                    final_status = AgentStatus.COMPLETED
                    needs_escalation = False
                    summary_text = (
                        f"Completed in {round_idx} round(s) using "
                        f"{len(evidence_references)} tool call(s)."
                    )
                elif verified_facts and last_tool_error is not None:
                    final_status = AgentStatus.PARTIAL
                    needs_escalation = True
                    summary_text = (
                        f"Partially completed in {round_idx} round(s) with "
                        f"{len(verified_facts)} verified fact(s) and a tool error."
                    )
                elif last_tool_error is not None:
                    final_status = AgentStatus.FAILED
                    needs_escalation = True
                    summary_text = (
                        f"Investigation failed after {len(evidence_references)} tool call(s) "
                        "with zero verified facts."
                    )
                else:
                    final_status = AgentStatus.NEEDS_CLARIFICATION
                    needs_escalation = False
                    summary_text = (
                        f"Clarification required after {round_idx} round(s) with "
                        "no verified facts."
                    )

                return InvestigationAgentResult(
                    customer_id=customer_id,
                    original_request=request.customer_request,
                    status=final_status,
                    investigation_summary=summary_text,
                    verified_facts=verified_facts,
                    tools_invoked=tools_invoked,
                    evidence_references=evidence_references,
                    customer_facing_response=final_text,
                    needs_escalation=needs_escalation,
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
                tool_payload, audit, facts, err, is_invalid = self._execute_tool_call(
                    tc,
                    round_number=round_idx,
                    context=context,
                    seen_calls=seen_calls,
                    grounded_order_ids=grounded_order_ids,
                    target_order_id=request.order_id,
                )
                if audit is not None:
                    evidence_references.append(audit)
                    if audit.tool_name not in tools_invoked:
                        tools_invoked.append(audit.tool_name)
                if facts:
                    verified_facts.extend(facts)
                if err is not None:
                    last_tool_error = err

                if is_invalid:
                    invalid_tool_calls += 1
                    if (
                        tc.name in ("get_order_details", "investigate_customer")
                        and tc.arguments.get("order_id") is not None
                        and total_tool_calls < self._config.max_tool_calls
                    ):
                        total_tool_calls += 1
                        discovered_ids, rec_audit, rec_facts, rec_err = (
                            self._recover_customer_orders(
                                round_number=round_idx,
                                context=context,
                                seen_calls=seen_calls,
                                grounded_order_ids=grounded_order_ids,
                            )
                        )
                        if rec_audit is not None:
                            evidence_references.append(rec_audit)
                            if rec_audit.tool_name not in tools_invoked:
                                tools_invoked.append(rec_audit.tool_name)
                        if rec_facts:
                            verified_facts.extend(rec_facts)
                        if rec_err is not None:
                            last_tool_error = rec_err
                            tool_payload = json.dumps(
                                {
                                    "tool_name": tc.name,
                                    "status": "recovery_failed",
                                    "error": rec_err.message,
                                }
                            )
                        elif len(discovered_ids) == 1:
                            last_tool_error = None
                            tool_payload = json.dumps(
                                {
                                    "tool_name": tc.name,
                                    "status": "invalid_input_recovered",
                                    "discovered_order_ids": discovered_ids,
                                    "message": (
                                        f"Rejected ungrounded order_id. Discovered 1 order for "
                                        f"customer: order_id={discovered_ids[0]}. Call "
                                        f"get_order_details(order_id={discovered_ids[0]}) to inspect it."
                                    ),
                                }
                            )
                        elif len(discovered_ids) > 1:
                            last_tool_error = None
                            tool_payload = json.dumps(
                                {
                                    "tool_name": tc.name,
                                    "status": "clarification_required",
                                    "discovered_order_ids": discovered_ids,
                                    "message": (
                                        f"Rejected ungrounded order_id. Multiple customer orders "
                                        f"found ({discovered_ids}). Ask the customer which order "
                                        "they mean instead of guessing."
                                    ),
                                }
                            )
                        else:
                            last_tool_error = None
                            tool_payload = json.dumps(
                                {
                                    "tool_name": tc.name,
                                    "status": "no_orders_found",
                                    "discovered_order_ids": [],
                                    "message": "Rejected ungrounded order_id. Customer has no orders.",
                                }
                            )

                    if invalid_tool_calls >= self._config.max_invalid_tool_calls:
                        return InvestigationAgentResult(
                            customer_id=customer_id,
                            original_request=request.customer_request,
                            status=AgentStatus.FAILED,
                            investigation_summary=(
                                f"Stopped after {invalid_tool_calls} invalid or ungrounded "
                                "tool call(s)."
                            ),
                            verified_facts=verified_facts,
                            tools_invoked=tools_invoked,
                            evidence_references=evidence_references,
                            customer_facing_response=(
                                "We could not safely verify the requested order details. "
                                "A support specialist will assist you shortly."
                            ),
                            needs_escalation=True,
                            error=AgentError(
                                code=AgentErrorCode.TOOL_VALIDATION_FAILURE,
                                message="Stopped after repeated invalid or ungrounded tool arguments.",
                            ),
                        )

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
