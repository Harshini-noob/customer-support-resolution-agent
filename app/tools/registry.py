from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from pydantic import BaseModel, ValidationError as PydanticValidationError

from app.observability import get_metrics, log_event, mark_span_error, start_span
from app.tools.context import TrustedCustomerContext
from app.tools.schemas import (
    ToolError,
    ToolMetadata,
    ToolResult,
    ToolStatus,
)

logger = logging.getLogger(__name__)


class UnknownToolError(KeyError):
    """Raised when looking up a tool name that is not explicitly registered."""

    def __init__(self, tool_name: str) -> None:
        self.tool_name = tool_name
        super().__init__(f"Tool '{tool_name}' is not registered.")


@dataclass(frozen=True)
class ToolDefinition:
    """Explicit registration record for a validated, read-only or controlled tool."""

    name: str
    description: str
    input_schema: type[BaseModel]
    output_schema: type[BaseModel]
    handler: Callable[[BaseModel], ToolResult[Any]]
    read_only: bool = True
    requires_customer_context: bool = True

    def to_metadata(self) -> ToolMetadata:
        """Return serializable metadata and JSON schemas for this tool."""
        return ToolMetadata(
            name=self.name,
            description=self.description,
            input_json_schema=self.input_schema.model_json_schema(),
            output_json_schema=self.output_schema.model_json_schema(),
            read_only=self.read_only,
            requires_customer_context=self.requires_customer_context,
        )


def _format_validation_error(exc: PydanticValidationError) -> str:
    """Format Pydantic validation errors into a concise, safe message."""
    parts: list[str] = []
    for err in exc.errors(include_url=False):
        loc = ".".join(str(segment) for segment in err.get("loc", ())) or "input"
        msg = err.get("msg", "Invalid value")
        parts.append(f"{loc}: {msg}")
    return "; ".join(parts) if parts else "Invalid tool arguments."


class ToolRegistry:
    """Deterministic registry for explicitly registered ResolveAI tools."""

    def __init__(self, *, require_trusted_context: bool = True) -> None:
        self._tools: dict[str, ToolDefinition] = {}
        self._require_trusted_context = require_trusted_context

    @property
    def require_trusted_context(self) -> bool:
        """Whether invocations require an explicit TrustedCustomerContext."""
        return self._require_trusted_context

    def register(self, definition: ToolDefinition) -> None:
        """Register a tool definition by exact unique name."""
        name = definition.name.strip()
        if not name or name != definition.name:
            raise ValueError("Tool name must be a non-empty string without leading/trailing whitespace.")
        if name in self._tools:
            raise ValueError(f"Tool '{name}' is already registered.")
        self._tools[name] = definition

    def has_tool(self, name: str) -> bool:
        """Return True if an exact tool name is registered."""
        return isinstance(name, str) and name in self._tools

    def get_tool(self, name: str) -> ToolDefinition:
        """Look up a registered tool by exact name, or raise UnknownToolError."""
        if not isinstance(name, str) or name not in self._tools:
            raise UnknownToolError(str(name))
        return self._tools[name]

    def list_tools(self) -> list[ToolMetadata]:
        """Return metadata for all registered tools in deterministic registration order."""
        return [tool.to_metadata() for tool in self._tools.values()]

    def get_input_schema(self, name: str) -> dict[str, Any]:
        """Return the JSON schema for a registered tool's input model."""
        return self.get_tool(name).input_schema.model_json_schema()

    def invoke(
        self,
        name: str,
        arguments: Mapping[str, Any] | BaseModel | None = None,
        *,
        context: TrustedCustomerContext | None = None,
    ) -> ToolResult[Any]:
        """Validate tool name, arguments, and customer context, then invoke the tool."""
        if not isinstance(name, str) or name not in self._tools:
            return ToolResult(
                tool_name=str(name),
                status=ToolStatus.INVALID_INPUT,
                error=ToolError(
                    code="unknown_tool",
                    message=f"Tool '{name}' is not registered.",
                ),
            )

        definition = self._tools[name]

        if arguments is None:
            raw_args: Mapping[str, Any] = {}
        elif isinstance(arguments, BaseModel):
            raw_args = arguments.model_dump()
        elif isinstance(arguments, Mapping):
            raw_args = arguments
        else:
            return ToolResult(
                tool_name=name,
                status=ToolStatus.INVALID_INPUT,
                error=ToolError(
                    code="invalid_input",
                    message="Tool arguments must be a mapping or Pydantic model.",
                ),
            )

        try:
            parsed_input = definition.input_schema.model_validate(raw_args)
        except PydanticValidationError as exc:
            return ToolResult(
                tool_name=name,
                status=ToolStatus.INVALID_INPUT,
                error=ToolError(
                    code="invalid_input",
                    message=_format_validation_error(exc),
                ),
            )

        requires_ctx = (
            self._require_trusted_context and definition.requires_customer_context
        )
        if requires_ctx and context is None:
            return ToolResult(
                tool_name=name,
                status=ToolStatus.ACCESS_DENIED,
                error=ToolError(
                    code="access_denied",
                    message="Authenticated customer context is required.",
                ),
            )

        if context is not None:
            if not isinstance(context, TrustedCustomerContext) or not context.is_authenticated:
                return ToolResult(
                    tool_name=name,
                    status=ToolStatus.ACCESS_DENIED,
                    error=ToolError(
                        code="access_denied",
                        message="Customer context is not authenticated.",
                    ),
                )
            requested_customer_id = getattr(parsed_input, "customer_id", None)
            if (
                requested_customer_id is not None
                and requested_customer_id != context.customer_id
            ):
                return ToolResult(
                    tool_name=name,
                    status=ToolStatus.ACCESS_DENIED,
                    error=ToolError(
                        code="access_denied",
                        message="Access denied for the requested customer_id.",
                    ),
                )

        start = perf_counter()
        with start_span(
            "tool.invoke",
            attributes={
                "tool.name": name,
                "tool.read_only": definition.read_only,
            },
        ) as tool_span:
            try:
                result = definition.handler(parsed_input)
            except Exception as exc:
                elapsed_s = perf_counter() - start
                duration_ms = round(elapsed_s * 1000.0, 2)
                get_metrics().record_tool_call(
                    tool=name,
                    status=ToolStatus.INTERNAL_ERROR.value,
                    duration_seconds=elapsed_s,
                    error_category="internal_error",
                )
                tool_span.set_attribute("tool.status", ToolStatus.INTERNAL_ERROR.value)
                tool_span.set_attribute("tool.duration_ms", duration_ms)
                mark_span_error(
                    tool_span,
                    code="internal_error",
                    message="Unhandled tool handler exception.",
                    error_type=exc.__class__.__name__,
                )
                logger.error(
                    "Unhandled error in tool '%s' (%s).",
                    name,
                    exc.__class__.__name__,
                )
                log_event(
                    logger,
                    logging.ERROR,
                    "tool.failed",
                    f"Tool '{name}' raised an unhandled exception.",
                    attributes={
                        "tool_name": name,
                        "status": ToolStatus.INTERNAL_ERROR.value,
                        "error_code": "internal_error",
                        "duration_ms": duration_ms,
                    },
                    exc_info=exc,
                )
                return ToolResult(
                    tool_name=name,
                    status=ToolStatus.INTERNAL_ERROR,
                    error=ToolError(
                        code="internal_error",
                        message="An internal service error occurred while executing the tool.",
                    ),
                )

            elapsed_s = perf_counter() - start
            duration_ms = round(elapsed_s * 1000.0, 2)
            get_metrics().record_tool_call(
                tool=name,
                status=result.status.value,
                duration_seconds=elapsed_s,
                error_category=(
                    result.error.code
                    if result.status != ToolStatus.SUCCESS and result.error is not None
                    else None
                ),
            )
            tool_span.set_attribute("tool.status", result.status.value)
            tool_span.set_attribute("tool.duration_ms", duration_ms)
            if result.status == ToolStatus.SUCCESS:
                log_event(
                    logger,
                    logging.INFO,
                    "tool.invoked",
                    f"Tool '{name}' succeeded.",
                    attributes={
                        "tool_name": name,
                        "status": result.status.value,
                        "duration_ms": duration_ms,
                    },
                )
            else:
                err_code = result.error.code if result.error else "tool_error"
                mark_span_error(
                    tool_span,
                    code=err_code,
                    message=f"Tool '{name}' returned '{result.status.value}'.",
                )
                log_event(
                    logger,
                    logging.WARNING,
                    "tool.failed",
                    f"Tool '{name}' returned non-success status.",
                    attributes={
                        "tool_name": name,
                        "status": result.status.value,
                        "error_code": result.error.code if result.error else None,
                        "duration_ms": duration_ms,
                    },
                )
            return result
