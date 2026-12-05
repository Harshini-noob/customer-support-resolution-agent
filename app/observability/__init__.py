"""ResolveAI observability package (correlation context, redaction, structured logging)."""

from app.observability.context import (
    CorrelationContext,
    correlation_scope,
    generate_trace_id,
    get_correlation_context,
    hash_customer_id,
    validate_trace_id,
)
from app.observability.logging import (
    JsonLogFormatter,
    configure_logging,
    log_event,
)
from app.observability.metrics import (
    ResolveAIMetrics,
    generate_metrics_exposition,
    get_metrics,
    reset_metrics_for_tests,
)
from app.observability.redaction import (
    format_safe_exception,
    redact_text,
    sanitize_log_attributes,
    sanitize_log_value,
)
from app.observability.tracing import (
    configure_tracing,
    get_current_traceparent,
    get_tracer,
    mark_span_error,
    parse_traceparent_to_link,
    reset_tracing_for_tests,
    sanitize_span_attributes,
    start_span,
)

__all__ = [
    "CorrelationContext",
    "JsonLogFormatter",
    "ResolveAIMetrics",
    "configure_logging",
    "configure_tracing",
    "correlation_scope",
    "format_safe_exception",
    "generate_metrics_exposition",
    "generate_trace_id",
    "get_correlation_context",
    "get_current_traceparent",
    "get_metrics",
    "get_tracer",
    "hash_customer_id",
    "log_event",
    "mark_span_error",
    "parse_traceparent_to_link",
    "redact_text",
    "reset_metrics_for_tests",
    "reset_tracing_for_tests",
    "sanitize_log_attributes",
    "sanitize_log_value",
    "sanitize_span_attributes",
    "start_span",
    "validate_trace_id",
]
