"""Provider-neutral OpenTelemetry distributed tracing for ResolveAI."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter
from opentelemetry.trace import Link, NoOpTracerProvider, Span, SpanContext, Status, StatusCode, TraceFlags

from app.core.config import settings
from app.observability.context import correlation_scope
from app.observability.redaction import redact_text, sanitize_log_value

logger = logging.getLogger(__name__)

_TRACEPARENT_RE = re.compile(r"^00-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})$")

_SENSITIVE_SPAN_KEYS: frozenset[str] = frozenset(
    {
        "customer_request",
        "prompt",
        "messages",
        "raw_content",
        "response_content",
        "email",
        "phone",
        "password",
        "secret",
        "token",
        "api_key",
        "payment_reference",
        "provider_reference",
        "idempotency_key",
        "card_number",
        "cvv",
        "database_url",
    }
)

_PROVIDER: TracerProvider | NoOpTracerProvider | None = None


def _build_otlp_exporter(endpoint: str, protocol: str) -> SpanExporter | None:
    """Optionally load OTLP exporter if installed; never fail if absent."""
    try:
        if protocol == "grpc":
            from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (  # type: ignore[import-not-found]
                OTLPSpanExporter,
            )
        else:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (  # type: ignore[import-not-found]
                OTLPSpanExporter,
            )
        return OTLPSpanExporter(endpoint=endpoint)
    except ImportError:
        logger.warning(
            "OTLP exporter package is not installed; continuing without OTLP export."
        )
        return None


def configure_tracing(
    *,
    enabled: bool | None = None,
    service_name: str | None = None,
    exporter: SpanExporter | None = None,
    otlp_endpoint: str | None = None,
    otlp_protocol: str | None = None,
) -> TracerProvider | NoOpTracerProvider:
    """Configure OpenTelemetry tracing idempotently without requiring external backends."""
    global _PROVIDER
    is_enabled = settings.TRACING_ENABLED if enabled is None else enabled
    if not is_enabled and exporter is None:
        _PROVIDER = NoOpTracerProvider()
        return _PROVIDER

    resolved_name = (service_name or settings.TRACING_SERVICE_NAME).strip() or "resolveai"
    provider = TracerProvider(resource=Resource.create({"service.name": resolved_name}))

    if exporter is not None:
        provider.add_span_processor(SimpleSpanProcessor(exporter))
    else:
        endpoint = otlp_endpoint if otlp_endpoint is not None else settings.OTEL_EXPORTER_OTLP_ENDPOINT
        protocol = otlp_protocol or settings.OTEL_EXPORTER_OTLP_PROTOCOL
        if endpoint:
            otlp = _build_otlp_exporter(endpoint, protocol)
            if otlp is not None:
                provider.add_span_processor(BatchSpanProcessor(otlp))

    _PROVIDER = provider
    return provider


def reset_tracing_for_tests() -> None:
    """Reset the active TracerProvider for isolated unit tests."""
    global _PROVIDER
    if isinstance(_PROVIDER, TracerProvider):
        _PROVIDER.shutdown()
    _PROVIDER = None


def get_tracer(name: str = "resolveai") -> trace.Tracer:
    """Return a Tracer from the configured provider (or NoOpTracer when disabled)."""
    global _PROVIDER
    if _PROVIDER is None:
        configure_tracing()
    assert _PROVIDER is not None
    return _PROVIDER.get_tracer(name)


def sanitize_span_attributes(attributes: Mapping[str, Any] | None) -> dict[str, Any]:
    """Filter and redact span attributes to OTel-compatible primitive types."""
    if not attributes:
        return {}
    clean: dict[str, Any] = {}
    for k, v in attributes.items():
        key = str(k)
        if key.lower() in _SENSITIVE_SPAN_KEYS:
            continue
        if v is None:
            continue
        if isinstance(v, (bool, int, float)):
            clean[key] = v
        elif isinstance(v, str):
            clean[key] = redact_text(v, max_length=256)
        elif isinstance(v, (list, tuple)):
            primitives = [
                redact_text(item, max_length=128) if isinstance(item, str) else item
                for item in v[:20]
                if isinstance(item, (str, bool, int, float))
            ]
            if primitives:
                clean[key] = primitives
        else:
            sanitized = sanitize_log_value(v, key=key)
            if isinstance(sanitized, (str, bool, int, float)):
                clean[key] = sanitized
    return clean


def mark_span_error(
    span: Span,
    *,
    code: str,
    message: str,
    error_type: str | None = None,
) -> None:
    """Set OTel ERROR status and safe redacted error attributes on a span."""
    safe_msg = redact_text(message, max_length=200)
    span.set_status(Status(StatusCode.ERROR, safe_msg))
    span.set_attribute("error.code", code)
    if error_type:
        span.set_attribute("error.type", error_type)


def get_current_traceparent() -> str | None:
    """Return a W3C traceparent string for the active span if valid."""
    span = trace.get_current_span()
    ctx = span.get_span_context()
    if ctx is None or not ctx.is_valid:
        return None
    return f"00-{ctx.trace_id:032x}-{ctx.span_id:016x}-01"


def parse_traceparent_to_link(traceparent: str | None) -> Link | None:
    """Parse a persisted W3C traceparent into an OTel Span Link safely."""
    if not isinstance(traceparent, str):
        return None
    match = _TRACEPARENT_RE.fullmatch(traceparent.strip().lower())
    if not match:
        return None
    trace_id_int = int(match.group(1), 16)
    span_id_int = int(match.group(2), 16)
    if trace_id_int == 0 or span_id_int == 0:
        return None
    span_ctx = SpanContext(
        trace_id=trace_id_int,
        span_id=span_id_int,
        is_remote=True,
        trace_flags=TraceFlags(0x01),
    )
    return Link(span_ctx)


@contextmanager
def start_span(
    name: str,
    *,
    attributes: Mapping[str, Any] | None = None,
    links: Sequence[Link] | None = None,
    tracer_name: str = "resolveai",
) -> Iterator[Span]:
    """Start a traced span, sync correlation context, and record safe error status."""
    tracer = get_tracer(tracer_name)
    safe_attrs = sanitize_span_attributes(attributes)
    with tracer.start_as_current_span(
        name,
        attributes=safe_attrs,
        links=list(links) if links else None,
    ) as span:
        ctx = span.get_span_context()
        if ctx is not None and ctx.is_valid:
            with correlation_scope(
                trace_id=f"{ctx.trace_id:032x}",
                span_id=f"{ctx.span_id:016x}",
            ):
                try:
                    yield span
                except Exception as exc:
                    mark_span_error(
                        span,
                        code=getattr(exc, "error_code", exc.__class__.__name__),
                        message=str(exc),
                        error_type=exc.__class__.__name__,
                    )
                    raise
        else:
            try:
                yield span
            except Exception as exc:
                mark_span_error(
                    span,
                    code=getattr(exc, "error_code", exc.__class__.__name__),
                    message=str(exc),
                    error_type=exc.__class__.__name__,
                )
                raise
