"""Privacy-safe correlation context propagation using Python contextvars."""

from __future__ import annotations

import hashlib
import re
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

_TRACE_ID: ContextVar[str | None] = ContextVar("resolveai_trace_id", default=None)
_SPAN_ID: ContextVar[str | None] = ContextVar("resolveai_span_id", default=None)
_WORKFLOW_ID: ContextVar[str | None] = ContextVar("resolveai_workflow_id", default=None)
_CUSTOMER_REF: ContextVar[str | None] = ContextVar("resolveai_customer_ref", default=None)

_VALID_CORRELATION_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


@dataclass(frozen=True, slots=True)
class CorrelationContext:
    """Immutable snapshot of the active request/workflow correlation context."""

    trace_id: str | None = None
    span_id: str | None = None
    workflow_id: str | None = None
    customer_ref: str | None = None


def generate_trace_id() -> str:
    """Generate a new 32-hex-character trace identifier."""
    return uuid.uuid4().hex


def validate_trace_id(value: str | None) -> str | None:
    """Validate an incoming caller-supplied correlation ID against a strict allowlist."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned or not _VALID_CORRELATION_RE.fullmatch(cleaned):
        return None
    return cleaned


def hash_customer_id(customer_id: int | None) -> str | None:
    """Return a deterministic, privacy-safe pseudonymized customer reference."""
    if customer_id is None or isinstance(customer_id, bool) or not isinstance(customer_id, int):
        return None
    if customer_id <= 0:
        return None
    digest = hashlib.sha256(f"resolveai-customer:{customer_id}".encode("utf-8")).hexdigest()[:12]
    return f"cust_{digest}"


def get_correlation_context() -> CorrelationContext:
    """Return the active CorrelationContext for the current async/thread task."""
    return CorrelationContext(
        trace_id=_TRACE_ID.get(),
        span_id=_SPAN_ID.get(),
        workflow_id=_WORKFLOW_ID.get(),
        customer_ref=_CUSTOMER_REF.get(),
    )


@contextmanager
def correlation_scope(
    *,
    trace_id: str | None = None,
    span_id: str | None = None,
    workflow_id: str | None = None,
    customer_id: int | None = None,
    customer_ref: str | None = None,
    generate_if_missing: bool = False,
) -> Iterator[CorrelationContext]:
    """Bind correlation identifiers for the duration of a block and reset on exit."""
    resolved_trace = validate_trace_id(trace_id) if trace_id is not None else _TRACE_ID.get()
    if resolved_trace is None and generate_if_missing:
        resolved_trace = generate_trace_id()

    resolved_span = span_id if span_id is not None else _SPAN_ID.get()
    resolved_workflow = (
        workflow_id.strip()
        if isinstance(workflow_id, str) and workflow_id.strip()
        else _WORKFLOW_ID.get()
    )
    resolved_cust = (
        customer_ref
        if customer_ref is not None
        else (hash_customer_id(customer_id) if customer_id is not None else _CUSTOMER_REF.get())
    )

    t_trace = _TRACE_ID.set(resolved_trace)
    t_span = _SPAN_ID.set(resolved_span)
    t_wf = _WORKFLOW_ID.set(resolved_workflow)
    t_cust = _CUSTOMER_REF.set(resolved_cust)
    try:
        yield CorrelationContext(
            trace_id=resolved_trace,
            span_id=resolved_span,
            workflow_id=resolved_workflow,
            customer_ref=resolved_cust,
        )
    finally:
        _TRACE_ID.reset(t_trace)
        _SPAN_ID.reset(t_span)
        _WORKFLOW_ID.reset(t_wf)
        _CUSTOMER_REF.reset(t_cust)
