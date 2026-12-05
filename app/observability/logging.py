"""Structured JSON logging formatter and configuration."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from app.core.config import settings
from app.observability.context import get_correlation_context
from app.observability.redaction import (
    format_safe_exception,
    redact_text,
    sanitize_log_attributes,
)


class JsonLogFormatter(logging.Formatter):
    """Formats Python log records as single-line, privacy-safe JSON."""

    def format(self, record: logging.LogRecord) -> str:
        ctx = get_correlation_context()
        exc_obj = record.exc_info[1] if record.exc_info and len(record.exc_info) >= 2 else None
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "severity": record.levelname,
            "logger": record.name,
            "event": getattr(record, "event_name", None) or record.name,
            "message": redact_text(record.getMessage()),
            "trace_id": getattr(record, "trace_id", None) or ctx.trace_id,
            "span_id": getattr(record, "span_id", None) or ctx.span_id,
            "workflow_id": getattr(record, "workflow_id", None) or ctx.workflow_id,
            "customer_ref": getattr(record, "customer_ref", None) or ctx.customer_ref,
            "attributes": sanitize_log_attributes(getattr(record, "attributes", None)),
            "exception": format_safe_exception(exc_obj),
        }
        return json.dumps(payload, separators=(",", ":"), default=str)


def configure_logging(log_level: str | None = None) -> None:
    """Configure application logging with JsonLogFormatter idempotently."""
    resolved_level_name = (log_level or settings.LOG_LEVEL).upper()
    resolved_level = getattr(logging, resolved_level_name, logging.INFO)

    app_logger = logging.getLogger("app")
    app_logger.setLevel(resolved_level)

    if not any(isinstance(getattr(h, "formatter", None), JsonLogFormatter) for h in app_logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(JsonLogFormatter())
        app_logger.addHandler(handler)


def log_event(
    logger: logging.Logger,
    level: int,
    event_name: str,
    message: str,
    *,
    attributes: Mapping[str, Any] | None = None,
    exc_info: Any = None,
) -> None:
    """Emit a structured JSON log record with sanitized attributes."""
    logger.log(
        level,
        message,
        exc_info=exc_info,
        extra={
            "event_name": event_name,
            "attributes": dict(attributes) if attributes else {},
        },
    )
