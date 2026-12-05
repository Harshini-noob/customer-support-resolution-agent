"""Centralized PII, credential, payment, and prompt redaction utilities."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?){2}\d{4}\b")
_BEARER_RE = re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]+\b", re.IGNORECASE)
_SK_KEY_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b")
_DB_URL_RE = re.compile(
    r"\b(?:postgres(?:ql)?|mysql|sqlite|redis|amqp)://[^:\s]+:[^@\s]+@[^\s]+",
    re.IGNORECASE,
)
_KV_SECRET_RE = re.compile(
    r"(?i)\b(password|passwd|pwd|secret|api_key|apikey|token|access_token|auth_token)\s*[:=]\s*(['\"]?)([^\s,'\";]+)\2"
)
_CARD_PAN_RE = re.compile(r"\b(?:\d[ -]?){13,19}\b")

_SENSITIVE_KEYS: frozenset[str] = frozenset(
    {
        "password",
        "passwd",
        "pwd",
        "secret",
        "api_key",
        "apikey",
        "token",
        "access_token",
        "auth_token",
        "authorization",
        "cookie",
        "database_url",
        "postgres_password",
        "llm_api_key",
        "embedding_api_key",
        "email",
        "phone",
        "phone_number",
        "address",
        "shipping_address",
        "prompt",
        "messages",
        "customer_request",
        "raw_content",
        "response_content",
        "card_number",
        "cvv",
        "iban",
        "payment_reference",
        "provider_reference",
        "idempotency_key",
    }
)


def redact_text(value: str, *, max_length: int = 500) -> str:
    """Redact PII, credentials, tokens, and card-like numbers from free-form text."""
    if not isinstance(value, str):
        return "[REDACTED_NON_STR]"
    redacted = _DB_URL_RE.sub("[REDACTED_DB_URL]", value)
    redacted = _BEARER_RE.sub("Bearer [REDACTED_SECRET]", redacted)
    redacted = _SK_KEY_RE.sub("[REDACTED_SECRET]", redacted)
    redacted = _KV_SECRET_RE.sub(lambda m: f"{m.group(1)}=[REDACTED_SECRET]", redacted)
    redacted = _EMAIL_RE.sub("[REDACTED_EMAIL]", redacted)
    redacted = _PHONE_RE.sub("[REDACTED_PHONE]", redacted)
    redacted = _CARD_PAN_RE.sub("[REDACTED_PAYMENT]", redacted)
    if len(redacted) > max_length:
        return redacted[:max_length] + "..."
    return redacted


def sanitize_log_value(value: Any, *, key: str | None = None) -> Any:
    """Sanitize a scalar or shallow collection for safe structured JSON logging."""
    if key is not None and key.strip().lower() in _SENSITIVE_KEYS:
        return "[REDACTED]"
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, Mapping):
        return sanitize_log_attributes(value)
    if isinstance(value, (list, tuple, set)):
        return [sanitize_log_value(item) for item in list(value)[:25]]
    return redact_text(str(value))


def sanitize_log_attributes(attributes: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return a sanitized dictionary of structured log attributes."""
    if not attributes:
        return {}
    clean: dict[str, Any] = {}
    for k, v in attributes.items():
        key_str = str(k)
        clean[key_str] = sanitize_log_value(v, key=key_str)
    return clean


def format_safe_exception(exc: BaseException | None) -> dict[str, str] | None:
    """Return a redacted exception summary without raw stack traces or credentials."""
    if exc is None:
        return None
    return {
        "type": exc.__class__.__name__,
        "message": redact_text(str(exc), max_length=300),
    }
