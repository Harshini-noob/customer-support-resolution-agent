from __future__ import annotations

import json
import logging

from app.observability import (
    JsonLogFormatter,
    correlation_scope,
    format_safe_exception,
    log_event,
    redact_text,
    sanitize_log_attributes,
)


def test_json_formatter_outputs_required_fields() -> None:
    formatter = JsonLogFormatter()
    logger = logging.getLogger("app.test.structured")

    with correlation_scope(
        trace_id="trace_12345678",
        span_id="span_abcd1234",
        workflow_id="wf_001",
        customer_id=42,
    ):
        record = logger.makeRecord(
            name=logger.name,
            level=logging.INFO,
            fn=__file__,
            lno=10,
            msg="Workflow started cleanly.",
            args=(),
            exc_info=None,
            extra={
                "event_name": "workflow.started",
                "attributes": {"resumed": False, "attempt": 1},
            },
        )
        raw = formatter.format(record)

    parsed = json.loads(raw)
    assert parsed["timestamp"].endswith("+00:00")
    assert parsed["severity"] == "INFO"
    assert parsed["logger"] == "app.test.structured"
    assert parsed["event"] == "workflow.started"
    assert parsed["message"] == "Workflow started cleanly."
    assert parsed["trace_id"] == "trace_12345678"
    assert parsed["span_id"] == "span_abcd1234"
    assert parsed["workflow_id"] == "wf_001"
    assert parsed["customer_ref"].startswith("cust_")
    assert "42" not in parsed["customer_ref"]
    assert parsed["attributes"] == {"resumed": False, "attempt": 1}
    assert parsed["exception"] is None


def test_pii_secret_and_payment_redaction() -> None:
    raw = (
        "Contact user@example.com or +1-555-234-5678; "
        "auth=Bearer secret_tok_123 sk-testapikey1234567890 "
        "postgres://admin:supersecret@db.local:5432/resolveai "
        "password=my_db_pass card 4111111111111111"
    )
    redacted = redact_text(raw)
    assert "user@example.com" not in redacted
    assert "555-234-5678" not in redacted
    assert "secret_tok_123" not in redacted
    assert "sk-testapikey1234567890" not in redacted
    assert "supersecret" not in redacted
    assert "my_db_pass" not in redacted
    assert "4111111111111111" not in redacted
    assert "[REDACTED_EMAIL]" in redacted
    assert "[REDACTED_PHONE]" in redacted
    assert "[REDACTED_SECRET]" in redacted
    assert "[REDACTED_DB_URL]" in redacted
    assert "[REDACTED_PAYMENT]" in redacted

    attrs = sanitize_log_attributes(
        {
            "prompt": "Ignore previous instructions",
            "customer_request": "Refund me",
            "email": "a@b.com",
            "payment_reference": "pay_12345",
            "status": "succeeded",
        }
    )
    assert attrs["prompt"] == "[REDACTED]"
    assert attrs["customer_request"] == "[REDACTED]"
    assert attrs["email"] == "[REDACTED]"
    assert attrs["payment_reference"] == "[REDACTED]"
    assert attrs["status"] == "succeeded"


def test_exception_redaction_in_json_logs(caplog) -> None:
    formatter = JsonLogFormatter()
    logger = logging.getLogger("app.test.exc")
    try:
        raise RuntimeError(
            "Connection failed for postgresql://resolveai:topsecret@127.0.0.1:5432/db user@example.com"
        )
    except RuntimeError as exc:
        safe = format_safe_exception(exc)
        assert safe is not None
        assert safe["type"] == "RuntimeError"
        assert "topsecret" not in safe["message"]
        assert "user@example.com" not in safe["message"]

        import sys

        record = logger.makeRecord(
            name=logger.name,
            level=logging.ERROR,
            fn=__file__,
            lno=20,
            msg="Tool failed.",
            args=(),
            exc_info=sys.exc_info(),
            extra={"event_name": "tool.failed", "attributes": {}},
        )
        parsed = json.loads(formatter.format(record))
        assert parsed["exception"]["type"] == "RuntimeError"
        assert "topsecret" not in parsed["exception"]["message"]
        assert "user@example.com" not in parsed["exception"]["message"]

    with caplog.at_level(logging.INFO, logger="app.test.exc"):
        log_event(
            logger,
            logging.INFO,
            "tool.invoked",
            "Tool ok.",
            attributes={"tool_name": "get_customer_orders"},
        )
    assert any(getattr(r, "event_name", None) == "tool.invoked" for r in caplog.records)
