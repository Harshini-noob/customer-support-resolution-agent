from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app
from app.observability import get_metrics, reset_metrics_for_tests


def test_metrics_endpoint_exposition_and_privacy_cardinality() -> None:
    metrics = reset_metrics_for_tests(enabled=True)
    metrics.record_workflow_outcome(
        thread_id="wf_priv_123",
        status="completed",
        duration_seconds=0.42,
    )
    metrics.record_llm_request(
        provider="ollama",
        model="qwen2.5:3b",
        status="ok",
        duration_seconds=1.2,
        prompt_tokens=100,
        completion_tokens=25,
    )
    metrics.record_llm_request(
        provider="ollama",
        model="qwen2.5:3b",
        status="ok",
        duration_seconds=0.8,
        prompt_tokens=None,
        completion_tokens=None,
    )

    client = TestClient(app)
    resp = client.get("/metrics")
    assert resp.status_code == 200
    body = resp.text

    assert "resolveai_workflows_total" in body
    assert "resolveai_workflow_duration_seconds_bucket" in body
    assert "resolveai_llm_tokens_total" in body
    assert "resolveai_http_requests_total" in body

    # Token counter must only count reported tokens (100 prompt, 25 completion)
    assert (
        metrics.registry.get_sample_value(
            "resolveai_llm_tokens_total",
            {"provider": "ollama", "model": "qwen2.5:3b", "token_type": "prompt"},
        )
        == 100.0
    )
    assert (
        metrics.registry.get_sample_value(
            "resolveai_llm_tokens_total",
            {"provider": "ollama", "model": "qwen2.5:3b", "token_type": "completion"},
        )
        == 25.0
    )

    # No high-cardinality or PII identifiers in /metrics output
    assert "wf_priv_123" not in body
    for collector in metrics.registry.collect():
        for sample in collector.samples:
            for label_name in sample.labels:
                assert label_name not in {
                    "customer_id",
                    "customer_ref",
                    "workflow_id",
                    "thread_id",
                    "ticket_id",
                    "order_id",
                    "trace_id",
                    "payment_reference",
                    "provider_reference",
                }


def test_metrics_disabled_mode_preserves_application_behavior() -> None:
    metrics = reset_metrics_for_tests(enabled=False)
    try:
        metrics.record_workflow_outcome(
            thread_id="wf_disabled",
            status="completed",
            duration_seconds=0.5,
        )
        client = TestClient(app)
        assert client.get("/health").status_code == 200
        assert client.get("/metrics").status_code == 404
        assert get_metrics().enabled is False
    finally:
        reset_metrics_for_tests(enabled=True)


def test_grafana_dashboard_json_files_valid() -> None:
    dash_dir = Path("monitoring/grafana/dashboards")
    expected = {
        "workflow_health.json",
        "agent_and_llm_performance.json",
        "policy_retrieval.json",
        "approval_and_financial_ops.json",
        "system_health.json",
    }
    found = {p.name for p in dash_dir.glob("*.json")}
    assert expected == found
    for path in dash_dir.glob("*.json"):
        parsed = json.loads(path.read_text(encoding="utf-8"))
        assert parsed["title"]
        assert parsed["panels"]
