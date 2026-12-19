from __future__ import annotations

import uuid

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy.orm import Session

from app.auth.service import AuthService
from app.core.config import Settings, settings
from app.core.security import LoginRateLimiter, login_rate_limiter, metrics_request_authorized
from app.db.models import Customer
from app.db.session import get_db
from app.main import app


def test_api_responses_carry_security_headers() -> None:
    client = TestClient(app)
    resp = client.get("/api/v1/auth/me")
    assert resp.status_code == 401
    assert resp.headers["x-content-type-options"] == "nosniff"
    assert resp.headers["x-frame-options"] == "DENY"
    assert resp.headers["referrer-policy"] == "no-referrer"
    assert resp.headers["content-security-policy"].startswith("default-src 'none'")
    assert resp.headers["cache-control"] == "no-store"


def test_oversized_request_body_is_rejected_before_parsing() -> None:
    client = TestClient(app)
    body = b'{"email":"a@example.com","password":"' + b"x" * (settings.MAX_REQUEST_BODY_BYTES + 10) + b'"}'
    resp = client.post(
        "/api/v1/auth/login", content=body, headers={"content-type": "application/json"}
    )
    assert resp.status_code == 413


def test_metrics_bearer_token_is_enforced_with_constant_time_compare() -> None:
    cfg = Settings(_env_file=None, METRICS_BEARER_TOKEN=SecretStr("scrape-token-abc"))
    assert metrics_request_authorized(None, cfg) is False
    assert metrics_request_authorized("Bearer wrong", cfg) is False
    assert metrics_request_authorized("Basic scrape-token-abc", cfg) is False
    assert metrics_request_authorized("Bearer scrape-token-abc", cfg) is True
    open_cfg = Settings(_env_file=None, METRICS_BEARER_TOKEN=None)
    assert metrics_request_authorized(None, open_cfg) is True


def test_metrics_endpoint_requires_token_when_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "METRICS_BEARER_TOKEN", SecretStr("scrape-token-xyz"))
    client = TestClient(app)
    denied = client.get("/metrics")
    allowed = client.get("/metrics", headers={"Authorization": "Bearer scrape-token-xyz"})
    if allowed.status_code == 404:
        pytest.skip("metrics disabled in this environment")
    assert denied.status_code == 401
    assert allowed.status_code == 200


def test_login_rate_limiter_window_reset_and_bounded_memory() -> None:
    now = [1000.0]
    limiter = LoginRateLimiter(max_failures=3, window_seconds=60, max_keys=2, clock=lambda: now[0])
    key = limiter.key_for("10.0.0.1", "User@Example.com")
    assert key == limiter.key_for("10.0.0.1", "user@example.com ")
    for _ in range(3):
        assert limiter.retry_after_seconds(key) is None
        limiter.record_failure(key)
    assert limiter.retry_after_seconds(key) is not None
    now[0] += 61
    assert limiter.retry_after_seconds(key) is None
    limiter.record_failure(key)
    limiter.reset(key)
    assert limiter.retry_after_seconds(key) is None
    for i in range(5):
        limiter.record_failure(f"k{i}")
    assert len(limiter._failures) <= 2


def test_login_endpoint_throttles_repeated_failures_without_account_enumeration(
    isolated_db_session: Session,
) -> None:
    email = f"throttle.{uuid.uuid4().hex[:8]}@example.com"
    customer = Customer(name="Throttle Test", email=email)
    isolated_db_session.add(customer)
    isolated_db_session.flush()
    AuthService(isolated_db_session).provision_customer_account(
        email=email, password="CorrectHorse!Battery9", customer_id=customer.id
    )

    def _override_db():
        yield isolated_db_session

    app.dependency_overrides[get_db] = _override_db
    try:
        client = TestClient(app)
        for _ in range(settings.AUTH_LOGIN_MAX_FAILED_ATTEMPTS):
            bad = client.post("/api/v1/auth/login", json={"email": email, "password": "wrong-password-1"})
            assert bad.status_code == 401
        blocked = client.post(
            "/api/v1/auth/login", json={"email": email, "password": "CorrectHorse!Battery9"}
        )
        assert blocked.status_code == 429
        assert int(blocked.headers["retry-after"]) > 0
        assert email not in blocked.text

        # Unknown accounts are throttled identically (no enumeration signal).
        ghost = f"ghost.{uuid.uuid4().hex[:8]}@example.com"
        codes = [
            client.post("/api/v1/auth/login", json={"email": ghost, "password": "nope-nope-1"}).status_code
            for _ in range(settings.AUTH_LOGIN_MAX_FAILED_ATTEMPTS + 1)
        ]
        assert codes[-1] == 429
    finally:
        app.dependency_overrides.pop(get_db, None)
        login_rate_limiter.reset(login_rate_limiter.key_for("testclient", email))
