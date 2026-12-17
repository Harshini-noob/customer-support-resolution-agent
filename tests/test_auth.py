from __future__ import annotations

import logging
from collections.abc import Generator
from datetime import UTC, datetime, timedelta

import jwt
import pytest
from fastapi import Depends
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.auth import (
    AuthService,
    create_access_token,
    get_trusted_customer_context,
    get_trusted_reviewer_context,
    hash_password,
    verify_password,
)
from app.core.config import settings
from app.core.exceptions import (
    AuthConfigurationError,
    AuthenticationError,
    AuthorizationError,
    ResourceNotFoundError,
    ValidationError,
)
from app.db.models import AccountRole, Base, Customer, UserAccount
from app.db.session import SessionLocal, engine, get_db
from app.main import app
from app.observability.logging import JsonLogFormatter
from app.schemas.risk_approval import TrustedReviewerContext
from app.tools.context import TrustedCustomerContext

_TEST_JWT_SECRET = "test-only-signing-secret-with-sufficient-entropy-32bytes"


@pytest.fixture(scope="module", autouse=True)
def ensure_tables() -> None:
    """Ensure model tables exist without dropping data."""
    Base.metadata.create_all(bind=engine, checkfirst=True)


@pytest.fixture()
def db_session() -> Generator[Session, None, None]:
    """Provide a transactional session that rolls back all test changes."""
    connection = engine.connect()
    transaction = connection.begin()
    session = SessionLocal(bind=connection, join_transaction_mode="create_savepoint")
    try:
        yield session
    finally:
        session.close()
        transaction.rollback()
        connection.close()


@pytest.fixture(autouse=True)
def configure_test_jwt_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "AUTH_JWT_SECRET", SecretStr(_TEST_JWT_SECRET))


@pytest.fixture()
def auth_client(db_session: Session) -> Generator[TestClient, None, None]:
    """Provide a TestClient wired to the rollback-isolated DB session."""

    def _override_get_db() -> Generator[Session, None, None]:
        yield db_session

    app.dependency_overrides[get_db] = _override_get_db
    try:
        with TestClient(app) as client:
            yield client
    finally:
        app.dependency_overrides.pop(get_db, None)


def _create_customer_and_account(
    db_session: Session,
    *,
    email: str = "cust.auth@example.com",
    password: str = "CustPass!2026",
    is_active: bool = True,
) -> tuple[Customer, UserAccount]:
    customer = Customer(name="Auth Customer", email=email.lower())
    db_session.add(customer)
    db_session.flush()
    service = AuthService(db_session)
    account = service.provision_customer_account(
        email=email,
        password=password,
        customer_id=customer.id,
        is_active=is_active,
    )
    return customer, account


def _create_reviewer_account(
    db_session: Session,
    *,
    email: str = "rev.auth@example.com",
    password: str = "RevPass!2026",
    reviewer_id: str = "rev_auth_01",
    is_active: bool = True,
) -> UserAccount:
    service = AuthService(db_session)
    return service.provision_reviewer_account(
        email=email,
        password=password,
        reviewer_id=reviewer_id,
        is_active=is_active,
    )


def test_password_hash_is_argon2id_and_not_plaintext() -> None:
    secret_pw = "MyStrongPassword!99"
    hashed = hash_password(secret_pw)
    assert hashed != secret_pw
    assert secret_pw not in hashed
    assert hashed.startswith("$argon2id$")
    assert verify_password(secret_pw, hashed) is True
    assert verify_password("WrongPassword!99", hashed) is False


def test_successful_customer_login_and_me(
    auth_client: TestClient,
    db_session: Session,
) -> None:
    customer, account = _create_customer_and_account(
        db_session, email="Alice.Auth@Example.com", password="CustSecret!123"
    )

    login_resp = auth_client.post(
        "/api/v1/auth/login",
        json={"email": "  ALICE.AUTH@example.com ", "password": "CustSecret!123"},
    )
    assert login_resp.status_code == 200
    body = login_resp.json()
    assert body["token_type"] == "bearer"
    assert body["expires_in"] == settings.AUTH_ACCESS_TOKEN_EXPIRE_MINUTES * 60
    assert body["account"]["account_id"] == account.id
    assert body["account"]["email"] == "alice.auth@example.com"
    assert body["account"]["role"] == "customer"
    assert body["account"]["customer_id"] == customer.id
    assert body["account"]["reviewer_id"] is None

    # JWT claims must not contain sensitive customer PII
    unverified = jwt.decode(body["access_token"], options={"verify_signature": False})
    assert unverified["sub"] == str(account.id)
    assert unverified["role"] == "customer"
    assert unverified["token_type"] == "access"
    assert "email" not in unverified
    assert "password" not in unverified

    # /me returns server-verified identity and ignores spoofed query params
    me_resp = auth_client.get(
        "/api/v1/auth/me?role=reviewer&customer_id=999999&reviewer_id=forged",
        headers={"Authorization": f"Bearer {body['access_token']}"},
    )
    assert me_resp.status_code == 200
    me_data = me_resp.json()
    assert me_data["account_id"] == account.id
    assert me_data["role"] == "customer"
    assert me_data["customer_id"] == customer.id
    assert me_data["reviewer_id"] is None


def test_successful_reviewer_login_and_me(
    auth_client: TestClient,
    db_session: Session,
) -> None:
    account = _create_reviewer_account(
        db_session,
        email="supervisor.auth@example.com",
        password="RevSecret!123",
        reviewer_id="rev_sup_auth_01",
    )

    login_resp = auth_client.post(
        "/api/v1/auth/login",
        json={"email": "supervisor.auth@example.com", "password": "RevSecret!123"},
    )
    assert login_resp.status_code == 200
    body = login_resp.json()
    assert body["account"]["role"] == "reviewer"
    assert body["account"]["reviewer_id"] == "rev_sup_auth_01"
    assert body["account"]["customer_id"] is None

    me_resp = auth_client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {body['access_token']}"},
    )
    assert me_resp.status_code == 200
    assert me_resp.json()["role"] == "reviewer"
    assert me_resp.json()["reviewer_id"] == "rev_sup_auth_01"
    assert me_resp.json()["account_id"] == account.id


def test_incorrect_password_and_unknown_account_return_generic_error(
    auth_client: TestClient,
    db_session: Session,
) -> None:
    _create_customer_and_account(db_session, email="known.user@example.com", password="RealPassword!1")

    wrong_pw = auth_client.post(
        "/api/v1/auth/login",
        json={"email": "known.user@example.com", "password": "WrongPassword!1"},
    )
    unknown = auth_client.post(
        "/api/v1/auth/login",
        json={"email": "nobody@example.com", "password": "WrongPassword!1"},
    )
    assert wrong_pw.status_code == 401
    assert unknown.status_code == 401
    assert wrong_pw.json()["detail"] == unknown.json()["detail"]


def test_disabled_account_cannot_login_or_use_existing_token(
    auth_client: TestClient,
    db_session: Session,
) -> None:
    _, account = _create_customer_and_account(
        db_session, email="disabled.test@example.com", password="ActivePass!123", is_active=True
    )

    # Issue a valid token while active
    issued = create_access_token(account_id=account.id, role=AccountRole.CUSTOMER)
    ok_resp = auth_client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {issued.access_token}"},
    )
    assert ok_resp.status_code == 200

    # Disable the account
    account.is_active = False
    db_session.flush()

    # Existing token is rejected immediately
    blocked_me = auth_client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {issued.access_token}"},
    )
    assert blocked_me.status_code == 401

    # Login is also rejected
    blocked_login = auth_client.post(
        "/api/v1/auth/login",
        json={"email": "disabled.test@example.com", "password": "ActivePass!123"},
    )
    assert blocked_login.status_code == 401


def test_expired_invalid_signature_and_wrong_token_type_rejected(
    auth_client: TestClient,
    db_session: Session,
) -> None:
    _, account = _create_customer_and_account(db_session, email="token.checks@example.com")

    # 1. Expired token
    expired = create_access_token(
        account_id=account.id,
        role=AccountRole.CUSTOMER,
        expires_delta=timedelta(minutes=-5),
    )
    assert (
        auth_client.get(
            "/api/v1/auth/me",
            headers={"Authorization": f"Bearer {expired.access_token}"},
        ).status_code
        == 401
    )

    # 2. Invalid signature
    bad_sig_token = jwt.encode(
        {
            "sub": str(account.id),
            "role": "customer",
            "token_type": "access",
            "iss": settings.AUTH_JWT_ISSUER,
            "aud": settings.AUTH_JWT_AUDIENCE,
            "iat": int(datetime.now(UTC).timestamp()),
            "exp": int((datetime.now(UTC) + timedelta(minutes=10)).timestamp()),
        },
        "wrong-signing-secret-00000000000000000",
        algorithm=settings.AUTH_JWT_ALGORITHM,
    )
    assert (
        auth_client.get(
            "/api/v1/auth/me",
            headers={"Authorization": f"Bearer {bad_sig_token}"},
        ).status_code
        == 401
    )

    # 3. Wrong token_type
    wrong_type_token = jwt.encode(
        {
            "sub": str(account.id),
            "role": "customer",
            "token_type": "refresh",
            "iss": settings.AUTH_JWT_ISSUER,
            "aud": settings.AUTH_JWT_AUDIENCE,
            "iat": int(datetime.now(UTC).timestamp()),
            "exp": int((datetime.now(UTC) + timedelta(minutes=10)).timestamp()),
        },
        _TEST_JWT_SECRET,
        algorithm=settings.AUTH_JWT_ALGORITHM,
    )
    assert (
        auth_client.get(
            "/api/v1/auth/me",
            headers={"Authorization": f"Bearer {wrong_type_token}"},
        ).status_code
        == 401
    )


def test_missing_and_malformed_bearer_tokens_rejected(auth_client: TestClient) -> None:
    assert auth_client.get("/api/v1/auth/me").status_code == 401
    assert (
        auth_client.get(
            "/api/v1/auth/me",
            headers={"Authorization": "Basic dXNlcjpwYXNz"},
        ).status_code
        == 401
    )
    assert (
        auth_client.get(
            "/api/v1/auth/me",
            headers={"Authorization": "Bearer not.a.valid.jwt"},
        ).status_code
        == 401
    )


def test_customer_and_reviewer_role_separation(
    db_session: Session,
) -> None:
    customer, cust_acc = _create_customer_and_account(db_session, email="sep.cust@example.com")
    rev_acc = _create_reviewer_account(
        db_session, email="sep.rev@example.com", reviewer_id="rev_sep_01"
    )

    cust_token = create_access_token(account_id=cust_acc.id, role=AccountRole.CUSTOMER).access_token
    rev_token = create_access_token(account_id=rev_acc.id, role=AccountRole.REVIEWER).access_token

    service = AuthService(db_session)
    cust_principal = service.authenticate_bearer_token(cust_token)
    rev_principal = service.authenticate_bearer_token(rev_token)

    # Customer principal produces TrustedCustomerContext, never TrustedReviewerContext
    trusted_cust = cust_principal.to_trusted_customer_context()
    assert isinstance(trusted_cust, TrustedCustomerContext)
    assert trusted_cust.is_authenticated is True
    assert trusted_cust.customer_id == customer.id
    with pytest.raises(AuthorizationError):
        cust_principal.to_trusted_reviewer_context()

    # Reviewer principal produces TrustedReviewerContext, never TrustedCustomerContext
    trusted_rev = rev_principal.to_trusted_reviewer_context()
    assert isinstance(trusted_rev, TrustedReviewerContext)
    assert trusted_rev.is_authenticated is True
    assert trusted_rev.reviewer_id == "rev_sep_01"
    with pytest.raises(AuthorizationError):
        rev_principal.to_trusted_customer_context()

    # FastAPI dependency boundary test with ephemeral route
    from fastapi import FastAPI

    probe_app = FastAPI()

    def _override_db() -> Generator[Session, None, None]:
        yield db_session

    probe_app.dependency_overrides[get_db] = _override_db

    @probe_app.get("/probe/customer")
    def _probe_cust(ctx: TrustedCustomerContext = Depends(get_trusted_customer_context)) -> dict:
        return {"customer_id": ctx.customer_id}

    @probe_app.get("/probe/reviewer")
    def _probe_rev(ctx: TrustedReviewerContext = Depends(get_trusted_reviewer_context)) -> dict:
        return {"reviewer_id": ctx.reviewer_id}

    with TestClient(probe_app) as probe_client:
        # Customer token -> customer route 200, reviewer route 403
        assert (
            probe_client.get(
                "/probe/customer", headers={"Authorization": f"Bearer {cust_token}"}
            ).status_code
            == 200
        )
        assert (
            probe_client.get(
                "/probe/reviewer", headers={"Authorization": f"Bearer {cust_token}"}
            ).status_code
            == 403
        )
        # Reviewer token -> reviewer route 200, customer route 403
        assert (
            probe_client.get(
                "/probe/reviewer", headers={"Authorization": f"Bearer {rev_token}"}
            ).status_code
            == 200
        )
        assert (
            probe_client.get(
                "/probe/customer", headers={"Authorization": f"Bearer {rev_token}"}
            ).status_code
            == 403
        )


def test_login_rejects_extra_role_or_identity_fields(
    auth_client: TestClient,
    db_session: Session,
) -> None:
    _create_customer_and_account(
        db_session, email="no.spoof@example.com", password="ValidPassword!123"
    )
    resp = auth_client.post(
        "/api/v1/auth/login",
        json={
            "email": "no.spoof@example.com",
            "password": "ValidPassword!123",
            "role": "reviewer",
            "reviewer_id": "rev_admin",
        },
    )
    assert resp.status_code == 422


def test_oversized_password_rejected_cleanly(auth_client: TestClient) -> None:
    resp = auth_client.post(
        "/api/v1/auth/login",
        json={"email": "any@example.com", "password": "A" * 500},
    )
    assert resp.status_code == 422


def test_sensitive_credentials_never_appear_in_logs(
    auth_client: TestClient,
    db_session: Session,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_pw = "SuperSecretLoginPw!987"
    _, account = _create_customer_and_account(
        db_session, email="log.safety@example.com", password=secret_pw
    )

    with caplog.at_level(logging.INFO, logger="app"):
        ok = auth_client.post(
            "/api/v1/auth/login",
            json={"email": "log.safety@example.com", "password": secret_pw},
        )
        fail = auth_client.post(
            "/api/v1/auth/login",
            json={"email": "log.safety@example.com", "password": "WrongSecretPw!987"},
        )

    assert ok.status_code == 200
    assert fail.status_code == 401
    token = ok.json()["access_token"]

    formatter = JsonLogFormatter()
    formatted_logs = "\n".join(formatter.format(r) for r in caplog.records)
    assert secret_pw not in formatted_logs
    assert "WrongSecretPw!987" not in formatted_logs
    assert account.password_hash not in formatted_logs
    assert token not in formatted_logs
    assert _TEST_JWT_SECRET not in formatted_logs
    assert "log.safety@example.com" not in formatted_logs


def test_missing_jwt_secret_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
    db_session: Session,
) -> None:
    monkeypatch.setattr(settings, "AUTH_JWT_SECRET", None)
    _, account = _create_customer_and_account(db_session, email="nosecret@example.com")
    with pytest.raises(AuthConfigurationError):
        create_access_token(account_id=account.id, role=AccountRole.CUSTOMER)


def test_database_role_identity_constraint_enforced(db_session: Session) -> None:
    invalid = UserAccount(
        email="bad.constraint@example.com",
        password_hash=hash_password("ValidPass!123"),
        role=AccountRole.CUSTOMER,
        is_active=True,
        customer_id=None,
        reviewer_id="rev_should_not_be_here",
    )
    db_session.add(invalid)
    with pytest.raises(IntegrityError):
        db_session.flush()
    db_session.rollback()


def test_reset_password_updates_hash_preserves_identity_and_logs_safely(
    db_session: Session,
    caplog: pytest.LogCaptureFixture,
) -> None:
    old_pw = "OldCustomerPass!123"
    new_pw = "NewCustomerPass!456"
    customer, account = _create_customer_and_account(
        db_session, email="reset.cust@example.com", password=old_pw
    )
    original_id = account.id
    original_customer_id = account.customer_id
    original_email = account.email
    original_role = account.role
    original_active = account.is_active
    count_before = db_session.scalar(select(func.count(UserAccount.id)))

    service = AuthService(db_session)
    with caplog.at_level(logging.INFO, logger="app"):
        updated = service.reset_password(original_id, new_pw)

    assert updated.id == original_id
    assert updated.customer_id == original_customer_id == customer.id
    assert updated.email == original_email
    assert updated.role == original_role == AccountRole.CUSTOMER
    assert updated.is_active == original_active is True
    assert db_session.scalar(select(func.count(UserAccount.id))) == count_before

    with pytest.raises(AuthenticationError):
        service.authenticate_with_password(email=original_email, password=old_pw)

    principal, issued = service.authenticate_with_password(
        email=original_email, password=new_pw
    )
    assert principal.account_id == original_id
    assert principal.customer_id == original_customer_id
    assert issued.access_token

    formatter = JsonLogFormatter()
    formatted_logs = "\n".join(formatter.format(r) for r in caplog.records)
    assert "auth.password.reset" in formatted_logs
    assert old_pw not in formatted_logs
    assert new_pw not in formatted_logs
    assert updated.password_hash not in formatted_logs


def test_reset_password_rejects_invalid_inputs_and_missing_account(
    db_session: Session,
) -> None:
    _, account = _create_customer_and_account(
        db_session, email="reset.invalid@example.com"
    )
    service = AuthService(db_session)

    for bad_id in (0, -5, True):
        with pytest.raises(ValidationError):
            service.reset_password(bad_id, "ValidResetPass!123")

    with pytest.raises(ResourceNotFoundError):
        service.reset_password(99999999, "ValidResetPass!123")

    for bad_pw in ("", "short", "x" * 200):
        with pytest.raises(ValidationError):
            service.reset_password(account.id, bad_pw)


def test_provision_account_cli_reset_password_and_rollback(
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io

    from scripts import provision_account

    _, account = _create_customer_and_account(
        db_session, email="cli.reset@example.com", password="InitialCliPass!123"
    )
    committed = False
    rolled_back = False

    class _TrackingSession:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def commit(self) -> None:
            nonlocal committed
            committed = True
            db_session.flush()

        def rollback(self) -> None:
            nonlocal rolled_back
            rolled_back = True

        def __getattr__(self, name: str):
            return getattr(db_session, name)

    monkeypatch.setattr(provision_account, "SessionLocal", _TrackingSession)

    # Rejects plaintext password via CLI flag
    with pytest.raises(SystemExit):
        provision_account.main(
            ["reset-password", "--account-id", str(account.id), "--password", "BadFlag!123"]
        )

    # Valid reset via stdin commits and updates password
    monkeypatch.setattr("sys.stdin", io.StringIO("UpdatedCliPass!456\n"))
    rc = provision_account.main(
        ["reset-password", "--account-id", str(account.id), "--password-stdin"]
    )
    assert rc == 0
    assert committed is True
    assert rolled_back is False
    assert verify_password("UpdatedCliPass!456", account.password_hash)

    # Failure (nonexistent account) triggers rollback
    committed = False
    monkeypatch.setattr("sys.stdin", io.StringIO("UpdatedCliPass!789\n"))
    rc_fail = provision_account.main(
        ["reset-password", "--account-id", "99999999", "--password-stdin"]
    )
    assert rc_fail == 1
    assert committed is False
    assert rolled_back is True


def test_login_sets_httponly_cookie_authenticates_refresh_and_logout_clears(
    auth_client: TestClient,
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _customer, _account = _create_customer_and_account(
        db_session, email="cookie.user@example.com", password="CookiePass!123"
    )
    monkeypatch.setattr(settings, "APP_ENV", "test")
    monkeypatch.setattr(settings, "AUTH_COOKIE_SECURE", None)

    login_res = auth_client.post(
        "/api/v1/auth/login",
        json={"email": "cookie.user@example.com", "password": "CookiePass!123"},
    )
    assert login_res.status_code == 200
    set_cookie = login_res.headers.get("set-cookie", "")
    assert f"{settings.AUTH_COOKIE_NAME}=" in set_cookie
    assert "httponly" in set_cookie.lower()
    assert "samesite=lax" in set_cookie.lower()
    assert "path=/" in set_cookie.lower()

    # Simulated browser refresh: GET /me relies purely on the HttpOnly cookie
    me_res = auth_client.get("/api/v1/auth/me")
    assert me_res.status_code == 200
    assert me_res.json()["email"] == "cookie.user@example.com"

    # Cross-origin / missing-origin CSRF probes on cookie-authenticated POST must fail closed
    assert (
        auth_client.post(
            "/api/v1/auth/logout",
            headers={"Origin": "https://evil.example"},
        ).status_code
        == 403
    )
    assert (
        auth_client.post(
            "/api/v1/auth/logout",
            headers={"Origin": "http://testserver", "Sec-Fetch-Site": "cross-site"},
        ).status_code
        == 403
    )
    assert auth_client.post("/api/v1/auth/logout").status_code == 403

    # Vite dev proxy origin is allowed in local/test envs
    from fastapi import Request
    from app.auth.dependencies import verify_cookie_csrf

    dev_req = Request(
        {
            "type": "http",
            "method": "POST",
            "scheme": "http",
            "path": "/api/v1/auth/logout",
            "headers": [(b"host", b"127.0.0.1:8001"), (b"origin", b"http://localhost:5173")],
        }
    )
    verify_cookie_csrf(dev_req)

    # Same-origin logout succeeds and clears the cookie
    logout_res = auth_client.post(
        "/api/v1/auth/logout",
        headers={"Origin": "http://testserver"},
    )
    assert logout_res.status_code == 200
    assert logout_res.json() == {"status": "logged_out"}
    assert auth_client.get("/api/v1/auth/me").status_code == 401


def test_cookie_secure_defaults_true_in_production(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.auth.dependencies import is_auth_cookie_secure

    monkeypatch.setattr(settings, "AUTH_COOKIE_SECURE", None)
    monkeypatch.setattr(settings, "APP_ENV", "production")
    assert is_auth_cookie_secure() is True

    monkeypatch.setattr(settings, "APP_ENV", "development")
    assert is_auth_cookie_secure() is False

    monkeypatch.setattr(settings, "AUTH_COOKIE_SECURE", True)
    assert is_auth_cookie_secure() is True


def test_cookie_csrf_rejects_vite_dev_origin_in_production(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi import HTTPException, Request
    from app.auth.dependencies import verify_cookie_csrf

    monkeypatch.setattr(settings, "APP_ENV", "production")
    monkeypatch.setattr(settings, "AUTH_COOKIE_TRUSTED_ORIGINS", [])
    req = Request(
        {
            "type": "http",
            "method": "POST",
            "scheme": "https",
            "path": "/api/v1/auth/logout",
            "headers": [
                (b"host", b"api.resolveai.example"),
                (b"origin", b"http://localhost:5173"),
            ],
        }
    )
    with pytest.raises(HTTPException) as exc_info:
        verify_cookie_csrf(req)
    assert exc_info.value.status_code == 403
