from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import jwt
from jwt import PyJWTError

from app.core.config import Settings, settings
from app.core.exceptions import AuthConfigurationError, AuthenticationError
from app.db.models.enums import AccountRole

_ALLOWED_HMAC_ALGORITHMS: frozenset[str] = frozenset({"HS256", "HS384", "HS512"})
ACCESS_TOKEN_TYPE = "access"


@dataclass(frozen=True, slots=True)
class AccessTokenClaims:
    """Validated claims extracted from a signed ResolveAI access token."""

    account_id: int
    role: AccountRole
    token_type: str
    issuer: str
    audience: str
    expires_at: datetime
    issued_at: datetime
    jti: str


@dataclass(frozen=True, slots=True)
class IssuedToken:
    """Issued access token and metadata."""

    access_token: str
    token_type: str
    expires_in: int
    expires_at: datetime


def _resolve_signing_config(cfg: Settings | None = None) -> tuple[str, str, str, str, int]:
    active_settings = cfg or settings
    secret_obj = active_settings.AUTH_JWT_SECRET
    secret = secret_obj.get_secret_value().strip() if secret_obj is not None else ""
    if not secret:
        raise AuthConfigurationError(
            "AUTH_JWT_SECRET is not configured. Set a strong signing secret in the environment."
        )

    algorithm = active_settings.AUTH_JWT_ALGORITHM.strip().upper()
    if algorithm not in _ALLOWED_HMAC_ALGORITHMS:
        raise AuthConfigurationError(
            f"Unsupported AUTH_JWT_ALGORITHM '{active_settings.AUTH_JWT_ALGORITHM}'."
        )

    issuer = active_settings.AUTH_JWT_ISSUER.strip()
    audience = active_settings.AUTH_JWT_AUDIENCE.strip()
    if not issuer or not audience:
        raise AuthConfigurationError(
            "AUTH_JWT_ISSUER and AUTH_JWT_AUDIENCE must be non-empty."
        )

    expire_minutes = active_settings.AUTH_ACCESS_TOKEN_EXPIRE_MINUTES
    if expire_minutes <= 0:
        raise AuthConfigurationError(
            "AUTH_ACCESS_TOKEN_EXPIRE_MINUTES must be a positive integer."
        )

    return secret, algorithm, issuer, audience, expire_minutes


def create_access_token(
    *,
    account_id: int,
    role: AccountRole,
    cfg: Settings | None = None,
    expires_delta: timedelta | None = None,
) -> IssuedToken:
    """Create a short-lived signed JWT access token for an authenticated account."""
    if isinstance(account_id, bool) or not isinstance(account_id, int) or account_id <= 0:
        raise ValueError("account_id must be a positive integer.")

    secret, algorithm, issuer, audience, expire_minutes = _resolve_signing_config(cfg)
    now = datetime.now(UTC)
    lifetime = expires_delta if expires_delta is not None else timedelta(minutes=expire_minutes)
    expires_at = now + lifetime

    payload = {
        "sub": str(account_id),
        "role": role.value,
        "token_type": ACCESS_TOKEN_TYPE,
        "iss": issuer,
        "aud": audience,
        "iat": int(now.timestamp()),
        "exp": int(expires_at.timestamp()),
        "jti": uuid4().hex,
    }
    encoded = jwt.encode(payload, secret, algorithm=algorithm)
    expires_in = max(0, int(lifetime.total_seconds()))
    return IssuedToken(
        access_token=encoded,
        token_type="bearer",
        expires_in=expires_in,
        expires_at=expires_at,
    )


def decode_access_token(
    token: str,
    *,
    cfg: Settings | None = None,
) -> AccessTokenClaims:
    """Verify signature, expiration, issuer, audience, and claims of a bearer token."""
    if not isinstance(token, str) or not token.strip():
        raise AuthenticationError("Authentication token is required.")

    secret, algorithm, issuer, audience, _ = _resolve_signing_config(cfg)

    try:
        payload = jwt.decode(
            token.strip(),
            secret,
            algorithms=[algorithm],
            issuer=issuer,
            audience=audience,
            options={
                "require": ["sub", "role", "token_type", "iss", "aud", "iat", "exp"],
            },
        )
    except PyJWTError as exc:
        raise AuthenticationError("Invalid or expired authentication token.") from exc

    token_type = payload.get("token_type")
    if token_type != ACCESS_TOKEN_TYPE:
        raise AuthenticationError("Invalid token type.")

    raw_role = payload.get("role")
    try:
        role = AccountRole(raw_role)
    except ValueError as exc:
        raise AuthenticationError("Invalid token role claim.") from exc

    raw_sub = payload.get("sub")
    if not isinstance(raw_sub, str) or not raw_sub.isdigit() or int(raw_sub) <= 0:
        raise AuthenticationError("Invalid token subject claim.")

    return AccessTokenClaims(
        account_id=int(raw_sub),
        role=role,
        token_type=token_type,
        issuer=str(payload["iss"]),
        audience=str(payload["aud"]),
        issued_at=datetime.fromtimestamp(int(payload["iat"]), tz=UTC),
        expires_at=datetime.fromtimestamp(int(payload["exp"]), tz=UTC),
        jti=str(payload.get("jti", "")),
    )
