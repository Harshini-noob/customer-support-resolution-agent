from __future__ import annotations

from typing import Literal
from urllib.parse import urlsplit

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.auth.service import AuthenticatedPrincipal, AuthService
from app.core.config import settings
from app.core.exceptions import (
    AuthConfigurationError,
    AuthenticationError,
    AuthorizationError,
)
from app.db.models.enums import AccountRole
from app.db.session import get_db
from app.schemas.risk_approval import TrustedReviewerContext
from app.tools.context import TrustedCustomerContext

_bearer_scheme = HTTPBearer(auto_error=False)
_STATE_CHANGING_METHODS: frozenset[str] = frozenset({"POST", "PUT", "PATCH", "DELETE"})
_LOCAL_DEV_ENVS: frozenset[str] = frozenset({"development", "dev", "local", "test"})
_LOCAL_DEV_VITE_ORIGINS: frozenset[str] = frozenset(
    {
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    }
)


def is_auth_cookie_secure() -> bool:
    """Resolve the Secure attribute for the auth cookie based on configuration."""
    if settings.AUTH_COOKIE_SECURE is not None:
        return settings.AUTH_COOKIE_SECURE
    return settings.APP_ENV.lower() not in _LOCAL_DEV_ENVS


def _normalize_origin(raw: str | None) -> str | None:
    if not raw or not raw.strip():
        return None
    parts = urlsplit(raw.strip())
    if not parts.scheme or not parts.netloc:
        return None
    return f"{parts.scheme.lower()}://{parts.netloc.lower()}"


def _allowed_cookie_origins(request: Request) -> set[str]:
    allowed: set[str] = set()
    host = request.headers.get("host")
    if host and host.strip():
        allowed.add(f"{request.url.scheme.lower()}://{host.strip().lower()}")
    for origin in settings.AUTH_COOKIE_TRUSTED_ORIGINS:
        normalized = _normalize_origin(origin)
        if normalized is not None:
            allowed.add(normalized)
    if settings.APP_ENV.lower() in _LOCAL_DEV_ENVS:
        allowed.update(_LOCAL_DEV_VITE_ORIGINS)
    return allowed


def verify_cookie_csrf(request: Request) -> None:
    """Fail-closed Origin/Referer/Fetch-Metadata check for cookie-authenticated mutations."""
    sec_fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
    if sec_fetch_site == "cross-site":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cross-origin cookie-authenticated request rejected.",
        )

    origin = _normalize_origin(request.headers.get("origin"))
    if origin is None:
        origin = _normalize_origin(request.headers.get("referer"))

    if origin is not None:
        if origin not in _allowed_cookie_origins(request):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Cross-origin cookie-authenticated request rejected.",
            )
        return

    if sec_fetch_site == "same-origin":
        return

    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Cross-origin cookie-authenticated request rejected.",
    )


def get_auth_service(session: Session = Depends(get_db)) -> AuthService:
    """Provide an AuthService bound to the current request database session."""
    return AuthService(session)


def _extract_access_token(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> tuple[str, Literal["bearer", "cookie"]]:
    if (
        credentials is not None
        and credentials.scheme.lower() == "bearer"
        and credentials.credentials
        and credentials.credentials.strip()
    ):
        return credentials.credentials.strip(), "bearer"

    cookie_token = request.cookies.get(settings.AUTH_COOKIE_NAME)
    if cookie_token and cookie_token.strip():
        return cookie_token.strip(), "cookie"

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication required.",
        headers={"WWW-Authenticate": "Bearer"},
    )


def get_current_principal(
    request: Request,
    token_info: tuple[str, Literal["bearer", "cookie"]] = Depends(_extract_access_token),
    auth_service: AuthService = Depends(get_auth_service),
) -> AuthenticatedPrincipal:
    """Verify the bearer or HttpOnly-cookie token and return the active principal."""
    token, source = token_info
    if source == "cookie" and request.method.upper() in _STATE_CHANGING_METHODS:
        verify_cookie_csrf(request)
    try:
        return auth_service.authenticate_bearer_token(token)
    except AuthenticationError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=exc.message,
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    except AuthConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Authentication service is misconfigured.",
        ) from exc


def require_customer_principal(
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
) -> AuthenticatedPrincipal:
    """Require an active CUSTOMER principal."""
    if principal.role != AccountRole.CUSTOMER:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Customer role is required.",
        )
    return principal


def require_reviewer_principal(
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
) -> AuthenticatedPrincipal:
    """Require an active REVIEWER principal."""
    if principal.role != AccountRole.REVIEWER:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Reviewer role is required.",
        )
    return principal


def get_trusted_customer_context(
    principal: AuthenticatedPrincipal = Depends(require_customer_principal),
) -> TrustedCustomerContext:
    """Construct a server-verified TrustedCustomerContext from a CUSTOMER principal."""
    try:
        return principal.to_trusted_customer_context()
    except AuthorizationError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=exc.message,
        ) from exc


def get_trusted_reviewer_context(
    principal: AuthenticatedPrincipal = Depends(require_reviewer_principal),
) -> TrustedReviewerContext:
    """Construct a server-verified TrustedReviewerContext from a REVIEWER principal."""
    try:
        return principal.to_trusted_reviewer_context()
    except AuthorizationError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=exc.message,
        ) from exc
