from __future__ import annotations

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.auth.service import AuthenticatedPrincipal, AuthService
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


def get_auth_service(session: Session = Depends(get_db)) -> AuthService:
    """Provide an AuthService bound to the current request database session."""
    return AuthService(session)


def _extract_bearer_token(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> str:
    if (
        credentials is None
        or credentials.scheme.lower() != "bearer"
        or not credentials.credentials
        or not credentials.credentials.strip()
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return credentials.credentials.strip()


def get_current_principal(
    token: str = Depends(_extract_bearer_token),
    auth_service: AuthService = Depends(get_auth_service),
) -> AuthenticatedPrincipal:
    """Verify the bearer token and return the active AuthenticatedPrincipal."""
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
