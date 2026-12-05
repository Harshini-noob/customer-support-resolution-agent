from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from app.auth.dependencies import get_auth_service, get_current_principal
from app.auth.service import AuthenticatedPrincipal, AuthService
from app.core.exceptions import AuthConfigurationError, AuthenticationError
from app.schemas.auth import (
    AuthenticatedAccountResponse,
    LoginRequest,
    LoginResponse,
)

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])


def _to_account_response(
    principal: AuthenticatedPrincipal,
) -> AuthenticatedAccountResponse:
    return AuthenticatedAccountResponse(
        account_id=principal.account_id,
        email=principal.email,
        role=principal.role,
        customer_id=principal.customer_id,
        reviewer_id=principal.reviewer_id,
        reviewer_role=principal.reviewer_role,
        is_active=principal.is_active,
    )


@router.post("/login", response_model=LoginResponse, status_code=status.HTTP_200_OK)
def login(
    payload: LoginRequest,
    auth_service: AuthService = Depends(get_auth_service),
) -> LoginResponse:
    """Authenticate email/password credentials and issue a short-lived bearer token."""
    try:
        principal, issued = auth_service.authenticate_with_password(
            email=payload.email,
            password=payload.password,
        )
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

    return LoginResponse(
        access_token=issued.access_token,
        token_type=issued.token_type,
        expires_in=issued.expires_in,
        expires_at=issued.expires_at,
        account=_to_account_response(principal),
    )


@router.get(
    "/me",
    response_model=AuthenticatedAccountResponse,
    status_code=status.HTTP_200_OK,
)
def get_me(
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
) -> AuthenticatedAccountResponse:
    """Return the authenticated account identity derived from the bearer token."""
    return _to_account_response(principal)
