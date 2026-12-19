from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status

from app.auth.dependencies import (
    get_auth_service,
    get_current_principal,
    is_auth_cookie_secure,
    verify_cookie_csrf,
)
from app.auth.service import AuthenticatedPrincipal, AuthService
from app.core.config import settings
from app.core.exceptions import AuthConfigurationError, AuthenticationError
from app.core.security import login_rate_limiter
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
    request: Request,
    response: Response,
    auth_service: AuthService = Depends(get_auth_service),
) -> LoginResponse:
    """Authenticate email/password credentials, set an HttpOnly cookie, and return a bearer token."""
    throttle_key = login_rate_limiter.key_for(
        request.client.host if request.client else None, str(payload.email)
    )
    retry_after = login_rate_limiter.retry_after_seconds(throttle_key)
    if retry_after is not None:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many failed login attempts. Please try again later.",
            headers={"Retry-After": str(retry_after)},
        )
    try:
        principal, issued = auth_service.authenticate_with_password(
            email=payload.email,
            password=payload.password,
        )
    except AuthenticationError as exc:
        login_rate_limiter.record_failure(throttle_key)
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

    login_rate_limiter.reset(throttle_key)
    response.set_cookie(
        key=settings.AUTH_COOKIE_NAME,
        value=issued.access_token,
        max_age=issued.expires_in,
        httponly=True,
        secure=is_auth_cookie_secure(),
        samesite=settings.AUTH_COOKIE_SAMESITE,
        path="/",
    )

    return LoginResponse(
        access_token=issued.access_token,
        token_type=issued.token_type,
        expires_in=issued.expires_in,
        expires_at=issued.expires_at,
        account=_to_account_response(principal),
    )


@router.post("/logout", status_code=status.HTTP_200_OK)
def logout(request: Request, response: Response) -> dict[str, str]:
    """Clear the HttpOnly authentication cookie safely."""
    if request.cookies.get(settings.AUTH_COOKIE_NAME):
        verify_cookie_csrf(request)
    response.delete_cookie(
        key=settings.AUTH_COOKIE_NAME,
        path="/",
        httponly=True,
        secure=is_auth_cookie_secure(),
        samesite=settings.AUTH_COOKIE_SAMESITE,
    )
    return {"status": "logged_out"}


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
