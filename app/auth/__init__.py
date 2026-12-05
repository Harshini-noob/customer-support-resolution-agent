from app.auth.dependencies import (
    get_auth_service,
    get_current_principal,
    get_trusted_customer_context,
    get_trusted_reviewer_context,
    require_customer_principal,
    require_reviewer_principal,
)
from app.auth.password import hash_password, validate_password_length, verify_password
from app.auth.service import AuthenticatedPrincipal, AuthService
from app.auth.tokens import (
    AccessTokenClaims,
    IssuedToken,
    create_access_token,
    decode_access_token,
)

__all__ = [
    "AccessTokenClaims",
    "AuthService",
    "AuthenticatedPrincipal",
    "IssuedToken",
    "create_access_token",
    "decode_access_token",
    "get_auth_service",
    "get_current_principal",
    "get_trusted_customer_context",
    "get_trusted_reviewer_context",
    "hash_password",
    "require_customer_principal",
    "require_reviewer_principal",
    "validate_password_length",
    "verify_password",
]
