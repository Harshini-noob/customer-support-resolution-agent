from __future__ import annotations

import logging
from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.auth.password import dummy_verify, hash_password, verify_password
from app.auth.tokens import IssuedToken, create_access_token, decode_access_token
from app.core.config import Settings, settings
from app.core.exceptions import (
    AuthenticationError,
    AuthorizationError,
    BusinessRuleViolationError,
    ResourceNotFoundError,
    ValidationError,
)
from app.db.models import AccountRole, UserAccount
from app.observability.logging import log_event
from app.repositories import CustomerRepository, UserAccountRepository
from app.repositories.user_account_repository import normalize_login_email
from app.schemas.risk_approval import TrustedReviewerContext, create_trusted_reviewer_context
from app.tools.context import TrustedCustomerContext, create_trusted_customer_context

logger = logging.getLogger(__name__)

_GENERIC_LOGIN_ERROR = "Invalid email or password."


@dataclass(frozen=True, slots=True)
class AuthenticatedPrincipal:
    """Verified server-side identity derived from a validated token and active account."""

    account_id: int
    email: str
    role: AccountRole
    is_active: bool
    customer_id: int | None = None
    reviewer_id: str | None = None
    reviewer_role: str | None = None

    def to_trusted_customer_context(self) -> TrustedCustomerContext:
        """Construct a TrustedCustomerContext strictly for active CUSTOMER principals."""
        if not self.is_active:
            raise AuthenticationError("Account is disabled.")
        if self.role != AccountRole.CUSTOMER or self.customer_id is None:
            raise AuthorizationError("Customer role is required.")
        return create_trusted_customer_context(
            self.customer_id,
            auth_source="jwt_bearer",
            authenticated=True,
        )

    def to_trusted_reviewer_context(self) -> TrustedReviewerContext:
        """Construct a TrustedReviewerContext strictly for active REVIEWER principals."""
        if not self.is_active:
            raise AuthenticationError("Account is disabled.")
        if self.role != AccountRole.REVIEWER or not self.reviewer_id:
            raise AuthorizationError("Reviewer role is required.")
        return create_trusted_reviewer_context(
            self.reviewer_id,
            auth_source="jwt_bearer",
            authenticated=True,
            role=self.reviewer_role or "support_supervisor",
        )


def _build_principal(account: UserAccount) -> AuthenticatedPrincipal:
    if account.role == AccountRole.CUSTOMER:
        if account.customer_id is None or account.reviewer_id is not None:
            raise AuthenticationError("Account identity configuration is invalid.")
    elif account.role == AccountRole.REVIEWER:
        if not account.reviewer_id or account.customer_id is not None:
            raise AuthenticationError("Account identity configuration is invalid.")
    else:
        raise AuthenticationError("Unsupported account role.")

    return AuthenticatedPrincipal(
        account_id=account.id,
        email=account.email,
        role=account.role,
        is_active=account.is_active,
        customer_id=account.customer_id,
        reviewer_id=account.reviewer_id,
        reviewer_role=account.reviewer_role,
    )


class AuthService:
    """Service for account authentication, token issuance, and principal resolution."""

    def __init__(self, session: Session, *, cfg: Settings | None = None) -> None:
        self.session = session
        self.accounts = UserAccountRepository(session)
        self.customers = CustomerRepository(session)
        self.cfg = cfg or settings

    def authenticate_with_password(
        self,
        *,
        email: str,
        password: str,
    ) -> tuple[AuthenticatedPrincipal, IssuedToken]:
        """Verify email/password credentials and issue a signed access token."""
        normalized_email = normalize_login_email(email) if isinstance(email, str) else ""
        if not normalized_email or not isinstance(password, str) or not password:
            raise AuthenticationError(_GENERIC_LOGIN_ERROR)

        if len(password) > self.cfg.AUTH_PASSWORD_MAX_LENGTH:
            raise AuthenticationError(_GENERIC_LOGIN_ERROR)

        account = self.accounts.get_by_email(normalized_email)
        if account is None:
            dummy_verify(password)
            log_event(
                logger,
                logging.WARNING,
                "auth.login.failed",
                "Authentication failed for unknown account.",
                attributes={"outcome": "invalid_credentials"},
            )
            raise AuthenticationError(_GENERIC_LOGIN_ERROR)

        if not verify_password(password, account.password_hash):
            log_event(
                logger,
                logging.WARNING,
                "auth.login.failed",
                "Authentication failed due to invalid credentials.",
                attributes={"account_id": account.id, "outcome": "invalid_credentials"},
            )
            raise AuthenticationError(_GENERIC_LOGIN_ERROR)

        if not account.is_active:
            log_event(
                logger,
                logging.WARNING,
                "auth.login.failed",
                "Authentication rejected for disabled account.",
                attributes={"account_id": account.id, "outcome": "account_disabled"},
            )
            raise AuthenticationError(_GENERIC_LOGIN_ERROR)

        principal = _build_principal(account)
        issued = create_access_token(
            account_id=account.id,
            role=account.role,
            cfg=self.cfg,
        )
        log_event(
            logger,
            logging.INFO,
            "auth.login.succeeded",
            "Authenticated account and issued access token.",
            attributes={"account_id": account.id, "role": account.role.value},
        )
        return principal, issued

    def authenticate_bearer_token(self, token: str) -> AuthenticatedPrincipal:
        """Verify a bearer token and resolve an active server-side principal."""
        claims = decode_access_token(token, cfg=self.cfg)
        account = self.accounts.get_by_id(claims.account_id)
        if account is None:
            raise AuthenticationError("Invalid or expired authentication token.")
        if not account.is_active:
            raise AuthenticationError("Account is disabled.")
        if account.role != claims.role:
            raise AuthenticationError("Token role mismatch.")
        return _build_principal(account)

    def provision_customer_account(
        self,
        *,
        email: str,
        password: str,
        customer_id: int,
        is_active: bool = True,
    ) -> UserAccount:
        """Create a CUSTOMER authentication account linked to an existing Customer."""
        normalized_email = normalize_login_email(email)
        if not normalized_email:
            raise ValidationError("Email must be non-empty.")

        customer = self.customers.get_by_id(customer_id)
        if customer is None:
            raise ResourceNotFoundError("Customer", customer_id)

        if self.accounts.get_by_email(normalized_email) is not None:
            raise BusinessRuleViolationError("An account with this email already exists.")
        if self.accounts.get_by_customer_id(customer_id) is not None:
            raise BusinessRuleViolationError("Customer already has an authentication account.")

        account = UserAccount(
            email=normalized_email,
            password_hash=hash_password(password),
            role=AccountRole.CUSTOMER,
            is_active=is_active,
            customer_id=customer_id,
            reviewer_id=None,
            reviewer_role=None,
        )
        return self.accounts.add(account)

    def provision_reviewer_account(
        self,
        *,
        email: str,
        password: str,
        reviewer_id: str,
        reviewer_role: str = "support_supervisor",
        is_active: bool = True,
    ) -> UserAccount:
        """Create a REVIEWER authentication account with a distinct reviewer_id."""
        normalized_email = normalize_login_email(email)
        if not normalized_email:
            raise ValidationError("Email must be non-empty.")
        cleaned_reviewer_id = reviewer_id.strip() if isinstance(reviewer_id, str) else ""
        if not cleaned_reviewer_id:
            raise ValidationError("reviewer_id must be non-empty.")

        if self.accounts.get_by_email(normalized_email) is not None:
            raise BusinessRuleViolationError("An account with this email already exists.")
        if self.accounts.get_by_reviewer_id(cleaned_reviewer_id) is not None:
            raise BusinessRuleViolationError("Reviewer ID is already assigned to an account.")

        account = UserAccount(
            email=normalized_email,
            password_hash=hash_password(password),
            role=AccountRole.REVIEWER,
            is_active=is_active,
            customer_id=None,
            reviewer_id=cleaned_reviewer_id,
            reviewer_role=reviewer_role.strip() or "support_supervisor",
        )
        return self.accounts.add(account)

    def reset_password(
        self,
        account_id: int,
        new_password: str,
    ) -> UserAccount:
        """Reset password_hash for an existing account using Argon2id without altering identity."""
        if isinstance(account_id, bool) or not isinstance(account_id, int) or account_id <= 0:
            raise ValidationError("account_id must be a positive integer.")

        account = self.accounts.get_by_id(account_id)
        if account is None:
            raise ResourceNotFoundError("UserAccount", account_id)

        account.password_hash = hash_password(new_password)
        self.session.flush()
        log_event(
            logger,
            logging.INFO,
            "auth.password.reset",
            "Reset password hash for existing account.",
            attributes={"account_id": account.id, "role": account.role.value},
        )
        return account
