from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from app.db.models.enums import AccountRole


class LoginRequest(BaseModel):
    """Credentials payload for password-based authentication."""

    model_config = ConfigDict(extra="forbid")

    email: str = Field(..., min_length=1, max_length=320)
    password: str = Field(..., min_length=1, max_length=128)


class AuthenticatedAccountResponse(BaseModel):
    """Minimal server-verified account identity returned to authenticated callers."""

    model_config = ConfigDict(frozen=True)

    account_id: int
    email: str
    role: AccountRole
    customer_id: int | None = None
    reviewer_id: str | None = None
    reviewer_role: str | None = None
    is_active: bool


class LoginResponse(BaseModel):
    """Signed access token and minimal account metadata."""

    model_config = ConfigDict(frozen=True)

    access_token: str
    token_type: str = "bearer"
    expires_in: int
    expires_at: datetime
    account: AuthenticatedAccountResponse
