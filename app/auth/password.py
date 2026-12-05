from __future__ import annotations

from pwdlib import PasswordHash
from pwdlib.hashers.argon2 import Argon2Hasher

from app.core.config import settings
from app.core.exceptions import ValidationError

_PASSWORD_HASHER = PasswordHash((Argon2Hasher(),))


def validate_password_length(
    password: str,
    *,
    enforce_min: bool = False,
    min_length: int | None = None,
    max_length: int | None = None,
) -> None:
    """Validate password input type and bounds before hashing or verification."""
    if not isinstance(password, str) or not password:
        raise ValidationError("Password must be a non-empty string.")

    resolved_max = max_length if max_length is not None else settings.AUTH_PASSWORD_MAX_LENGTH
    if len(password) > resolved_max:
        raise ValidationError(
            f"Password exceeds maximum allowed length of {resolved_max} characters."
        )

    if enforce_min:
        resolved_min = min_length if min_length is not None else settings.AUTH_PASSWORD_MIN_LENGTH
        if len(password) < resolved_min:
            raise ValidationError(
                f"Password must be at least {resolved_min} characters long."
            )


def hash_password(password: str) -> str:
    """Hash a plaintext password using Argon2id."""
    validate_password_length(password, enforce_min=True)
    return _PASSWORD_HASHER.hash(password)


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored Argon2id hash in constant time."""
    if not isinstance(plain_password, str) or not plain_password:
        return False
    if len(plain_password) > settings.AUTH_PASSWORD_MAX_LENGTH:
        return False
    if not isinstance(password_hash, str) or not password_hash:
        return False
    try:
        return _PASSWORD_HASHER.verify(plain_password, password_hash)
    except Exception:
        return False


def dummy_verify(plain_password: str) -> None:
    """Run a dummy Argon2id verification to mitigate user-enumeration timing."""
    _DUMMY_HASH = (
        "$argon2id$v=19$m=65536,t=3,p=4$"
        "c29tZXNhbHR2YWx1ZQ$AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    )
    verify_password(plain_password, _DUMMY_HASH)
