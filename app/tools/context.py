from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final

# Module-private capability sentinel. Python object construction is not
# cryptographically unforgeable; the security boundary comes from ensuring
# only trusted server-side authentication/dependency code calls
# create_trusted_customer_context() and passes the context to ToolRegistry.
_TRUSTED_CONTEXT_TOKEN: Final[object] = object()


@dataclass(frozen=True, slots=True)
class TrustedCustomerContext:
    """Server-side customer identity context.

    This class is intentionally separated from Pydantic tool input schemas so
    neither LLM tool arguments nor API request bodies can deserialize into it.
    """

    customer_id: int
    auth_source: str
    _is_authenticated: bool = field(default=False, repr=False)
    _token: object = field(default=None, repr=False, compare=False)

    @property
    def is_authenticated(self) -> bool:
        """Return True only when issued by the trusted server factory."""
        return (
            self._is_authenticated is True
            and self._token is _TRUSTED_CONTEXT_TOKEN
            and isinstance(self.customer_id, int)
            and not isinstance(self.customer_id, bool)
            and self.customer_id > 0
            and isinstance(self.auth_source, str)
            and bool(self.auth_source.strip())
        )


def create_trusted_customer_context(
    customer_id: int,
    *,
    auth_source: str,
    authenticated: bool,
) -> TrustedCustomerContext:
    """Trusted server-side factory for constructing TrustedCustomerContext.

    Callers must explicitly supply `authenticated` (there is no True default)
    and a non-empty `auth_source` identifying the server verification boundary.
    """
    if isinstance(customer_id, bool) or not isinstance(customer_id, int) or customer_id <= 0:
        raise ValueError("customer_id must be a positive integer.")
    if not isinstance(auth_source, str) or not auth_source.strip():
        raise ValueError("auth_source must be a non-empty string.")
    if not isinstance(authenticated, bool):
        raise ValueError("authenticated must be a boolean.")

    return TrustedCustomerContext(
        customer_id=customer_id,
        auth_source=auth_source.strip(),
        _is_authenticated=authenticated,
        _token=_TRUSTED_CONTEXT_TOKEN if authenticated else None,
    )
