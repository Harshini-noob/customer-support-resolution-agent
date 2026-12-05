from __future__ import annotations

from app.db.models import Customer, Order
from app.services.base import BaseService
from app.services.dependencies import RepositoryBundle
from app.services.exceptions import OwnershipError, ResourceNotFoundError, ValidationError
from app.tools.context import TrustedCustomerContext


def _require_customer_context(
    context: TrustedCustomerContext | None,
) -> TrustedCustomerContext:
    if (
        context is None
        or not isinstance(context, TrustedCustomerContext)
        or not context.is_authenticated
    ):
        raise OwnershipError("Customer", "unauthenticated")
    return context


class CustomerPortalService(BaseService):
    """Read-only customer-scoped service for profile and order queries."""

    def __init__(self, repositories: RepositoryBundle) -> None:
        super().__init__(repositories.session)
        self._repositories = repositories

    def get_profile(self, *, context: TrustedCustomerContext | None) -> Customer:
        """Return the authenticated customer's profile record."""
        verified = _require_customer_context(context)
        customer = self._repositories.customers.get_by_id(verified.customer_id)
        if customer is None:
            raise ResourceNotFoundError("Customer", verified.customer_id)
        return customer

    def list_orders(
        self,
        *,
        context: TrustedCustomerContext | None,
        limit: int = 20,
        offset: int = 0,
    ) -> list[Order]:
        """Return a paginated list of orders owned by the authenticated customer."""
        verified = _require_customer_context(context)
        if offset < 0:
            raise ValidationError("offset must be non-negative.")
        if limit < 1 or limit > 100:
            raise ValidationError("limit must be between 1 and 100.")
        return self._repositories.orders.list_by_customer(
            verified.customer_id,
            limit=limit,
            offset=offset,
        )
