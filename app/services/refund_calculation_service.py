from __future__ import annotations

from datetime import datetime

from sqlalchemy import func, select

from app.db.models.refunded_order_item import RefundedOrderItem
from app.schemas.refund import (
    PaymentAllocationItem,
    RefundItemDetail,
    RefundItemRequest,
    RefundProposal,
    RefundProposalStatus,
)
from app.services.base import BaseService
from app.services.dependencies import RepositoryBundle
from app.services.exceptions import (
    RefundIneligibleError,
    ResourceNotFoundError,
    ValidationError,
)
from app.services.payment_service import PaymentService
from app.services.return_eligibility_service import ReturnEligibilityService


class RefundCalculationService(BaseService):
    """Read-only service that calculates deterministic refund proposals."""

    def __init__(
        self,
        repositories: RepositoryBundle,
        *,
        eligibility_service: ReturnEligibilityService | None = None,
        payment_service: PaymentService | None = None,
    ) -> None:
        super().__init__(repositories.session)
        self._repositories = repositories
        self._eligibility_service = eligibility_service or ReturnEligibilityService(
            repositories
        )
        self._payment_service = payment_service or PaymentService(repositories)

    @property
    def payment_service(self) -> PaymentService:
        """Expose the underlying read-only PaymentService for balance verification."""
        return self._payment_service

    def propose_refund(
        self,
        customer_id: int,
        order_id: int,
        selected_items: list[RefundItemRequest],
        *,
        evaluated_at: datetime | None = None,
    ) -> RefundProposal:
        """Calculate a non-executed, unapproved refund proposal in integer minor units."""
        if customer_id <= 0:
            raise ValidationError("customer_id must be a positive integer.")
        if order_id <= 0:
            raise ValidationError("order_id must be a positive integer.")
        if not selected_items:
            raise ValidationError("At least one order item must be selected.")

        seen_item_ids: set[int] = set()
        for req in selected_items:
            if req.order_item_id <= 0:
                raise ValidationError("order_item_id must be a positive integer.")
            if req.quantity <= 0:
                raise ValidationError(
                    "Requested refund quantity must be a positive integer."
                )
            if req.order_item_id in seen_item_ids:
                raise ValidationError(
                    f"Duplicate order_item_id {req.order_item_id} in refund request."
                )
            seen_item_ids.add(req.order_item_id)

        customer = self._repositories.customers.get_by_id(customer_id)
        if customer is None:
            raise ResourceNotFoundError("Customer", customer_id)

        order = self._repositories.orders.get_order_with_items(order_id, customer_id)
        if order is None:
            raise ResourceNotFoundError("Order", order_id)

        eligibility = self._eligibility_service.evaluate_return_eligibility(
            customer_id, order.id, evaluated_at=evaluated_at
        )
        if not eligibility.eligible:
            raise RefundIneligibleError(
                eligibility.explanation, reason_code=eligibility.reason_code.value
            )

        items_by_id = {item.id: item for item in order.items}
        refunded_qty_rows = self._repositories.session.execute(
            select(
                RefundedOrderItem.order_item_id,
                func.coalesce(func.sum(RefundedOrderItem.quantity), 0),
            )
            .where(RefundedOrderItem.order_id == order.id)
            .group_by(RefundedOrderItem.order_item_id)
        ).all()
        refunded_qty_by_item = {
            int(item_id): int(qty) for item_id, qty in refunded_qty_rows
        }
        item_details: list[RefundItemDetail] = []
        item_subtotal_minor = 0

        for req in selected_items:
            order_item = items_by_id.get(req.order_item_id)
            if order_item is None:
                raise ValidationError(
                    f"Order item {req.order_item_id} does not belong to order {order.id}."
                )
            if req.quantity > order_item.quantity:
                raise ValidationError(
                    f"Requested quantity ({req.quantity}) exceeds purchased quantity "
                    f"({order_item.quantity}) for order item {order_item.id}."
                )
            already_refunded = refunded_qty_by_item.get(order_item.id, 0)
            remaining_qty = max(0, order_item.quantity - already_refunded)
            if remaining_qty <= 0:
                raise RefundIneligibleError(
                    f"Order item {order_item.id} ({order_item.product_name}) has no remaining "
                    f"refundable quantity (already refunded {already_refunded}/{order_item.quantity}).",
                    reason_code="item_already_refunded",
                )
            if req.quantity > remaining_qty:
                raise RefundIneligibleError(
                    f"Requested quantity ({req.quantity}) exceeds remaining refundable quantity "
                    f"({remaining_qty}) for order item {order_item.id} ({order_item.product_name}; "
                    f"already refunded {already_refunded}/{order_item.quantity}).",
                    reason_code="quantity_exceeds_remaining",
                )

            subtotal_minor = req.quantity * order_item.unit_price_minor
            item_subtotal_minor += subtotal_minor
            item_details.append(
                RefundItemDetail(
                    order_item_id=order_item.id,
                    product_id=order_item.product_id,
                    product_name=order_item.product_name,
                    requested_quantity=req.quantity,
                    purchased_quantity=order_item.quantity,
                    unit_price_minor=order_item.unit_price_minor,
                    subtotal_minor=subtotal_minor,
                )
            )

        if item_subtotal_minor <= 0:
            raise ValidationError("Proposed refund amount must be positive.")

        verification = self._payment_service.get_payment_verification(
            customer_id, order.id
        )
        if verification.total_remaining_refundable_minor <= 0:
            raise RefundIneligibleError(
                f"Order {order.id} has no remaining refundable captured payment balance.",
                reason_code="no_remaining_refundable_balance",
            )
        if item_subtotal_minor > verification.total_remaining_refundable_minor:
            raise RefundIneligibleError(
                f"Requested refund ({item_subtotal_minor} {order.currency}) exceeds "
                f"remaining refundable balance ({verification.total_remaining_refundable_minor} {order.currency}).",
                reason_code="exceeds_remaining_refundable_balance",
            )

        # FIFO chronological allocation across captured/partially refunded payments.
        allocations: list[PaymentAllocationItem] = []
        remaining_to_allocate = item_subtotal_minor
        for payment in verification.payments:
            if remaining_to_allocate <= 0:
                break
            if payment.remaining_refundable_minor <= 0:
                continue
            allocated = min(remaining_to_allocate, payment.remaining_refundable_minor)
            allocations.append(
                PaymentAllocationItem(
                    payment_id=payment.payment_id,
                    provider_reference=payment.provider_reference,
                    allocated_refund_minor=allocated,
                    currency=payment.currency,
                )
            )
            remaining_to_allocate -= allocated

        return RefundProposal(
            customer_id=customer_id,
            order_id=order.id,
            selected_items=item_details,
            item_subtotal_minor=item_subtotal_minor,
            proposed_refund_minor=item_subtotal_minor,
            currency=order.currency,
            payment_allocation=allocations,
            eligibility_result=eligibility,
            reason="Refund proposal calculated from eligible order items and verified captured payment balance.",
            proposal_status=RefundProposalStatus.PROPOSED,
            executed=False,
            approved=False,
        )
