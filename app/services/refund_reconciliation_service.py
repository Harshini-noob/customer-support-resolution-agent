from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict
from sqlalchemy import func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.models.enums import PaymentStatus
from app.db.models.order_item import OrderItem
from app.db.models.payment import Payment
from app.db.models.refund_transaction import RefundTransaction
from app.db.models.refunded_order_item import RefundedOrderItem
from app.schemas.refund import RefundItemRequest
from app.schemas.risk_approval import VerificationOutcomeStatus
from app.services.audit_service import AuditService
from app.services.base import BaseService
from app.services.exceptions import (
    BusinessRuleViolationError,
    ResourceNotFoundError,
    ValidationError,
)


class RefundReconciliationResult(BaseModel):
    """Result of an idempotent refund reconciliation against PostgreSQL state."""

    model_config = ConfigDict(frozen=True)

    reconciled: bool
    idempotent_replay: bool
    payment_id: int
    provider_refund_reference: str
    idempotency_key: str
    amount_minor: int
    currency: str
    payment_refunded_amount_minor: int
    payment_status: PaymentStatus
    reconciled_at: datetime


class RefundReconciliationService(BaseService):
    """Idempotent, atomic service reconciling confirmed refunds into Payment balances."""

    def __init__(
        self,
        session: Session,
        *,
        audit_service: AuditService | None = None,
    ) -> None:
        super().__init__(session)
        self._audit = audit_service or AuditService(session)

    def _find_existing(
        self, *, provider_refund_reference: str, idempotency_key: str
    ) -> RefundTransaction | None:
        stmt = select(RefundTransaction).where(
            or_(
                RefundTransaction.provider_refund_reference == provider_refund_reference,
                RefundTransaction.idempotency_key == idempotency_key,
            )
        )
        return self.session.scalar(stmt)

    @staticmethod
    def _validate_replay_consistency(
        existing: RefundTransaction,
        *,
        payment_id: int,
        order_id: int,
        customer_id: int,
        amount_minor: int,
        currency: str,
    ) -> None:
        if (
            existing.payment_id != payment_id
            or existing.order_id != order_id
            or existing.customer_id != customer_id
            or existing.amount_minor != amount_minor
            or existing.currency != currency
        ):
            raise BusinessRuleViolationError(
                "Existing refund ledger record does not match reconciliation parameters."
            )

    def _persist_refunded_items_in_tx(
        self,
        *,
        workflow_id: str,
        order_id: int,
        customer_id: int,
        currency: str,
        refunded_items: list[RefundItemRequest],
    ) -> None:
        """Idempotently record refunded line-item quantities inside the caller's transaction."""
        for req in refunded_items:
            existing_item = self.session.scalar(
                select(RefundedOrderItem).where(
                    RefundedOrderItem.workflow_id == workflow_id,
                    RefundedOrderItem.order_item_id == req.order_item_id,
                )
            )
            if existing_item is not None:
                continue

            order_item = self.session.scalar(
                select(OrderItem)
                .where(OrderItem.id == req.order_item_id, OrderItem.order_id == order_id)
                .with_for_update()
            )
            if order_item is None:
                raise ResourceNotFoundError("OrderItem", req.order_item_id)

            already_refunded = int(
                self.session.scalar(
                    select(func.coalesce(func.sum(RefundedOrderItem.quantity), 0)).where(
                        RefundedOrderItem.order_item_id == order_item.id
                    )
                )
                or 0
            )
            if already_refunded + req.quantity > order_item.quantity:
                raise BusinessRuleViolationError(
                    f"Refunded quantity ({already_refunded + req.quantity}) exceeds purchased "
                    f"quantity ({order_item.quantity}) for order item {order_item.id}."
                )

            item_amount_minor = req.quantity * order_item.unit_price_minor
            if item_amount_minor <= 0:
                continue

            self.session.add(
                RefundedOrderItem(
                    workflow_id=workflow_id,
                    order_id=order_id,
                    order_item_id=order_item.id,
                    customer_id=customer_id,
                    quantity=req.quantity,
                    amount_minor=item_amount_minor,
                    currency=currency,
                )
            )
        self.session.flush()

    def record_refunded_items(
        self,
        *,
        workflow_id: str,
        order_id: int,
        customer_id: int,
        currency: str,
        refunded_items: list[RefundItemRequest],
    ) -> None:
        """Atomically persist refunded line-item quantities (idempotent per workflow & item)."""
        if not refunded_items:
            return
        with self.transaction():
            self._persist_refunded_items_in_tx(
                workflow_id=workflow_id.strip(),
                order_id=order_id,
                customer_id=customer_id,
                currency=currency.strip().upper(),
                refunded_items=refunded_items,
            )

    def reconcile_refund(
        self,
        *,
        payment_id: int,
        order_id: int,
        customer_id: int,
        workflow_id: str,
        provider_refund_reference: str,
        idempotency_key: str,
        amount_minor: int,
        currency: str,
        verification_status: VerificationOutcomeStatus,
        approval_id: str | None = None,
        proposal_fingerprint: str | None = None,
        refunded_items: list[RefundItemRequest] | None = None,
    ) -> RefundReconciliationResult:
        """Atomically record a confirmed refund and update Payment.refunded_amount_minor."""
        if verification_status != VerificationOutcomeStatus.SUCCEEDED:
            raise BusinessRuleViolationError(
                f"Only confirmed SUCCEEDED outcomes can be reconciled (got '{verification_status.value}')."
            )
        if payment_id <= 0 or order_id <= 0 or customer_id <= 0:
            raise ValidationError("payment_id, order_id, and customer_id must be positive.")
        if amount_minor <= 0:
            raise ValidationError("amount_minor must be positive.")

        clean_ref = provider_refund_reference.strip()
        clean_idem = idempotency_key.strip()
        clean_wf = workflow_id.strip()
        clean_cur = currency.strip().upper()
        if not clean_ref or not clean_idem or not clean_wf or len(clean_cur) != 3:
            raise ValidationError("Invalid refund reconciliation reference, key, or currency.")

        try:
            with self.transaction():
                payment = self.session.scalar(
                    select(Payment).where(Payment.id == payment_id).with_for_update()
                )
                existing = self._find_existing(
                    provider_refund_reference=clean_ref, idempotency_key=clean_idem
                )
                if existing is not None:
                    self._validate_replay_consistency(
                        existing,
                        payment_id=payment_id,
                        order_id=order_id,
                        customer_id=customer_id,
                        amount_minor=amount_minor,
                        currency=clean_cur,
                    )
                    locked_payment = (
                        payment
                        if payment is not None and payment.id == existing.payment_id
                        else self.session.get(Payment, existing.payment_id)
                    )
                    if locked_payment is None:
                        raise ResourceNotFoundError("Payment", existing.payment_id)
                    return RefundReconciliationResult(
                        reconciled=True,
                        idempotent_replay=True,
                        payment_id=locked_payment.id,
                        provider_refund_reference=existing.provider_refund_reference,
                        idempotency_key=existing.idempotency_key,
                        amount_minor=existing.amount_minor,
                        currency=existing.currency,
                        payment_refunded_amount_minor=locked_payment.refunded_amount_minor,
                        payment_status=locked_payment.status,
                        reconciled_at=existing.reconciled_at,
                    )

                if payment is None:
                    raise ResourceNotFoundError("Payment", payment_id)
                if payment.order_id != order_id:
                    raise BusinessRuleViolationError(
                        f"Payment {payment_id} does not belong to order {order_id}."
                    )
                if payment.currency.upper() != clean_cur:
                    raise BusinessRuleViolationError(
                        f"Currency mismatch: payment currency is {payment.currency}, refund is {clean_cur}."
                    )
                if payment.status not in (
                    PaymentStatus.CAPTURED,
                    PaymentStatus.PARTIALLY_REFUNDED,
                ):
                    raise BusinessRuleViolationError(
                        f"Payment {payment_id} in status '{payment.status.value}' cannot be refunded."
                    )
                if payment.refunded_amount_minor + amount_minor > payment.amount_minor:
                    raise BusinessRuleViolationError(
                        f"Refund amount {amount_minor} exceeds remaining refundable balance "
                        f"{payment.amount_minor - payment.refunded_amount_minor}."
                    )

                entry = RefundTransaction(
                    provider_refund_reference=clean_ref,
                    idempotency_key=clean_idem,
                    workflow_id=clean_wf,
                    approval_id=approval_id,
                    payment_id=payment.id,
                    order_id=order_id,
                    customer_id=customer_id,
                    amount_minor=amount_minor,
                    currency=clean_cur,
                    provider_outcome=verification_status.value,
                    reconciliation_status="reconciled",
                )
                self.session.add(entry)
                self.session.flush()

                payment.refunded_amount_minor += amount_minor
                payment.status = (
                    PaymentStatus.REFUNDED
                    if payment.refunded_amount_minor >= payment.amount_minor
                    else PaymentStatus.PARTIALLY_REFUNDED
                )
                self.session.flush()

                if refunded_items:
                    self._persist_refunded_items_in_tx(
                        workflow_id=clean_wf,
                        order_id=order_id,
                        customer_id=customer_id,
                        currency=clean_cur,
                        refunded_items=refunded_items,
                    )

                self._audit.record_event(
                    workflow_id=clean_wf,
                    customer_id=customer_id,
                    event_type="refund_reconciled",
                    actor_type="system",
                    proposal_fingerprint=proposal_fingerprint,
                    metadata={
                        "payment_id": payment.id,
                        "provider_refund_reference": clean_ref,
                        "amount_minor": amount_minor,
                        "currency": clean_cur,
                        "payment_refunded_amount_minor": payment.refunded_amount_minor,
                        "payment_status": payment.status.value,
                    },
                )
                return RefundReconciliationResult(
                    reconciled=True,
                    idempotent_replay=False,
                    payment_id=payment.id,
                    provider_refund_reference=clean_ref,
                    idempotency_key=clean_idem,
                    amount_minor=amount_minor,
                    currency=clean_cur,
                    payment_refunded_amount_minor=payment.refunded_amount_minor,
                    payment_status=payment.status,
                    reconciled_at=entry.reconciled_at,
                )
        except IntegrityError as exc:
            # Concurrent worker committed the same provider_refund_reference or idempotency_key
            existing = self._find_existing(
                provider_refund_reference=clean_ref, idempotency_key=clean_idem
            )
            if existing is None:
                raise BusinessRuleViolationError(
                    "Refund reconciliation failed due to database integrity constraint."
                ) from exc
            self._validate_replay_consistency(
                existing,
                payment_id=payment_id,
                order_id=order_id,
                customer_id=customer_id,
                amount_minor=amount_minor,
                currency=clean_cur,
            )
            payment = self.session.get(Payment, existing.payment_id)
            if payment is None:
                raise ResourceNotFoundError("Payment", existing.payment_id) from exc
            return RefundReconciliationResult(
                reconciled=True,
                idempotent_replay=True,
                payment_id=payment.id,
                provider_refund_reference=existing.provider_refund_reference,
                idempotency_key=existing.idempotency_key,
                amount_minor=existing.amount_minor,
                currency=existing.currency,
                payment_refunded_amount_minor=payment.refunded_amount_minor,
                payment_status=payment.status,
                reconciled_at=existing.reconciled_at,
            )
