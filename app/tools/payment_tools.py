from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TypeVar

from fastapi import Depends
from pydantic import BaseModel
from sqlalchemy.exc import SQLAlchemyError

from app.schemas.refund import (
    OrderPaymentVerification,
    RefundItemRequest,
    RefundProposal,
)
from app.services.dependencies import RepositoryBundle, get_repository_bundle
from app.services.exceptions import (
    BusinessRuleViolationError,
    DatabaseOperationError,
    OwnershipError,
    ResourceNotFoundError,
    ServiceError,
    ValidationError,
)
from app.services.payment_service import PaymentService
from app.services.refund_calculation_service import RefundCalculationService
from app.tools.registry import ToolDefinition, ToolRegistry
from app.tools.return_eligibility_tools import _to_eligibility_output
from app.tools.schemas import (
    CalculateRefundProposalInput,
    GetPaymentSummaryInput,
    PaymentSummaryOutput,
    RefundProposalOutput,
    ToolError,
    ToolOrderPaymentItem,
    ToolPaymentAllocation,
    ToolRefundItemDetail,
    ToolResult,
    ToolStatus,
)

logger = logging.getLogger(__name__)

OutputT = TypeVar("OutputT", bound=BaseModel)


def _to_payment_summary_output(
    verification: OrderPaymentVerification,
) -> PaymentSummaryOutput:
    return PaymentSummaryOutput(
        customer_id=verification.customer_id,
        order_id=verification.order_id,
        currency=verification.currency,
        total_captured_minor=verification.total_captured_minor,
        total_refunded_minor=verification.total_refunded_minor,
        total_remaining_refundable_minor=verification.total_remaining_refundable_minor,
        payments=[
            ToolOrderPaymentItem(
                payment_id=p.payment_id,
                provider_reference=p.provider_reference,
                status=p.status,
                amount_minor=p.amount_minor,
                refunded_amount_minor=p.refunded_amount_minor,
                remaining_refundable_minor=p.remaining_refundable_minor,
                currency=p.currency,
            )
            for p in verification.payments
        ],
    )


def _to_refund_proposal_output(proposal: RefundProposal) -> RefundProposalOutput:
    return RefundProposalOutput(
        customer_id=proposal.customer_id,
        order_id=proposal.order_id,
        selected_items=[
            ToolRefundItemDetail(
                order_item_id=item.order_item_id,
                product_id=item.product_id,
                product_name=item.product_name,
                requested_quantity=item.requested_quantity,
                purchased_quantity=item.purchased_quantity,
                unit_price_minor=item.unit_price_minor,
                subtotal_minor=item.subtotal_minor,
            )
            for item in proposal.selected_items
        ],
        item_subtotal_minor=proposal.item_subtotal_minor,
        proposed_refund_minor=proposal.proposed_refund_minor,
        currency=proposal.currency,
        payment_allocation=[
            ToolPaymentAllocation(
                payment_id=alloc.payment_id,
                provider_reference=alloc.provider_reference,
                allocated_refund_minor=alloc.allocated_refund_minor,
                currency=alloc.currency,
            )
            for alloc in proposal.payment_allocation
        ],
        eligibility_result=_to_eligibility_output(proposal.eligibility_result),
        reason=proposal.reason,
        proposal_status=proposal.proposal_status,
        executed=proposal.executed,
        approved=proposal.approved,
    )


class PaymentRefundToolset:
    """Read-only payment summary and refund proposal tools backed by T3 services."""

    def __init__(
        self,
        payment_service: PaymentService,
        refund_service: RefundCalculationService,
    ) -> None:
        self._payment_service = payment_service
        self._refund_service = refund_service

    def _execute(
        self, tool_name: str, operation: Callable[[], OutputT]
    ) -> ToolResult[OutputT]:
        try:
            data = operation()
            return ToolResult(
                tool_name=tool_name,
                status=ToolStatus.SUCCESS,
                data=data,
            )
        except ResourceNotFoundError as exc:
            return ToolResult(
                tool_name=tool_name,
                status=ToolStatus.NOT_FOUND,
                error=ToolError(code=exc.error_code, message=exc.message),
            )
        except OwnershipError as exc:
            return ToolResult(
                tool_name=tool_name,
                status=ToolStatus.ACCESS_DENIED,
                error=ToolError(code=exc.error_code, message=exc.message),
            )
        except (ValidationError, BusinessRuleViolationError) as exc:
            return ToolResult(
                tool_name=tool_name,
                status=ToolStatus.INVALID_INPUT,
                error=ToolError(code=exc.error_code, message=exc.message),
            )
        except (DatabaseOperationError, SQLAlchemyError, ServiceError, Exception) as exc:
            logger.error(
                "Tool '%s' failed with internal error (%s).",
                tool_name,
                exc.__class__.__name__,
            )
            return ToolResult(
                tool_name=tool_name,
                status=ToolStatus.INTERNAL_ERROR,
                error=ToolError(
                    code="internal_error",
                    message="An internal service error occurred while processing the request.",
                ),
            )

    def get_payment_summary(
        self, params: GetPaymentSummaryInput
    ) -> ToolResult[PaymentSummaryOutput]:
        """Retrieve read-only payment history and refundable balances for an order."""

        def _op() -> PaymentSummaryOutput:
            verification = self._payment_service.get_payment_verification(
                params.customer_id, params.order_id
            )
            return _to_payment_summary_output(verification)

        return self._execute("get_payment_summary", _op)

    def calculate_refund_proposal(
        self, params: CalculateRefundProposalInput
    ) -> ToolResult[RefundProposalOutput]:
        """Calculate a non-executed, unapproved refund proposal in integer minor units."""

        def _op() -> RefundProposalOutput:
            requests = [
                RefundItemRequest(
                    order_item_id=item.order_item_id,
                    quantity=item.quantity,
                )
                for item in params.selected_items
            ]
            proposal = self._refund_service.propose_refund(
                params.customer_id,
                params.order_id,
                requests,
            )
            return _to_refund_proposal_output(proposal)

        return self._execute("calculate_refund_proposal", _op)

    def definitions(self) -> list[ToolDefinition]:
        """Return explicit ToolDefinitions for payment and refund proposal tools."""
        return [
            ToolDefinition(
                name="get_payment_summary",
                description=(
                    "Read-only lookup of payment attempts, refunded amounts, and "
                    "remaining refundable balances for a customer-owned order."
                ),
                input_schema=GetPaymentSummaryInput,
                output_schema=PaymentSummaryOutput,
                handler=self.get_payment_summary,
                read_only=True,
                requires_customer_context=True,
            ),
            ToolDefinition(
                name="calculate_refund_proposal",
                description=(
                    "Read-only calculation of an unapproved, non-executed refund "
                    "proposal with FIFO payment allocation in integer minor units. "
                    "Does not execute refunds or move money."
                ),
                input_schema=CalculateRefundProposalInput,
                output_schema=RefundProposalOutput,
                handler=self.calculate_refund_proposal,
                read_only=True,
                requires_customer_context=True,
            ),
        ]


def register_payment_refund_tools(
    registry: ToolRegistry, toolset: PaymentRefundToolset
) -> ToolRegistry:
    """Register payment summary and refund proposal tools on a ToolRegistry."""
    for definition in toolset.definitions():
        registry.register(definition)
    return registry


def create_payment_refund_tool_registry(
    repositories: RepositoryBundle,
    *,
    require_trusted_context: bool = True,
) -> ToolRegistry:
    """Construct a ToolRegistry with payment and refund proposal tools registered."""
    toolset = PaymentRefundToolset(
        payment_service=PaymentService(repositories),
        refund_service=RefundCalculationService(repositories),
    )
    registry = ToolRegistry(require_trusted_context=require_trusted_context)
    return register_payment_refund_tools(registry, toolset)


def get_payment_refund_tool_registry(
    repositories: RepositoryBundle = Depends(get_repository_bundle),
) -> ToolRegistry:
    """FastAPI dependency providing a request-scoped, context-enforcing ToolRegistry."""
    return create_payment_refund_tool_registry(
        repositories, require_trusted_context=True
    )
