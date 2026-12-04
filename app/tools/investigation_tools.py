from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TypeVar

from fastapi import Depends
from pydantic import BaseModel
from sqlalchemy.exc import SQLAlchemyError

from app.db.models.enums import OrderStatus, TicketStatus
from app.schemas.investigation import (
    CustomerSummarySchema,
    InvestigationResult,
    OrderSummarySchema,
)
from app.schemas.ticket import TicketSummary
from app.services.dependencies import RepositoryBundle, get_repository_bundle
from app.services.exceptions import (
    BusinessRuleViolationError,
    DatabaseOperationError,
    OwnershipError,
    ResourceNotFoundError,
    ServiceError,
    ValidationError,
)
from app.services.investigation_service import InvestigationService
from app.services.ticket_service import TicketLifecycleService
from app.tools.registry import ToolDefinition, ToolRegistry
from app.tools.schemas import (
    CustomerOrdersOutput,
    CustomerProfileOutput,
    DEFAULT_INVESTIGATION_HISTORY_LIMIT,
    GetCustomerOrdersInput,
    GetCustomerProfileInput,
    GetOrderDetailsInput,
    InvestigateCustomerInput,
    InvestigateCustomerOutput,
    InvestigationSummary,
    OrderDetailsOutput,
    ToolError,
    ToolOrderDetail,
    ToolOrderItem,
    ToolOrderSummary,
    ToolPaymentSummary,
    ToolResult,
    ToolReturnSummary,
    ToolStatus,
    ToolTicketSummary,
)

logger = logging.getLogger(__name__)

OutputT = TypeVar("OutputT", bound=BaseModel)


def _to_customer_profile(customer: CustomerSummarySchema) -> CustomerProfileOutput:
    return CustomerProfileOutput(
        customer_id=customer.id,
        name=customer.name,
        created_at=customer.created_at,
    )


def _to_order_summary(order: OrderSummarySchema) -> ToolOrderSummary:
    return ToolOrderSummary(
        order_id=order.id,
        status=order.status,
        order_date=order.created_at,
        delivery_date=order.delivered_at,
        total_amount_minor=order.total_amount_minor,
        currency=order.currency,
    )


def _to_ticket_summary(ticket: TicketSummary) -> ToolTicketSummary:
    return ToolTicketSummary(
        ticket_id=ticket.id,
        order_id=ticket.order_id,
        category=ticket.category,
        status=ticket.status,
        summary=ticket.summary,
        created_at=ticket.created_at,
        updated_at=ticket.updated_at,
    )


def _to_order_details_output(result: InvestigationResult) -> OrderDetailsOutput:
    return OrderDetailsOutput(
        customer_id=result.customer.id,
        order=ToolOrderDetail(
            order_id=result.order.id,
            status=result.order.status,
            currency=result.order.currency,
            total_amount_minor=result.order.total_amount_minor,
            order_date=result.order.created_at,
            updated_at=result.order.updated_at,
            delivery_date=result.order.delivered_at,
            is_delivered=(
                result.order.status == OrderStatus.DELIVERED
                or result.order.delivered_at is not None
            ),
        ),
        items=[
            ToolOrderItem(
                item_id=item.id,
                product_id=item.product_id,
                product_name=item.product_name,
                quantity=item.quantity,
                unit_price_minor=item.unit_price_minor,
            )
            for item in result.items
        ],
        payments=[
            ToolPaymentSummary(
                payment_id=payment.id,
                provider_reference=payment.provider_reference,
                status=payment.status,
                amount_minor=payment.amount_minor,
                currency=payment.currency,
                created_at=payment.created_at,
            )
            for payment in result.payments
        ],
        returns=[
            ToolReturnSummary(
                return_id=ret.id,
                status=ret.status,
                inspection_status=ret.inspection_status,
                received_at=ret.received_at,
                created_at=ret.created_at,
            )
            for ret in result.returns
        ],
        tickets=[
            ToolTicketSummary(
                ticket_id=ticket.id,
                order_id=ticket.order_id,
                category=ticket.category,
                status=ticket.status,
                summary=ticket.summary,
                created_at=ticket.created_at,
                updated_at=ticket.updated_at,
            )
            for ticket in result.tickets
        ],
    )


class InvestigationToolset:
    """Read-only customer and order investigation tools backed by T3 services."""

    def __init__(
        self,
        investigation_service: InvestigationService,
        ticket_service: TicketLifecycleService,
    ) -> None:
        self._investigation_service = investigation_service
        self._ticket_service = ticket_service

    def _execute(
        self, tool_name: str, operation: Callable[[], OutputT]
    ) -> ToolResult[OutputT]:
        """Run a read-only service call and map domain exceptions to ToolResult."""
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
        except ValidationError as exc:
            return ToolResult(
                tool_name=tool_name,
                status=ToolStatus.INVALID_INPUT,
                error=ToolError(code=exc.error_code, message=exc.message),
            )
        except BusinessRuleViolationError as exc:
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
                    message="An internal service error occurred while executing the tool.",
                ),
            )

    def get_customer_profile(
        self, params: GetCustomerProfileInput
    ) -> ToolResult[CustomerProfileOutput]:
        """Retrieve non-sensitive profile details for a customer."""

        def _op() -> CustomerProfileOutput:
            history = self._investigation_service.get_customer_order_history(
                params.customer_id, limit=1, offset=0
            )
            return _to_customer_profile(history.customer)

        return self._execute("get_customer_profile", _op)

    def get_customer_orders(
        self, params: GetCustomerOrdersInput
    ) -> ToolResult[CustomerOrdersOutput]:
        """Retrieve a bounded, paginated list of orders for a customer."""

        def _op() -> CustomerOrdersOutput:
            history = self._investigation_service.get_customer_order_history(
                params.customer_id,
                limit=params.limit + 1,
                offset=params.offset,
            )
            has_more = len(history.orders) > params.limit
            bounded = history.orders[: params.limit]
            return CustomerOrdersOutput(
                customer_id=params.customer_id,
                orders=[_to_order_summary(order) for order in bounded],
                limit=params.limit,
                offset=params.offset,
                returned_count=len(bounded),
                has_more=has_more,
            )

        return self._execute("get_customer_orders", _op)

    def get_order_details(
        self, params: GetOrderDetailsInput
    ) -> ToolResult[OrderDetailsOutput]:
        """Retrieve full read-only details for a customer-owned order."""

        def _op() -> OrderDetailsOutput:
            result = self._investigation_service.investigate_order(
                params.customer_id, params.order_id
            )
            return _to_order_details_output(result)

        return self._execute("get_order_details", _op)

    def investigate_customer(
        self, params: InvestigateCustomerInput
    ) -> ToolResult[InvestigateCustomerOutput]:
        """Run a structured read-only customer investigation via InvestigationService."""

        def _op() -> InvestigateCustomerOutput:
            target_order: OrderDetailsOutput | None = None
            payments: list[ToolPaymentSummary] = []
            returns: list[ToolReturnSummary] = []

            if params.order_id is not None:
                inv_result = self._investigation_service.investigate_order(
                    params.customer_id, params.order_id
                )
                target_order = _to_order_details_output(inv_result)
                payments = target_order.payments
                returns = target_order.returns

            order_history = self._investigation_service.get_customer_order_history(
                params.customer_id,
                limit=DEFAULT_INVESTIGATION_HISTORY_LIMIT,
                offset=0,
            )
            ticket_list = self._ticket_service.list_customer_tickets(
                params.customer_id,
                limit=DEFAULT_INVESTIGATION_HISTORY_LIMIT,
                offset=0,
            )

            recent_orders = [_to_order_summary(order) for order in order_history.orders]
            ticket_history = [
                _to_ticket_summary(ticket) for ticket in ticket_list.tickets
            ]
            open_tickets_count = sum(
                1
                for ticket in ticket_history
                if ticket.status
                in (
                    TicketStatus.OPEN,
                    TicketStatus.IN_PROGRESS,
                    TicketStatus.AWAITING_APPROVAL,
                )
            )

            summary = InvestigationSummary(
                has_target_order=target_order is not None,
                target_order_id=(
                    target_order.order.order_id if target_order is not None else None
                ),
                target_order_status=(
                    target_order.order.status if target_order is not None else None
                ),
                recent_orders_count=len(recent_orders),
                ticket_history_count=len(ticket_history),
                open_tickets_count=open_tickets_count,
                payments_count=len(payments),
                returns_count=len(returns),
            )

            return InvestigateCustomerOutput(
                customer=_to_customer_profile(order_history.customer),
                summary=summary,
                target_order=target_order,
                recent_orders=recent_orders,
                ticket_history=ticket_history,
                payments=payments,
                returns=returns,
            )

        return self._execute("investigate_customer", _op)

    def definitions(self) -> list[ToolDefinition]:
        """Return explicit ToolDefinitions for all four investigation tools."""
        return [
            ToolDefinition(
                name="get_customer_profile",
                description=(
                    "Read-only lookup of a customer's minimal non-sensitive profile "
                    "information (customer_id, name, created_at)."
                ),
                input_schema=GetCustomerProfileInput,
                output_schema=CustomerProfileOutput,
                handler=self.get_customer_profile,
                read_only=True,
            ),
            ToolDefinition(
                name="get_customer_orders",
                description=(
                    "Read-only paginated listing of a customer's orders with "
                    "status, dates, and minor-unit totals."
                ),
                input_schema=GetCustomerOrdersInput,
                output_schema=CustomerOrdersOutput,
                handler=self.get_customer_orders,
                read_only=True,
            ),
            ToolDefinition(
                name="get_order_details",
                description=(
                    "Read-only lookup of a customer-owned order including items, "
                    "payments, returns, delivery status, and related tickets."
                ),
                input_schema=GetOrderDetailsInput,
                output_schema=OrderDetailsOutput,
                handler=self.get_order_details,
                read_only=True,
            ),
            ToolDefinition(
                name="investigate_customer",
                description=(
                    "Read-only customer investigation combining profile, recent "
                    "orders, ticket history, and optional order-level payment and "
                    "return details."
                ),
                input_schema=InvestigateCustomerInput,
                output_schema=InvestigateCustomerOutput,
                handler=self.investigate_customer,
                read_only=True,
            ),
        ]


def register_investigation_tools(
    registry: ToolRegistry, toolset: InvestigationToolset
) -> ToolRegistry:
    """Register all read-only investigation tools on an existing ToolRegistry."""
    for definition in toolset.definitions():
        registry.register(definition)
    return registry


def create_investigation_tool_registry(
    repositories: RepositoryBundle,
    *,
    require_trusted_context: bool = True,
) -> ToolRegistry:
    """Construct a ToolRegistry wired to T3 services using an existing RepositoryBundle.

    Trusted customer context is mandatory by default. Context-free execution
    (`require_trusted_context=False`) is an explicit opt-in for isolated tests
    or trusted internal jobs only.
    """
    toolset = InvestigationToolset(
        investigation_service=InvestigationService(repositories),
        ticket_service=TicketLifecycleService(repositories),
    )
    registry = ToolRegistry(require_trusted_context=require_trusted_context)
    return register_investigation_tools(registry, toolset)


def get_investigation_tool_registry(
    repositories: RepositoryBundle = Depends(get_repository_bundle),
) -> ToolRegistry:
    """FastAPI dependency providing a request-scoped, context-enforcing ToolRegistry."""
    return create_investigation_tool_registry(
        repositories, require_trusted_context=True
    )
