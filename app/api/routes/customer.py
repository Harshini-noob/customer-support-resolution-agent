from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.api.dependencies.workflows import get_support_workflow_service
from app.auth.dependencies import get_trusted_customer_context
from app.db.session import get_db
from app.repositories.workflow_reference_repository import WorkflowReferenceRepository
from app.schemas.customer_api import (
    CustomerOrderItemResponse,
    CustomerOrdersListResponse,
    CustomerOrderSummaryResponse,
    CustomerProfileResponse,
    CustomerWorkflowDetailResponse,
    CustomerWorkflowListResponse,
    CustomerWorkflowRespondRequest,
    to_customer_workflow_detail,
    to_customer_workflow_summary,
)
from app.services.customer_portal_service import CustomerPortalService
from app.services.dependencies import RepositoryBundle, get_repository_bundle
from app.services.exceptions import (
    BusinessRuleViolationError,
    OwnershipError,
    ResourceNotFoundError,
    ServiceError,
    ValidationError,
)
from app.tools.context import TrustedCustomerContext
from app.workflows.service import SupportWorkflowService
from app.workflows.state import WorkflowStartRequest

router = APIRouter(prefix="/api/v1/customer", tags=["customer"])


def _get_customer_portal_service(
    repositories: RepositoryBundle = Depends(get_repository_bundle),
) -> CustomerPortalService:
    return CustomerPortalService(repositories)


def _http_error_from_service(exc: ServiceError) -> HTTPException:
    if isinstance(exc, OwnershipError):
        return HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=exc.message)
    if isinstance(exc, ResourceNotFoundError):
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=exc.message)
    if isinstance(exc, ValidationError):
        return HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=exc.message
        )
    if isinstance(exc, BusinessRuleViolationError):
        return HTTPException(status_code=status.HTTP_409_CONFLICT, detail=exc.message)
    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail="An internal service error occurred.",
    )


@router.get("/profile", response_model=CustomerProfileResponse)
def get_customer_profile(
    context: TrustedCustomerContext = Depends(get_trusted_customer_context),
    portal_service: CustomerPortalService = Depends(_get_customer_portal_service),
) -> CustomerProfileResponse:
    """Return the authenticated customer's basic profile."""
    try:
        customer = portal_service.get_profile(context=context)
    except ServiceError as exc:
        raise _http_error_from_service(exc) from exc

    return CustomerProfileResponse(
        customer_id=customer.id,
        name=customer.name,
        email=customer.email,
        created_at=customer.created_at,
    )


@router.get("/orders", response_model=CustomerOrdersListResponse)
def list_customer_orders(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    context: TrustedCustomerContext = Depends(get_trusted_customer_context),
    portal_service: CustomerPortalService = Depends(_get_customer_portal_service),
) -> CustomerOrdersListResponse:
    """Return a paginated list of orders owned by the authenticated customer."""
    try:
        orders = portal_service.list_orders(
            context=context, limit=limit, offset=offset
        )
    except ServiceError as exc:
        raise _http_error_from_service(exc) from exc

    return CustomerOrdersListResponse(
        orders=[
            CustomerOrderSummaryResponse(
                order_id=o.id,
                status=o.status,
                currency=o.currency,
                total_amount_minor=o.total_amount_minor,
                delivered_at=o.delivered_at,
                created_at=o.created_at,
                items=[
                    CustomerOrderItemResponse(
                        order_item_id=item.id,
                        product_name=item.product_name,
                        quantity=item.quantity,
                        unit_price_minor=item.unit_price_minor,
                    )
                    for item in sorted(o.items, key=lambda i: i.id)
                ],
            )
            for o in orders
        ],
        limit=limit,
        offset=offset,
    )


@router.post(
    "/workflows",
    response_model=CustomerWorkflowDetailResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_customer_workflow(
    payload: WorkflowStartRequest,
    context: TrustedCustomerContext = Depends(get_trusted_customer_context),
    workflow_service: SupportWorkflowService = Depends(get_support_workflow_service),
    session: Session = Depends(get_db),
) -> CustomerWorkflowDetailResponse:
    """Create and execute a support workflow for the authenticated customer."""
    try:
        result = await workflow_service.start_workflow(payload, context=context)
        session.commit()
    except ServiceError as exc:
        raise _http_error_from_service(exc) from exc
    return to_customer_workflow_detail(result)


@router.get("/workflows", response_model=CustomerWorkflowListResponse)
async def list_customer_workflows(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    context: TrustedCustomerContext = Depends(get_trusted_customer_context),
    workflow_service: SupportWorkflowService = Depends(get_support_workflow_service),
) -> CustomerWorkflowListResponse:
    """List workflows belonging exclusively to the authenticated customer."""
    try:
        results = await workflow_service.list_workflows_for_customer(
            context=context, offset=offset, limit=limit
        )
    except ServiceError as exc:
        raise _http_error_from_service(exc) from exc

    return CustomerWorkflowListResponse(
        workflows=[to_customer_workflow_summary(r) for r in results],
        limit=limit,
        offset=offset,
    )


@router.get("/workflows/{thread_id}", response_model=CustomerWorkflowDetailResponse)
async def get_customer_workflow(
    thread_id: str,
    context: TrustedCustomerContext = Depends(get_trusted_customer_context),
    workflow_service: SupportWorkflowService = Depends(get_support_workflow_service),
    session: Session = Depends(get_db),
) -> CustomerWorkflowDetailResponse:
    """Retrieve a customer-owned workflow's customer-safe state."""
    resolved_tid = WorkflowReferenceRepository(session).resolve_thread_id(thread_id)
    try:
        result = await workflow_service.get_workflow_state(resolved_tid, context=context)
    except ServiceError as exc:
        raise _http_error_from_service(exc) from exc
    return to_customer_workflow_detail(result)


@router.post(
    "/workflows/{thread_id}/respond",
    response_model=CustomerWorkflowDetailResponse,
)
async def respond_to_customer_workflow(
    thread_id: str,
    payload: CustomerWorkflowRespondRequest,
    context: TrustedCustomerContext = Depends(get_trusted_customer_context),
    workflow_service: SupportWorkflowService = Depends(get_support_workflow_service),
    session: Session = Depends(get_db),
) -> CustomerWorkflowDetailResponse:
    """Submit customer clarification when a workflow is in NEEDS_INFORMATION status."""
    resolved_tid = WorkflowReferenceRepository(session).resolve_thread_id(thread_id)
    try:
        result = await workflow_service.respond_to_information_request(
            resolved_tid,
            response_text=payload.response_text,
            context=context,
        )
        session.commit()
    except ServiceError as exc:
        raise _http_error_from_service(exc) from exc
    return to_customer_workflow_detail(result)
