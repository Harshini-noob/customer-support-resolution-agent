from __future__ import annotations

import logging

from fastapi import Depends
from sqlalchemy.exc import SQLAlchemyError

from app.schemas.return_eligibility import ReturnEligibilityResult
from app.services.dependencies import RepositoryBundle, get_repository_bundle
from app.services.exceptions import (
    BusinessRuleViolationError,
    DatabaseOperationError,
    OwnershipError,
    ResourceNotFoundError,
    ServiceError,
    ValidationError,
)
from app.services.return_eligibility_service import ReturnEligibilityService
from app.tools.registry import ToolDefinition, ToolRegistry
from app.tools.schemas import (
    CheckReturnEligibilityInput,
    ReturnEligibilityOutput,
    ToolError,
    ToolResult,
    ToolStatus,
)

logger = logging.getLogger(__name__)


def _to_eligibility_output(
    result: ReturnEligibilityResult,
) -> ReturnEligibilityOutput:
    return ReturnEligibilityOutput(
        customer_id=result.customer_id,
        order_id=result.order_id,
        eligible=result.eligible,
        reason_code=result.reason_code,
        explanation=result.explanation,
        delivered_at=result.delivered_at,
        return_window_days=result.return_window_days,
        days_since_delivery=result.days_since_delivery,
        existing_return_status=result.existing_return_status,
        evaluated_at=result.evaluated_at,
    )


class ReturnEligibilityToolset:
    """Read-only return eligibility tool backed by T3 ReturnEligibilityService."""

    def __init__(self, eligibility_service: ReturnEligibilityService) -> None:
        self._eligibility_service = eligibility_service

    def check_return_eligibility(
        self, params: CheckReturnEligibilityInput
    ) -> ToolResult[ReturnEligibilityOutput]:
        """Evaluate deterministic return eligibility for a customer-owned order."""
        tool_name = "check_return_eligibility"
        try:
            result = self._eligibility_service.evaluate_return_eligibility(
                params.customer_id,
                params.order_id,
            )
            return ToolResult(
                tool_name=tool_name,
                status=ToolStatus.SUCCESS,
                data=_to_eligibility_output(result),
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
                    message="An internal service error occurred while evaluating return eligibility.",
                ),
            )

    def definitions(self) -> list[ToolDefinition]:
        """Return explicit ToolDefinition for check_return_eligibility."""
        return [
            ToolDefinition(
                name="check_return_eligibility",
                description=(
                    "Read-only deterministic evaluation of whether a customer-owned "
                    "order is eligible for return. Does not create returns or "
                    "authorize refunds."
                ),
                input_schema=CheckReturnEligibilityInput,
                output_schema=ReturnEligibilityOutput,
                handler=self.check_return_eligibility,
                read_only=True,
                requires_customer_context=True,
            )
        ]


def register_return_eligibility_tools(
    registry: ToolRegistry, toolset: ReturnEligibilityToolset
) -> ToolRegistry:
    """Register return eligibility tools on an existing ToolRegistry."""
    for definition in toolset.definitions():
        registry.register(definition)
    return registry


def create_return_eligibility_tool_registry(
    repositories: RepositoryBundle,
    *,
    require_trusted_context: bool = True,
) -> ToolRegistry:
    """Construct a ToolRegistry with check_return_eligibility registered."""
    toolset = ReturnEligibilityToolset(ReturnEligibilityService(repositories))
    registry = ToolRegistry(require_trusted_context=require_trusted_context)
    return register_return_eligibility_tools(registry, toolset)


def get_return_eligibility_tool_registry(
    repositories: RepositoryBundle = Depends(get_repository_bundle),
) -> ToolRegistry:
    """FastAPI dependency providing a request-scoped, context-enforcing ToolRegistry."""
    return create_return_eligibility_tool_registry(
        repositories, require_trusted_context=True
    )
