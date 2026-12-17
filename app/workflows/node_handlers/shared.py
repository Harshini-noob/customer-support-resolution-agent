from __future__ import annotations

import logging
from datetime import UTC, datetime
from time import perf_counter
from typing import Any

from langchain_core.runnables import RunnableConfig

from app.observability import get_metrics, log_event, mark_span_error, start_span

from app.agents.investigation_agent import InvestigationAgent
from app.agents.policy_agent import PolicyAgent
from app.agents.policy_agent_schemas import (
    PolicyAgentErrorCode,
    PolicyAgentRequest,
    PolicyAgentResult,
    PolicyAgentStatus,
    PolicyRetrievalSnapshot,
    RefundVerificationContext,
)
from app.agents.resolution_agent import ResolutionAgent
from app.agents.resolution_agent_schemas import (
    ResolutionAgentRequest,
    ResolutionAgentResult,
    ResolutionErrorCode,
    ResolutionStatus,
    ResolutionType,
)
from app.agents.schemas import (
    AgentErrorCode,
    AgentStatus,
    InvestigationAgentRequest,
    InvestigationAgentResult,
)
from app.db.models.enums import ApprovalStatus, PolicyCategory
from app.integrations.execution_authorization import (
    WORKFLOW_EXECUTABLE_RESOLUTION_TYPES,
    ExecutionAuthorization,
    issue_execution_authorization,
)
from app.schemas.refund import RefundItemRequest
from app.schemas.risk_approval import (
    OutcomeVerificationResult,
    RiskAssessmentResult,
    SafeExecutionResult,
    VerificationOutcomeStatus,
)
from app.services.audit_service import AuditService
from app.services.escalation_service import EscalationService
from app.services.exceptions import (
    BusinessRuleViolationError,
    OwnershipError,
    ResourceNotFoundError,
    ServiceError,
    ValidationError,
)
from app.services.refund_calculation_service import RefundCalculationService
from app.services.refund_reconciliation_service import RefundReconciliationService
from app.services.return_eligibility_service import ReturnEligibilityService
from app.services.human_approval_service import (
    HumanApprovalService,
    compute_proposal_fingerprint,
)
from app.services.outcome_verification_service import OutcomeVerificationService
from app.services.risk_assessment_service import RiskAssessmentService
from app.services.safe_execution_service import SafeExecutionService
from app.tools.context import TrustedCustomerContext
from app.workflows.state import (
    SupportWorkflowState,
    WorkflowErrorCode,
    WorkflowErrorRecord,
    WorkflowStage,
    WorkflowStatus,
)


_RETRYABLE_INVESTIGATION_ERRORS = frozenset({AgentErrorCode.PROVIDER_UNAVAILABLE})
_RETRYABLE_POLICY_ERRORS = frozenset(
    {
        PolicyAgentErrorCode.PROVIDER_UNAVAILABLE,
        PolicyAgentErrorCode.RETRIEVAL_UNAVAILABLE,
    }
)


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _compute_policy_retrieval_binding_key(
    *,
    thread_id: str,
    customer_request: str,
    investigation_result: dict[str, Any],
    requested_categories: list[str],
) -> str:
    import hashlib
    import json

    canonical = json.dumps(
        {
            "thread_id": thread_id,
            "customer_request": customer_request,
            "investigation_result": investigation_result,
            "requested_policy_categories": requested_categories,
        },
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _extract_trusted_context(
    state: SupportWorkflowState, config: RunnableConfig
) -> tuple[TrustedCustomerContext | None, WorkflowErrorRecord | None]:
    configurable = config.get("configurable") or {}
    context = configurable.get("trusted_customer_context")
    if (
        context is None
        or not isinstance(context, TrustedCustomerContext)
        or not context.is_authenticated
    ):
        return None, WorkflowErrorRecord(
            stage=WorkflowStage(state.get("current_stage", WorkflowStage.INVESTIGATION)),
            code=WorkflowErrorCode.MISSING_TRUSTED_CONTEXT.value,
            message="Authenticated TrustedCustomerContext is required in RunnableConfig.",
            retryable=False,
        )
    if context.customer_id != state.get("customer_id"):
        return None, WorkflowErrorRecord(
            stage=WorkflowStage(state.get("current_stage", WorkflowStage.INVESTIGATION)),
            code=WorkflowErrorCode.OWNERSHIP_MISMATCH.value,
            message="TrustedCustomerContext customer_id does not match workflow state.",
            retryable=False,
        )
    return context, None
