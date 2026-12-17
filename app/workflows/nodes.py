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

from app.workflows.node_handlers.approval_nodes import ApprovalNodesMixin
from app.workflows.node_handlers.core_nodes import CoreNodesMixin
from app.workflows.node_handlers.escalation_nodes import EscalationNodesMixin
from app.workflows.node_handlers.shared import (
    _RETRYABLE_INVESTIGATION_ERRORS,
    _RETRYABLE_POLICY_ERRORS,
    _compute_policy_retrieval_binding_key,
    _extract_trusted_context,
    _now_iso,
)

_REEXPORTED_HELPERS = (
    _RETRYABLE_INVESTIGATION_ERRORS,
    _RETRYABLE_POLICY_ERRORS,
    _compute_policy_retrieval_binding_key,
    _extract_trusted_context,
    _now_iso,
)

class SupportWorkflowNodes(CoreNodesMixin, EscalationNodesMixin, ApprovalNodesMixin):
    """Narrow, stateless LangGraph node handlers delegating to T6 agents."""

    def __init__(
        self,
        investigation_agent: InvestigationAgent,
        policy_agent: PolicyAgent,
        resolution_agent: ResolutionAgent,
        *,
        risk_service: RiskAssessmentService | None = None,
        approval_service: HumanApprovalService | None = None,
        execution_service: SafeExecutionService | None = None,
        verification_service: OutcomeVerificationService | None = None,
        audit_service: AuditService | None = None,
        eligibility_service: ReturnEligibilityService | None = None,
        refund_service: RefundCalculationService | None = None,
        reconciliation_service: RefundReconciliationService | None = None,
        escalation_service: EscalationService | None = None,
    ) -> None:
        self._investigation_agent = investigation_agent
        self._policy_agent = policy_agent
        self._resolution_agent = resolution_agent
        self._risk_service = risk_service
        self._approval_service = approval_service
        self._execution_service = execution_service
        self._verification_service = verification_service
        self._audit_service = audit_service
        self._eligibility_service = eligibility_service
        self._refund_service = refund_service
        self._reconciliation_service = reconciliation_service
        self._escalation_service = escalation_service
