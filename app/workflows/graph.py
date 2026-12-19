from __future__ import annotations

import logging
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from app.observability import log_event

from app.agents.investigation_agent import InvestigationAgent
from app.agents.policy_agent import PolicyAgent
from app.agents.policy_agent_schemas import (
    PolicyAgentErrorCode,
    PolicyAgentStatus,
)
from app.agents.resolution_agent import ResolutionAgent
from app.agents.resolution_agent_schemas import ResolutionStatus, ResolutionType
from app.agents.schemas import AgentErrorCode, AgentStatus
from app.schemas.risk_approval import RiskAssessmentResult
from app.services.audit_service import AuditService
from app.services.escalation_service import EscalationService
from app.services.human_approval_service import HumanApprovalService
from app.services.outcome_verification_service import OutcomeVerificationService
from app.services.refund_calculation_service import RefundCalculationService
from app.services.refund_reconciliation_service import RefundReconciliationService
from app.services.return_eligibility_service import ReturnEligibilityService
from app.services.risk_assessment_service import RiskAssessmentService
from app.services.safe_execution_service import SafeExecutionService
from app.workflows.nodes import SupportWorkflowNodes
from app.workflows.state import (
    SupportWorkflowState,
    WorkflowConfig,
    WorkflowRoute,
    WorkflowStatus,
)


def make_investigation_router(config: WorkflowConfig):
    """Build deterministic conditional router after investigation_node."""

    def route_after_investigation(state: SupportWorkflowState) -> str:
        if state.get("workflow_status") == WorkflowStatus.FAILED.value:
            return WorkflowRoute.FAIL.value

        raw_inv = state.get("investigation_result")
        if not raw_inv:
            return WorkflowRoute.FAIL.value

        status = raw_inv.get("status")
        if status == AgentStatus.COMPLETED.value:
            return WorkflowRoute.POLICY.value

        error_code = (raw_inv.get("error") or {}).get("code")
        attempts = state.get("investigation_attempts", 0)
        if (
            error_code == AgentErrorCode.PROVIDER_UNAVAILABLE.value
            and attempts <= config.max_investigation_retries
        ):
            return WorkflowRoute.RETRY_INVESTIGATION.value

        if status == AgentStatus.FAILED.value:
            return WorkflowRoute.FAIL.value

        if status in (
            AgentStatus.MAX_ROUNDS_REACHED.value,
            AgentStatus.NEEDS_CLARIFICATION.value,
            AgentStatus.PARTIAL.value,
            AgentStatus.ESCALATED.value,
        ) or raw_inv.get("needs_escalation"):
            return WorkflowRoute.ESCALATE.value

        return WorkflowRoute.FAIL.value

    return route_after_investigation


def make_policy_router(config: WorkflowConfig):
    """Build deterministic conditional router after policy_node."""

    def route_after_policy(state: SupportWorkflowState) -> str:
        if state.get("workflow_status") == WorkflowStatus.FAILED.value:
            return WorkflowRoute.FAIL.value

        raw_pol = state.get("policy_result")
        if not raw_pol:
            return WorkflowRoute.FAIL.value

        status = raw_pol.get("status")
        error_code = (raw_pol.get("error") or {}).get("code")
        attempts = state.get("policy_attempts", 0)

        if (
            status
            in (
                PolicyAgentStatus.FAILED.value,
                PolicyAgentStatus.RETRIEVAL_UNAVAILABLE.value,
            )
            and error_code
            in (
                PolicyAgentErrorCode.PROVIDER_UNAVAILABLE.value,
                PolicyAgentErrorCode.RETRIEVAL_UNAVAILABLE.value,
            )
            and attempts <= config.max_policy_retries
        ):
            return WorkflowRoute.RETRY_POLICY.value

        if status in (
            PolicyAgentStatus.FAILED.value,
            PolicyAgentStatus.RETRIEVAL_UNAVAILABLE.value,
        ):
            return WorkflowRoute.FAIL.value

        if status == PolicyAgentStatus.CONFLICTING_EVIDENCE.value:
            return WorkflowRoute.ESCALATE.value

        if status in (
            PolicyAgentStatus.ASSESSED.value,
            PolicyAgentStatus.UNDETERMINED.value,
            PolicyAgentStatus.NO_RELEVANT_EVIDENCE.value,
        ):
            return WorkflowRoute.RESOLUTION.value

        return WorkflowRoute.FAIL.value

    return route_after_policy


def route_after_resolution(
    state: SupportWorkflowState, *, enable_t8: bool = False
) -> str:
    """Route after resolution_node: failures go to failure_node, T8 goes to risk_assessment."""
    if state.get("workflow_status") == WorkflowStatus.FAILED.value:
        return WorkflowRoute.FAIL.value

    raw_res = state.get("resolution_result")
    if not raw_res or raw_res.get("status") == ResolutionStatus.FAILED.value:
        return WorkflowRoute.FAIL.value

    if enable_t8:
        res_status = raw_res.get("status")
        proposal = raw_res.get("proposal")
        has_proposal = proposal is not None
        proposal_type = (
            proposal.get("resolution_type") if isinstance(proposal, dict) else None
        )
        if (
            proposal_type == ResolutionType.ESCALATION.value
            or res_status == ResolutionStatus.UNDETERMINED.value
            or (
                res_status == ResolutionStatus.REQUIRES_HUMAN_REVIEW.value
                and not has_proposal
            )
            or (
                state.get("workflow_status") == WorkflowStatus.ESCALATED.value
                and not has_proposal
            )
        ):
            decision = WorkflowRoute.ESCALATE.value
        else:
            decision = WorkflowRoute.RISK_ASSESSMENT.value
        log_event(
            logging.getLogger(__name__),
            logging.INFO,
            "workflow.route_after_resolution",
            "Routed workflow after resolution node.",
            attributes={
                "resolution_status": res_status,
                "proposal_generated": has_proposal,
                "resolution_type": proposal_type,
                "workflow_status": state.get("workflow_status"),
                "route_decision": decision,
            },
        )
        return decision

    return WorkflowRoute.END.value


def route_after_risk(state: SupportWorkflowState) -> str:
    """Route after risk_assessment_node based on deterministic risk classification."""
    if state.get("workflow_status") == WorkflowStatus.FAILED.value:
        return WorkflowRoute.FAIL.value
    if state.get("workflow_status") == WorkflowStatus.NEEDS_INFORMATION.value:
        return WorkflowRoute.END.value

    raw_risk = state.get("risk_assessment")
    if not raw_risk:
        return WorkflowRoute.FAIL.value

    risk = RiskAssessmentResult.model_validate(raw_risk)
    if risk.human_approval_required:
        return WorkflowRoute.APPROVAL_REQUEST.value
    if risk.automatic_execution_allowed:
        return WorkflowRoute.EXECUTE.value
    return WorkflowRoute.END.value


def route_after_execution(state: SupportWorkflowState) -> str:
    """Route after execution_node."""
    if state.get("workflow_status") == WorkflowStatus.FAILED.value:
        return WorkflowRoute.FAIL.value
    if state.get("workflow_status") == WorkflowStatus.ESCALATED.value:
        return WorkflowRoute.ESCALATE.value
    if (
        state.get("workflow_status") == WorkflowStatus.COMPLETED.value
        and state.get("execution_result") is None
    ):
        # Approved non-executable decision (return_rejection) finalized without execution.
        return WorkflowRoute.END.value
    if state.get("execution_result") is None:
        return WorkflowRoute.FAIL.value
    return WorkflowRoute.VERIFY.value


def build_support_workflow_graph(
    *,
    investigation_agent: InvestigationAgent,
    policy_agent: PolicyAgent,
    resolution_agent: ResolutionAgent,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    config: WorkflowConfig | None = None,
    interrupt_before: list[str] | None = None,
    risk_service: RiskAssessmentService | None = None,
    approval_service: HumanApprovalService | None = None,
    execution_service: SafeExecutionService | None = None,
    verification_service: OutcomeVerificationService | None = None,
    audit_service: AuditService | None = None,
    eligibility_service: ReturnEligibilityService | None = None,
    refund_service: RefundCalculationService | None = None,
    reconciliation_service: RefundReconciliationService | None = None,
    escalation_service: EscalationService | None = None,
):
    """Compile the stateful ResolveAI LangGraph workflow."""
    wf_config = config or WorkflowConfig()
    enable_t8 = risk_service is not None
    nodes = SupportWorkflowNodes(
        investigation_agent=investigation_agent,
        policy_agent=policy_agent,
        resolution_agent=resolution_agent,
        risk_service=risk_service,
        approval_service=approval_service,
        execution_service=execution_service,
        verification_service=verification_service,
        audit_service=audit_service,
        eligibility_service=eligibility_service,
        refund_service=refund_service,
        reconciliation_service=reconciliation_service,
        escalation_service=escalation_service,
    )

    builder = StateGraph(SupportWorkflowState)
    builder.add_node("investigation_node", nodes.investigation_node)
    builder.add_node("policy_node", nodes.policy_node)
    builder.add_node("resolution_node", nodes.resolution_node)
    builder.add_node("escalation_node", nodes.escalation_node)
    builder.add_node("failure_node", nodes.failure_node)

    if enable_t8:
        builder.add_node("risk_assessment_node", nodes.risk_assessment_node)
        builder.add_node("approval_request_node", nodes.approval_request_node)
        builder.add_node("execution_node", nodes.execution_node)
        builder.add_node("verification_node", nodes.verification_node)

    builder.add_edge(START, "investigation_node")
    builder.add_conditional_edges(
        "investigation_node",
        make_investigation_router(wf_config),
        {
            WorkflowRoute.POLICY.value: "policy_node",
            WorkflowRoute.RETRY_INVESTIGATION.value: "investigation_node",
            WorkflowRoute.ESCALATE.value: "escalation_node",
            WorkflowRoute.FAIL.value: "failure_node",
        },
    )
    builder.add_conditional_edges(
        "policy_node",
        make_policy_router(wf_config),
        {
            WorkflowRoute.RESOLUTION.value: "resolution_node",
            WorkflowRoute.RETRY_POLICY.value: "policy_node",
            WorkflowRoute.ESCALATE.value: "escalation_node",
            WorkflowRoute.FAIL.value: "failure_node",
        },
    )
    if enable_t8:
        builder.add_conditional_edges(
            "resolution_node",
            lambda s: route_after_resolution(s, enable_t8=True),
            {
                WorkflowRoute.FAIL.value: "failure_node",
                WorkflowRoute.ESCALATE.value: "escalation_node",
                WorkflowRoute.RISK_ASSESSMENT.value: "risk_assessment_node",
            },
        )
        builder.add_conditional_edges(
            "risk_assessment_node",
            route_after_risk,
            {
                WorkflowRoute.FAIL.value: "failure_node",
                WorkflowRoute.APPROVAL_REQUEST.value: "approval_request_node",
                WorkflowRoute.EXECUTE.value: "execution_node",
                WorkflowRoute.END.value: END,
            },
        )
        builder.add_edge("approval_request_node", "execution_node")
        builder.add_conditional_edges(
            "execution_node",
            route_after_execution,
            {
                WorkflowRoute.FAIL.value: "failure_node",
                WorkflowRoute.ESCALATE.value: "escalation_node",
                WorkflowRoute.VERIFY.value: "verification_node",
                WorkflowRoute.END.value: END,
            },
        )
        builder.add_edge("verification_node", END)
    else:
        builder.add_conditional_edges(
            "resolution_node",
            route_after_resolution,
            {
                WorkflowRoute.FAIL.value: "failure_node",
                WorkflowRoute.END.value: END,
            },
        )

    builder.add_edge("escalation_node", END)
    builder.add_edge("failure_node", END)

    effective_interrupt_before = list(interrupt_before or [])
    effective_interrupt_after = ["approval_request_node"] if enable_t8 else []

    return builder.compile(
        checkpointer=checkpointer,
        interrupt_before=effective_interrupt_before,
        interrupt_after=effective_interrupt_after,
    )
