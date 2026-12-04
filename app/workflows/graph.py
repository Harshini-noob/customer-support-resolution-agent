from __future__ import annotations

from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from app.agents.investigation_agent import InvestigationAgent
from app.agents.policy_agent import PolicyAgent
from app.agents.policy_agent_schemas import (
    PolicyAgentErrorCode,
    PolicyAgentStatus,
)
from app.agents.resolution_agent import ResolutionAgent
from app.agents.resolution_agent_schemas import ResolutionStatus
from app.agents.schemas import AgentErrorCode, AgentStatus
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

        if status == AgentStatus.MAX_ROUNDS_REACHED.value or raw_inv.get("needs_escalation"):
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


def route_after_resolution(state: SupportWorkflowState) -> str:
    """Route after resolution_node: failures go to failure_node, others end."""
    if state.get("workflow_status") == WorkflowStatus.FAILED.value:
        return WorkflowRoute.FAIL.value

    raw_res = state.get("resolution_result")
    if not raw_res or raw_res.get("status") == ResolutionStatus.FAILED.value:
        return WorkflowRoute.FAIL.value

    return WorkflowRoute.END.value


def build_support_workflow_graph(
    *,
    investigation_agent: InvestigationAgent,
    policy_agent: PolicyAgent,
    resolution_agent: ResolutionAgent,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    config: WorkflowConfig | None = None,
    interrupt_before: list[str] | None = None,
):
    """Compile the stateful ResolveAI LangGraph workflow."""
    wf_config = config or WorkflowConfig()
    nodes = SupportWorkflowNodes(
        investigation_agent=investigation_agent,
        policy_agent=policy_agent,
        resolution_agent=resolution_agent,
    )

    builder = StateGraph(SupportWorkflowState)
    builder.add_node("investigation_node", nodes.investigation_node)
    builder.add_node("policy_node", nodes.policy_node)
    builder.add_node("resolution_node", nodes.resolution_node)
    builder.add_node("escalation_node", nodes.escalation_node)
    builder.add_node("failure_node", nodes.failure_node)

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

    return builder.compile(
        checkpointer=checkpointer,
        interrupt_before=interrupt_before or [],
    )
