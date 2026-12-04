from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from langchain_core.runnables import RunnableConfig

from app.agents.investigation_agent import InvestigationAgent
from app.agents.policy_agent import PolicyAgent
from app.agents.policy_agent_schemas import (
    PolicyAgentErrorCode,
    PolicyAgentRequest,
    PolicyAgentResult,
    PolicyAgentStatus,
)
from app.agents.resolution_agent import ResolutionAgent
from app.agents.resolution_agent_schemas import (
    ResolutionAgentRequest,
    ResolutionAgentResult,
    ResolutionStatus,
)
from app.agents.schemas import (
    AgentErrorCode,
    AgentStatus,
    InvestigationAgentRequest,
    InvestigationAgentResult,
)
from app.db.models.enums import PolicyCategory
from app.schemas.refund import RefundItemRequest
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


class SupportWorkflowNodes:
    """Narrow, stateless LangGraph node handlers delegating to T6 agents."""

    def __init__(
        self,
        investigation_agent: InvestigationAgent,
        policy_agent: PolicyAgent,
        resolution_agent: ResolutionAgent,
    ) -> None:
        self._investigation_agent = investigation_agent
        self._policy_agent = policy_agent
        self._resolution_agent = resolution_agent

    async def investigation_node(
        self, state: SupportWorkflowState, config: RunnableConfig
    ) -> dict[str, Any]:
        """Run InvestigationAgent and record structured findings."""
        seq = [*state.get("node_sequence", []), "investigation_node"]
        errors = list(state.get("errors", []))
        attempts = state.get("investigation_attempts", 0) + 1

        context, ctx_err = _extract_trusted_context(state, config)
        if ctx_err is not None or context is None:
            if ctx_err is not None:
                errors.append(ctx_err.model_dump(mode="json"))
            return {
                "current_stage": WorkflowStage.FAILED.value,
                "workflow_status": WorkflowStatus.FAILED.value,
                "investigation_attempts": attempts,
                "node_sequence": seq,
                "errors": errors,
                "updated_at": _now_iso(),
            }

        result = await self._investigation_agent.run(
            InvestigationAgentRequest(customer_request=state["customer_request"]),
            context=context,
        )
        # Never allow agent output to alter server-controlled customer_id
        safe_result = result.model_copy(update={"customer_id": context.customer_id})

        if safe_result.status != AgentStatus.COMPLETED and safe_result.error is not None:
            retryable = safe_result.error.code in _RETRYABLE_INVESTIGATION_ERRORS
            errors.append(
                WorkflowErrorRecord(
                    stage=WorkflowStage.INVESTIGATION,
                    code=safe_result.error.code.value,
                    message=safe_result.error.message,
                    retryable=retryable,
                ).model_dump(mode="json")
            )

        return {
            "investigation_result": safe_result.model_dump(mode="json"),
            "current_stage": WorkflowStage.INVESTIGATION.value,
            "workflow_status": WorkflowStatus.RUNNING.value,
            "investigation_attempts": attempts,
            "node_sequence": seq,
            "errors": errors,
            "updated_at": _now_iso(),
        }

    async def policy_node(
        self, state: SupportWorkflowState, config: RunnableConfig
    ) -> dict[str, Any]:
        """Run PolicyAgent against verified investigation findings."""
        seq = [*state.get("node_sequence", []), "policy_node"]
        errors = list(state.get("errors", []))
        attempts = state.get("policy_attempts", 0) + 1

        _, ctx_err = _extract_trusted_context(state, config)
        if ctx_err is not None:
            errors.append(ctx_err.model_dump(mode="json"))
            return {
                "current_stage": WorkflowStage.FAILED.value,
                "workflow_status": WorkflowStatus.FAILED.value,
                "policy_attempts": attempts,
                "node_sequence": seq,
                "errors": errors,
                "updated_at": _now_iso(),
            }

        raw_inv = state.get("investigation_result")
        if raw_inv is None:
            errors.append(
                WorkflowErrorRecord(
                    stage=WorkflowStage.POLICY,
                    code=WorkflowErrorCode.INVALID_THREAD_STATE.value,
                    message="Missing investigation_result before policy_node.",
                ).model_dump(mode="json")
            )
            return {
                "current_stage": WorkflowStage.FAILED.value,
                "workflow_status": WorkflowStatus.FAILED.value,
                "policy_attempts": attempts,
                "node_sequence": seq,
                "errors": errors,
                "updated_at": _now_iso(),
            }

        inv_result = InvestigationAgentResult.model_validate(raw_inv)
        requested_cats = [
            PolicyCategory(c) for c in state.get("requested_policy_categories", [])
        ]
        pol_result = await self._policy_agent.run(
            PolicyAgentRequest(
                customer_request=state["customer_request"],
                investigation_result=inv_result,
                requested_categories=requested_cats,
            )
        )

        if pol_result.error is not None:
            retryable = pol_result.error.code in _RETRYABLE_POLICY_ERRORS
            errors.append(
                WorkflowErrorRecord(
                    stage=WorkflowStage.POLICY,
                    code=pol_result.error.code.value,
                    message=pol_result.error.message,
                    retryable=retryable,
                ).model_dump(mode="json")
            )

        return {
            "policy_result": pol_result.model_dump(mode="json"),
            "current_stage": WorkflowStage.POLICY.value,
            "workflow_status": WorkflowStatus.RUNNING.value,
            "policy_attempts": attempts,
            "node_sequence": seq,
            "errors": errors,
            "updated_at": _now_iso(),
        }

    async def resolution_node(
        self, state: SupportWorkflowState, config: RunnableConfig
    ) -> dict[str, Any]:
        """Run ResolutionAgent with deterministic T3 business validation."""
        seq = [*state.get("node_sequence", []), "resolution_node"]
        errors = list(state.get("errors", []))
        attempts = state.get("resolution_attempts", 0) + 1

        context, ctx_err = _extract_trusted_context(state, config)
        if ctx_err is not None or context is None:
            if ctx_err is not None:
                errors.append(ctx_err.model_dump(mode="json"))
            return {
                "current_stage": WorkflowStage.FAILED.value,
                "workflow_status": WorkflowStatus.FAILED.value,
                "resolution_attempts": attempts,
                "node_sequence": seq,
                "errors": errors,
                "updated_at": _now_iso(),
            }

        raw_inv = state.get("investigation_result")
        raw_pol = state.get("policy_result")
        if raw_inv is None or raw_pol is None:
            errors.append(
                WorkflowErrorRecord(
                    stage=WorkflowStage.RESOLUTION,
                    code=WorkflowErrorCode.INVALID_THREAD_STATE.value,
                    message="Missing upstream agent results before resolution_node.",
                ).model_dump(mode="json")
            )
            return {
                "current_stage": WorkflowStage.FAILED.value,
                "workflow_status": WorkflowStatus.FAILED.value,
                "resolution_attempts": attempts,
                "node_sequence": seq,
                "errors": errors,
                "updated_at": _now_iso(),
            }

        inv_result = InvestigationAgentResult.model_validate(raw_inv)
        pol_result = PolicyAgentResult.model_validate(raw_pol)
        selected_items = [
            RefundItemRequest.model_validate(item)
            for item in state.get("selected_refund_items", [])
        ]

        res_result = await self._resolution_agent.run(
            ResolutionAgentRequest(
                customer_request=state["customer_request"],
                investigation_result=inv_result,
                policy_result=pol_result,
                order_id=state.get("order_id"),
                selected_refund_items=selected_items,
            ),
            context=context,
        )
        safe_result = res_result.model_copy(update={"customer_id": context.customer_id})

        if safe_result.error is not None:
            errors.append(
                WorkflowErrorRecord(
                    stage=WorkflowStage.RESOLUTION,
                    code=safe_result.error.code.value,
                    message=safe_result.error.message,
                    retryable=False,
                ).model_dump(mode="json")
            )

        if safe_result.status == ResolutionStatus.FAILED:
            next_stage = WorkflowStage.RESOLUTION.value
            next_status = WorkflowStatus.RUNNING.value
            escalation_reason = state.get("escalation_reason")
        elif safe_result.status in (
            ResolutionStatus.REQUIRES_HUMAN_REVIEW,
            ResolutionStatus.UNDETERMINED,
        ):
            next_stage = WorkflowStage.ESCALATION.value
            next_status = WorkflowStatus.ESCALATED.value
            escalation_reason = (
                safe_result.proposal.rejection_or_escalation_reason
                if safe_result.proposal
                and safe_result.proposal.rejection_or_escalation_reason
                else (
                    safe_result.error.message
                    if safe_result.error
                    else "Human review required for resolution."
                )
            )
        else:
            # VALIDATED, PROPOSED, NEEDS_INFORMATION, REJECTED are valid completed outcomes
            next_stage = WorkflowStage.COMPLETED.value
            next_status = WorkflowStatus.COMPLETED.value
            escalation_reason = None

        now = _now_iso()
        return {
            "resolution_result": safe_result.model_dump(mode="json"),
            "current_stage": next_stage,
            "workflow_status": next_status,
            "resolution_attempts": attempts,
            "node_sequence": seq,
            "errors": errors,
            "escalation_reason": escalation_reason,
            "updated_at": now,
            "completion_metadata": {
                "completed_at": now,
                "resolution_status": safe_result.status.value,
                "human_review_recommended": safe_result.human_review_recommended,
            },
        }

    async def escalation_node(
        self, state: SupportWorkflowState, config: RunnableConfig
    ) -> dict[str, Any]:
        """Finalize workflow in an explicit ESCALATED state."""
        seq = [*state.get("node_sequence", []), "escalation_node"]
        reason = state.get("escalation_reason")
        if not reason:
            raw_pol = state.get("policy_result")
            raw_inv = state.get("investigation_result")
            if raw_pol and raw_pol.get("status") == PolicyAgentStatus.CONFLICTING_EVIDENCE.value:
                reason = "Conflicting policy evidence requires human review."
            elif raw_inv and raw_inv.get("needs_escalation"):
                reason = (
                    (raw_inv.get("error") or {}).get("message")
                    or "Investigation requires human specialist escalation."
                )
            else:
                reason = "Workflow escalated for human review."

        now = _now_iso()
        return {
            "current_stage": WorkflowStage.ESCALATION.value,
            "workflow_status": WorkflowStatus.ESCALATED.value,
            "escalation_reason": reason,
            "node_sequence": seq,
            "updated_at": now,
            "completion_metadata": {
                "completed_at": now,
                "escalated": True,
                "human_review_recommended": True,
            },
        }

    async def failure_node(
        self, state: SupportWorkflowState, config: RunnableConfig
    ) -> dict[str, Any]:
        """Finalize workflow in an explicit FAILED state without masking errors."""
        seq = [*state.get("node_sequence", []), "failure_node"]
        now = _now_iso()
        return {
            "current_stage": WorkflowStage.FAILED.value,
            "workflow_status": WorkflowStatus.FAILED.value,
            "node_sequence": seq,
            "updated_at": now,
            "completion_metadata": {
                "completed_at": now,
                "failed": True,
            },
        }
