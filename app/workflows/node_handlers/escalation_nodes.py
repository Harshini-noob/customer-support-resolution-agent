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

from app.workflows.node_handlers.shared import (
    _extract_trusted_context,
    _now_iso,
)


class EscalationNodesMixin:
    """Escalation classification, persistence, and failure LangGraph node handlers."""

    _DEFAULT_ESCALATION_REASON = "Workflow escalated for human review."
    _DEFAULT_RESOLUTION_ESCALATION_REASON = "Resolution requires human specialist review."
    _GENERIC_ESCALATION_REASONS: frozenset[str] = frozenset(
        {
            _DEFAULT_ESCALATION_REASON,
            _DEFAULT_RESOLUTION_ESCALATION_REASON,
            "Human review required for resolution.",
            "No proposal available for approval.",
        }
    )
    _TECHNICAL_RESOLUTION_ERROR_CODES: frozenset[str] = frozenset(
        {
            ResolutionErrorCode.PROVIDER_UNAVAILABLE.value,
            ResolutionErrorCode.MALFORMED_STRUCTURED_OUTPUT.value,
            ResolutionErrorCode.INTERNAL_SERVICE_ERROR.value,
        }
    )

    @staticmethod
    def _clean_text(value: Any) -> str | None:
        if isinstance(value, str):
            cleaned = value.strip()
            if cleaned:
                return cleaned
        return None

    @classmethod
    def _safe_resolution_escalation_reason(cls, raw_res: dict[str, Any]) -> str | None:
        """Derive a safe escalation reason from resolution_result without leaking technical errors."""
        proposal = raw_res.get("proposal")
        if isinstance(proposal, dict):
            prop_reason = cls._clean_text(proposal.get("rejection_or_escalation_reason"))
            if prop_reason:
                return prop_reason

        raw_err = raw_res.get("error")
        if isinstance(raw_err, dict):
            err_code = str(raw_err.get("code") or "").strip().lower()
            if err_code in cls._TECHNICAL_RESOLUTION_ERROR_CODES:
                return (
                    "Resolution evaluation could not be completed due to a technical issue "
                    "and has been escalated for human review."
                )
            err_msg = cls._clean_text(raw_err.get("message"))
            if err_msg:
                return err_msg

        res_status = raw_res.get("status")
        proposal_type = proposal.get("resolution_type") if isinstance(proposal, dict) else None
        if res_status == ResolutionStatus.FAILED.value:
            return (
                "Resolution evaluation could not be completed and has been escalated "
                "for human review."
            )
        if res_status == ResolutionStatus.UNDETERMINED.value:
            return "Resolution outcome could not be determined and requires human review."
        if (
            res_status == ResolutionStatus.REQUIRES_HUMAN_REVIEW.value
            or proposal_type == ResolutionType.ESCALATION.value
        ):
            return cls._DEFAULT_RESOLUTION_ESCALATION_REASON
        return None

    @staticmethod
    def _extract_unsupported_execution_action(state: SupportWorkflowState) -> str | None:
        """Return action type label if execution escalated due to unsupported action."""
        for err in reversed(state.get("errors") or []):
            if isinstance(err, dict) and err.get("code") == "unsupported_execution_action":
                raw_res = state.get("resolution_result")
                if isinstance(raw_res, dict) and isinstance(raw_res.get("proposal"), dict):
                    res_type = raw_res["proposal"].get("resolution_type")
                    if isinstance(res_type, str) and res_type.strip():
                        return res_type.strip()
                return "unknown"
        return None

    @classmethod
    def _select_escalation_reason(cls, state: SupportWorkflowState) -> str:
        """Select a safe, specific customer-facing escalation reason without leaking internal errors."""
        existing = cls._clean_text(state.get("escalation_reason"))
        if existing and existing not in cls._GENERIC_ESCALATION_REASONS:
            return existing

        unsupported_action = cls._extract_unsupported_execution_action(state)
        if unsupported_action is not None:
            return (
                f"Resolution type '{unsupported_action}' is not supported for automated "
                "execution and requires specialist review."
            )

        raw_pol = state.get("policy_result")
        if isinstance(raw_pol, dict):
            pol_status = raw_pol.get("status")
            uncertainty = cls._clean_text(raw_pol.get("uncertainty_explanation"))
            if pol_status == PolicyAgentStatus.CONFLICTING_EVIDENCE.value:
                return uncertainty or "Conflicting policy evidence requires human review."
            if pol_status == PolicyAgentStatus.UNDETERMINED.value:
                return uncertainty or "Policy eligibility could not be determined and requires human review."
            if pol_status == PolicyAgentStatus.NO_RELEVANT_EVIDENCE.value:
                return uncertainty or "No relevant policy evidence was found; human review is required."
            if pol_status in (
                PolicyAgentStatus.FAILED.value,
                PolicyAgentStatus.RETRIEVAL_UNAVAILABLE.value,
            ):
                return "Policy evaluation could not be completed and has been escalated for human review."

        raw_res = state.get("resolution_result")
        if isinstance(raw_res, dict):
            res_reason = cls._safe_resolution_escalation_reason(raw_res)
            if res_reason is not None:
                return res_reason

        raw_inv = state.get("investigation_result")
        if isinstance(raw_inv, dict):
            inv_status = raw_inv.get("status")
            customer_msg = cls._clean_text(raw_inv.get("customer_facing_response"))
            if inv_status == AgentStatus.NEEDS_CLARIFICATION.value:
                return customer_msg or "Investigation requires additional customer information."
            if inv_status == AgentStatus.PARTIAL.value:
                return "Investigation could not be completed and requires human review."
            if inv_status == AgentStatus.FAILED.value:
                return "Investigation could not be completed due to a technical issue and has been escalated for human review."
            if inv_status == AgentStatus.MAX_ROUNDS_REACHED.value:
                return (
                    customer_msg
                    or "Investigation reached the maximum number of steps and requires human specialist escalation."
                )
            if inv_status == AgentStatus.ESCALATED.value or raw_inv.get("needs_escalation"):
                return "Investigation requires human specialist escalation."

        if existing:
            return existing
        return cls._DEFAULT_ESCALATION_REASON

    @classmethod
    def _derive_escalation_category(
        cls,
        state: SupportWorkflowState,
        *,
        resolved_reason: str | None = None,
    ) -> str:
        """Derive a structured escalation category from workflow state."""
        if cls._extract_unsupported_execution_action(state) is not None:
            return "unsupported_execution_action"
        raw_pol = state.get("policy_result")
        if isinstance(raw_pol, dict):
            pol_status = raw_pol.get("status")
            if pol_status == PolicyAgentStatus.CONFLICTING_EVIDENCE.value:
                return "conflicting_evidence"
            if pol_status == PolicyAgentStatus.UNDETERMINED.value:
                return "undetermined_policy"
            if pol_status == PolicyAgentStatus.NO_RELEVANT_EVIDENCE.value:
                return "no_relevant_evidence"
            if pol_status in (
                PolicyAgentStatus.FAILED.value,
                PolicyAgentStatus.RETRIEVAL_UNAVAILABLE.value,
            ):
                return "policy_unavailable"

        raw_res = state.get("resolution_result")
        if isinstance(raw_res, dict):
            res_status = raw_res.get("status")
            proposal = raw_res.get("proposal")
            proposal_type = (
                proposal.get("resolution_type") if isinstance(proposal, dict) else None
            )
            if (
                res_status == ResolutionStatus.REQUIRES_HUMAN_REVIEW.value
                or proposal_type == ResolutionType.ESCALATION.value
            ):
                reason_text = str(
                    resolved_reason or state.get("escalation_reason") or ""
                ).lower()
                if "special circumstance" in reason_text:
                    return "special_circumstances"
                return "resolution_escalated"
            if res_status == ResolutionStatus.UNDETERMINED.value:
                return "undetermined_resolution"
            if res_status == ResolutionStatus.FAILED.value:
                return "resolution_failed"

        raw_inv = state.get("investigation_result")
        if isinstance(raw_inv, dict):
            inv_status = raw_inv.get("status")
            if inv_status in (
                AgentStatus.PARTIAL.value,
                AgentStatus.FAILED.value,
                AgentStatus.MAX_ROUNDS_REACHED.value,
                AgentStatus.NEEDS_CLARIFICATION.value,
            ):
                return "investigation_incomplete"
            if inv_status == AgentStatus.ESCALATED.value or raw_inv.get("needs_escalation"):
                return "special_circumstances"

        return "general"

    @staticmethod
    def _extract_policy_references(state: SupportWorkflowState) -> list[str]:
        """Extract deduplicated policy document references from policy_result."""
        raw_pol = state.get("policy_result")
        if not isinstance(raw_pol, dict):
            return []
        refs: list[str] = []
        seen: set[str] = set()
        for assessment in raw_pol.get("assessments") or []:
            if not isinstance(assessment, dict):
                continue
            for citation in assessment.get("citations") or []:
                if isinstance(citation, dict):
                    pid = citation.get("policy_id")
                    if isinstance(pid, str) and pid and pid not in seen:
                        seen.add(pid)
                        refs.append(pid)
        for citation in raw_pol.get("supporting_citations") or []:
            if isinstance(citation, dict):
                pid = citation.get("policy_id")
                if isinstance(pid, str) and pid and pid not in seen:
                    seen.add(pid)
                    refs.append(pid)
        return refs

    async def escalation_node(
        self, state: SupportWorkflowState, config: RunnableConfig
    ) -> dict[str, Any]:
        """Finalize workflow in an explicit ESCALATED state and persist EscalationCase."""
        seq = [*state.get("node_sequence", []), "escalation_node"]
        reason = self._select_escalation_reason(state)

        escalation_id: int | None = None
        if self._escalation_service is not None:
            errors = list(state.get("errors", []))
            trusted_ctx, ctx_err = _extract_trusted_context(state, config)
            if ctx_err is not None or trusted_ctx is None:
                if ctx_err is not None:
                    errors.append(ctx_err.model_dump(mode="json"))
                return {
                    "current_stage": WorkflowStage.FAILED.value,
                    "workflow_status": WorkflowStatus.FAILED.value,
                    "node_sequence": seq,
                    "errors": errors,
                    "updated_at": _now_iso(),
                }

            source_stage = str(state.get("current_stage") or WorkflowStage.ESCALATION.value)
            category = self._derive_escalation_category(state, resolved_reason=reason)
            policy_refs = self._extract_policy_references(state)
            try:
                escalation, _created = self._escalation_service.record_escalation(
                    workflow_id=state["thread_id"],
                    customer_id=trusted_ctx.customer_id,
                    escalation_reason=reason,
                    escalation_category=category,
                    source_stage=source_stage,
                    policy_references=policy_refs,
                )
                escalation_id = escalation.id
            except ServiceError as exc:
                errors.append(
                    WorkflowErrorRecord(
                        stage=WorkflowStage.ESCALATION,
                        code=exc.error_code,
                        message=exc.message,
                        retryable=False,
                    ).model_dump(mode="json")
                )
                return {
                    "current_stage": WorkflowStage.FAILED.value,
                    "workflow_status": WorkflowStatus.FAILED.value,
                    "node_sequence": seq,
                    "errors": errors,
                    "updated_at": _now_iso(),
                }

        now = _now_iso()
        completion_metadata: dict[str, Any] = {
            "completed_at": now,
            "escalated": True,
            "human_review_recommended": True,
        }
        if escalation_id is not None:
            completion_metadata["escalation_id"] = escalation_id
        return {
            "current_stage": WorkflowStage.ESCALATION.value,
            "workflow_status": WorkflowStatus.ESCALATED.value,
            "escalation_reason": reason,
            "node_sequence": seq,
            "updated_at": now,
            "completion_metadata": completion_metadata,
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
