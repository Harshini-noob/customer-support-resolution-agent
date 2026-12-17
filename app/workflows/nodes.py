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


class SupportWorkflowNodes:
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

        _node_logger = logging.getLogger(__name__)
        with start_span(
            "investigation_node", attributes={"node.attempt": attempts}
        ) as span:
            log_event(
                _node_logger,
                logging.INFO,
                "agent.started",
                "Starting InvestigationAgent.",
                attributes={"agent": "investigation", "attempt": attempts},
            )
            if attempts > 1:
                get_metrics().record_workflow_retry("investigation")
            t0 = perf_counter()
            result = await self._investigation_agent.run(
                InvestigationAgentRequest(
                    customer_request=state["customer_request"],
                    order_id=state.get("order_id"),
                ),
                context=context,
            )
            inv_dur = perf_counter() - t0
            get_metrics().record_agent_execution(
                agent="investigation",
                status=result.status.value,
                duration_seconds=inv_dur,
                error_category=(
                    result.error.code.value
                    if result.status != AgentStatus.COMPLETED and result.error is not None
                    else None
                ),
            )
            span.set_attribute("agent.status", result.status.value)
            if result.status != AgentStatus.COMPLETED and result.error is not None:
                mark_span_error(
                    span, code=result.error.code.value, message=result.error.message
                )
            log_event(
                _node_logger,
                logging.INFO,
                "agent.completed",
                "Completed InvestigationAgent.",
                attributes={
                    "agent": "investigation",
                    "status": result.status.value,
                    "attempt": attempts,
                    "duration_ms": round((perf_counter() - t0) * 1000.0, 2),
                },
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

    def _build_refund_verification_context(
        self,
        *,
        customer_id: int,
        order_id: int,
        raw_items: Any,
    ) -> RefundVerificationContext:
        """Evaluate trusted payment and refund calculation context without duplicating arithmetic."""
        if self._refund_service is None:
            return RefundVerificationContext(
                order_id=order_id,
                calculation_succeeded=False,
                failure_reason="RefundCalculationService is unavailable.",
            )

        if not isinstance(raw_items, list) or not raw_items:
            return RefundVerificationContext(
                order_id=order_id,
                calculation_succeeded=False,
                failure_reason="No selected refund items provided for refund verification.",
            )

        try:
            item_requests = [RefundItemRequest.model_validate(it) for it in raw_items]
        except Exception:
            return RefundVerificationContext(
                order_id=order_id,
                calculation_succeeded=False,
                failure_reason="Selected refund items contain invalid item IDs or quantities.",
            )

        try:
            verification = self._refund_service._payment_service.get_payment_verification(
                customer_id, order_id
            )
        except (BusinessRuleViolationError, ResourceNotFoundError, ValidationError) as exc:
            return RefundVerificationContext(
                order_id=order_id,
                payment_verified=False,
                calculation_succeeded=False,
                failure_reason=str(exc),
            )

        if not verification.payments:
            return RefundVerificationContext(
                order_id=order_id,
                payment_verified=False,
                calculation_succeeded=False,
                ineligible=False,
                failure_reason="No payment records found for order.",
            )

        observed_statuses = [p.status.value for p in verification.payments]
        if verification.total_remaining_refundable_minor <= 0:
            return RefundVerificationContext(
                order_id=order_id,
                payment_verified=True,
                observed_payment_statuses=observed_statuses,
                total_remaining_refundable_minor=0,
                currency=verification.currency,
                calculation_succeeded=False,
                ineligible=True,
                failure_reason=(
                    "Order has zero remaining refundable balance across captured or "
                    "partially refunded payments."
                ),
            )

        try:
            proposal = self._refund_service.propose_refund(
                customer_id, order_id, item_requests
            )
        except BusinessRuleViolationError as exc:
            msg = str(exc)
            lower_msg = msg.lower()
            is_deterministic_ineligible = (
                "exceeds remaining refundable balance" in lower_msg
                or "no remaining refundable" in lower_msg
                or "already has an active return" in lower_msg
                or "not eligible for refund" in lower_msg
            )
            return RefundVerificationContext(
                order_id=order_id,
                payment_verified=True,
                observed_payment_statuses=observed_statuses,
                total_remaining_refundable_minor=verification.total_remaining_refundable_minor,
                currency=verification.currency,
                calculation_succeeded=False,
                ineligible=is_deterministic_ineligible,
                failure_reason=msg,
            )
        except (ResourceNotFoundError, ValidationError) as exc:
            return RefundVerificationContext(
                order_id=order_id,
                payment_verified=True,
                observed_payment_statuses=observed_statuses,
                total_remaining_refundable_minor=verification.total_remaining_refundable_minor,
                currency=verification.currency,
                calculation_succeeded=False,
                ineligible=False,
                failure_reason=str(exc),
            )

        return RefundVerificationContext(
            order_id=order_id,
            payment_verified=True,
            observed_payment_statuses=observed_statuses,
            total_remaining_refundable_minor=verification.total_remaining_refundable_minor,
            requested_refund_minor=proposal.proposed_refund_minor,
            currency=proposal.currency,
            fifo_allocations=proposal.payment_allocation,
            calculation_succeeded=True,
            eligible=True,
            ineligible=False,
        )

    async def policy_node(
        self, state: SupportWorkflowState, config: RunnableConfig
    ) -> dict[str, Any]:
        """Run PolicyAgent against verified investigation findings."""
        seq = [*state.get("node_sequence", []), "policy_node"]
        errors = list(state.get("errors", []))
        attempts = state.get("policy_attempts", 0) + 1

        trusted_ctx, ctx_err = _extract_trusted_context(state, config)
        if ctx_err is not None or trusted_ctx is None:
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
        raw_requested_cats = list(state.get("requested_policy_categories", []))
        requested_cats = [PolicyCategory(c) for c in raw_requested_cats]
        binding_key = _compute_policy_retrieval_binding_key(
            thread_id=str(state.get("thread_id", "")),
            customer_request=state["customer_request"],
            investigation_result=raw_inv,
            requested_categories=raw_requested_cats,
        )

        prev_pol = state.get("policy_result") or {}
        prev_err_code = (
            (prev_pol.get("error") or {}).get("code")
            if isinstance(prev_pol, dict)
            else None
        )
        raw_cache = state.get("cached_policy_retrieval")
        reusable_snapshot: PolicyRetrievalSnapshot | None = None
        if (
            attempts > 1
            and prev_err_code == PolicyAgentErrorCode.PROVIDER_UNAVAILABLE.value
            and isinstance(raw_cache, dict)
            and raw_cache.get("binding_key") == binding_key
            and isinstance(raw_cache.get("snapshot"), dict)
        ):
            try:
                candidate = PolicyRetrievalSnapshot.model_validate(raw_cache["snapshot"])
                if candidate.evidence_items:
                    reusable_snapshot = candidate
            except Exception:
                reusable_snapshot = None

        retrieval_collector: dict[str, PolicyRetrievalSnapshot] = {}
        _node_logger = logging.getLogger(__name__)
        with start_span("policy_node", attributes={"node.attempt": attempts}) as span:
            log_event(
                _node_logger,
                logging.INFO,
                "agent.started",
                "Starting PolicyAgent.",
                attributes={"agent": "policy", "attempt": attempts},
            )
            if attempts > 1:
                get_metrics().record_workflow_retry("policy")
            t0 = perf_counter()
            eligibility_result = None
            target_order_id = state.get("order_id")
            if (
                self._eligibility_service is not None
                and isinstance(target_order_id, int)
                and target_order_id > 0
            ):
                try:
                    eligibility_result = self._eligibility_service.evaluate_return_eligibility(
                        trusted_ctx.customer_id,
                        target_order_id,
                    )
                except (ResourceNotFoundError, OwnershipError, ValidationError):
                    eligibility_result = None

            base_pol_req = PolicyAgentRequest(
                customer_request=state["customer_request"],
                investigation_result=inv_result,
                requested_categories=requested_cats,
                return_eligibility=eligibility_result,
            )
            refund_verification = None
            is_refund_context = (
                PolicyCategory.REFUND in requested_cats
                or PolicyCategory.REFUND
                in PolicyAgent._infer_categories(base_pol_req, inv_result.verified_facts)
            )
            if (
                self._refund_service is not None
                and is_refund_context
                and isinstance(target_order_id, int)
                and target_order_id > 0
            ):
                refund_verification = self._build_refund_verification_context(
                    customer_id=trusted_ctx.customer_id,
                    order_id=target_order_id,
                    raw_items=state.get("selected_refund_items"),
                )

            pol_req = base_pol_req.model_copy(
                update={"refund_verification": refund_verification}
            )
            if isinstance(self._policy_agent, PolicyAgent):
                pol_result = await self._policy_agent.run(
                    pol_req,
                    cached_retrieval=reusable_snapshot,
                    retrieval_collector=retrieval_collector,
                )
            else:
                pol_result = await self._policy_agent.run(pol_req)
            pol_dur = perf_counter() - t0
            get_metrics().record_agent_execution(
                agent="policy",
                status=pol_result.status.value,
                duration_seconds=pol_dur,
                error_category=pol_result.error.code.value if pol_result.error is not None else None,
            )
            span.set_attribute("agent.status", pol_result.status.value)
            span.set_attribute("policy.citation_count", len(pol_result.supporting_citations))
            if pol_result.error is not None:
                mark_span_error(
                    span, code=pol_result.error.code.value, message=pol_result.error.message
                )
            log_event(
                _node_logger,
                logging.INFO,
                "agent.completed",
                "Completed PolicyAgent.",
                attributes={
                    "agent": "policy",
                    "status": pol_result.status.value,
                    "attempt": attempts,
                    "citation_count": len(pol_result.supporting_citations),
                    "duration_ms": round((perf_counter() - t0) * 1000.0, 2),
                },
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

        next_cached_retrieval: dict[str, Any] | None = None
        if (
            pol_result.error is not None
            and pol_result.error.code == PolicyAgentErrorCode.PROVIDER_UNAVAILABLE
        ):
            snapshot_to_keep = retrieval_collector.get("snapshot") or reusable_snapshot
            if snapshot_to_keep is not None and snapshot_to_keep.evidence_items:
                next_cached_retrieval = {
                    "binding_key": binding_key,
                    "snapshot": snapshot_to_keep.model_dump(mode="json"),
                }

        return {
            "policy_result": pol_result.model_dump(mode="json"),
            "cached_policy_retrieval": next_cached_retrieval,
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

        _node_logger = logging.getLogger(__name__)
        with start_span("resolution_node", attributes={"node.attempt": attempts}) as span:
            log_event(
                _node_logger,
                logging.INFO,
                "agent.started",
                "Starting ResolutionAgent.",
                attributes={"agent": "resolution", "attempt": attempts},
            )
            t0 = perf_counter()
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
            res_dur = perf_counter() - t0
            get_metrics().record_agent_execution(
                agent="resolution",
                status=res_result.status.value,
                duration_seconds=res_dur,
                error_category=res_result.error.code.value if res_result.error is not None else None,
            )
            span.set_attribute("agent.status", res_result.status.value)
            if res_result.error is not None:
                mark_span_error(
                    span, code=res_result.error.code.value, message=res_result.error.message
                )
            log_event(
                _node_logger,
                logging.INFO,
                "agent.completed",
                "Completed ResolutionAgent.",
                attributes={
                    "agent": "resolution",
                    "status": res_result.status.value,
                    "attempt": attempts,
                    "resolution_type": (
                        res_result.proposal.resolution_type.value
                        if res_result.proposal is not None
                        else None
                    ),
                    "proposal_generated": res_result.proposal is not None,
                    "llm_invoked": bool(
                        res_result.audit_metadata.get("llm_invoked")
                        or res_result.audit_metadata.get("llm_provider")
                    ),
                    "duration_ms": round((perf_counter() - t0) * 1000.0, 2),
                },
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
                self._safe_resolution_escalation_reason(
                    safe_result.model_dump(mode="json")
                )
                or self._DEFAULT_RESOLUTION_ESCALATION_REASON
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

    async def risk_assessment_node(
        self, state: SupportWorkflowState, config: RunnableConfig
    ) -> dict[str, Any]:
        """Run deterministic RiskAssessmentService on the validated resolution."""
        seq = [*state.get("node_sequence", []), "risk_assessment_node"]
        errors = list(state.get("errors", []))
        context, ctx_err = _extract_trusted_context(state, config)
        if ctx_err is not None or context is None:
            if ctx_err is not None:
                errors.append(ctx_err.model_dump(mode="json"))
            return {
                "current_stage": WorkflowStage.FAILED.value,
                "workflow_status": WorkflowStatus.FAILED.value,
                "node_sequence": seq,
                "errors": errors,
                "updated_at": _now_iso(),
            }

        assert self._risk_service is not None
        res_result = ResolutionAgentResult.model_validate(state["resolution_result"])
        pol_result = (
            PolicyAgentResult.model_validate(state["policy_result"])
            if state.get("policy_result") is not None
            else None
        )
        risk = self._risk_service.assess(
            res_result,
            policy_result=pol_result,
            ownership_verified=(res_result.customer_id == context.customer_id),
        )
        fingerprint = (
            compute_proposal_fingerprint(
                res_result.proposal,
                customer_id=context.customer_id,
                workflow_id=state["thread_id"],
            )
            if res_result.proposal is not None
            else None
        )
        if self._audit_service is not None:
            try:
                with self._audit_service.transaction():
                    self._audit_service.record_event(
                        workflow_id=state["thread_id"],
                        customer_id=context.customer_id,
                        event_type="risk_assessed",
                        actor_type="system",
                        proposal_fingerprint=fingerprint,
                        metadata={
                            "risk_level": risk.risk_level.value,
                            "automatic_execution_allowed": risk.automatic_execution_allowed,
                            "human_approval_required": risk.human_approval_required,
                            "reason_codes": [c.value for c in risk.reason_codes],
                        },
                    )
            except ServiceError as exc:
                errors.append(
                    WorkflowErrorRecord(
                        stage=WorkflowStage.RISK_ASSESSMENT,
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
        next_stage = WorkflowStage.RISK_ASSESSMENT.value
        next_status = WorkflowStatus.RUNNING.value
        if not risk.human_approval_required and not risk.automatic_execution_allowed:
            next_stage = WorkflowStage.COMPLETED.value
            if (
                res_result.status == ResolutionStatus.NEEDS_INFORMATION
                or (
                    res_result.proposal is not None
                    and res_result.proposal.resolution_type
                    == ResolutionType.REQUEST_INFORMATION
                )
            ):
                next_status = WorkflowStatus.NEEDS_INFORMATION.value
            else:
                next_status = WorkflowStatus.COMPLETED.value

        return {
            "risk_assessment": risk.model_dump(mode="json"),
            "proposal_fingerprint": fingerprint,
            "current_stage": next_stage,
            "workflow_status": next_status,
            "node_sequence": seq,
            "updated_at": _now_iso(),
        }

    async def approval_request_node(
        self, state: SupportWorkflowState, config: RunnableConfig
    ) -> dict[str, Any]:
        """Persist a PENDING human-approval request and pause before execution."""
        seq = [*state.get("node_sequence", []), "approval_request_node"]
        errors = list(state.get("errors", []))
        context, ctx_err = _extract_trusted_context(state, config)
        if ctx_err is not None or context is None or self._approval_service is None:
            if ctx_err is not None:
                errors.append(ctx_err.model_dump(mode="json"))
            return {
                "current_stage": WorkflowStage.FAILED.value,
                "workflow_status": WorkflowStatus.FAILED.value,
                "node_sequence": seq,
                "errors": errors,
                "updated_at": _now_iso(),
            }

        res_result = ResolutionAgentResult.model_validate(state["resolution_result"])
        risk = RiskAssessmentResult.model_validate(state["risk_assessment"])
        if res_result.proposal is None:
            existing_reason = self._clean_text(state.get("escalation_reason"))
            return {
                "current_stage": WorkflowStage.ESCALATION.value,
                "workflow_status": WorkflowStatus.ESCALATED.value,
                "escalation_reason": existing_reason or "No proposal available for approval.",
                "node_sequence": seq,
                "updated_at": _now_iso(),
            }

        try:
            with start_span(
                "approval_request_node",
                attributes={"risk.level": risk.risk_level.value},
            ):
                with self._approval_service.transaction():
                    record = self._approval_service.submit_for_approval(
                        workflow_id=state["thread_id"],
                        customer_id=context.customer_id,
                        proposal=res_result.proposal,
                        risk_assessment=risk,
                        requester_id=f"customer:{context.customer_id}",
                    )
        except ServiceError as exc:
            errors.append(
                WorkflowErrorRecord(
                    stage=WorkflowStage.AWAITING_APPROVAL,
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
        log_event(
            logging.getLogger(__name__),
            logging.INFO,
            "approval.requested",
            "Submitted human approval request.",
            attributes={
                "approval_id": record.approval_id,
                "risk_level": risk.risk_level.value,
                "resolution_type": res_result.proposal.resolution_type.value,
            },
        )
        return {
            "approval_id": record.approval_id,
            "approval_status": record.status.value,
            "proposal_fingerprint": record.proposal_fingerprint,
            "current_stage": WorkflowStage.AWAITING_APPROVAL.value,
            "workflow_status": WorkflowStatus.AWAITING_APPROVAL.value,
            "escalation_reason": None,
            "node_sequence": seq,
            "updated_at": _now_iso(),
        }

    async def execution_node(
        self, state: SupportWorkflowState, config: RunnableConfig
    ) -> dict[str, Any]:
        """Execute an authorized action safely via SafeExecutionService."""
        seq = [*state.get("node_sequence", []), "execution_node"]
        errors = list(state.get("errors", []))
        context, ctx_err = _extract_trusted_context(state, config)
        if ctx_err is not None or context is None or self._execution_service is None:
            if ctx_err is not None:
                errors.append(ctx_err.model_dump(mode="json"))
            return {
                "current_stage": WorkflowStage.FAILED.value,
                "workflow_status": WorkflowStatus.FAILED.value,
                "node_sequence": seq,
                "errors": errors,
                "updated_at": _now_iso(),
            }

        # Idempotent guard: never execute twice if execution_result already succeeded
        existing_exec = state.get("execution_result")
        if existing_exec is not None and existing_exec.get("executed") is True:
            return {
                "current_stage": WorkflowStage.EXECUTION.value,
                "workflow_status": WorkflowStatus.RUNNING.value,
                "node_sequence": seq,
                "updated_at": _now_iso(),
            }

        res_result = ResolutionAgentResult.model_validate(state["resolution_result"])
        risk = RiskAssessmentResult.model_validate(state["risk_assessment"])
        if res_result.proposal is None:
            return {
                "current_stage": WorkflowStage.FAILED.value,
                "workflow_status": WorkflowStatus.FAILED.value,
                "node_sequence": seq,
                "updated_at": _now_iso(),
            }

        if res_result.proposal.resolution_type not in WORKFLOW_EXECUTABLE_RESOLUTION_TYPES:
            action_type = res_result.proposal.resolution_type.value
            errors.append(
                WorkflowErrorRecord(
                    stage=WorkflowStage.EXECUTION,
                    code="unsupported_execution_action",
                    message=f"Automated graph execution does not support {action_type}.",
                ).model_dump(mode="json")
            )
            with start_span(
                "execution_node",
                attributes={"execution.action_type": action_type},
            ) as exec_span:
                mark_span_error(
                    exec_span,
                    code="unsupported_execution_action",
                    message="Unsupported automated execution action.",
                )
            return {
                "approval_status": (
                    ApprovalStatus.APPROVED.value
                    if state.get("approval_id")
                    else state.get("approval_status")
                ),
                "escalation_reason": (
                    f"Resolution type '{action_type}' is not supported for automated "
                    "execution and requires specialist review."
                ),
                "current_stage": WorkflowStage.ESCALATION.value,
                "workflow_status": WorkflowStatus.ESCALATED.value,
                "node_sequence": seq,
                "errors": errors,
                "updated_at": _now_iso(),
            }

        configurable = config.get("configurable") or {}
        auth: ExecutionAuthorization | None = configurable.get("execution_authorization")

        # LOW-risk automatic execution path issues a server-side authorization here
        if auth is None and risk.automatic_execution_allowed and not risk.human_approval_required:
            with start_span(
                "execution.authorize",
                attributes={
                    "execution.action_type": res_result.proposal.resolution_type.value,
                    "risk.level": risk.risk_level.value,
                },
            ):
                fp = state.get("proposal_fingerprint") or compute_proposal_fingerprint(
                    res_result.proposal,
                    customer_id=context.customer_id,
                    workflow_id=state["thread_id"],
                )
                auth = issue_execution_authorization(
                    customer_id=context.customer_id,
                    workflow_id=state["thread_id"],
                    proposal_fingerprint=fp,
                    action_type=res_result.proposal.resolution_type,
                    amount_minor=res_result.proposal.estimated_refund_minor,
                    currency=res_result.proposal.currency,
                    risk_assessment=risk,
                    approval_id=None,
                )

        if auth is None:
            errors.append(
                WorkflowErrorRecord(
                    stage=WorkflowStage.EXECUTION,
                    code="missing_execution_authorization",
                    message="ExecutionAuthorization is required before execution.",
                ).model_dump(mode="json")
            )
            return {
                "current_stage": WorkflowStage.FAILED.value,
                "workflow_status": WorkflowStatus.FAILED.value,
                "node_sequence": seq,
                "errors": errors,
                "updated_at": _now_iso(),
            }

        order_id = res_result.order_id or state.get("order_id")
        if order_id is None:
            errors.append(
                WorkflowErrorRecord(
                    stage=WorkflowStage.EXECUTION,
                    code="missing_order_id",
                    message="order_id is required for execution.",
                ).model_dump(mode="json")
            )
            return {
                "current_stage": WorkflowStage.FAILED.value,
                "workflow_status": WorkflowStatus.FAILED.value,
                "node_sequence": seq,
                "errors": errors,
                "updated_at": _now_iso(),
            }

        _exec_logger = logging.getLogger(__name__)
        with start_span(
            "execution_node",
            attributes={"execution.action_type": res_result.proposal.resolution_type.value},
        ) as exec_span:
            log_event(
                _exec_logger,
                logging.INFO,
                "execution.started",
                "Executing authorized workflow action.",
                attributes={
                    "action_type": res_result.proposal.resolution_type.value,
                    "amount_minor": res_result.proposal.estimated_refund_minor,
                    "currency": res_result.proposal.currency,
                },
            )
            try:
                if res_result.proposal.resolution_type == ResolutionType.REFUND:
                    selected_items = [
                        RefundItemRequest.model_validate(i)
                        for i in state.get("selected_refund_items", [])
                    ]
                    exec_res = self._execution_service.execute_refund(
                        authorization=auth,
                        customer_id=context.customer_id,
                        workflow_id=state["thread_id"],
                        order_id=order_id,
                        proposal=res_result.proposal,
                        selected_items=selected_items,
                    )
                else:
                    errors.append(
                        WorkflowErrorRecord(
                            stage=WorkflowStage.EXECUTION,
                            code="unsupported_execution_action",
                            message=f"Automated graph execution does not support {res_result.proposal.resolution_type.value}.",
                        ).model_dump(mode="json")
                    )
                    mark_span_error(
                        exec_span,
                        code="unsupported_execution_action",
                        message="Unsupported automated execution action.",
                    )
                    return {
                        "approval_status": (
                            ApprovalStatus.APPROVED.value
                            if state.get("approval_id")
                            else state.get("approval_status")
                        ),
                        "escalation_reason": (
                            f"Resolution type '{res_result.proposal.resolution_type.value}' "
                            "is not supported for automated execution and requires specialist review."
                        ),
                        "current_stage": WorkflowStage.ESCALATION.value,
                        "workflow_status": WorkflowStatus.ESCALATED.value,
                        "node_sequence": seq,
                        "errors": errors,
                        "updated_at": _now_iso(),
                    }
            except (BusinessRuleViolationError, OwnershipError, ServiceError) as exc:
                errors.append(
                    WorkflowErrorRecord(
                        stage=WorkflowStage.EXECUTION,
                        code=exc.error_code,
                        message=exc.message,
                    ).model_dump(mode="json")
                )
                mark_span_error(
                    exec_span,
                    code=exc.error_code,
                    message=exc.message,
                    error_type=exc.__class__.__name__,
                )
                return {
                    "current_stage": WorkflowStage.FAILED.value,
                    "workflow_status": WorkflowStatus.FAILED.value,
                    "node_sequence": seq,
                    "errors": errors,
                    "updated_at": _now_iso(),
                }
            exec_span.set_attribute("execution.executed", exec_res.executed)
            exec_span.set_attribute(
                "verification.status", exec_res.verification_status.value
            )
            if exec_res.verification_status == VerificationOutcomeStatus.UNKNOWN:
                mark_span_error(
                    exec_span,
                    code="execution_uncertain",
                    message="Execution outcome is uncertain pending verification.",
                )

        if exec_res.verification_status == VerificationOutcomeStatus.UNKNOWN:
            log_event(
                _exec_logger,
                logging.WARNING,
                "execution.uncertain",
                "Execution outcome is uncertain pending provider verification.",
                attributes={
                    "action_type": exec_res.action_type.value,
                    "verification_status": exec_res.verification_status.value,
                },
            )

        return {
            "execution_result": exec_res.model_dump(mode="json"),
            "approval_status": (
                ApprovalStatus.APPROVED.value
                if state.get("approval_id")
                else state.get("approval_status")
            ),
            "current_stage": WorkflowStage.EXECUTION.value,
            "workflow_status": WorkflowStatus.RUNNING.value,
            "node_sequence": seq,
            "updated_at": _now_iso(),
        }

    async def verification_node(
        self, state: SupportWorkflowState, config: RunnableConfig
    ) -> dict[str, Any]:
        """Verify external execution outcome via OutcomeVerificationService."""
        seq = [*state.get("node_sequence", []), "verification_node"]
        exec_res = SafeExecutionResult.model_validate(state["execution_result"])
        selected_items = [
            RefundItemRequest.model_validate(item)
            for item in (state.get("selected_refund_items") or [])
        ]
        is_multi_leg = (
            exec_res.action_type == ResolutionType.REFUND and len(exec_res.allocations) > 1
        )
        leg_verifications: list[tuple[Any, OutcomeVerificationResult]] = []

        with start_span(
            "verification_node",
            attributes={"execution.action_type": exec_res.action_type.value},
        ) as ver_span:
            if is_multi_leg:
                for leg in exec_res.allocations:
                    if self._verification_service is not None and leg.provider_reference:
                        leg_ver = self._verification_service.verify_payment_refund(
                            leg.provider_reference
                        )
                    else:
                        leg_ver = OutcomeVerificationResult(
                            status=leg.verification_status,
                            provider_reference=leg.provider_reference,
                            payment_id=leg.payment_id,
                            amount_minor=leg.amount_minor,
                            currency=leg.currency,
                            confirmed=(
                                leg.verification_status == VerificationOutcomeStatus.SUCCEEDED
                            ),
                            message=leg.message,
                            verified_at=datetime.now(UTC),
                        )
                    leg_verifications.append((leg, leg_ver))

                statuses = [lv.status for _leg, lv in leg_verifications]
                if (
                    exec_res.executed
                    and leg_verifications
                    and all(
                        lv.status == VerificationOutcomeStatus.SUCCEEDED and lv.confirmed
                        for _leg, lv in leg_verifications
                    )
                ):
                    agg_status = VerificationOutcomeStatus.SUCCEEDED
                    agg_confirmed = True
                    agg_msg = (
                        f"Confirmed split refund across {len(leg_verifications)} payments."
                    )
                elif VerificationOutcomeStatus.UNKNOWN in statuses:
                    agg_status = VerificationOutcomeStatus.UNKNOWN
                    agg_confirmed = False
                    agg_msg = "One or more split refund payment legs have an unknown status."
                elif VerificationOutcomeStatus.PENDING in statuses:
                    agg_status = VerificationOutcomeStatus.PENDING
                    agg_confirmed = False
                    agg_msg = "One or more split refund payment legs are pending confirmation."
                else:
                    agg_status = VerificationOutcomeStatus.FAILED
                    agg_confirmed = False
                    agg_msg = "One or more split refund payment legs failed verification."

                verification = OutcomeVerificationResult(
                    status=agg_status,
                    provider_reference=exec_res.provider_reference,
                    payment_id=exec_res.payment_id,
                    amount_minor=exec_res.amount_minor,
                    currency=exec_res.currency,
                    confirmed=agg_confirmed,
                    message=agg_msg,
                    verified_at=datetime.now(UTC),
                )
            elif (
                self._verification_service is not None
                and exec_res.provider_reference
                and exec_res.action_type == ResolutionType.REFUND
            ):
                verification = self._verification_service.verify_payment_refund(
                    exec_res.provider_reference
                )
            else:
                verification = OutcomeVerificationResult(
                    status=exec_res.verification_status,
                    provider_reference=exec_res.provider_reference,
                    amount_minor=exec_res.amount_minor,
                    currency=exec_res.currency,
                    confirmed=(exec_res.verification_status == VerificationOutcomeStatus.SUCCEEDED),
                    message=exec_res.message,
                    verified_at=datetime.now(UTC),
                )
            ver_span.set_attribute("verification.status", verification.status.value)
            ver_span.set_attribute("verification.confirmed", verification.confirmed)
            if verification.status in (
                VerificationOutcomeStatus.FAILED,
                VerificationOutcomeStatus.UNKNOWN,
            ):
                mark_span_error(
                    ver_span,
                    code=verification.status.value,
                    message=f"Verification ended with status '{verification.status.value}'.",
                )

        log_event(
            logging.getLogger(__name__),
            logging.INFO
            if verification.status == VerificationOutcomeStatus.SUCCEEDED
            else logging.WARNING,
            "execution.verified",
            "Completed execution outcome verification.",
            attributes={
                "verification_status": verification.status.value,
                "confirmed": verification.confirmed,
            },
        )
        if self._audit_service is not None:
            try:
                with self._audit_service.transaction():
                    self._audit_service.record_event(
                        workflow_id=state["thread_id"],
                        customer_id=state["customer_id"],
                        event_type="outcome_verified",
                        actor_type="system",
                        proposal_fingerprint=state.get("proposal_fingerprint"),
                        metadata={
                            "verification_status": verification.status.value,
                            "confirmed": verification.confirmed,
                            "provider_reference": verification.provider_reference,
                        },
                    )
            except ServiceError as exc:
                logging.getLogger(__name__).error(
                    "Verification audit persistence failed (%s).", exc.error_code
                )

        # Always reconcile every confirmed succeeded leg so the ledger stays accurate,
        # even if a later split-payment leg failed or returned unknown.
        reconciliation_error: ServiceError | None = None
        if (
            self._reconciliation_service is not None
            and exec_res.action_type == ResolutionType.REFUND
            and state.get("order_id") is not None
        ):
            try:
                if is_multi_leg:
                    succeeded_legs = [
                        (leg, lv)
                        for leg, lv in leg_verifications
                        if lv.status == VerificationOutcomeStatus.SUCCEEDED
                        and lv.confirmed
                        and leg.provider_reference
                    ]
                    all_legs_succeeded = (
                        verification.status == VerificationOutcomeStatus.SUCCEEDED
                        and verification.confirmed
                        and len(succeeded_legs) == len(leg_verifications)
                    )
                    for idx, (leg, lv) in enumerate(succeeded_legs):
                        attach_items = (
                            selected_items
                            if (all_legs_succeeded and idx == len(succeeded_legs) - 1)
                            else None
                        )
                        self._reconciliation_service.reconcile_refund(
                            payment_id=leg.payment_id,
                            order_id=int(state["order_id"]),
                            customer_id=int(state["customer_id"]),
                            workflow_id=str(state["thread_id"]),
                            approval_id=state.get("approval_id"),
                            provider_refund_reference=str(leg.provider_reference),
                            idempotency_key=leg.idempotency_key,
                            amount_minor=leg.amount_minor,
                            currency=leg.currency,
                            verification_status=lv.status,
                            proposal_fingerprint=state.get("proposal_fingerprint"),
                            refunded_items=attach_items,
                        )
                elif (
                    verification.status == VerificationOutcomeStatus.SUCCEEDED
                    and verification.confirmed
                    and exec_res.provider_reference
                    and exec_res.payment_id is not None
                    and exec_res.amount_minor is not None
                    and exec_res.currency
                ):
                    self._reconciliation_service.reconcile_refund(
                        payment_id=exec_res.payment_id,
                        order_id=int(state["order_id"]),
                        customer_id=int(state["customer_id"]),
                        workflow_id=str(state["thread_id"]),
                        approval_id=state.get("approval_id"),
                        provider_refund_reference=exec_res.provider_reference,
                        idempotency_key=exec_res.idempotency_key,
                        amount_minor=exec_res.amount_minor,
                        currency=exec_res.currency,
                        verification_status=verification.status,
                        proposal_fingerprint=state.get("proposal_fingerprint"),
                        refunded_items=selected_items or None,
                    )
            except ServiceError as exc:
                reconciliation_error = exc

        if reconciliation_error is not None:
            errors = list(state.get("errors", []))
            errors.append(
                WorkflowErrorRecord(
                    stage=WorkflowStage.VERIFICATION,
                    code=reconciliation_error.error_code,
                    message=reconciliation_error.message,
                    retryable=False,
                ).model_dump(mode="json")
            )
            now = _now_iso()
            return {
                "verification_result": verification.model_dump(mode="json"),
                "current_stage": WorkflowStage.VERIFICATION.value,
                "workflow_status": WorkflowStatus.FAILED.value,
                "node_sequence": seq,
                "errors": errors,
                "updated_at": now,
            }

        if verification.status == VerificationOutcomeStatus.SUCCEEDED and verification.confirmed:
            final_status = WorkflowStatus.COMPLETED.value
            final_stage = WorkflowStage.COMPLETED.value
        elif verification.status in (
            VerificationOutcomeStatus.PENDING,
            VerificationOutcomeStatus.UNKNOWN,
        ):
            final_status = WorkflowStatus.PENDING_VERIFICATION.value
            final_stage = WorkflowStage.VERIFICATION.value
        else:
            final_status = WorkflowStatus.FAILED.value
            final_stage = WorkflowStage.FAILED.value

        now = _now_iso()
        return {
            "verification_result": verification.model_dump(mode="json"),
            "current_stage": final_stage,
            "workflow_status": final_status,
            "node_sequence": seq,
            "updated_at": now,
            "completion_metadata": {
                "completed_at": now,
                "verification_status": verification.status.value,
                "confirmed": verification.confirmed,
            },
        }
