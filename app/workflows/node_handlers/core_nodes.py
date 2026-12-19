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
from app.schemas.return_eligibility import ReturnEligibilityResult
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
    RefundIneligibleError,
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
    _RETRYABLE_INVESTIGATION_ERRORS,
    _RETRYABLE_POLICY_ERRORS,
    _compute_policy_retrieval_binding_key,
    _extract_trusted_context,
    _now_iso,
)



# Order-level return states that block any further refund on the order.
_ORDER_LEVEL_REFUND_BLOCKING_REASONS = frozenset(
    {"existing_active_return", "return_already_completed"}
)

# RefundIneligibleError reason codes that make a refund deterministically ineligible
# (no LLM judgement needed). Mirrors ReturnEligibilityReasonCode / RefundCalculationService.
_DETERMINISTIC_REFUND_INELIGIBLE_REASONS = frozenset(
    {
        "existing_active_return",
        "return_already_completed",
        "item_already_refunded",
        "quantity_exceeds_remaining",
        "no_remaining_refundable_balance",
        "exceeds_remaining_refundable_balance",
    }
)

class CoreNodesMixin:
    """Investigation, policy assessment, and resolution LangGraph node handlers."""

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
        return_eligibility: ReturnEligibilityResult | None = None,
    ) -> RefundVerificationContext:
        """Evaluate trusted payment and refund calculation context without duplicating arithmetic."""
        if self._refund_service is None:
            return RefundVerificationContext(
                order_id=order_id,
                calculation_succeeded=False,
                failure_reason="RefundCalculationService is unavailable.",
            )

        # An order whose return is already completed or in progress cannot be refunded again,
        # whichever items are selected, so classify it before requiring item selection.
        if (
            return_eligibility is not None
            and return_eligibility.order_id == order_id
            and not return_eligibility.eligible
            and return_eligibility.reason_code.value in _ORDER_LEVEL_REFUND_BLOCKING_REASONS
        ):
            return RefundVerificationContext(
                order_id=order_id,
                calculation_succeeded=False,
                ineligible=True,
                failure_reason=return_eligibility.explanation,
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
            # Classify by the service's stable reason code. An expired return window is
            # deliberately not in the set: POL-RET-001 Section 3 routes it to supervisor review.
            is_deterministic_ineligible = (
                isinstance(exc, RefundIneligibleError)
                and exc.reason_code in _DETERMINISTIC_REFUND_INELIGIBLE_REASONS
            ) or (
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
                    return_eligibility=eligibility_result,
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
