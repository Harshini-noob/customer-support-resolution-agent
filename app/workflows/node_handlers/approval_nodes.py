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


class ApprovalNodesMixin:
    """Risk assessment, approval request, safe execution, and verification node handlers."""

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

        if (
            res_result.proposal.resolution_type == ResolutionType.RETURN_REJECTION
            and state.get("approval_id")
            and self._approval_service is not None
        ):
            finalized = self._finalize_approved_rejection(
                state, context=context, res_result=res_result, seq=seq, errors=errors
            )
            if finalized is not None:
                return finalized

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

    def _finalize_approved_rejection(
        self,
        state: SupportWorkflowState,
        *,
        context: TrustedCustomerContext,
        res_result: ResolutionAgentResult,
        seq: list[str],
        errors: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        """Complete a reviewer-approved return_rejection without any external execution.

        Returns None when the approval cannot be verified so the caller falls back to the
        existing fail-safe escalation path.
        """
        assert self._approval_service is not None
        assert res_result.proposal is not None
        approval_id = str(state["approval_id"])
        try:
            with self._approval_service.transaction():
                self._approval_service.finalize_approved_rejection(
                    approval_id,
                    customer_id=context.customer_id,
                    workflow_id=state["thread_id"],
                    proposal=res_result.proposal,
                )
        except ServiceError as exc:
            errors.append(
                WorkflowErrorRecord(
                    stage=WorkflowStage.EXECUTION,
                    code=exc.error_code,
                    message=exc.message,
                    retryable=False,
                ).model_dump(mode="json")
            )
            log_event(
                logging.getLogger(__name__),
                logging.WARNING,
                "return_rejection.finalize_failed",
                "Approved return_rejection could not be finalized; escalating.",
                attributes={"approval_id": approval_id, "error_code": exc.error_code},
            )
            return None

        proposal = res_result.proposal
        now = _now_iso()
        log_event(
            logging.getLogger(__name__),
            logging.INFO,
            "return_rejection.finalized",
            "Finalized reviewer-approved return rejection without execution.",
            attributes={"approval_id": approval_id},
        )
        return {
            "approval_status": ApprovalStatus.APPROVED.value,
            "escalation_reason": None,
            "current_stage": WorkflowStage.COMPLETED.value,
            "workflow_status": WorkflowStatus.COMPLETED.value,
            "node_sequence": seq,
            "errors": errors,
            "updated_at": now,
            "completion_metadata": {
                "completed_at": now,
                "outcome": "return_rejection_finalized",
                "approval_id": approval_id,
                "customer_explanation": proposal.rejection_or_escalation_reason
                or proposal.explanation,
                "policy_ids": list(proposal.applicable_policy_ids),
                "executed": False,
            },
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
