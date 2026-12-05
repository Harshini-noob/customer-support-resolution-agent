from __future__ import annotations

import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from app.agents.investigation_agent import InvestigationAgent
from app.agents.policy_agent import PolicyAgent
from app.agents.policy_agent_schemas import PolicyAgentResult
from app.agents.resolution_agent import ResolutionAgent
from app.agents.resolution_agent_schemas import ResolutionAgentResult
from app.agents.schemas import InvestigationAgentResult
from app.core.config import settings
from app.db.models.enums import ApprovalStatus
from app.integrations.execution_authorization import ExecutionAuthorization
from app.observability import (
    correlation_scope,
    get_current_traceparent,
    get_metrics,
    hash_customer_id,
    log_event,
    mark_span_error,
    parse_traceparent_to_link,
    start_span,
)
from app.schemas.risk_approval import (
    OutcomeVerificationResult,
    RiskAssessmentResult,
    SafeExecutionResult,
    TrustedReviewerContext,
)
from app.services.audit_service import AuditService
from app.services.exceptions import (
    BusinessRuleViolationError,
    OwnershipError,
    ResourceNotFoundError,
    ValidationError,
)
from app.services.human_approval_service import (
    HumanApprovalService,
    compute_proposal_fingerprint,
)
from app.services.outcome_verification_service import OutcomeVerificationService
from app.services.risk_assessment_service import RiskAssessmentService
from app.services.safe_execution_service import SafeExecutionService
from app.tools.context import TrustedCustomerContext
from app.workflows.graph import build_support_workflow_graph
from app.workflows.state import (
    SupportWorkflowState,
    WorkflowConfig,
    WorkflowErrorRecord,
    WorkflowExecutionResult,
    WorkflowStage,
    WorkflowStartRequest,
    WorkflowStatus,
)


@asynccontextmanager
async def open_sqlite_checkpointer(
    db_path: str | Path | None = None,
) -> AsyncIterator[AsyncSqliteSaver]:
    """Open an AsyncSqliteSaver backed by a local SQLite database file."""
    raw_path = str(db_path or settings.WORKFLOW_CHECKPOINT_DB_PATH)
    if raw_path != ":memory:":
        Path(raw_path).parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(raw_path) as saver:
        yield saver


def _require_authenticated_context(
    context: TrustedCustomerContext | None,
) -> TrustedCustomerContext:
    if (
        context is None
        or not isinstance(context, TrustedCustomerContext)
        or not context.is_authenticated
    ):
        raise OwnershipError("WorkflowThread", "unauthenticated")
    return context


class SupportWorkflowService:
    """Application service boundary for starting, inspecting, and resuming workflows."""

    def __init__(
        self,
        *,
        investigation_agent: InvestigationAgent,
        policy_agent: PolicyAgent,
        resolution_agent: ResolutionAgent,
        checkpointer: BaseCheckpointSaver[Any],
        config: WorkflowConfig | None = None,
        interrupt_before: list[str] | None = None,
        risk_service: RiskAssessmentService | None = None,
        approval_service: HumanApprovalService | None = None,
        execution_service: SafeExecutionService | None = None,
        verification_service: OutcomeVerificationService | None = None,
        audit_service: AuditService | None = None,
    ) -> None:
        self._config = config or WorkflowConfig(
            max_investigation_retries=settings.WORKFLOW_MAX_INVESTIGATION_RETRIES,
            max_policy_retries=settings.WORKFLOW_MAX_POLICY_RETRIES,
            max_graph_steps=settings.WORKFLOW_MAX_GRAPH_STEPS,
        )
        self._approval_service = approval_service
        self._graph = build_support_workflow_graph(
            investigation_agent=investigation_agent,
            policy_agent=policy_agent,
            resolution_agent=resolution_agent,
            checkpointer=checkpointer,
            config=self._config,
            interrupt_before=interrupt_before,
            risk_service=risk_service,
            approval_service=approval_service,
            execution_service=execution_service,
            verification_service=verification_service,
            audit_service=audit_service,
        )

    def _runnable_config(
        self,
        thread_id: str,
        context: TrustedCustomerContext,
        *,
        execution_authorization: ExecutionAuthorization | None = None,
    ) -> RunnableConfig:
        configurable: dict[str, Any] = {
            "thread_id": thread_id,
            "trusted_customer_context": context,
        }
        if execution_authorization is not None:
            configurable["execution_authorization"] = execution_authorization
        return RunnableConfig(
            recursion_limit=self._config.max_graph_steps,
            configurable=configurable,
        )

    @staticmethod
    def _to_execution_result(
        values: dict[str, Any],
        *,
        thread_id: str,
        resumed: bool,
        has_pending_next: bool,
    ) -> WorkflowExecutionResult:
        raw_inv = values.get("investigation_result")
        raw_pol = values.get("policy_result")
        raw_res = values.get("resolution_result")
        raw_risk = values.get("risk_assessment")
        raw_exec = values.get("execution_result")
        raw_ver = values.get("verification_result")
        raw_apr_status = values.get("approval_status")

        status = WorkflowStatus(
            values.get("workflow_status", WorkflowStatus.RUNNING.value)
        )
        if has_pending_next and status == WorkflowStatus.RUNNING:
            status = WorkflowStatus.INTERRUPTED

        return WorkflowExecutionResult(
            thread_id=thread_id,
            customer_id=values["customer_id"],
            resumed=resumed,
            current_stage=WorkflowStage(
                values.get("current_stage", WorkflowStage.INVESTIGATION.value)
            ),
            workflow_status=status,
            investigation_attempts=values.get("investigation_attempts", 0),
            policy_attempts=values.get("policy_attempts", 0),
            resolution_attempts=values.get("resolution_attempts", 0),
            node_sequence=list(values.get("node_sequence", [])),
            investigation_result=(
                InvestigationAgentResult.model_validate(raw_inv)
                if raw_inv is not None
                else None
            ),
            policy_result=(
                PolicyAgentResult.model_validate(raw_pol)
                if raw_pol is not None
                else None
            ),
            resolution_result=(
                ResolutionAgentResult.model_validate(raw_res)
                if raw_res is not None
                else None
            ),
            risk_assessment=(
                RiskAssessmentResult.model_validate(raw_risk)
                if raw_risk is not None
                else None
            ),
            approval_id=values.get("approval_id"),
            approval_status=(
                ApprovalStatus(raw_apr_status)
                if raw_apr_status is not None
                else None
            ),
            proposal_fingerprint=values.get("proposal_fingerprint"),
            execution_result=(
                SafeExecutionResult.model_validate(raw_exec)
                if raw_exec is not None
                else None
            ),
            verification_result=(
                OutcomeVerificationResult.model_validate(raw_ver)
                if raw_ver is not None
                else None
            ),
            errors=[
                WorkflowErrorRecord.model_validate(e)
                for e in values.get("errors", [])
            ],
            escalation_reason=values.get("escalation_reason"),
            started_at=values.get("started_at", ""),
            updated_at=values.get("updated_at", ""),
            completion_metadata=dict(values.get("completion_metadata", {})),
        )

    async def start_workflow(
        self,
        request: WorkflowStartRequest,
        *,
        context: TrustedCustomerContext | None,
        thread_id: str | None = None,
    ) -> WorkflowExecutionResult:
        """Start a new stateful customer support workflow with a unique thread ID."""
        verified_ctx = _require_authenticated_context(context)
        resolved_thread_id = (
            thread_id.strip() if thread_id is not None else uuid.uuid4().hex
        )
        if not resolved_thread_id:
            raise ValidationError("thread_id must not be empty.")

        existing = await self._graph.aget_state(
            {"configurable": {"thread_id": resolved_thread_id}}
        )
        if existing and existing.values:
            raise ValidationError(
                f"Workflow thread '{resolved_thread_id}' already exists; use resume_workflow."
            )

        now = datetime.now(UTC).isoformat()
        initial_state: SupportWorkflowState = {
            "thread_id": resolved_thread_id,
            "customer_id": verified_ctx.customer_id,
            "customer_request": request.customer_request,
            "order_id": request.order_id,
            "selected_refund_items": [
                item.model_dump(mode="json") for item in request.selected_refund_items
            ],
            "requested_policy_categories": [
                cat.value for cat in request.requested_policy_categories
            ],
            "investigation_result": None,
            "policy_result": None,
            "resolution_result": None,
            "current_stage": WorkflowStage.INVESTIGATION.value,
            "workflow_status": WorkflowStatus.RUNNING.value,
            "investigation_attempts": 0,
            "policy_attempts": 0,
            "resolution_attempts": 0,
            "node_sequence": [],
            "errors": [],
            "escalation_reason": None,
            "started_at": now,
            "updated_at": now,
            "completion_metadata": {},
        }

        run_cfg = self._runnable_config(resolved_thread_id, verified_ctx)
        wf_logger = logging.getLogger(__name__)
        with correlation_scope(
            workflow_id=resolved_thread_id,
            customer_id=verified_ctx.customer_id,
            generate_if_missing=True,
        ):
            with start_span(
                "workflow.start",
                attributes={
                    "workflow.id": resolved_thread_id,
                    "customer.ref": hash_customer_id(verified_ctx.customer_id),
                },
            ) as wf_span:
                origin_tp = get_current_traceparent()
                if origin_tp is not None:
                    initial_state["origin_traceparent"] = origin_tp
                log_event(
                    wf_logger,
                    logging.INFO,
                    "workflow.started",
                    "Started support resolution workflow.",
                    attributes={"resumed": False},
                )
                wf_t0 = perf_counter()
                try:
                    await self._graph.ainvoke(initial_state, config=run_cfg)
                except Exception as exc:
                    get_metrics().record_workflow_outcome(
                        thread_id=resolved_thread_id,
                        status="failed",
                        duration_seconds=perf_counter() - wf_t0,
                        outcome_category="exception",
                    )
                    log_event(
                        wf_logger,
                        logging.ERROR,
                        "workflow.failed",
                        "Workflow execution raised an unhandled error.",
                        exc_info=exc,
                    )
                    raise
                snapshot = await self._graph.aget_state(
                    {"configurable": {"thread_id": resolved_thread_id}}
                )
                result = self._to_execution_result(
                    snapshot.values,
                    thread_id=resolved_thread_id,
                    resumed=False,
                    has_pending_next=bool(snapshot.next),
                )
                get_metrics().record_workflow_outcome(
                    thread_id=resolved_thread_id,
                    status=result.workflow_status.value,
                    duration_seconds=perf_counter() - wf_t0,
                    escalation_reason=result.escalation_reason,
                )
                wf_span.set_attribute("workflow.status", result.workflow_status.value)
                wf_span.set_attribute("workflow.stage", result.current_stage.value)
                if result.workflow_status in (
                    WorkflowStatus.FAILED,
                    WorkflowStatus.ESCALATED,
                ):
                    mark_span_error(
                        wf_span,
                        code=result.workflow_status.value,
                        message=result.escalation_reason
                        or f"Workflow ended with status '{result.workflow_status.value}'.",
                    )
                evt_name = (
                    "workflow.failed"
                    if result.workflow_status == WorkflowStatus.FAILED
                    else "workflow.completed"
                )
                log_event(
                    wf_logger,
                    logging.INFO if evt_name == "workflow.completed" else logging.WARNING,
                    evt_name,
                    "Finished workflow invocation.",
                    attributes={
                        "workflow_status": result.workflow_status.value,
                        "current_stage": result.current_stage.value,
                        "resumed": False,
                    },
                )
                return result

    async def get_workflow_state(
        self,
        thread_id: str,
        *,
        context: TrustedCustomerContext | None,
    ) -> WorkflowExecutionResult:
        """Inspect persisted state for a customer-owned workflow thread."""
        verified_ctx = _require_authenticated_context(context)
        if not isinstance(thread_id, str) or not thread_id.strip():
            raise ValidationError("thread_id must be a non-empty string.")

        cleaned_id = thread_id.strip()
        snapshot = await self._graph.aget_state(
            {"configurable": {"thread_id": cleaned_id}}
        )
        if not snapshot or not snapshot.values:
            raise ResourceNotFoundError("WorkflowThread", cleaned_id)

        if snapshot.values.get("customer_id") != verified_ctx.customer_id:
            raise OwnershipError("WorkflowThread", cleaned_id)

        return self._to_execution_result(
            snapshot.values,
            thread_id=cleaned_id,
            resumed=False,
            has_pending_next=bool(snapshot.next),
        )

    async def resume_workflow(
        self,
        thread_id: str,
        *,
        context: TrustedCustomerContext | None,
    ) -> WorkflowExecutionResult:
        """Resume an interrupted customer-owned workflow from its last checkpoint."""
        verified_ctx = _require_authenticated_context(context)
        if not isinstance(thread_id, str) or not thread_id.strip():
            raise ValidationError("thread_id must be a non-empty string.")

        cleaned_id = thread_id.strip()
        snapshot = await self._graph.aget_state(
            {"configurable": {"thread_id": cleaned_id}}
        )
        if not snapshot or not snapshot.values:
            raise ResourceNotFoundError("WorkflowThread", cleaned_id)

        if snapshot.values.get("customer_id") != verified_ctx.customer_id:
            raise OwnershipError("WorkflowThread", cleaned_id)

        if not snapshot.next:
            raise BusinessRuleViolationError(
                f"Workflow thread '{cleaned_id}' is already in terminal state "
                f"({snapshot.values.get('workflow_status')}) and cannot be resumed."
            )

        run_cfg = self._runnable_config(cleaned_id, verified_ctx)
        await self._graph.ainvoke(None, config=run_cfg)
        updated = await self._graph.aget_state(
            {"configurable": {"thread_id": cleaned_id}}
        )
        return self._to_execution_result(
            updated.values,
            thread_id=cleaned_id,
            resumed=True,
            has_pending_next=bool(updated.next),
        )

    async def approve_workflow_and_resume(
        self,
        thread_id: str,
        *,
        reviewer: TrustedReviewerContext | None,
        context: TrustedCustomerContext | None,
        comments: str | None = None,
    ) -> WorkflowExecutionResult:
        """Approve a pending approval-gated workflow and safely resume execution."""
        verified_ctx = _require_authenticated_context(context)
        if self._approval_service is None:
            raise BusinessRuleViolationError("HumanApprovalService is not configured.")

        snapshot = await self._graph.aget_state(
            {"configurable": {"thread_id": thread_id}}
        )
        if not snapshot or not snapshot.values:
            raise ResourceNotFoundError("WorkflowThread", thread_id)
        if snapshot.values.get("customer_id") != verified_ctx.customer_id:
            raise OwnershipError("WorkflowThread", thread_id)

        approval_id = snapshot.values.get("approval_id")
        if not approval_id:
            raise BusinessRuleViolationError(
                f"Workflow thread '{thread_id}' has no pending approval_id."
            )

        res_result = ResolutionAgentResult.model_validate(
            snapshot.values["resolution_result"]
        )
        risk = RiskAssessmentResult.model_validate(snapshot.values["risk_assessment"])
        assert res_result.proposal is not None
        expected_fp = compute_proposal_fingerprint(
            res_result.proposal,
            customer_id=verified_ctx.customer_id,
            workflow_id=thread_id,
        )

        wf_logger = logging.getLogger(__name__)
        origin_link = parse_traceparent_to_link(snapshot.values.get("origin_traceparent"))
        links = [origin_link] if origin_link is not None else None
        with correlation_scope(
            workflow_id=thread_id,
            customer_id=verified_ctx.customer_id,
            generate_if_missing=True,
        ):
            with start_span(
                "workflow.resume",
                attributes={
                    "workflow.id": thread_id,
                    "customer.ref": hash_customer_id(verified_ctx.customer_id),
                },
                links=links,
            ) as resume_span:
                with start_span(
                    "workflow.approve",
                    attributes={"workflow.id": thread_id, "approval.id": approval_id},
                ):
                    with start_span(
                        "approval.evaluate",
                        attributes={"approval.id": approval_id, "approval.decision": "approve"},
                    ):
                        self._approval_service.approve(
                            approval_id,
                            reviewer=reviewer,
                            customer_id=verified_ctx.customer_id,
                            workflow_id=thread_id,
                            expected_fingerprint=expected_fp,
                            comments=comments,
                        )
                    with start_span(
                        "execution.authorize",
                        attributes={
                            "approval.id": approval_id,
                            "execution.action_type": res_result.proposal.resolution_type.value,
                        },
                    ):
                        auth = self._approval_service.authorize_from_approved_record(
                            approval_id,
                            customer_id=verified_ctx.customer_id,
                            workflow_id=thread_id,
                            proposal=res_result.proposal,
                            risk_assessment=risk,
                        )

                run_cfg = self._runnable_config(
                    thread_id, verified_ctx, execution_authorization=auth
                )
                log_event(
                    wf_logger,
                    logging.INFO,
                    "workflow.started",
                    "Resuming approved workflow.",
                    attributes={"resumed": True},
                )
                res_t0 = perf_counter()
                await self._graph.ainvoke(None, config=run_cfg)
                updated = await self._graph.aget_state(
                    {"configurable": {"thread_id": thread_id}}
                )
                result = self._to_execution_result(
                    updated.values,
                    thread_id=thread_id,
                    resumed=True,
                    has_pending_next=bool(updated.next),
                )
                get_metrics().record_workflow_outcome(
                    thread_id=thread_id,
                    status=result.workflow_status.value,
                    duration_seconds=perf_counter() - res_t0,
                    outcome_category="resumed",
                    escalation_reason=result.escalation_reason,
                )
                resume_span.set_attribute("workflow.status", result.workflow_status.value)
                resume_span.set_attribute("workflow.stage", result.current_stage.value)
                if result.workflow_status in (
                    WorkflowStatus.FAILED,
                    WorkflowStatus.PENDING_VERIFICATION,
                ):
                    mark_span_error(
                        resume_span,
                        code=result.workflow_status.value,
                        message=f"Resumed workflow ended with status '{result.workflow_status.value}'.",
                    )
                evt_name = (
                    "workflow.failed"
                    if result.workflow_status == WorkflowStatus.FAILED
                    else "workflow.completed"
                )
                log_event(
                    wf_logger,
                    logging.INFO if evt_name == "workflow.completed" else logging.WARNING,
                    evt_name,
                    "Finished resumed workflow invocation.",
                    attributes={
                        "workflow_status": result.workflow_status.value,
                        "current_stage": result.current_stage.value,
                        "resumed": True,
                    },
                )
                return result

    async def reject_workflow(
        self,
        thread_id: str,
        *,
        reviewer: TrustedReviewerContext | None,
        context: TrustedCustomerContext | None,
        comments: str | None = None,
    ) -> WorkflowExecutionResult:
        """Reject a pending approval-gated workflow without executing any action."""
        verified_ctx = _require_authenticated_context(context)
        if self._approval_service is None:
            raise BusinessRuleViolationError("HumanApprovalService is not configured.")

        snapshot = await self._graph.aget_state(
            {"configurable": {"thread_id": thread_id}}
        )
        if not snapshot or not snapshot.values:
            raise ResourceNotFoundError("WorkflowThread", thread_id)
        if snapshot.values.get("customer_id") != verified_ctx.customer_id:
            raise OwnershipError("WorkflowThread", thread_id)

        approval_id = snapshot.values.get("approval_id")
        if not approval_id:
            raise BusinessRuleViolationError(
                f"Workflow thread '{thread_id}' has no pending approval_id."
            )

        wf_logger = logging.getLogger(__name__)
        origin_link = parse_traceparent_to_link(snapshot.values.get("origin_traceparent"))
        links = [origin_link] if origin_link is not None else None
        with correlation_scope(
            workflow_id=thread_id,
            customer_id=verified_ctx.customer_id,
            generate_if_missing=True,
        ):
            with start_span(
                "workflow.reject",
                attributes={
                    "workflow.id": thread_id,
                    "approval.id": approval_id,
                    "customer.ref": hash_customer_id(verified_ctx.customer_id),
                },
                links=links,
            ) as reject_span:
                rej_t0 = perf_counter()
                self._approval_service.reject(
                    approval_id,
                    reviewer=reviewer,
                    customer_id=verified_ctx.customer_id,
                    workflow_id=thread_id,
                    comments=comments,
                )
                await self._graph.aupdate_state(
                    {"configurable": {"thread_id": thread_id}},
                    {
                        "approval_status": ApprovalStatus.REJECTED.value,
                        "workflow_status": WorkflowStatus.REJECTED.value,
                        "current_stage": WorkflowStage.COMPLETED.value,
                        "updated_at": datetime.now(UTC).isoformat(),
                    },
                    as_node="approval_request_node",
                )
                updated = await self._graph.aget_state(
                    {"configurable": {"thread_id": thread_id}}
                )
                result = self._to_execution_result(
                    updated.values,
                    thread_id=thread_id,
                    resumed=False,
                    has_pending_next=False,
                )
                get_metrics().record_workflow_outcome(
                    thread_id=thread_id,
                    status=result.workflow_status.value,
                    duration_seconds=perf_counter() - rej_t0,
                    outcome_category="rejected",
                )
                reject_span.set_attribute("workflow.status", result.workflow_status.value)
                log_event(
                    wf_logger,
                    logging.INFO,
                    "workflow.completed",
                    "Workflow rejected by reviewer.",
                    attributes={"workflow_status": result.workflow_status.value},
                )
                return result
