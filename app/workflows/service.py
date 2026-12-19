from __future__ import annotations

import logging
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from time import perf_counter
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver

from app.agents.investigation_agent import InvestigationAgent
from app.agents.policy_agent import PolicyAgent
from app.agents.policy_agent_schemas import PolicyAgentResult
from app.agents.resolution_agent import ResolutionAgent
from app.agents.resolution_constants import CUSTOMER_FOLLOW_UP_MARKER
from app.agents.resolution_agent_schemas import ResolutionAgentResult
from app.agents.schemas import InvestigationAgentResult
from app.core.config import settings
from app.db.models.approval_request import ApprovalRequest
from app.db.models.enums import ApprovalStatus, PolicyCategory, ResolutionType
from sqlalchemy import select
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.orm import Session, sessionmaker

from app.repositories.workflow_record_repository import WorkflowRecordRepository
from app.repositories.workflow_reference_repository import WorkflowReferenceRepository
from app.integrations.execution_authorization import (
    WORKFLOW_EXECUTABLE_RESOLUTION_TYPES,
    ExecutionAuthorization,
)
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
from app.services.refund_calculation_service import RefundCalculationService
from app.services.refund_reconciliation_service import RefundReconciliationService
from app.services.return_eligibility_service import ReturnEligibilityService
from app.services.audit_service import (
    AuditService,
    WORKFLOW_RESUMED_EVENT,
)
from app.services.escalation_service import EscalationService
from app.services.exceptions import (
    BusinessRuleViolationError,
    OwnershipError,
    ResourceNotFoundError,
    ResumeAuditPersistenceError,
    ServiceError,
    ValidationError,
)
from app.services.human_approval_service import (
    HumanApprovalService,
    compute_proposal_fingerprint,
)
from app.services.outcome_verification_service import OutcomeVerificationService
from app.services.risk_assessment_service import RiskAssessmentService
from app.services.safe_execution_service import SafeExecutionService
from app.tools.context import TrustedCustomerContext, create_trusted_customer_context
from app.workflows.checkpointer import (
    open_postgres_checkpointer,
    open_sqlite_checkpointer,
    open_workflow_checkpointer,
)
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


_ = (open_postgres_checkpointer, open_sqlite_checkpointer, open_workflow_checkpointer)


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


def _require_authenticated_reviewer(
    reviewer: TrustedReviewerContext | None,
) -> TrustedReviewerContext:
    if (
        reviewer is None
        or not isinstance(reviewer, TrustedReviewerContext)
        or not reviewer.is_authenticated
    ):
        raise OwnershipError("WorkflowThread", "unauthenticated_reviewer")
    return reviewer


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
        eligibility_service: ReturnEligibilityService | None = None,
        refund_service: RefundCalculationService | None = None,
        reconciliation_service: RefundReconciliationService | None = None,
        escalation_service: EscalationService | None = None,
        workflow_ref_repo: WorkflowReferenceRepository | None = None,
        workflow_record_repo: WorkflowRecordRepository | None = None,
        failure_audit_session_factory: Callable[[], Session] | None = None,
    ) -> None:
        self._config = config or WorkflowConfig(
            max_investigation_retries=settings.WORKFLOW_MAX_INVESTIGATION_RETRIES,
            max_policy_retries=settings.WORKFLOW_MAX_POLICY_RETRIES,
            max_graph_steps=settings.WORKFLOW_MAX_GRAPH_STEPS,
        )
        self._approval_service = approval_service
        self._audit_service = audit_service
        if failure_audit_session_factory is None and audit_service is not None:
            audit_sess = getattr(audit_service, "session", None)
            if isinstance(audit_sess, Session):
                bind = audit_sess.get_bind()
                target_engine = bind.engine if isinstance(bind, Connection) else bind
                if isinstance(target_engine, Engine):
                    failure_audit_session_factory = sessionmaker(
                        bind=target_engine,
                        autoflush=False,
                        autocommit=False,
                        expire_on_commit=False,
                    )
        self._failure_audit_session_factory = failure_audit_session_factory
        self._checkpointer = checkpointer
        if workflow_ref_repo is None:
            for svc in (
                approval_service,
                escalation_service,
                audit_service,
                refund_service,
                eligibility_service,
            ):
                sess = getattr(svc, "session", None)
                if isinstance(sess, Session):
                    workflow_ref_repo = WorkflowReferenceRepository(sess)
                    break
        self._workflow_ref_repo = workflow_ref_repo
        if workflow_record_repo is None:
            for svc in (
                approval_service,
                escalation_service,
                audit_service,
                refund_service,
                eligibility_service,
            ):
                sess = getattr(svc, "session", None)
                if isinstance(sess, Session):
                    workflow_record_repo = WorkflowRecordRepository(sess)
                    break
        self._workflow_record_repo = workflow_record_repo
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
            eligibility_service=eligibility_service,
            refund_service=refund_service,
            reconciliation_service=reconciliation_service,
            escalation_service=escalation_service,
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
    def _build_resume_key(
        snapshot: Any,
        *,
        resume_source: str,
        approval_id: str | None = None,
    ) -> str:
        if resume_source == "approval_granted" and approval_id:
            return f"approval_granted:{approval_id}"
        cfg = getattr(snapshot, "config", None) or {}
        configurable = cfg.get("configurable") or {}
        checkpoint_id = configurable.get("checkpoint_id")
        if isinstance(checkpoint_id, str) and checkpoint_id.strip():
            return f"{resume_source}:{checkpoint_id.strip()}"
        values = getattr(snapshot, "values", None) or {}
        updated_at = str(values.get("updated_at") or "")
        seq_len = len(values.get("node_sequence") or [])
        return f"{resume_source}:{updated_at}:{seq_len}"

    def _record_resume_succeeded(
        self,
        *,
        workflow_id: str,
        customer_id: int,
        resume_source: str,
        resume_key: str,
        actor_type: str,
        actor_id: str | None,
        result: WorkflowExecutionResult,
        proposal_fingerprint: str | None = None,
        span: Any = None,
    ) -> None:
        wf_logger = logging.getLogger(__name__)
        if self._audit_service is None:
            log_event(
                wf_logger,
                logging.WARNING,
                "workflow.resume_audit_unavailable",
                "AuditService is not configured; workflow_resumed event was not persisted.",
                attributes={"resume_source": resume_source},
            )
            return
        try:
            with self._audit_service.transaction():
                self._audit_service.record_workflow_resumed(
                    workflow_id=workflow_id,
                    customer_id=customer_id,
                    resume_source=resume_source,
                    resume_key=resume_key,
                    actor_type=actor_type,
                    actor_id=actor_id,
                    resulting_status=result.workflow_status.value,
                    resulting_stage=result.current_stage.value,
                    proposal_fingerprint=proposal_fingerprint,
                )
        except Exception as audit_exc:
            log_event(
                wf_logger,
                logging.ERROR,
                "workflow.resume_audit_persistence_failed",
                "Graph resume succeeded, but persisting workflow_resumed audit event failed.",
                attributes={
                    "graph_execution_succeeded": True,
                    "audit_persisted": False,
                    "resume_source": resume_source,
                    "workflow_status": result.workflow_status.value,
                    "current_stage": result.current_stage.value,
                    "error_type": audit_exc.__class__.__name__,
                },
            )
            if span is not None:
                mark_span_error(
                    span,
                    code="workflow_resume_audit_failed",
                    message="Graph resume succeeded but workflow_resumed audit persistence failed.",
                    error_type=audit_exc.__class__.__name__,
                )
            raise ResumeAuditPersistenceError(
                workflow_id,
                resume_source=resume_source,
                resulting_status=result.workflow_status.value,
                resulting_stage=result.current_stage.value,
            ) from audit_exc

    def _record_resume_failed(
        self,
        *,
        workflow_id: str,
        customer_id: int,
        resume_source: str,
        resume_key: str,
        actor_type: str,
        actor_id: str | None,
        exc: Exception,
    ) -> None:
        wf_logger = logging.getLogger(__name__)
        if self._failure_audit_session_factory is None:
            log_event(
                wf_logger,
                logging.WARNING,
                "workflow.resume_audit_unavailable",
                "Independent failure-audit session factory is not configured; "
                "workflow_resume_failed event was not persisted.",
                attributes={"resume_source": resume_source},
            )
            return
        try:
            err_code = exc.error_code if isinstance(exc, ServiceError) else None
            with self._failure_audit_session_factory() as independent_session:
                independent_audit = AuditService(independent_session)
                with independent_audit.transaction():
                    independent_audit.record_workflow_resume_failed(
                        workflow_id=workflow_id,
                        customer_id=customer_id,
                        resume_source=resume_source,
                        resume_key=resume_key,
                        actor_type=actor_type,
                        actor_id=actor_id,
                        error_type=exc.__class__.__name__,
                        error_code=err_code,
                    )
        except Exception as audit_exc:
            log_event(
                wf_logger,
                logging.ERROR,
                "workflow.resume_failed_audit_error",
                "Failed to persist workflow_resume_failed audit event; preserving original exception.",
                attributes={
                    "resume_source": resume_source,
                    "original_error_type": exc.__class__.__name__,
                    "audit_error_type": audit_exc.__class__.__name__,
                },
            )

    async def _ensure_no_pending_duplicate_refund_workflow(
        self,
        *,
        customer_id: int,
        request: WorkflowStartRequest,
    ) -> None:
        """Prevent duplicate pending refund requests for the same customer order."""
        if request.order_id is None or self._approval_service is None:
            return
        is_refund_request = bool(request.selected_refund_items) or (
            PolicyCategory.REFUND in request.requested_policy_categories
        )
        if not is_refund_request:
            return

        pending_wf_ids = list(
            self._approval_service.session.scalars(
                select(ApprovalRequest.workflow_id)
                .where(
                    ApprovalRequest.customer_id == customer_id,
                    ApprovalRequest.status == ApprovalStatus.PENDING,
                    ApprovalRequest.resolution_type == ResolutionType.REFUND.value,
                )
                .limit(50)
            ).all()
        )
        seen: set[str] = set()
        for wf_id in pending_wf_ids:
            if wf_id in seen:
                continue
            seen.add(wf_id)
            snap = await self._graph.aget_state({"configurable": {"thread_id": wf_id}})
            if not snap or not snap.values:
                continue
            if (
                snap.values.get("customer_id") == customer_id
                and snap.values.get("order_id") == request.order_id
                and snap.values.get("workflow_status") == WorkflowStatus.AWAITING_APPROVAL.value
            ):
                ref = self._resolve_reference(wf_id) or "existing pending request"
                raise BusinessRuleViolationError(
                    f"Order #{request.order_id} already has a pending refund request awaiting "
                    f"human review ({ref}). Please wait for that request to finish before "
                    "submitting another."
                )

    def _resolve_reference(
        self,
        thread_id: str,
        *,
        customer_id: int | None = None,
        create_if_missing: bool = False,
    ) -> str | None:
        if self._workflow_ref_repo is None:
            return None
        if create_if_missing:
            return self._workflow_ref_repo.get_or_create_reference(
                thread_id, customer_id=customer_id
            ).reference_number
        row = self._workflow_ref_repo.get_by_thread_id(thread_id)
        return row.reference_number if row is not None else None

    def _sync_workflow_record(
        self,
        result: WorkflowExecutionResult,
        *,
        order_id: int | None = None,
    ) -> None:
        if self._workflow_record_repo is None:
            return
        sess = self._workflow_record_repo._session
        was_in_tx = sess.in_transaction()
        self._workflow_record_repo.upsert(
            thread_id=result.thread_id,
            customer_id=result.customer_id,
            workflow_status=result.workflow_status.value,
            current_stage=result.current_stage.value,
            workflow_reference=result.workflow_reference,
            order_id=order_id,
            created_at=result.started_at,
            updated_at=result.updated_at,
        )
        # Never leave a new uncommitted transaction open after a workflow call
        # finishes when the outer caller had already committed its transaction.
        if not was_in_tx:
            sess.commit()

    @staticmethod
    def _to_execution_result(
        values: dict[str, Any],
        *,
        thread_id: str,
        workflow_reference: str | None = None,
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
            workflow_reference=workflow_reference,
            customer_id=values["customer_id"],
            customer_request=values.get("customer_request"),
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

        await self._ensure_no_pending_duplicate_refund_workflow(
            customer_id=verified_ctx.customer_id,
            request=request,
        )

        now = datetime.now(UTC).isoformat()
        workflow_reference = self._resolve_reference(
            resolved_thread_id,
            customer_id=verified_ctx.customer_id,
            create_if_missing=True,
        )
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
                    workflow_reference=workflow_reference,
                    resumed=False,
                    has_pending_next=bool(snapshot.next),
                )
                self._sync_workflow_record(
                    result,
                    order_id=snapshot.values.get("order_id"),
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

        has_resumed = (
            self._audit_service.has_event_type(
                cleaned_id, verified_ctx.customer_id, WORKFLOW_RESUMED_EVENT
            )
            if self._audit_service is not None
            else False
        )
        return self._to_execution_result(
            snapshot.values,
            thread_id=cleaned_id,
            workflow_reference=self._resolve_reference(cleaned_id),
            resumed=has_resumed,
            has_pending_next=bool(snapshot.next),
        )

    async def list_workflows_for_customer(
        self,
        *,
        context: TrustedCustomerContext | None,
        offset: int = 0,
        limit: int = 20,
    ) -> list[WorkflowExecutionResult]:
        """List workflows belonging exclusively to the authenticated customer."""
        verified_ctx = _require_authenticated_context(context)
        if offset < 0:
            raise ValidationError("offset must be non-negative.")
        if limit < 1 or limit > 100:
            raise ValidationError("limit must be between 1 and 100.")

        if self._workflow_record_repo is not None:
            index_rows = self._workflow_record_repo.list_by_customer(
                verified_ctx.customer_id, offset=offset, limit=limit
            )
            paginated_ids = [row.thread_id for row in index_rows]
            indexed_refs = {
                row.thread_id: row.workflow_reference
                for row in index_rows
                if row.workflow_reference
            }
        else:
            seen_threads: set[str] = set()
            matched_thread_ids: list[str] = []
            async for cp_tuple in self._checkpointer.alist(None):
                thread_id = cp_tuple.config.get("configurable", {}).get("thread_id")
                if not isinstance(thread_id, str) or not thread_id or thread_id in seen_threads:
                    continue
                seen_threads.add(thread_id)
                values = cp_tuple.checkpoint.get("channel_values", {})
                if values.get("customer_id") == verified_ctx.customer_id:
                    matched_thread_ids.append(thread_id)
            paginated_ids = matched_thread_ids[offset : offset + limit]
            indexed_refs = {}

        missing_ref_ids = [tid for tid in paginated_ids if tid not in indexed_refs]
        ref_map = dict(indexed_refs)
        if missing_ref_ids and self._workflow_ref_repo is not None:
            ref_map.update(self._workflow_ref_repo.get_reference_map(missing_ref_ids))
        resumed_ids = (
            self._audit_service.get_workflow_ids_with_event_type(
                paginated_ids, verified_ctx.customer_id, WORKFLOW_RESUMED_EVENT
            )
            if self._audit_service is not None
            else set()
        )
        results: list[WorkflowExecutionResult] = []
        for tid in paginated_ids:
            snapshot = await self._graph.aget_state({"configurable": {"thread_id": tid}})
            if snapshot and snapshot.values and snapshot.values.get("customer_id") == verified_ctx.customer_id:
                results.append(
                    self._to_execution_result(
                        snapshot.values,
                        thread_id=tid,
                        workflow_reference=ref_map.get(tid),
                        resumed=(tid in resumed_ids),
                        has_pending_next=bool(snapshot.next),
                    )
                )
        return results

    async def respond_to_information_request(
        self,
        thread_id: str,
        *,
        response_text: str,
        context: TrustedCustomerContext | None,
    ) -> WorkflowExecutionResult:
        """Resume a NEEDS_INFORMATION workflow with customer-supplied clarification."""
        verified_ctx = _require_authenticated_context(context)
        if not isinstance(thread_id, str) or not thread_id.strip():
            raise ValidationError("thread_id must be a non-empty string.")
        if not isinstance(response_text, str) or not response_text.strip():
            raise ValidationError("response_text must not be empty.")
        cleaned_response = response_text.strip()
        if len(cleaned_response) > 2000:
            raise ValidationError("response_text must not exceed 2000 characters.")

        cleaned_id = thread_id.strip()
        snapshot = await self._graph.aget_state(
            {"configurable": {"thread_id": cleaned_id}}
        )
        if not snapshot or not snapshot.values:
            raise ResourceNotFoundError("WorkflowThread", cleaned_id)

        if snapshot.values.get("customer_id") != verified_ctx.customer_id:
            raise OwnershipError("WorkflowThread", cleaned_id)

        current_status = snapshot.values.get("workflow_status")
        if current_status != WorkflowStatus.NEEDS_INFORMATION.value:
            raise BusinessRuleViolationError(
                f"Workflow thread '{cleaned_id}' is in status '{current_status}' "
                "and is not awaiting customer information."
            )

        prior_request = str(snapshot.values.get("customer_request", "")).strip()
        updated_request = (
            f"{prior_request}\n\n{CUSTOMER_FOLLOW_UP_MARKER}\n{cleaned_response}"
            if prior_request
            else cleaned_response
        )
        now = datetime.now(UTC).isoformat()
        resumed_state: SupportWorkflowState = {
            "thread_id": cleaned_id,
            "customer_id": verified_ctx.customer_id,
            "customer_request": updated_request,
            "order_id": snapshot.values.get("order_id"),
            "selected_refund_items": list(snapshot.values.get("selected_refund_items", [])),
            "requested_policy_categories": list(
                snapshot.values.get("requested_policy_categories", [])
            ),
            "investigation_result": None,
            "policy_result": None,
            "resolution_result": None,
            "risk_assessment": None,
            "proposal_fingerprint": None,
            "current_stage": WorkflowStage.INVESTIGATION.value,
            "workflow_status": WorkflowStatus.RUNNING.value,
            "investigation_attempts": 0,
            "policy_attempts": 0,
            "resolution_attempts": 0,
            "node_sequence": list(snapshot.values.get("node_sequence", [])),
            "errors": list(snapshot.values.get("errors", [])),
            "escalation_reason": None,
            "started_at": snapshot.values.get("started_at", now),
            "updated_at": now,
            "completion_metadata": dict(snapshot.values.get("completion_metadata", {})),
        }
        if snapshot.values.get("origin_traceparent") is not None:
            resumed_state["origin_traceparent"] = snapshot.values["origin_traceparent"]

        resume_key = self._build_resume_key(
            snapshot, resume_source="customer_information_provided"
        )
        actor_id = f"customer:{verified_ctx.customer_id}"
        run_cfg = self._runnable_config(cleaned_id, verified_ctx)
        wf_logger = logging.getLogger(__name__)
        with correlation_scope(
            workflow_id=cleaned_id,
            customer_id=verified_ctx.customer_id,
            generate_if_missing=True,
        ):
            with start_span(
                "workflow.respond",
                attributes={
                    "workflow.id": cleaned_id,
                    "customer.ref": hash_customer_id(verified_ctx.customer_id),
                },
            ) as span:
                log_event(
                    wf_logger,
                    logging.INFO,
                    "workflow.customer_responded",
                    "Resuming NEEDS_INFORMATION workflow with customer response.",
                    attributes={"resumed": True},
                )
                try:
                    await self._graph.ainvoke(resumed_state, config=run_cfg)
                except Exception as exc:
                    self._record_resume_failed(
                        workflow_id=cleaned_id,
                        customer_id=verified_ctx.customer_id,
                        resume_source="customer_information_provided",
                        resume_key=resume_key,
                        actor_type="customer",
                        actor_id=actor_id,
                        exc=exc,
                    )
                    raise
                updated = await self._graph.aget_state(
                    {"configurable": {"thread_id": cleaned_id}}
                )
                result = self._to_execution_result(
                    updated.values,
                    thread_id=cleaned_id,
                    workflow_reference=self._resolve_reference(cleaned_id),
                    resumed=True,
                    has_pending_next=bool(updated.next),
                )
                self._sync_workflow_record(result, order_id=updated.values.get("order_id"))
                self._record_resume_succeeded(
                    workflow_id=cleaned_id,
                    customer_id=verified_ctx.customer_id,
                    resume_source="customer_information_provided",
                    resume_key=resume_key,
                    actor_type="customer",
                    actor_id=actor_id,
                    result=result,
                    span=span,
                )
                span.set_attribute("workflow.status", result.workflow_status.value)
                span.set_attribute("workflow.stage", result.current_stage.value)
                return result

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

        resume_key = self._build_resume_key(
            snapshot, resume_source="checkpoint_interrupt"
        )
        actor_id = f"customer:{verified_ctx.customer_id}"
        run_cfg = self._runnable_config(cleaned_id, verified_ctx)
        try:
            await self._graph.ainvoke(None, config=run_cfg)
        except Exception as exc:
            self._record_resume_failed(
                workflow_id=cleaned_id,
                customer_id=verified_ctx.customer_id,
                resume_source="checkpoint_interrupt",
                resume_key=resume_key,
                actor_type="customer",
                actor_id=actor_id,
                exc=exc,
            )
            raise
        updated = await self._graph.aget_state(
            {"configurable": {"thread_id": cleaned_id}}
        )
        result = self._to_execution_result(
            updated.values,
            thread_id=cleaned_id,
            workflow_reference=self._resolve_reference(cleaned_id),
            resumed=True,
            has_pending_next=bool(updated.next),
        )
        self._sync_workflow_record(result, order_id=updated.values.get("order_id"))
        self._record_resume_succeeded(
            workflow_id=cleaned_id,
            customer_id=verified_ctx.customer_id,
            resume_source="checkpoint_interrupt",
            resume_key=resume_key,
            actor_type="customer",
            actor_id=actor_id,
            result=result,
        )
        return result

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
                    auth: ExecutionAuthorization | None = None
                    if (
                        res_result.proposal.resolution_type
                        in WORKFLOW_EXECUTABLE_RESOLUTION_TYPES
                    ):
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
                    else:
                        log_event(
                            wf_logger,
                            logging.INFO,
                            "execution.authorization_skipped",
                            "Skipped ExecutionAuthorization for unsupported automated resolution type.",
                            attributes={
                                "approval_id": approval_id,
                                "action_type": res_result.proposal.resolution_type.value,
                            },
                        )

                resume_key = self._build_resume_key(
                    snapshot,
                    resume_source="approval_granted",
                    approval_id=approval_id,
                )
                reviewer_actor_id = (
                    reviewer.reviewer_id
                    if reviewer is not None and reviewer.is_authenticated
                    else None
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
                try:
                    await self._graph.ainvoke(None, config=run_cfg)
                except Exception as exc:
                    self._record_resume_failed(
                        workflow_id=thread_id,
                        customer_id=verified_ctx.customer_id,
                        resume_source="approval_granted",
                        resume_key=resume_key,
                        actor_type="reviewer",
                        actor_id=reviewer_actor_id,
                        exc=exc,
                    )
                    raise
                updated = await self._graph.aget_state(
                    {"configurable": {"thread_id": thread_id}}
                )
                result = self._to_execution_result(
                    updated.values,
                    thread_id=thread_id,
                    workflow_reference=self._resolve_reference(thread_id),
                    resumed=True,
                    has_pending_next=bool(updated.next),
                )
                self._sync_workflow_record(result, order_id=updated.values.get("order_id"))
                self._record_resume_succeeded(
                    workflow_id=thread_id,
                    customer_id=verified_ctx.customer_id,
                    resume_source="approval_granted",
                    resume_key=resume_key,
                    actor_type="reviewer",
                    actor_id=reviewer_actor_id,
                    result=result,
                    proposal_fingerprint=expected_fp,
                    span=resume_span,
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
                    workflow_reference=self._resolve_reference(thread_id),
                    resumed=False,
                    has_pending_next=False,
                )
                self._sync_workflow_record(result, order_id=updated.values.get("order_id"))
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

    async def _reviewer_workflow_customer_context(
        self,
        thread_id: str,
        *,
        reviewer: TrustedReviewerContext | None,
    ) -> tuple[str, TrustedCustomerContext]:
        _require_authenticated_reviewer(reviewer)
        if not isinstance(thread_id, str) or not thread_id.strip():
            raise ValidationError("thread_id must be a non-empty string.")
        cleaned_id = thread_id.strip()
        snapshot = await self._graph.aget_state(
            {"configurable": {"thread_id": cleaned_id}}
        )
        if not snapshot or not snapshot.values:
            raise ResourceNotFoundError("WorkflowThread", cleaned_id)
        customer_id = snapshot.values.get("customer_id")
        if isinstance(customer_id, bool) or not isinstance(customer_id, int) or customer_id <= 0:
            raise BusinessRuleViolationError(
                f"Workflow thread '{cleaned_id}' has invalid customer ownership metadata."
            )
        return cleaned_id, create_trusted_customer_context(
            customer_id,
            auth_source="reviewer_workspace",
            authenticated=True,
        )

    async def get_workflow_state_for_reviewer(
        self,
        thread_id: str,
        *,
        reviewer: TrustedReviewerContext | None,
    ) -> WorkflowExecutionResult:
        """Inspect persisted workflow state on behalf of an authenticated reviewer."""
        cleaned_id, customer_ctx = await self._reviewer_workflow_customer_context(
            thread_id, reviewer=reviewer
        )
        return await self.get_workflow_state(cleaned_id, context=customer_ctx)

    async def approve_workflow_for_reviewer(
        self,
        thread_id: str,
        *,
        reviewer: TrustedReviewerContext | None,
        comments: str | None = None,
    ) -> WorkflowExecutionResult:
        """Approve and resume a pending workflow on behalf of an authenticated reviewer."""
        verified_reviewer = _require_authenticated_reviewer(reviewer)
        cleaned_id, customer_ctx = await self._reviewer_workflow_customer_context(
            thread_id, reviewer=verified_reviewer
        )
        return await self.approve_workflow_and_resume(
            cleaned_id,
            reviewer=verified_reviewer,
            context=customer_ctx,
            comments=comments,
        )

    async def reject_workflow_for_reviewer(
        self,
        thread_id: str,
        *,
        reviewer: TrustedReviewerContext | None,
        comments: str | None = None,
    ) -> WorkflowExecutionResult:
        """Reject a pending workflow on behalf of an authenticated reviewer."""
        verified_reviewer = _require_authenticated_reviewer(reviewer)
        cleaned_id, customer_ctx = await self._reviewer_workflow_customer_context(
            thread_id, reviewer=verified_reviewer
        )
        return await self.reject_workflow(
            cleaned_id,
            reviewer=verified_reviewer,
            context=customer_ctx,
            comments=comments,
        )
