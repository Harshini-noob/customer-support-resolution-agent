from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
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
from app.services.exceptions import (
    BusinessRuleViolationError,
    OwnershipError,
    ResourceNotFoundError,
    ValidationError,
)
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
    ) -> None:
        self._config = config or WorkflowConfig(
            max_investigation_retries=settings.WORKFLOW_MAX_INVESTIGATION_RETRIES,
            max_policy_retries=settings.WORKFLOW_MAX_POLICY_RETRIES,
            max_graph_steps=settings.WORKFLOW_MAX_GRAPH_STEPS,
        )
        self._graph = build_support_workflow_graph(
            investigation_agent=investigation_agent,
            policy_agent=policy_agent,
            resolution_agent=resolution_agent,
            checkpointer=checkpointer,
            config=self._config,
            interrupt_before=interrupt_before,
        )

    def _runnable_config(
        self, thread_id: str, context: TrustedCustomerContext
    ) -> RunnableConfig:
        return RunnableConfig(
            recursion_limit=self._config.max_graph_steps,
            configurable={
                "thread_id": thread_id,
                "trusted_customer_context": context,
            },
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
        await self._graph.ainvoke(initial_state, config=run_cfg)
        snapshot = await self._graph.aget_state(
            {"configurable": {"thread_id": resolved_thread_id}}
        )
        return self._to_execution_result(
            snapshot.values,
            thread_id=resolved_thread_id,
            resumed=False,
            has_pending_next=bool(snapshot.next),
        )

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
