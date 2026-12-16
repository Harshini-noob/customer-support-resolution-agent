from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from app.api.routes.customer import respond_to_customer_workflow
from app.schemas.customer_api import CustomerWorkflowRespondRequest
from app.services.human_approval_service import HumanApprovalService
from app.tools.context import create_trusted_customer_context
from app.workflows.state import WorkflowExecutionResult, WorkflowStage, WorkflowStatus


def test_human_approval_get_scoped_record_uses_for_update_when_requested() -> None:
    session = MagicMock()
    record = MagicMock()
    record.customer_id = 42
    session.scalar.return_value = record
    svc = HumanApprovalService(session)

    got = svc._get_scoped_record("apr_123", 42, for_update=True)
    assert got is record
    stmt = session.scalar.call_args[0][0]
    assert "FOR UPDATE" in str(stmt).upper()

    session.scalar.reset_mock()
    svc._get_scoped_record("apr_123", 42, for_update=False)
    stmt_no_lock = session.scalar.call_args[0][0]
    assert "FOR UPDATE" not in str(stmt_no_lock).upper()


@pytest.mark.anyio
async def test_respond_to_customer_workflow_commits_session() -> None:
    ctx = create_trusted_customer_context(10, auth_source="test", authenticated=True)
    wf_svc = MagicMock()

    async def _respond(*args, **kwargs):
        return WorkflowExecutionResult(
            thread_id="t_10",
            customer_id=10,
            workflow_status=WorkflowStatus.COMPLETED,
            current_stage=WorkflowStage.COMPLETED,
            resumed=True,
            investigation_attempts=1,
            policy_attempts=1,
            resolution_attempts=1,
            node_sequence=["investigation", "policy", "resolution"],
            started_at="2026-12-16T00:00:00Z",
            updated_at="2026-12-16T00:00:01Z",
        )

    wf_svc.respond_to_information_request = _respond
    session = MagicMock()

    res = await respond_to_customer_workflow(
        "t_10",
        CustomerWorkflowRespondRequest(response_text="Order #10 status please"),
        context=ctx,
        workflow_service=wf_svc,
        session=session,
    )
    assert res.thread_id == "t_10"
    session.commit.assert_called_once()
