from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.observability import (
    correlation_scope,
    get_correlation_context,
    validate_trace_id,
)


@pytest.mark.anyio
async def test_async_context_propagation_and_isolation_between_concurrent_tasks() -> None:
    async def _worker(trace: str, wf: str, cid: int) -> tuple[str | None, str | None, str | None]:
        with correlation_scope(trace_id=trace, workflow_id=wf, customer_id=cid):
            await asyncio.sleep(0.01)
            snap = get_correlation_context()
            return snap.trace_id, snap.workflow_id, snap.customer_ref

    r1, r2 = await asyncio.gather(
        _worker("trace_task_1111", "wf_task_1", 101),
        _worker("trace_task_2222", "wf_task_2", 202),
    )
    assert r1[0] == "trace_task_1111" and r1[1] == "wf_task_1"
    assert r2[0] == "trace_task_2222" and r2[1] == "wf_task_2"
    assert r1[2] != r2[2]

    # Outside scope, context must be completely clean
    after = get_correlation_context()
    assert after.trace_id is None
    assert after.workflow_id is None
    assert after.customer_ref is None


def test_fastapi_correlation_middleware_validation_and_sequential_isolation() -> None:
    client = TestClient(app)

    # Valid caller-provided correlation ID is echoed back
    r1 = client.get("/health", headers={"X-Correlation-ID": "req_valid_123456"})
    assert r1.status_code == 200
    assert r1.headers["X-Correlation-ID"] == "req_valid_123456"

    # Invalid caller-provided correlation IDs are rejected and replaced
    for bad in ("short", "bad\nheader", "<script>alert(1)</script>", "has spaces here"):
        assert validate_trace_id(bad) is None
        r_bad = client.get("/health", headers={"X-Correlation-ID": bad})
        assert r_bad.status_code == 200
        returned = r_bad.headers["X-Correlation-ID"]
        assert returned != bad
        assert validate_trace_id(returned) == returned

    # Sequential request without header gets a fresh ID and no leakage
    r2 = client.get("/health")
    assert r2.status_code == 200
    assert r2.headers["X-Correlation-ID"] != "req_valid_123456"
    assert get_correlation_context().trace_id is None


@pytest.mark.anyio
async def test_workflow_start_and_resume_restore_context_without_checkpoint_leak() -> None:
    from tests.safety.test_p0_safety_boundaries import (
        _SpyPaymentGateway,
        _build_workflow_service,
        _ctx,
        _reviewer,
        _seed_order,
    )
    from app.db.session import SessionLocal, engine
    from app.integrations import MockPaymentProvider, PaymentIntegrationGateway
    from app.schemas import RefundItemRequest
    from app.workflows import WorkflowStartRequest, WorkflowStatus, open_sqlite_checkpointer

    connection = engine.connect()
    transaction = connection.begin()
    db_session = SessionLocal(bind=connection, join_transaction_mode="create_savepoint")
    try:
        c, o, item, _p = _seed_order(db_session, amount_minor=150_000, payment_ref="pay_obs_wf")
        gateway = _SpyPaymentGateway(PaymentIntegrationGateway(MockPaymentProvider()))

        async with open_sqlite_checkpointer(":memory:") as checkpointer:
            wf = _build_workflow_service(
                db_session,
                cid=c.id,
                oid=o.id,
                item_id=item.id,
                amount_minor=150_000,
                gateway=gateway,
                checkpointer=checkpointer,
            )
            paused = await wf.start_workflow(
                WorkflowStartRequest(
                    customer_request="Please refund my order.",
                    order_id=o.id,
                    selected_refund_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
                ),
                context=_ctx(c.id),
                thread_id="wf_obs_resume",
            )
            assert paused.workflow_status == WorkflowStatus.AWAITING_APPROVAL
            # ContextVar must be reset after start_workflow returns
            assert get_correlation_context().workflow_id is None

            resumed = await wf.approve_workflow_and_resume(
                "wf_obs_resume", reviewer=_reviewer(), context=_ctx(c.id)
            )
            assert resumed.workflow_status == WorkflowStatus.COMPLETED
            # ContextVar must be reset after approve_workflow_and_resume returns
            assert get_correlation_context().workflow_id is None
            assert get_correlation_context().trace_id is None
    finally:
        db_session.close()
        transaction.rollback()
        connection.close()
