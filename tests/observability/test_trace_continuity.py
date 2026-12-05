from __future__ import annotations

import asyncio
from collections.abc import Generator

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from sqlalchemy.orm import Session

from app.db.session import SessionLocal, engine
from app.integrations import MockPaymentProvider, PaymentIntegrationGateway
from app.observability import (
    configure_tracing,
    get_correlation_context,
    reset_tracing_for_tests,
)
from app.schemas import RefundItemRequest
from app.workflows import WorkflowStartRequest, WorkflowStatus, open_sqlite_checkpointer
from tests.safety.test_p0_safety_boundaries import (
    _SpyPaymentGateway,
    _build_workflow_service,
    _ctx,
    _reviewer,
    _seed_order,
)


@pytest.fixture()
def span_exporter() -> Generator[InMemorySpanExporter, None, None]:
    exporter = InMemorySpanExporter()
    configure_tracing(enabled=True, service_name="resolveai-continuity", exporter=exporter)
    try:
        yield exporter
    finally:
        reset_tracing_for_tests()


@pytest.fixture()
def db_session() -> Generator[Session, None, None]:
    connection = engine.connect()
    transaction = connection.begin()
    session = SessionLocal(bind=connection, join_transaction_mode="create_savepoint")
    try:
        yield session
    finally:
        session.close()
        transaction.rollback()
        connection.close()


@pytest.mark.anyio
async def test_trace_continuity_across_approval_pause_and_resume(
    span_exporter: InMemorySpanExporter,
    db_session: Session,
) -> None:
    c, o, item, _p = _seed_order(db_session, amount_minor=150_000, payment_ref="pay_cont_1")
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
                customer_request="Refund my high-value order.",
                order_id=o.id,
                selected_refund_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
            ),
            context=_ctx(c.id),
            thread_id="wf_cont_approve",
        )
        assert paused.workflow_status == WorkflowStatus.AWAITING_APPROVAL
        assert get_correlation_context().trace_id is None

        # Checkpoint must store plain string origin_traceparent (never live Span or ContextVar)
        snapshot = await wf._graph.aget_state({"configurable": {"thread_id": "wf_cont_approve"}})
        assert isinstance(snapshot.values.get("origin_traceparent"), str)

        resumed = await wf.approve_workflow_and_resume(
            "wf_cont_approve", reviewer=_reviewer("sup_cont"), context=_ctx(c.id)
        )
        assert resumed.workflow_status == WorkflowStatus.COMPLETED
        assert get_correlation_context().trace_id is None

    spans = span_exporter.get_finished_spans()
    start_span = next(s for s in spans if s.name == "workflow.start")
    resume_span = next(s for s in spans if s.name == "workflow.resume")
    approve_span = next(s for s in spans if s.name == "workflow.approve")

    # Separate traces connected via OTel Span Link
    assert resume_span.context.trace_id != start_span.context.trace_id
    assert len(resume_span.links) == 1
    assert resume_span.links[0].context.trace_id == start_span.context.trace_id
    assert resume_span.links[0].context.span_id == start_span.context.span_id
    assert approve_span.parent is not None
    assert approve_span.parent.span_id == resume_span.context.span_id


@pytest.mark.anyio
async def test_trace_continuity_on_workflow_reject_and_concurrent_isolation(
    span_exporter: InMemorySpanExporter,
    db_session: Session,
) -> None:
    c1, o1, item1, _p1 = _seed_order(db_session, amount_minor=150_000, payment_ref="pay_cont_r1")
    c2, o2, item2, _p2 = _seed_order(db_session, amount_minor=160_000, payment_ref="pay_cont_r2")
    gateway = _SpyPaymentGateway(PaymentIntegrationGateway(MockPaymentProvider()))

    async with open_sqlite_checkpointer(":memory:") as checkpointer:
        wf1 = _build_workflow_service(
            db_session,
            cid=c1.id,
            oid=o1.id,
            item_id=item1.id,
            amount_minor=150_000,
            gateway=gateway,
            checkpointer=checkpointer,
        )
        wf2 = _build_workflow_service(
            db_session,
            cid=c2.id,
            oid=o2.id,
            item_id=item2.id,
            amount_minor=160_000,
            gateway=gateway,
            checkpointer=checkpointer,
        )

        p1, p2 = await asyncio.gather(
            wf1.start_workflow(
                WorkflowStartRequest(
                    customer_request="Refund order 1.",
                    order_id=o1.id,
                    selected_refund_items=[RefundItemRequest(order_item_id=item1.id, quantity=1)],
                ),
                context=_ctx(c1.id),
                thread_id="wf_cont_iso_1",
            ),
            wf2.start_workflow(
                WorkflowStartRequest(
                    customer_request="Refund order 2.",
                    order_id=o2.id,
                    selected_refund_items=[RefundItemRequest(order_item_id=item2.id, quantity=1)],
                ),
                context=_ctx(c2.id),
                thread_id="wf_cont_iso_2",
            ),
        )
        assert p1.workflow_status == WorkflowStatus.AWAITING_APPROVAL
        assert p2.workflow_status == WorkflowStatus.AWAITING_APPROVAL

        rej1 = await wf1.reject_workflow(
            "wf_cont_iso_1", reviewer=_reviewer("sup_rej"), context=_ctx(c1.id)
        )
        assert rej1.workflow_status == WorkflowStatus.REJECTED

    spans = span_exporter.get_finished_spans()
    starts = {
        s.attributes.get("workflow.id"): s
        for s in spans
        if s.name == "workflow.start"
    }
    assert starts["wf_cont_iso_1"].context.trace_id != starts["wf_cont_iso_2"].context.trace_id

    reject_span = next(s for s in spans if s.name == "workflow.reject")
    assert len(reject_span.links) == 1
    assert reject_span.links[0].context.trace_id == starts["wf_cont_iso_1"].context.trace_id
