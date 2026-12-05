from __future__ import annotations

import json
from collections.abc import Generator

import httpx
import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.db.models import PolicyCategory
from app.db.session import SessionLocal, engine
from app.integrations import MockPaymentProvider, PaymentIntegrationGateway
from app.llm import (
    LLMMessage,
    LLMMessageRole,
    LLMRequest,
    LLMStructuredOutputError,
    LLMTimeoutError,
)
from app.llm.ollama_provider import OllamaLLMProvider
from app.observability import (
    configure_tracing,
    reset_tracing_for_tests,
)
from app.policies import EmbeddingProviderError, FakeEmbeddingProvider
from app.schemas import RefundItemRequest
from app.services import PolicyRetrievalService, create_repository_bundle
from app.tools import create_investigation_tool_registry, create_trusted_customer_context
from app.workflows import WorkflowStartRequest, WorkflowStatus, open_sqlite_checkpointer
from tests.safety.test_p0_safety_boundaries import (
    _SpyPaymentGateway,
    _build_workflow_service,
    _ctx,
    _seed_order,
)


@pytest.fixture()
def span_exporter() -> Generator[InMemorySpanExporter, None, None]:
    exporter = InMemorySpanExporter()
    configure_tracing(enabled=True, service_name="resolveai-test", exporter=exporter)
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
async def test_workflow_span_hierarchy_and_privacy_filtering(
    span_exporter: InMemorySpanExporter,
    db_session: Session,
) -> None:
    c, o, item, _p = _seed_order(db_session, amount_minor=30_000, payment_ref="pay_trace_1")
    gateway = _SpyPaymentGateway(PaymentIntegrationGateway(MockPaymentProvider()))

    async with open_sqlite_checkpointer(":memory:") as checkpointer:
        wf = _build_workflow_service(
            db_session,
            cid=c.id,
            oid=o.id,
            item_id=item.id,
            amount_minor=30_000,
            gateway=gateway,
            checkpointer=checkpointer,
        )
        res = await wf.start_workflow(
            WorkflowStartRequest(
                customer_request="Refund my order user@example.com",
                order_id=o.id,
                selected_refund_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
            ),
            context=_ctx(c.id),
            thread_id="wf_trace_hierarchy",
        )
        assert res.workflow_status == WorkflowStatus.COMPLETED

    spans = span_exporter.get_finished_spans()
    names = [s.name for s in spans]
    for expected in (
        "workflow.start",
        "investigation_node",
        "policy_node",
        "resolution_node",
        "execution.authorize",
        "execution_node",
        "payment.execute",
        "verification_node",
        "payment.verify",
    ):
        assert expected in names

    wf_span = next(s for s in spans if s.name == "workflow.start")
    trace_ids = {s.context.trace_id for s in spans}
    assert trace_ids == {wf_span.context.trace_id}

    # Parent-child checks
    inv_span = next(s for s in spans if s.name == "investigation_node")
    pay_exec_span = next(s for s in spans if s.name == "payment.execute")
    exec_node_span = next(s for s in spans if s.name == "execution_node")
    assert inv_span.parent is not None
    assert inv_span.parent.span_id == wf_span.context.span_id
    assert pay_exec_span.parent is not None
    assert pay_exec_span.parent.span_id == exec_node_span.context.span_id

    # Sensitive attributes must never appear in any span
    for s in spans:
        attrs = dict(s.attributes or {})
        for forbidden in (
            "payment_reference",
            "provider_reference",
            "idempotency_key",
            "customer_request",
            "prompt",
            "email",
        ):
            assert forbidden not in attrs
        serialized = json.dumps(attrs)
        assert "pay_trace_1" not in serialized
        assert "user@example.com" not in serialized


@pytest.mark.anyio
async def test_ollama_token_usage_propagation_and_missing_usage_not_fabricated(
    span_exporter: InMemorySpanExporter,
) -> None:
    # 1. Provider-reported token counts
    def _handler_with_tokens(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "qwen2.5:3b",
                "message": {"role": "assistant", "content": "Hello"},
                "done_reason": "stop",
                "prompt_eval_count": 120,
                "eval_count": 30,
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler_with_tokens)) as client:
        provider = OllamaLLMProvider(model_name="qwen2.5:3b", http_client=client)
        await provider.generate(
            LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="Hi")])
        )

    spans = span_exporter.get_finished_spans()
    s1 = spans[-1]
    assert s1.name == "llm.generate"
    assert s1.attributes["llm.provider"] == "ollama"
    assert s1.attributes["llm.model"] == "qwen2.5:3b"
    assert s1.attributes["llm.usage_reported"] is True
    assert s1.attributes["llm.prompt_tokens"] == 120
    assert s1.attributes["llm.completion_tokens"] == 30
    assert s1.attributes["llm.total_tokens"] == 150
    assert "prompt" not in s1.attributes

    span_exporter.clear()

    # 2. Missing token counts must NOT be fabricated
    def _handler_no_tokens(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "qwen2.5:3b",
                "message": {"role": "assistant", "content": "Hello"},
                "done_reason": "stop",
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler_no_tokens)) as client2:
        provider2 = OllamaLLMProvider(model_name="qwen2.5:3b", http_client=client2)
        await provider2.generate(
            LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="Hi")])
        )

    s2 = span_exporter.get_finished_spans()[-1]
    assert s2.attributes["llm.usage_reported"] is False
    assert "llm.prompt_tokens" not in s2.attributes
    assert "llm.completion_tokens" not in s2.attributes
    assert "llm.total_tokens" not in s2.attributes


@pytest.mark.anyio
async def test_error_span_statuses_across_llm_tool_retrieval_and_payment(
    span_exporter: InMemorySpanExporter,
    db_session: Session,
) -> None:
    # 1. LLM timeout
    def _timeout_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    async with httpx.AsyncClient(transport=httpx.MockTransport(_timeout_handler)) as client:
        provider = OllamaLLMProvider(model_name="qwen2.5:3b", http_client=client)
        with pytest.raises(LLMTimeoutError):
            await provider.generate(
                LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="Hi")])
            )

    # 2. Invalid structured output
    class _OutSchema(BaseModel):
        required_int: int

    def _bad_json_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"model": "qwen2.5:3b", "message": {"role": "assistant", "content": "not json"}},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_bad_json_handler)) as client2:
        provider2 = OllamaLLMProvider(model_name="qwen2.5:3b", http_client=client2, structured_max_retries=0)
        with pytest.raises(LLMStructuredOutputError):
            await provider2.generate_structured(
                [LLMMessage(role=LLMMessageRole.USER, content="Hi")],
                _OutSchema,
                max_retries=0,
            )

    # 3. Tool validation failure
    repos = create_repository_bundle(db_session)
    reg = create_investigation_tool_registry(repos, require_trusted_context=True)
    ctx = create_trusted_customer_context(1, auth_source="test", authenticated=True)
    res_tool = reg.invoke("get_order_details", {"order_id": -1}, context=ctx)
    assert res_tool.status.value == "invalid_input"

    # 4. Retrieval unavailable
    class _FailEmbedder(FakeEmbeddingProvider):
        def embed_texts(self, texts):
            raise EmbeddingProviderError("down")

    ret_svc = PolicyRetrievalService(db_session, _FailEmbedder())
    ret_res = ret_svc.retrieve_policy_evidence("refund", category=PolicyCategory.RETURN)
    assert ret_res.status.value == "retrieval_unavailable"

    # 5. Payment timeout -> PENDING_VERIFICATION
    from tests.safety.test_p2_robustness_and_failure_handling import (
        _ScenarioSpyGateway,
        _build_wf,
    )

    c, o, item, _p = _seed_order(db_session, amount_minor=30_000, payment_ref="pay_err_span")
    timeout_gw = _ScenarioSpyGateway("timeout")
    async with open_sqlite_checkpointer(":memory:") as checkpointer:
        wf = _build_wf(
            db_session,
            cid=c.id,
            oid=o.id,
            amount_minor=30_000,
            gateway=timeout_gw,
            checkpointer=checkpointer,
        )
        wf_res = await wf.start_workflow(
            WorkflowStartRequest(
                customer_request="Refund order.",
                order_id=o.id,
                selected_refund_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
            ),
            context=_ctx(c.id),
            thread_id="wf_err_span",
        )
        assert wf_res.workflow_status == WorkflowStatus.PENDING_VERIFICATION

    spans = span_exporter.get_finished_spans()
    err_spans = [s for s in spans if s.status.status_code == StatusCode.ERROR]
    err_names = {s.name for s in err_spans}
    assert "llm.generate" in err_names
    assert "policy.retrieve" in err_names
    assert "payment.execute" in err_names
    assert "verification_node" in err_names


@pytest.mark.anyio
async def test_tracing_disabled_preserves_application_behavior(
    db_session: Session,
) -> None:
    exporter = InMemorySpanExporter()
    reset_tracing_for_tests()
    configure_tracing(enabled=False)
    try:
        c, o, item, _p = _seed_order(db_session, amount_minor=30_000, payment_ref="pay_noop")
        gateway = _SpyPaymentGateway(PaymentIntegrationGateway(MockPaymentProvider()))
        async with open_sqlite_checkpointer(":memory:") as checkpointer:
            wf = _build_workflow_service(
                db_session,
                cid=c.id,
                oid=o.id,
                item_id=item.id,
                amount_minor=30_000,
                gateway=gateway,
                checkpointer=checkpointer,
            )
            res = await wf.start_workflow(
                WorkflowStartRequest(
                    customer_request="Refund my order.",
                    order_id=o.id,
                    selected_refund_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
                ),
                context=_ctx(c.id),
                thread_id="wf_noop",
            )
            assert res.workflow_status == WorkflowStatus.COMPLETED
        assert exporter.get_finished_spans() == ()
    finally:
        reset_tracing_for_tests()
