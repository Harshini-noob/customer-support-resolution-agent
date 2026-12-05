from __future__ import annotations

import asyncio
from collections.abc import Generator

import httpx
import pytest
from sqlalchemy.orm import Session

from app.db.models import PolicyCategory
from app.db.session import SessionLocal, engine
from app.integrations import MockPaymentProvider, PaymentIntegrationGateway
from app.llm import LLMMessage, LLMMessageRole, LLMRequest
from app.llm.ollama_provider import OllamaLLMProvider
from app.observability import reset_metrics_for_tests
from app.policies import FakeEmbeddingProvider
from app.schemas import RefundItemRequest
from app.services import PolicyRetrievalService, create_repository_bundle
from app.tools import create_investigation_tool_registry, create_trusted_customer_context
from app.workflows import WorkflowStartRequest, WorkflowStatus, open_sqlite_checkpointer
from tests.safety.test_p0_safety_boundaries import (
    _SpyPaymentGateway,
    _build_workflow_service,
    _ctx,
    _reviewer,
    _seed_order,
)
from tests.safety.test_p2_robustness_and_failure_handling import (
    _ScenarioSpyGateway,
    _build_wf,
)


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
async def test_workflow_resume_does_not_double_count_and_records_approval_wait(
    db_session: Session,
) -> None:
    metrics = reset_metrics_for_tests(enabled=True)
    try:
        c, o, item, _p = _seed_order(db_session, amount_minor=150_000, payment_ref="pay_m_res")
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
                    customer_request="Refund my order.",
                    order_id=o.id,
                    selected_refund_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
                ),
                context=_ctx(c.id),
                thread_id="wf_metrics_resume",
            )
            assert paused.workflow_status == WorkflowStatus.AWAITING_APPROVAL
            # Intermediate pause must NOT be counted as terminal
            assert (
                metrics.registry.get_sample_value(
                    "resolveai_workflows_total",
                    {"status": "awaiting_approval", "outcome_category": "standard"},
                )
                is None
            )
            assert (
                metrics.registry.get_sample_value(
                    "resolveai_approval_requests_total", {"status": "pending"}
                )
                == 1.0
            )

            resumed = await wf.approve_workflow_and_resume(
                "wf_metrics_resume", reviewer=_reviewer("sup_m"), context=_ctx(c.id)
            )
            assert resumed.workflow_status == WorkflowStatus.COMPLETED

        # Terminal completed counted exactly once
        assert (
            metrics.registry.get_sample_value(
                "resolveai_workflows_total",
                {"status": "completed", "outcome_category": "resumed"},
            )
            == 1.0
        )
        assert (
            metrics.registry.get_sample_value(
                "resolveai_approval_requests_total", {"status": "approved"}
            )
            == 1.0
        )
        assert (
            metrics.registry.get_sample_value(
                "resolveai_approval_wait_duration_seconds_count", {"decision": "approved"}
            )
            == 1.0
        )
        assert (
            metrics.registry.get_sample_value(
                "resolveai_payment_executions_total", {"outcome": "success"}
            )
            == 1.0
        )
        assert (
            metrics.registry.get_sample_value(
                "resolveai_payment_verifications_total", {"outcome": "succeeded"}
            )
            == 1.0
        )
        assert (
            metrics.registry.get_sample_value(
                "resolveai_agent_executions_total",
                {"agent": "investigation", "status": "completed"},
            )
            == 1.0
        )
    finally:
        reset_metrics_for_tests(enabled=True)


@pytest.mark.anyio
async def test_pending_verification_gauge_tool_retrieval_and_llm_metrics(
    db_session: Session,
) -> None:
    metrics = reset_metrics_for_tests(enabled=True)
    try:
        # 1. Pending verification gauge increments on timeout
        c, o, item, _p = _seed_order(db_session, amount_minor=30_000, payment_ref="pay_m_pv")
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
            res = await wf.start_workflow(
                WorkflowStartRequest(
                    customer_request="Refund my order.",
                    order_id=o.id,
                    selected_refund_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
                ),
                context=_ctx(c.id),
                thread_id="wf_metrics_pv",
            )
            assert res.workflow_status == WorkflowStatus.PENDING_VERIFICATION

        assert (
            metrics.registry.get_sample_value("resolveai_pending_verification_workflows")
            == 1.0
        )
        assert (
            metrics.registry.get_sample_value(
                "resolveai_payment_executions_total", {"outcome": "unknown"}
            )
            == 1.0
        )

        # 2. Tool & retrieval instrumentation
        repos = create_repository_bundle(db_session)
        reg = create_investigation_tool_registry(repos, require_trusted_context=True)
        ctx = create_trusted_customer_context(c.id, auth_source="test", authenticated=True)
        res_tool = reg.invoke("get_customer_orders", {"customer_id": c.id}, context=ctx)
        assert res_tool.status.value == "success"
        assert (
            metrics.registry.get_sample_value(
                "resolveai_tool_calls_total",
                {"tool": "get_customer_orders", "status": "success"},
            )
            == 1.0
        )

        PolicyRetrievalService(db_session, FakeEmbeddingProvider()).retrieve_policy_evidence(
            "unrelated query", category=PolicyCategory.RETURN
        )
        assert (
            metrics.registry.get_sample_value(
                "resolveai_policy_retrieval_total",
                {"status": "no_relevant_evidence"},
            )
            == 1.0
        )

        # 3. Concurrent LLM calls do not corrupt metric state
        def _ok_handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "model": "qwen2.5:3b",
                    "message": {"role": "assistant", "content": "OK"},
                    "prompt_eval_count": 10,
                    "eval_count": 5,
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(_ok_handler)) as client:
            provider = OllamaLLMProvider(model_name="qwen2.5:3b", http_client=client)
            req = LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="Hi")])
            await asyncio.gather(*(provider.generate(req) for _ in range(5)))

        assert (
            metrics.registry.get_sample_value(
                "resolveai_llm_requests_total",
                {"provider": "ollama", "model": "qwen2.5:3b", "status": "ok"},
            )
            == 5.0
        )
        assert (
            metrics.registry.get_sample_value(
                "resolveai_llm_tokens_total",
                {"provider": "ollama", "model": "qwen2.5:3b", "token_type": "prompt"},
            )
            == 50.0
        )
    finally:
        reset_metrics_for_tests(enabled=True)
