from __future__ import annotations

import json
from collections.abc import Generator
from datetime import UTC, datetime, timedelta

import pytest
from langgraph.checkpoint.memory import MemorySaver
from sqlalchemy.orm import Session

from app.agents.investigation_agent import InvestigationAgent
from app.agents.policy_agent import PolicyAgent
from app.agents.policy_agent_schemas import PolicyAgentResult, PolicyAgentStatus
from app.agents.resolution_agent import ResolutionAgent
from app.agents.resolution_agent_schemas import (
    ResolutionAgentResult,
    ResolutionProposal,
    ResolutionStatus,
)
from app.agents.schemas import (
    AgentErrorCode,
    AgentStatus,
    InvestigationAgentConfig,
    InvestigationAgentRequest,
)
from app.api.dependencies.workflows import get_support_workflow_service
from app.core.config import settings
from app.db.models import Base, Customer, Order, OrderItem, OrderStatus
from app.db.models.enums import ResolutionType
from app.db.session import SessionLocal, engine
from app.llm.exceptions import LLMInvalidResponseError, LLMTimeoutError
from app.llm.schemas import LLMMessageRole, LLMResponse, LLMTokenUsage, LLMToolCall
from app.services.dependencies import create_repository_bundle
from app.tools import (
    ToolStatus,
    create_investigation_tool_registry,
    create_trusted_customer_context,
)
from app.workflows import (
    SupportWorkflowService,
    WorkflowConfig,
    WorkflowStartRequest,
    WorkflowStatus,
)


@pytest.fixture(scope="module", autouse=True)
def ensure_tables() -> None:
    Base.metadata.create_all(bind=engine, checkfirst=True)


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


class _RecordingLLM:
    def __init__(self, steps: list[LLMResponse | Exception]) -> None:
        self._steps = list(steps)
        self.requests = []

    async def generate(self, request):
        self.requests.append(request)
        item = self._steps.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    async def generate_structured(self, messages, schema, *, config=None, max_retries=None):
        raise AssertionError("InvestigationAgent should not call generate_structured.")


@pytest.mark.anyio
async def test_tool_success_uses_compact_round2_payload_and_config(db_session: Session) -> None:
    cust = Customer(name="Opt Cust", email="opt.cust@example.com")
    db_session.add(cust)
    db_session.flush()

    order = Order(
        customer_id=cust.id,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=150000,
        delivered_at=datetime.now(UTC) - timedelta(days=4),
    )
    db_session.add(order)
    db_session.flush()

    db_session.add(
        OrderItem(
            order_id=order.id,
            product_id="SKU-OPT-1",
            product_name="Audio Adapter",
            quantity=1,
            unit_price_minor=150000,
        )
    )
    db_session.flush()

    registry = create_investigation_tool_registry(create_repository_bundle(db_session))
    llm = _RecordingLLM(
        [
            LLMResponse(
                content="",
                tool_calls=[
                    LLMToolCall(
                        id="tc_1",
                        name="investigate_customer",
                        arguments={"customer_id": cust.id, "order_id": order.id},
                    )
                ],
                model="qwen2.5:3b",
                provider="ollama",
                usage=LLMTokenUsage(),
            ),
            LLMResponse(
                content=f"Order #{order.id} was delivered and is eligible for return review.",
                tool_calls=[],
                model="qwen2.5:3b",
                provider="ollama",
                usage=LLMTokenUsage(),
            ),
        ]
    )

    cfg = InvestigationAgentConfig(
        timeout_seconds=120.0,
        keep_alive="10m",
        deterministic_fast_path_enabled=False,
    )
    assert cfg.max_tokens == 256
    agent = InvestigationAgent(llm, registry, config=cfg)

    res = await agent.run(
        InvestigationAgentRequest(customer_request="I want a refund.", order_id=order.id),
        context=create_trusted_customer_context(cust.id, auth_source="test", authenticated=True),
    )

    assert res.status == AgentStatus.COMPLETED
    assert res.tools_invoked == ["investigate_customer"]
    assert len(res.evidence_references) == 1
    assert res.evidence_references[0].status == ToolStatus.SUCCESS
    assert any(f"Target Order #{order.id}" in f for f in res.verified_facts)

    # Verify keep_alive, timeout_seconds, and max_tokens were forwarded
    assert len(llm.requests) == 2
    assert llm.requests[0].config.timeout_seconds == 120.0
    assert llm.requests[0].config.keep_alive == "10m"
    assert llm.requests[0].config.max_tokens == 256

    # Verify Round 2 received compact tool payload rather than full raw ToolResult
    round2_tool_msgs = [m for m in llm.requests[1].messages if m.role == LLMMessageRole.TOOL]
    assert len(round2_tool_msgs) == 1
    parsed_tool = json.loads(round2_tool_msgs[0].content)
    assert parsed_tool["tool"] == "investigate_customer"
    assert parsed_tool["status"] == "success"
    assert parsed_tool["verified_facts"] == res.verified_facts
    assert parsed_tool["target_order_items"][0]["product_name"] == "Audio Adapter"
    assert "recent_orders" not in parsed_tool


@pytest.mark.anyio
async def test_round2_timeout_retries_bounded_and_recovers(db_session: Session) -> None:
    cust = Customer(name="Retry Cust", email="retry.opt@example.com")
    db_session.add(cust)
    db_session.flush()

    order = Order(
        customer_id=cust.id,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=150000,
        delivered_at=datetime.now(UTC) - timedelta(days=3),
    )
    db_session.add(order)
    db_session.flush()

    registry = create_investigation_tool_registry(create_repository_bundle(db_session))
    llm = _RecordingLLM(
        [
            # Attempt 1: Round 1 tool call, Round 2 times out
            LLMResponse(
                content="",
                tool_calls=[
                    LLMToolCall(
                        id="tc_a1",
                        name="investigate_customer",
                        arguments={"customer_id": cust.id, "order_id": order.id},
                    )
                ],
                model="qwen2.5:3b",
                provider="ollama",
                usage=LLMTokenUsage(),
            ),
            LLMTimeoutError("Ollama timed out after 120.0s."),
            # Attempt 2: Round 1 tool call, Round 2 succeeds
            LLMResponse(
                content="",
                tool_calls=[
                    LLMToolCall(
                        id="tc_a2",
                        name="investigate_customer",
                        arguments={"customer_id": cust.id, "order_id": order.id},
                    )
                ],
                model="qwen2.5:3b",
                provider="ollama",
                usage=LLMTokenUsage(),
            ),
            LLMResponse(
                content=f"Order #{order.id} verified.",
                tool_calls=[],
                model="qwen2.5:3b",
                provider="ollama",
                usage=LLMTokenUsage(),
            ),
        ]
    )

    class _StubPol(PolicyAgent):
        def __init__(self) -> None:
            pass

        async def run(self, request, **_kwargs):
            return PolicyAgentResult(status=PolicyAgentStatus.ASSESSED)

    class _StubRes(ResolutionAgent):
        def __init__(self) -> None:
            pass

        async def run(self, request, *, context=None):
            return ResolutionAgentResult(
                customer_id=context.customer_id,
                order_id=order.id,
                status=ResolutionStatus.VALIDATED,
                proposal=ResolutionProposal(
                    resolution_type=ResolutionType.NO_ACTION,
                    proposed_action="Done",
                    explanation="Done",
                    supporting_citations=[],
                    validation_status=ResolutionStatus.VALIDATED,
                    human_review_recommended=False,
                ),
            )

    svc = SupportWorkflowService(
        investigation_agent=InvestigationAgent(
            llm,
            registry,
            config=InvestigationAgentConfig(deterministic_fast_path_enabled=False),
        ),
        policy_agent=_StubPol(),
        resolution_agent=_StubRes(),
        checkpointer=MemorySaver(),
        config=WorkflowConfig(max_investigation_retries=1),
    )

    res = await svc.start_workflow(
        WorkflowStartRequest(customer_request="Return order", order_id=order.id),
        context=create_trusted_customer_context(cust.id, auth_source="test", authenticated=True),
    )
    assert res.workflow_status == WorkflowStatus.COMPLETED
    assert res.node_sequence.count("investigation_node") == 2


@pytest.mark.anyio
async def test_malformed_response_missing_facts_conflict_and_ownership(
    db_session: Session,
) -> None:
    cust1 = Customer(name="Owner One", email="owner1.opt@example.com")
    cust2 = Customer(name="Owner Two", email="owner2.opt@example.com")
    db_session.add_all([cust1, cust2])
    db_session.flush()

    o1 = Order(
        customer_id=cust1.id,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=10000,
        delivered_at=datetime.now(UTC) - timedelta(days=2),
    )
    o2 = Order(
        customer_id=cust1.id,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=20000,
        delivered_at=datetime.now(UTC) - timedelta(days=2),
    )
    other_order = Order(
        customer_id=cust2.id,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=30000,
        delivered_at=datetime.now(UTC) - timedelta(days=2),
    )
    db_session.add_all([o1, o2, other_order])
    db_session.flush()

    registry = create_investigation_tool_registry(create_repository_bundle(db_session))
    ctx1 = create_trusted_customer_context(cust1.id, auth_source="test", authenticated=True)

    # 1. Malformed LLM response -> FAILED
    bad_agent = InvestigationAgent(
        _RecordingLLM([LLMInvalidResponseError("bad json")]),
        registry,
        config=InvestigationAgentConfig(deterministic_fast_path_enabled=False),
    )
    bad_res = await bad_agent.run(
        InvestigationAgentRequest(customer_request="Return", order_id=o1.id),
        context=ctx1,
    )
    assert bad_res.status == AgentStatus.FAILED
    assert bad_res.error is not None
    assert bad_res.error.code == AgentErrorCode.MODEL_RESPONSE_FAILURE

    # 2. Missing verified facts -> NEEDS_CLARIFICATION (never COMPLETED)
    no_facts_agent = InvestigationAgent(
        _RecordingLLM(
            [LLMResponse(content="Which order?", tool_calls=[], model="m", provider="p", usage=LLMTokenUsage())]
        ),
        registry,
    )
    no_facts_res = await no_facts_agent.run(
        InvestigationAgentRequest(customer_request="Return"),
        context=ctx1,
    )
    assert no_facts_res.status == AgentStatus.NEEDS_CLARIFICATION
    assert no_facts_res.verified_facts == []

    # 3. Conflicting order_id rejected
    conflict_agent = InvestigationAgent(
        _RecordingLLM(
            [
                LLMResponse(
                    content="",
                    tool_calls=[LLMToolCall(id="tc_bad", name="get_order_details", arguments={"order_id": o2.id})],
                    model="m",
                    provider="p",
                    usage=LLMTokenUsage(),
                ),
                LLMResponse(
                    content="Checked.",
                    tool_calls=[],
                    model="m",
                    provider="p",
                    usage=LLMTokenUsage(),
                ),
            ]
        ),
        registry,
    )
    conflict_res = await conflict_agent.run(
        InvestigationAgentRequest(customer_request=f"Check #{o2.id}", order_id=o1.id),
        context=ctx1,
    )
    assert conflict_res.evidence_references[0].status == ToolStatus.INVALID_INPUT
    assert conflict_res.evidence_references[0].error_code == AgentErrorCode.TOOL_VALIDATION_FAILURE.value

    # 4. Cross-customer ownership enforcement
    cross_agent = InvestigationAgent(
        _RecordingLLM(
            [
                LLMResponse(
                    content="",
                    tool_calls=[
                        LLMToolCall(
                            id="tc_cross",
                            name="get_order_details",
                            arguments={"customer_id": cust2.id, "order_id": other_order.id},
                        )
                    ],
                    model="m",
                    provider="p",
                    usage=LLMTokenUsage(),
                ),
                LLMResponse(content="Not found.", tool_calls=[], model="m", provider="p", usage=LLMTokenUsage()),
            ]
        ),
        registry,
        config=InvestigationAgentConfig(deterministic_fast_path_enabled=False),
    )
    cross_res = await cross_agent.run(
        InvestigationAgentRequest(customer_request="Return", order_id=other_order.id),
        context=ctx1,
    )
    assert not any(f"Order #{other_order.id}" in f for f in cross_res.verified_facts)
    assert cross_res.evidence_references[0].status == ToolStatus.ACCESS_DENIED


@pytest.mark.anyio
async def test_settings_and_dependency_wiring_keep_alive_and_timeout(db_session: Session) -> None:
    assert settings.LLM_TIMEOUT_SECONDS == 60.0
    assert settings.INVESTIGATION_AGENT_TIMEOUT_SECONDS == 120.0
    assert settings.POLICY_AGENT_TIMEOUT_SECONDS == 120.0

    gen = get_support_workflow_service(db_session)
    svc = await gen.__anext__()
    try:
        inv_node = svc._graph.nodes["investigation_node"]
        inv_cfg = inv_node.bound.afunc.__self__._investigation_agent._config
        assert inv_cfg.timeout_seconds == 120.0
        assert inv_cfg.keep_alive == "10m"
        assert inv_cfg.max_tokens == 256
    finally:
        await gen.aclose()
