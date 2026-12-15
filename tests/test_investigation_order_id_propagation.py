from __future__ import annotations

from collections.abc import Generator
from datetime import UTC, datetime, timedelta

import pytest
from langgraph.checkpoint.memory import MemorySaver
from sqlalchemy.orm import Session

from app.agents.investigation_agent import InvestigationAgent
from app.agents.policy_agent import PolicyAgent
from app.agents.policy_agent_schemas import (
    PolicyAgentResult,
    PolicyAgentStatus,
)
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
from app.db.models import Base, Customer, Order, OrderStatus
from app.db.models.enums import ResolutionType
from app.db.session import SessionLocal, engine
from app.llm.schemas import LLMResponse, LLMTokenUsage, LLMToolCall
from app.services.dependencies import create_repository_bundle
from app.tools import (
    ToolStatus,
    create_investigation_tool_registry,
    create_trusted_customer_context,
)
from app.workflows import (
    SupportWorkflowService,
    WorkflowStartRequest,
)
from app.workflows.nodes import SupportWorkflowNodes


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


class _ScriptedInvLLM:
    provider_name = "scripted"
    model_name = "scripted-inv"

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.seen_user_messages: list[str] = []

    async def generate(self, request):
        for msg in request.messages:
            if msg.role.value == "user" and msg.content not in self.seen_user_messages:
                self.seen_user_messages.append(msg.content)
        return self._responses.pop(0)


@pytest.mark.anyio
async def test_investigation_node_forwards_trusted_order_id_without_text_mention(
    db_session: Session,
) -> None:
    cust = Customer(name="Prop Customer", email="prop.cust@example.com")
    db_session.add(cust)
    db_session.flush()

    order = Order(
        id=1297501,
        customer_id=cust.id,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=150000,
        delivered_at=datetime.now(UTC) - timedelta(days=5),
    )
    db_session.add(order)
    db_session.flush()

    repos = create_repository_bundle(db_session)
    registry = create_investigation_tool_registry(repos)

    llm = _ScriptedInvLLM(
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
                model="scripted-inv",
                provider="scripted",
                usage=LLMTokenUsage(),
            ),
            LLMResponse(
                content="Order verified.",
                tool_calls=[],
                model="scripted-inv",
                provider="scripted",
                usage=LLMTokenUsage(),
            ),
        ]
    )
    inv_agent = InvestigationAgent(
        llm,
        registry,
        config=InvestigationAgentConfig(deterministic_fast_path_enabled=False),
    )

    class _FakePol(PolicyAgent):
        def __init__(self) -> None:
            pass

        async def run(self, request, **_kwargs):
            return PolicyAgentResult(status=PolicyAgentStatus.UNDETERMINED)

    class _FakeRes(ResolutionAgent):
        def __init__(self) -> None:
            pass

        async def run(self, request, *, context=None):
            return ResolutionAgentResult(
                customer_id=context.customer_id,
                order_id=order.id,
                status=ResolutionStatus.VALIDATED,
                proposal=ResolutionProposal(
                    resolution_type=ResolutionType.NO_ACTION,
                    proposed_action="Checked",
                    explanation="Checked.",
                    supporting_citations=[],
                    validation_status=ResolutionStatus.VALIDATED,
                    human_review_recommended=False,
                ),
            )

    svc = SupportWorkflowService(
        investigation_agent=inv_agent,
        policy_agent=_FakePol(),
        resolution_agent=_FakeRes(),
        checkpointer=MemorySaver(),
    )

    res = await svc.start_workflow(
        WorkflowStartRequest(
            customer_request="I received the product and would like to return it and request a refund.",
            order_id=order.id,
        ),
        context=create_trusted_customer_context(
            cust.id, auth_source="test", authenticated=True
        ),
    )

    assert res.investigation_result is not None
    assert res.investigation_result.status == AgentStatus.COMPLETED
    assert "investigate_customer" in res.investigation_result.tools_invoked
    assert any(f"Order #{order.id} delivered_at=" in f for f in res.investigation_result.verified_facts)
    assert any(f"Target Order ID: {order.id}" in m for m in llm.seen_user_messages)


@pytest.mark.anyio
async def test_other_customers_order_id_rejected_by_ownership_validation(
    db_session: Session,
) -> None:
    cust_a = Customer(name="Cust A", email="own.a@example.com")
    cust_b = Customer(name="Cust B", email="own.b@example.com")
    db_session.add_all([cust_a, cust_b])
    db_session.flush()

    order_b = Order(
        customer_id=cust_b.id,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=50000,
        delivered_at=datetime.now(UTC) - timedelta(days=3),
    )
    db_session.add(order_b)
    db_session.flush()

    registry = create_investigation_tool_registry(create_repository_bundle(db_session))
    llm = _ScriptedInvLLM(
        [
            LLMResponse(
                content="",
                tool_calls=[
                    LLMToolCall(
                        id="tc_1",
                        name="get_order_details",
                        arguments={"customer_id": cust_a.id, "order_id": order_b.id},
                    )
                ],
                model="scripted-inv",
                provider="scripted",
                usage=LLMTokenUsage(),
            ),
            LLMResponse(
                content="Order could not be found for your account.",
                tool_calls=[],
                model="scripted-inv",
                provider="scripted",
                usage=LLMTokenUsage(),
            ),
        ]
    )
    agent = InvestigationAgent(llm, registry)
    res = await agent.run(
        InvestigationAgentRequest(
            customer_request="Please check my order.",
            order_id=order_b.id,
        ),
        context=create_trusted_customer_context(
            cust_a.id, auth_source="test", authenticated=True
        ),
    )

    assert res.status == AgentStatus.FAILED
    assert res.verified_facts == []
    assert res.evidence_references[0].status == ToolStatus.NOT_FOUND


@pytest.mark.anyio
async def test_absent_order_id_preserves_existing_behavior_and_blocks_conflicting_llm_order_id(
    db_session: Session,
) -> None:
    cust = Customer(name="Conflict Cust", email="conflict.cust@example.com")
    db_session.add(cust)
    db_session.flush()

    order1 = Order(
        customer_id=cust.id,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=10000,
        delivered_at=datetime.now(UTC) - timedelta(days=2),
    )
    order2 = Order(
        customer_id=cust.id,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=20000,
        delivered_at=datetime.now(UTC) - timedelta(days=2),
    )
    db_session.add_all([order1, order2])
    db_session.flush()

    registry = create_investigation_tool_registry(create_repository_bundle(db_session))

    # 1. Absent order_id: prompt is unaltered and clarification works as before
    llm_absent = _ScriptedInvLLM(
        [
            LLMResponse(
                content="Which order ID would you like me to check?",
                tool_calls=[],
                model="scripted-inv",
                provider="scripted",
                usage=LLMTokenUsage(),
            )
        ]
    )
    agent_absent = InvestigationAgent(llm_absent, registry)
    res_absent = await agent_absent.run(
        InvestigationAgentRequest(customer_request="I want a refund."),
        context=create_trusted_customer_context(
            cust.id, auth_source="test", authenticated=True
        ),
    )
    assert res_absent.status == AgentStatus.NEEDS_CLARIFICATION
    assert llm_absent.seen_user_messages == ["I want a refund."]

    # 2. Conflicting LLM-supplied order_id cannot override trusted request.order_id
    llm_conflict = _ScriptedInvLLM(
        [
            LLMResponse(
                content="",
                tool_calls=[
                    LLMToolCall(
                        id="tc_bad",
                        name="get_order_details",
                        arguments={"customer_id": cust.id, "order_id": order2.id},
                    )
                ],
                model="scripted-inv",
                provider="scripted",
                usage=LLMTokenUsage(),
            ),
            LLMResponse(
                content="",
                tool_calls=[
                    LLMToolCall(
                        id="tc_ok",
                        name="get_order_details",
                        arguments={"customer_id": cust.id, "order_id": order1.id},
                    )
                ],
                model="scripted-inv",
                provider="scripted",
                usage=LLMTokenUsage(),
            ),
            LLMResponse(
                content="Verified trusted order.",
                tool_calls=[],
                model="scripted-inv",
                provider="scripted",
                usage=LLMTokenUsage(),
            ),
        ]
    )
    agent_conflict = InvestigationAgent(llm_conflict, registry)
    res_conflict = await agent_conflict.run(
        InvestigationAgentRequest(
            customer_request=f"Check order #{order2.id} instead.",
            order_id=order1.id,
        ),
        context=create_trusted_customer_context(
            cust.id, auth_source="test", authenticated=True
        ),
    )
    assert res_conflict.evidence_references[0].tool_name == "get_order_details"
    assert res_conflict.evidence_references[0].status == ToolStatus.INVALID_INPUT
    assert (
        res_conflict.evidence_references[0].error_code
        == AgentErrorCode.TOOL_VALIDATION_FAILURE.value
    )
    assert any(f"Order #{order1.id} has " in f for f in res_conflict.verified_facts)
    assert not any(f"Order #{order2.id} has " in f for f in res_conflict.verified_facts)
