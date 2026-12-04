from __future__ import annotations

import json
from collections.abc import Generator
from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest
from sqlalchemy import event
from sqlalchemy.orm import Session

from app.db.models import (
    Customer,
    InspectionStatus,
    Order,
    OrderItem,
    OrderStatus,
    Payment,
    PaymentStatus,
    Return,
    ReturnStatus,
    Ticket,
    TicketCategory,
    TicketStatus,
)
from app.db.session import SessionLocal, engine
from app.services import (
    DatabaseOperationError,
    InvestigationService,
    TicketLifecycleService,
    create_repository_bundle,
)
from app.tools import (
    CustomerOrdersOutput,
    CustomerProfileOutput,
    InvestigateCustomerOutput,
    InvestigationToolset,
    MAX_ORDER_LIST_LIMIT,
    OrderDetailsOutput,
    ToolRegistry,
    ToolResult,
    ToolStatus,
    TrustedCustomerContext,
    UnknownToolError,
    create_investigation_tool_registry,
    create_trusted_customer_context,
    get_investigation_tool_registry,
    register_investigation_tools,
)


@pytest.fixture()
def db_session() -> Generator[Session, None, None]:
    """Provide a transactional session that rolls back all synthetic test data."""
    connection = engine.connect()
    transaction = connection.begin()
    session = SessionLocal(bind=connection, join_transaction_mode="create_savepoint")
    try:
        yield session
    finally:
        session.close()
        transaction.rollback()
        connection.close()


def _trusted_ctx(customer_id: int) -> TrustedCustomerContext:
    return create_trusted_customer_context(
        customer_id,
        auth_source="test_server_auth",
        authenticated=True,
    )


def _create_tool_fixtures(
    session: Session,
) -> tuple[Customer, Order, Order, Order, Customer, Order, Customer]:
    delivered_at = datetime(2026, 11, 15, 10, 30, tzinfo=timezone.utc)

    c1 = Customer(name="Tool User One", email="tool.user.one@example.com")
    c2 = Customer(name="Tool User Two", email="tool.user.two@example.com")
    c_empty = Customer(name="Tool Empty User", email="tool.user.empty@example.com")

    o1 = Order(
        customer=c1,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=2999800,
        delivered_at=delivered_at,
    )
    o2 = Order(
        customer=c1,
        status=OrderStatus.SHIPPED,
        currency="INR",
        total_amount_minor=499900,
    )
    o3 = Order(
        customer=c1,
        status=OrderStatus.PAID,
        currency="INR",
        total_amount_minor=199900,
    )
    c2_o1 = Order(
        customer=c2,
        status=OrderStatus.PAID,
        currency="INR",
        total_amount_minor=99900,
    )

    items = [
        OrderItem(
            order=o1,
            product_id="SKU-TOOL-1",
            product_name="Mechanical Keyboard",
            quantity=1,
            unit_price_minor=2499900,
        ),
        OrderItem(
            order=o1,
            product_id="SKU-TOOL-2",
            product_name="USB-C Coiled Cable",
            quantity=2,
            unit_price_minor=249950,
        ),
        OrderItem(
            order=o2,
            product_id="SKU-TOOL-3",
            product_name="Ergonomic Mouse",
            quantity=1,
            unit_price_minor=499900,
        ),
        OrderItem(
            order=c2_o1,
            product_id="SKU-TOOL-4",
            product_name="Laptop Stand",
            quantity=1,
            unit_price_minor=99900,
        ),
    ]

    payments = [
        Payment(
            order=o1,
            provider_reference="pay_tool_o1_ok",
            status=PaymentStatus.CAPTURED,
            amount_minor=2999800,
            currency="INR",
        ),
        Payment(
            order=o2,
            provider_reference="pay_tool_o2_ok",
            status=PaymentStatus.CAPTURED,
            amount_minor=499900,
            currency="INR",
        ),
        Payment(
            order=c2_o1,
            provider_reference="pay_tool_c2_ok",
            status=PaymentStatus.CAPTURED,
            amount_minor=99900,
            currency="INR",
        ),
    ]

    ret = Return(
        order=o1,
        status=ReturnStatus.RECEIVED,
        inspection_status=InspectionStatus.PENDING,
    )

    t1 = Ticket(
        customer=c1,
        order=o1,
        category=TicketCategory.DAMAGED_ITEM,
        status=TicketStatus.OPEN,
        summary="Keycap arrived cracked.",
    )
    t2 = Ticket(
        customer=c1,
        order=None,
        category=TicketCategory.GENERAL,
        status=TicketStatus.RESOLVED,
        summary="Asked about warranty coverage.",
    )
    c2_ticket = Ticket(
        customer=c2,
        order=c2_o1,
        category=TicketCategory.GENERAL,
        status=TicketStatus.OPEN,
        summary="Secret customer two ticket.",
    )

    session.add_all(
        [c1, c2, c_empty, o1, o2, o3, c2_o1, *items, *payments, ret, t1, t2, c2_ticket]
    )
    session.flush()
    return c1, o1, o2, o3, c2, c2_o1, c_empty


def test_registry_metadata_and_exact_lookup(db_session: Session) -> None:
    registry = create_investigation_tool_registry(create_repository_bundle(db_session))
    assert registry.require_trusted_context is True

    tools = registry.list_tools()
    assert [tool.name for tool in tools] == [
        "get_customer_profile",
        "get_customer_orders",
        "get_order_details",
        "investigate_customer",
    ]
    for tool in tools:
        assert tool.read_only is True
        assert tool.description
        props = tool.input_json_schema["properties"]
        assert "customer_id" in props
        # Input schemas must not contain authentication context fields
        assert "context" not in props
        assert "is_authenticated" not in props
        assert "auth_source" not in props

    assert registry.has_tool("get_customer_profile") is True
    assert registry.has_tool("GET_CUSTOMER_PROFILE") is False
    assert registry.get_tool("get_order_details").name == "get_order_details"
    assert "order_id" in registry.get_input_schema("get_order_details")["properties"]

    with pytest.raises(UnknownToolError):
        registry.get_tool("delete_customer")


def test_get_customer_profile_success_and_data_minimization(
    db_session: Session,
) -> None:
    c1, *_ = _create_tool_fixtures(db_session)
    registry = create_investigation_tool_registry(create_repository_bundle(db_session))

    result = registry.invoke(
        "get_customer_profile",
        {"customer_id": c1.id},
        context=_trusted_ctx(c1.id),
    )

    assert isinstance(result, ToolResult)
    assert result.status == ToolStatus.SUCCESS
    assert result.error is None
    assert isinstance(result.data, CustomerProfileOutput)
    assert result.data.customer_id == c1.id
    assert result.data.name == "Tool User One"

    # Data minimization: email and auth metadata must not be exposed
    dumped = result.model_dump(mode="json")
    assert "email" not in dumped["data"]
    assert "auth_source" not in dumped
    assert "is_authenticated" not in dumped
    assert not db_session.dirty
    assert not db_session.new
    assert not db_session.deleted


def test_get_customer_orders_pagination_and_bounds(db_session: Session) -> None:
    c1, _o1, _o2, _o3, _c2, c2_o1, c_empty = _create_tool_fixtures(db_session)
    registry = create_investigation_tool_registry(create_repository_bundle(db_session))
    ctx = _trusted_ctx(c1.id)

    page_1 = registry.invoke(
        "get_customer_orders",
        {"customer_id": c1.id, "limit": 2, "offset": 0},
        context=ctx,
    )
    assert page_1.status == ToolStatus.SUCCESS
    assert isinstance(page_1.data, CustomerOrdersOutput)
    assert page_1.data.returned_count == 2
    assert page_1.data.has_more is True
    assert page_1.data.limit == 2
    assert page_1.data.offset == 0

    page_2 = registry.invoke(
        "get_customer_orders",
        {"customer_id": c1.id, "limit": 2, "offset": 2},
        context=ctx,
    )
    assert page_2.status == ToolStatus.SUCCESS
    assert isinstance(page_2.data, CustomerOrdersOutput)
    assert page_2.data.returned_count == 1
    assert page_2.data.has_more is False

    returned_ids = {o.order_id for o in page_1.data.orders} | {
        o.order_id for o in page_2.data.orders
    }
    assert len(returned_ids) == 3
    assert c2_o1.id not in returned_ids

    empty_res = registry.invoke(
        "get_customer_orders",
        {"customer_id": c_empty.id},
        context=_trusted_ctx(c_empty.id),
    )
    assert empty_res.status == ToolStatus.SUCCESS
    assert empty_res.data.orders == []
    assert empty_res.data.returned_count == 0
    assert empty_res.data.has_more is False

    # Pagination limit bounds
    too_low = registry.invoke(
        "get_customer_orders", {"customer_id": c1.id, "limit": 0}, context=ctx
    )
    assert too_low.status == ToolStatus.INVALID_INPUT

    too_high = registry.invoke(
        "get_customer_orders",
        {"customer_id": c1.id, "limit": MAX_ORDER_LIST_LIMIT + 1},
        context=ctx,
    )
    assert too_high.status == ToolStatus.INVALID_INPUT

    neg_offset = registry.invoke(
        "get_customer_orders", {"customer_id": c1.id, "offset": -1}, context=ctx
    )
    assert neg_offset.status == ToolStatus.INVALID_INPUT


def test_get_order_details_success(db_session: Session) -> None:
    c1, o1, *_ = _create_tool_fixtures(db_session)
    registry = create_investigation_tool_registry(create_repository_bundle(db_session))

    result = registry.invoke(
        "get_order_details",
        {"customer_id": c1.id, "order_id": o1.id},
        context=_trusted_ctx(c1.id),
    )

    assert result.status == ToolStatus.SUCCESS
    assert isinstance(result.data, OrderDetailsOutput)
    assert result.data.customer_id == c1.id
    assert result.data.order.order_id == o1.id
    assert result.data.order.is_delivered is True
    assert result.data.order.delivery_date is not None
    assert result.data.order.total_amount_minor == 2999800
    assert result.data.order.currency == "INR"
    assert len(result.data.items) == 2
    assert {item.product_name for item in result.data.items} == {
        "Mechanical Keyboard",
        "USB-C Coiled Cable",
    }
    assert len(result.data.payments) == 1
    assert result.data.payments[0].status == PaymentStatus.CAPTURED
    assert len(result.data.returns) == 1
    assert result.data.returns[0].status == ReturnStatus.RECEIVED
    assert len(result.data.tickets) == 1
    assert result.data.tickets[0].summary == "Keycap arrived cracked."
    assert not db_session.dirty


def test_investigate_customer_with_and_without_order(db_session: Session) -> None:
    c1, o1, *_ = _create_tool_fixtures(db_session)
    registry = create_investigation_tool_registry(create_repository_bundle(db_session))
    ctx = _trusted_ctx(c1.id)

    with_order = registry.invoke(
        "investigate_customer",
        {"customer_id": c1.id, "order_id": o1.id},
        context=ctx,
    )
    assert with_order.status == ToolStatus.SUCCESS
    assert isinstance(with_order.data, InvestigateCustomerOutput)
    assert with_order.data.customer.customer_id == c1.id
    assert "email" not in with_order.data.customer.model_dump()
    assert with_order.data.summary.has_target_order is True
    assert with_order.data.summary.target_order_id == o1.id
    assert with_order.data.summary.recent_orders_count == 3
    assert with_order.data.summary.ticket_history_count == 2
    assert with_order.data.summary.open_tickets_count == 1
    assert with_order.data.summary.payments_count == 1
    assert with_order.data.summary.returns_count == 1
    assert with_order.data.target_order is not None
    assert len(with_order.data.ticket_history) == 2
    assert all(
        "Secret customer two" not in t.summary for t in with_order.data.ticket_history
    )

    without_order = registry.invoke(
        "investigate_customer",
        {"customer_id": c1.id},
        context=ctx,
    )
    assert without_order.status == ToolStatus.SUCCESS
    assert isinstance(without_order.data, InvestigateCustomerOutput)
    assert without_order.data.summary.has_target_order is False
    assert without_order.data.target_order is None
    assert without_order.data.summary.recent_orders_count == 3
    assert without_order.data.summary.ticket_history_count == 2
    assert without_order.data.payments == []
    assert without_order.data.returns == []


def test_nonexistent_customer_and_order(db_session: Session) -> None:
    c1, *_ = _create_tool_fixtures(db_session)
    registry = create_investigation_tool_registry(create_repository_bundle(db_session))

    missing_customer = registry.invoke(
        "get_customer_profile",
        {"customer_id": 9999999},
        context=_trusted_ctx(9999999),
    )
    assert missing_customer.status == ToolStatus.NOT_FOUND
    assert missing_customer.data is None
    assert missing_customer.error is not None
    assert missing_customer.error.code == "resource_not_found"

    missing_order = registry.invoke(
        "get_order_details",
        {"customer_id": c1.id, "order_id": 9999999},
        context=_trusted_ctx(c1.id),
    )
    assert missing_order.status == ToolStatus.NOT_FOUND
    assert missing_order.data is None
    assert missing_order.error is not None
    assert missing_order.error.code == "resource_not_found"


def test_trusted_context_cannot_be_forged_or_bypassed(db_session: Session) -> None:
    c1, _o1, _o2, _o3, c2, c2_o1, _c_empty = _create_tool_fixtures(db_session)

    # Default registry requires trusted context
    default_registry = create_investigation_tool_registry(
        create_repository_bundle(db_session)
    )
    assert default_registry.require_trusted_context is True

    # Production FastAPI dependency also enforces trusted context
    dep_registry = get_investigation_tool_registry(
        create_repository_bundle(db_session)
    )
    assert dep_registry.require_trusted_context is True

    # 1. Missing context is rejected by default registry
    missing_ctx = default_registry.invoke(
        "get_customer_profile", {"customer_id": c1.id}
    )
    assert missing_ctx.status == ToolStatus.ACCESS_DENIED
    assert missing_ctx.error is not None
    assert missing_ctx.error.code == "access_denied"

    # 2. Direct construction cannot set is_authenticated=True
    with pytest.raises(TypeError):
        TrustedCustomerContext(
            customer_id=c1.id, auth_source="server_context", is_authenticated=True  # type: ignore[call-arg]
        )

    # 3. Direct construction without factory yields is_authenticated == False
    unverified_direct = TrustedCustomerContext(
        customer_id=c1.id, auth_source="server_context"
    )
    assert unverified_direct.is_authenticated is False
    assert (
        default_registry.invoke(
            "get_customer_profile", {"customer_id": c1.id}, context=unverified_direct
        ).status
        == ToolStatus.ACCESS_DENIED
    )

    # 4. Even forcing _is_authenticated=True without the module-private token fails
    forged_direct = TrustedCustomerContext(
        customer_id=c1.id, auth_source="server_context", _is_authenticated=True
    )
    assert forged_direct.is_authenticated is False
    assert (
        default_registry.invoke(
            "get_customer_profile", {"customer_id": c1.id}, context=forged_direct
        ).status
        == ToolStatus.ACCESS_DENIED
    )

    # 5. Unauthenticated context from factory is rejected
    unauth_factory = create_trusted_customer_context(
        c1.id, auth_source="session", authenticated=False
    )
    assert unauth_factory.is_authenticated is False
    assert (
        default_registry.invoke(
            "get_customer_profile", {"customer_id": c1.id}, context=unauth_factory
        ).status
        == ToolStatus.ACCESS_DENIED
    )

    # 6. Mismatched customer identity is rejected (agent cannot choose another customer)
    mismatched = default_registry.invoke(
        "get_order_details",
        {"customer_id": c2.id, "order_id": c2_o1.id},
        context=_trusted_ctx(c1.id),
    )
    assert mismatched.status == ToolStatus.ACCESS_DENIED
    assert mismatched.data is None

    # 7. Agent input cannot inject context fields to override identity
    injected = default_registry.invoke(
        "get_customer_profile",
        {
            "customer_id": c2.id,
            "is_authenticated": True,
            "auth_source": "server_context",
        },
        context=_trusted_ctx(c1.id),
    )
    assert injected.status == ToolStatus.INVALID_INPUT

    # 8. Cross-customer order access with matching context still hides other customer's order
    cross_order = default_registry.invoke(
        "get_order_details",
        {"customer_id": c1.id, "order_id": c2_o1.id},
        context=_trusted_ctx(c1.id),
    )
    assert cross_order.status == ToolStatus.NOT_FOUND
    assert cross_order.data is None


def test_explicit_context_free_opt_in_for_internal_tests(db_session: Session) -> None:
    c1, *_ = _create_tool_fixtures(db_session)
    opt_in_registry = create_investigation_tool_registry(
        create_repository_bundle(db_session),
        require_trusted_context=False,
    )
    assert opt_in_registry.require_trusted_context is False

    res = opt_in_registry.invoke("get_customer_profile", {"customer_id": c1.id})
    assert res.status == ToolStatus.SUCCESS
    assert res.data.customer_id == c1.id

    # Even in opt-in mode, an invalid/mismatched context is still rejected
    bad = opt_in_registry.invoke(
        "get_customer_profile",
        {"customer_id": c1.id},
        context=TrustedCustomerContext(
            customer_id=c1.id, auth_source="forged", _is_authenticated=True
        ),
    )
    assert bad.status == ToolStatus.ACCESS_DENIED


def test_invalid_arguments_and_unknown_tool_name(db_session: Session) -> None:
    registry = create_investigation_tool_registry(create_repository_bundle(db_session))
    ctx = _trusted_ctx(1)

    unknown = registry.invoke(
        "execute_sql", {"query": "SELECT * FROM customers"}, context=ctx
    )
    assert unknown.status == ToolStatus.INVALID_INPUT
    assert unknown.error is not None
    assert unknown.error.code == "unknown_tool"

    bad_id = registry.invoke(
        "get_customer_profile", {"customer_id": 0}, context=ctx
    )
    assert bad_id.status == ToolStatus.INVALID_INPUT

    bool_id = registry.invoke(
        "get_customer_profile", {"customer_id": True}, context=ctx
    )
    assert bool_id.status == ToolStatus.INVALID_INPUT

    extra_field = registry.invoke(
        "get_customer_profile",
        {"customer_id": 1, "unexpected": "payload"},
        context=ctx,
    )
    assert extra_field.status == ToolStatus.INVALID_INPUT

    non_mapping = registry.invoke(
        "get_customer_profile", ["not", "a", "dict"], context=ctx  # type: ignore[arg-type]
    )
    assert non_mapping.status == ToolStatus.INVALID_INPUT


def test_output_serialization_and_read_only_ticket_investigation(
    db_session: Session,
) -> None:
    c1, o1, *_ = _create_tool_fixtures(db_session)
    registry = create_investigation_tool_registry(create_repository_bundle(db_session))

    executed_statements: list[str] = []

    def record_sql(conn, cursor, statement, parameters, context, executemany):
        executed_statements.append(statement.strip().upper())

    event.listen(engine, "before_cursor_execute", record_sql)
    try:
        result = registry.invoke(
            "investigate_customer",
            {"customer_id": c1.id, "order_id": o1.id},
            context=_trusted_ctx(c1.id),
        )
    finally:
        event.remove(engine, "before_cursor_execute", record_sql)

    assert result.status == ToolStatus.SUCCESS
    assert executed_statements
    assert all(stmt.startswith("SELECT") for stmt in executed_statements)

    payload = result.model_dump(mode="json")
    serialized = json.dumps(payload)
    assert isinstance(serialized, str)
    assert payload["status"] == "success"
    assert payload["tool_name"] == "investigate_customer"
    assert payload["data"]["customer"]["customer_id"] == c1.id
    assert "email" not in payload["data"]["customer"]
    assert not db_session.dirty
    assert not db_session.new
    assert not db_session.deleted


def test_internal_error_does_not_leak_sensitive_details() -> None:
    mock_investigation = MagicMock(spec=InvestigationService)
    mock_investigation.get_customer_order_history.side_effect = RuntimeError(
        "FATAL: password authentication failed for postgresql://admin:super_secret@db:5432/resolveai"
    )
    mock_tickets = MagicMock(spec=TicketLifecycleService)

    toolset = InvestigationToolset(mock_investigation, mock_tickets)
    registry = ToolRegistry(require_trusted_context=False)
    register_investigation_tools(registry, toolset)

    result = registry.invoke("get_customer_profile", {"customer_id": 1})
    assert result.status == ToolStatus.INTERNAL_ERROR
    assert result.data is None
    assert result.error is not None
    assert result.error.code == "internal_error"
    assert "super_secret" not in result.error.message
    assert "postgresql://" not in result.error.message
    assert "RuntimeError" not in result.error.message

    mock_investigation.get_customer_order_history.side_effect = DatabaseOperationError(
        "Internal DB failure"
    )
    db_err_result = registry.invoke("get_customer_profile", {"customer_id": 1})
    assert db_err_result.status == ToolStatus.INTERNAL_ERROR
    assert db_err_result.error is not None
    assert db_err_result.error.code == "internal_error"
