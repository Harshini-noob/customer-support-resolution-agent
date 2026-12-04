"""Optional live verification script for InvestigationAgent with local Ollama (qwen2.5:3b).

Creates isolated synthetic test records inside a rolled-back transaction so
no database state is modified and no real customer records are accessed.

Run manually with:
    .\\venv\\Scripts\\python.exe scripts/verify_investigation_agent.py
"""

from __future__ import annotations

import asyncio
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agents import (
    InvestigationAgent,
    InvestigationAgentConfig,
    InvestigationAgentRequest,
)
from app.db.models import (
    Customer,
    Order,
    OrderItem,
    OrderStatus,
    Payment,
    PaymentStatus,
)
from app.db.session import SessionLocal, engine
from app.llm import create_llm_provider
from app.services import create_repository_bundle
from app.tools import create_investigation_tool_registry, create_trusted_customer_context


async def main() -> int:
    connection = engine.connect()
    transaction = connection.begin()
    session = SessionLocal(bind=connection, join_transaction_mode="create_savepoint")
    try:
        now = datetime.now(UTC)
        customer = Customer(
            name="Synthetic Verify User",
            email="synthetic.verify@example.com",
        )
        order = Order(
            customer=customer,
            status=OrderStatus.DELIVERED,
            currency="INR",
            total_amount_minor=249900,
            delivered_at=now - timedelta(days=4),
        )
        item = OrderItem(
            order=order,
            product_id="SKU-SYN-001",
            product_name="Wireless Headset",
            quantity=1,
            unit_price_minor=249900,
        )
        payment = Payment(
            order=order,
            provider_reference="pay_syn_001",
            status=PaymentStatus.CAPTURED,
            amount_minor=249900,
            currency="INR",
        )
        session.add_all([customer, order, item, payment])
        session.flush()

        llm = create_llm_provider()
        registry = create_investigation_tool_registry(
            create_repository_bundle(session)
        )
        agent = InvestigationAgent(
            llm,
            registry,
            config=InvestigationAgentConfig(max_rounds=4, max_tool_calls=6),
        )
        context = create_trusted_customer_context(
            customer.id,
            auth_source="synthetic_verification",
            authenticated=True,
        )

        prompt = f"Can you check the status and items of my order #{order.id}?"
        print(f"Customer Request: {prompt}")
        result = await agent.run(
            InvestigationAgentRequest(customer_request=prompt),
            context=context,
        )

        print(f"Agent Status: {result.status.value}")
        print(f"Tools Invoked: {result.tools_invoked}")
        for audit in result.evidence_references:
            print(
                f"  [Round {audit.round_number}] {audit.tool_name} -> "
                f"{audit.status.value} ({audit.summary})"
            )
        print(f"Verified Facts: {result.verified_facts}")
        print(f"Customer-Facing Response: {result.customer_facing_response}")
        return 0
    finally:
        session.close()
        transaction.rollback()
        connection.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
