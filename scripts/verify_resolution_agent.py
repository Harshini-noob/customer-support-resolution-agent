"""Optional live verification script for ResolutionAgent with local Ollama (qwen2.5:3b).

Uses rolled-back synthetic customer/order data and seeded policies so no
persistent database mutations occur.

Run manually with:
    .\\venv\\Scripts\\python.exe scripts/verify_resolution_agent.py
"""

from __future__ import annotations

import asyncio
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agents import (
    AgentStatus,
    InvestigationAgentResult,
    PolicyAgent,
    PolicyAgentRequest,
    ResolutionAgent,
    ResolutionAgentRequest,
    ToolInvocationAudit,
)
from app.db.models import (
    Customer,
    Order,
    OrderItem,
    OrderStatus,
    Payment,
    PaymentStatus,
    PolicyCategory,
)
from app.db.session import SessionLocal, engine
from app.llm import create_llm_provider
from app.policies import OllamaEmbeddingProvider
from app.schemas import RefundItemRequest
from app.services import (
    PolicyEmbeddingService,
    PolicyIngestionService,
    RefundCalculationService,
    ReturnEligibilityService,
    create_repository_bundle,
)
from app.tools import (
    ToolStatus,
    create_policy_tool_registry,
    create_trusted_customer_context,
)


async def main() -> int:
    connection = engine.connect()
    transaction = connection.begin()
    session = SessionLocal(bind=connection, join_transaction_mode="create_savepoint")
    try:
        now = datetime.now(UTC)
        customer = Customer(name="Res Verify User", email="res.verify@example.com")
        order = Order(
            customer=customer,
            status=OrderStatus.DELIVERED,
            currency="INR",
            total_amount_minor=249900,
            delivered_at=now - timedelta(days=5),
        )
        item = OrderItem(
            order=order,
            product_id="SKU-RES-SYN-1",
            product_name="Wireless Headset",
            quantity=1,
            unit_price_minor=249900,
        )
        payment = Payment(
            order=order,
            provider_reference="pay_res_syn_1",
            status=PaymentStatus.CAPTURED,
            amount_minor=249900,
            currency="INR",
        )
        session.add_all([customer, order, item, payment])
        session.flush()

        PolicyIngestionService(session).ingest_directory("data/policies")
        embed_provider = OllamaEmbeddingProvider()
        PolicyEmbeddingService(session, embed_provider).embed_chunks()

        prompt = f"I want a refund for my delivered order #{order.id}."
        inv_result = InvestigationAgentResult(
            customer_id=customer.id,
            original_request=prompt,
            status=AgentStatus.COMPLETED,
            investigation_summary="Verified delivered order within 5 days.",
            verified_facts=[
                f"Order #{order.id}: status=delivered, delivered_at={order.delivered_at.isoformat()} (delivered 5 calendar days ago), total_minor=249900 INR.",
                f"Order #{order.id} has 1 item (Wireless Headset) and 1 captured payment.",
            ],
            tools_invoked=["get_order_details"],
            evidence_references=[
                ToolInvocationAudit(
                    round_number=1,
                    tool_name="get_order_details",
                    arguments={"customer_id": customer.id, "order_id": order.id},
                    status=ToolStatus.SUCCESS,
                    summary="Succeeded",
                )
            ],
            customer_facing_response="Order details verified.",
        )

        llm = create_llm_provider(timeout_seconds=180.0)
        pol_registry = create_policy_tool_registry(session, embed_provider)
        pol_result = await PolicyAgent(llm, pol_registry).run(
            PolicyAgentRequest(
                customer_request=prompt,
                investigation_result=inv_result,
                requested_categories=[PolicyCategory.RETURN],
                max_evidence_per_call=2,
            )
        )

        repos = create_repository_bundle(session)
        res_agent = ResolutionAgent(
            llm,
            eligibility_service=ReturnEligibilityService(repos),
            refund_service=RefundCalculationService(repos),
        )
        res_result = await res_agent.run(
            ResolutionAgentRequest(
                customer_request=prompt,
                investigation_result=inv_result,
                policy_result=pol_result,
                order_id=order.id,
                selected_refund_items=[
                    RefundItemRequest(order_item_id=item.id, quantity=1)
                ],
            ),
            context=create_trusted_customer_context(
                customer.id, auth_source="synthetic_verify", authenticated=True
            ),
        )

        print(f"Investigation Status: {inv_result.status.value}")
        print(f"Policy Assessment Status: {pol_result.status.value}")
        print(f"Resolution Validation Status: {res_result.status.value}")
        if res_result.proposal is not None:
            print(f"Proposed Resolution Type: {res_result.proposal.resolution_type.value}")
            print(
                f"Deterministic Refund Amount: {res_result.proposal.estimated_refund_minor} "
                f"{res_result.proposal.currency}"
            )
            print(f"Supporting Citations: {len(res_result.proposal.supporting_citations)}")
        print(f"Human Review Recommended: {res_result.human_review_recommended}")
        if res_result.error:
            print(f"Error: {res_result.error.code.value} - {res_result.error.message}")
        return 0
    finally:
        session.close()
        transaction.rollback()
        connection.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
