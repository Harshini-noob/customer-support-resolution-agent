"""Optional live verification script for SupportWorkflowService with local Ollama (qwen2.5:3b).

Uses rolled-back synthetic customer/order/policy data and a temporary SQLite
checkpoint file so no persistent business mutations occur.

Run manually with:
    .\\venv\\Scripts\\python.exe scripts/verify_workflow.py
"""

from __future__ import annotations

import asyncio
import sys
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agents import InvestigationAgent, PolicyAgent, ResolutionAgent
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
    InvestigationToolset,
    PolicyToolset,
    ToolRegistry,
    create_trusted_customer_context,
    register_investigation_tools,
    register_policy_tools,
)
from app.services.investigation_service import InvestigationService
from app.services.policy_retrieval_service import PolicyRetrievalService
from app.services.ticket_service import TicketLifecycleService
from app.workflows import (
    SupportWorkflowService,
    WorkflowStartRequest,
    open_sqlite_checkpointer,
)


async def main() -> int:
    connection = engine.connect()
    transaction = connection.begin()
    session = SessionLocal(bind=connection, join_transaction_mode="create_savepoint")
    try:
        now = datetime.now(UTC)
        customer = Customer(name="Workflow Verify User", email="wf.verify@example.com")
        order = Order(
            customer=customer,
            status=OrderStatus.DELIVERED,
            currency="INR",
            total_amount_minor=249900,
            delivered_at=now - timedelta(days=5),
        )
        item = OrderItem(
            order=order,
            product_id="SKU-WF-1",
            product_name="Wireless Headset",
            quantity=1,
            unit_price_minor=249900,
        )
        payment = Payment(
            order=order,
            provider_reference="pay_wf_syn_1",
            status=PaymentStatus.CAPTURED,
            amount_minor=249900,
            currency="INR",
        )
        session.add_all([customer, order, item, payment])
        session.flush()

        PolicyIngestionService(session).ingest_directory("data/policies")
        embed_provider = OllamaEmbeddingProvider()
        PolicyEmbeddingService(session, embed_provider).embed_chunks()

        repos = create_repository_bundle(session)
        registry = ToolRegistry(require_trusted_context=True)
        register_investigation_tools(
            registry,
            InvestigationToolset(
                InvestigationService(repos), TicketLifecycleService(repos)
            ),
        )
        register_policy_tools(
            registry, PolicyToolset(PolicyRetrievalService(session, embed_provider))
        )

        llm = create_llm_provider(timeout_seconds=180.0)
        inv_agent = InvestigationAgent(llm, registry)
        pol_agent = PolicyAgent(llm, registry)
        res_agent = ResolutionAgent(
            llm,
            eligibility_service=ReturnEligibilityService(repos),
            refund_service=RefundCalculationService(repos),
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "verify_checkpoints.db"
            async with open_sqlite_checkpointer(ckpt_path) as saver:
                wf_service = SupportWorkflowService(
                    investigation_agent=inv_agent,
                    policy_agent=pol_agent,
                    resolution_agent=res_agent,
                    checkpointer=saver,
                )
                ctx = create_trusted_customer_context(
                    customer.id, auth_source="synthetic_wf", authenticated=True
                )
                result = await wf_service.start_workflow(
                    WorkflowStartRequest(
                        customer_request=f"Please check order #{order.id} and help with a refund.",
                        order_id=order.id,
                        selected_refund_items=[
                            RefundItemRequest(order_item_id=item.id, quantity=1)
                        ],
                        requested_policy_categories=[PolicyCategory.RETURN],
                    ),
                    context=ctx,
                )

                print(f"Thread ID: {result.thread_id}")
                print(f"Node Sequence: {result.node_sequence}")
                print(
                    f"Investigation Status: "
                    f"{result.investigation_result.status.value if result.investigation_result else None}"
                )
                print(
                    f"Policy Status: "
                    f"{result.policy_result.status.value if result.policy_result else None}"
                )
                print(
                    f"Resolution Status: "
                    f"{result.resolution_result.status.value if result.resolution_result else None}"
                )
                print(f"Final Workflow Status: {result.workflow_status.value}")
                print(
                    f"Attempts: inv={result.investigation_attempts}, "
                    f"pol={result.policy_attempts}, res={result.resolution_attempts}"
                )
                print(f"Checkpoint DB exists: {ckpt_path.exists()}")
        return 0
    finally:
        session.close()
        transaction.rollback()
        connection.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
