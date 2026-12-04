"""Optional live verification script for PolicyAgent with local Ollama (qwen2.5:3b).

Ingests and embeds seeded data/policies inside a rolled-back transaction so no
permanent database changes occur.

Run manually with:
    .\\venv\\Scripts\\python.exe scripts/verify_policy_agent.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agents import PolicyAgent, PolicyAgentRequest
from app.db.models import PolicyCategory
from app.db.session import SessionLocal, engine
from app.llm import create_llm_provider
from app.policies import OllamaEmbeddingProvider
from app.services import PolicyEmbeddingService, PolicyIngestionService
from app.tools import create_policy_tool_registry


async def main() -> int:
    connection = engine.connect()
    transaction = connection.begin()
    session = SessionLocal(bind=connection, join_transaction_mode="create_savepoint")
    try:
        PolicyIngestionService(session).ingest_directory("data/policies")
        embed_provider = OllamaEmbeddingProvider()
        PolicyEmbeddingService(session, embed_provider).embed_chunks()

        registry = create_policy_tool_registry(session, embed_provider)
        llm = create_llm_provider(timeout_seconds=180.0)
        agent = PolicyAgent(llm, registry)

        request = PolicyAgentRequest(
            customer_request="My order was delivered 5 days ago and I want to return it.",
            verified_facts=[
                "Order #1001 status is delivered.",
                "Order #1001 was delivered 5 calendar days ago.",
                "No existing return request is open.",
            ],
            requested_categories=[PolicyCategory.RETURN],
            max_evidence_per_call=2,
        )

        result = await agent.run(request)
        print(f"Final Agent Status: {result.status.value}")
        for audit in result.retrieval_audits:
            print(
                f"Retrieved policy_ids={audit.evidence_policy_ids}, "
                f"chunk_ids={audit.evidence_chunk_ids}, "
                f"status={audit.retrieval_status.value}"
            )
        print(f"Assessments ({len(result.assessments)}):")
        for item in result.assessments:
            print(
                f"  - {item.policy_id}: {item.eligibility_interpretation.value} | "
                f"citations={len(item.citations)} | {item.explanation}"
            )
        print(f"Verified Citations ({len(result.supporting_citations)}):")
        for cit in result.supporting_citations:
            print(
                f"  - [{cit.policy_id} v{cit.policy_version} chunk={cit.chunk_id} "
                f"section={cit.section!r}] {cit.supporting_text[:100]!r}"
            )
        if result.error:
            print(f"Error: {result.error.code.value} - {result.error.message}")
        return 0
    finally:
        session.close()
        transaction.rollback()
        connection.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
