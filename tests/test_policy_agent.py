from __future__ import annotations

from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError as PydanticValidationError
from sqlalchemy import event
from sqlalchemy.orm import Session

from app.agents import (
    POLICY_AGENT_TOOL_ALLOWLIST,
    PolicyAgent,
    PolicyAgentConfig,
    PolicyAgentErrorCode,
    PolicyAgentRequest,
    PolicyAgentStatus,
    PolicyEligibilityInterpretation,
)
from app.db.models import (
    PolicyCategory,
    PolicyChunk,
    PolicyDocument,
    PolicyStatus,
)
from app.db.session import SessionLocal, engine
from app.llm import (
    LLMProviderUnavailableError,
    LLMStructuredOutputError,
    StructuredOutputResult,
)
from app.policies import EmbeddingProviderError, FakeEmbeddingProvider
from app.services import (
    PaymentService,
    PolicyEmbeddingService,
    PolicyIngestionService,
    PolicyRetrievalService,
    RefundCalculationService,
    create_repository_bundle,
)
from app.tools import (
    PaymentRefundToolset,
    PolicyToolset,
    ToolRegistry,
    create_policy_tool_registry,
    register_payment_refund_tools,
    register_policy_tools,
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


class _SectionTopicProvider(FakeEmbeddingProvider):
    _TOPICS = ("eligibility", "refund", "damaged", "cancellation", "warranty", "return")

    def _embed_one(self, text_val: str) -> list[float]:
        lower = text_val.lower()
        vec = [0.0] * self.dimension
        matched = False
        for idx, topic in enumerate(self._TOPICS):
            if topic in lower:
                vec[idx] = float(lower.count(topic) + 1)
                matched = True
        if "unrelated_xyz" in lower:
            vec[11] = 1.0
        elif not matched:
            vec[10] = 1.0
        norm = sum(x * x for x in vec) ** 0.5
        return [x / norm for x in vec]


class _FailingEmbeddingProvider(FakeEmbeddingProvider):
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        raise EmbeddingProviderError("Simulated embedding outage.")


class _FakeStructuredLLM:
    def __init__(self, outcome) -> None:
        self._outcome = outcome
        self.calls = 0

    @property
    def provider_name(self) -> str:
        return "fake"

    @property
    def model_name(self) -> str:
        return "fake-model"

    async def generate(self, request):
        raise NotImplementedError

    async def generate_structured(
        self, messages, schema, *, config=None, max_retries=None
    ):
        self.calls += 1
        result = self._outcome(messages, schema) if callable(self._outcome) else self._outcome
        if isinstance(result, Exception):
            raise result
        parsed = schema.model_validate(result)
        return StructuredOutputResult(
            parsed=parsed,
            raw_content=parsed.model_dump_json(),
            model="fake-model",
            provider="fake",
            attempts=1,
        )


def _seed_two_policies(session: Session, provider: _SectionTopicProvider):
    now = datetime.now(UTC)
    ret_doc = PolicyDocument(
        policy_id="POL-SYN-RET-001",
        title="Standard Return Policy",
        category=PolicyCategory.RETURN,
        version="1.0.0",
        source_path="data/policies/return_policy.md",
        content="Items may be returned within 30 days of delivery in original condition.",
        content_hash="1" * 64,
        status=PolicyStatus.PUBLISHED,
        effective_from=now - timedelta(days=30),
    )
    ref_doc = PolicyDocument(
        policy_id="POL-SYN-REF-001",
        title="Standard Refund Policy",
        category=PolicyCategory.REFUND,
        version="2.0.0",
        source_path="data/policies/refund_policy.md",
        content="Approved returns are refunded to the original payment method within 5 days.",
        content_hash="2" * 64,
        status=PolicyStatus.PUBLISHED,
        effective_from=now - timedelta(days=30),
    )
    session.add_all([ret_doc, ref_doc])
    session.flush()

    ret_chunk = PolicyChunk(
        document_id=ret_doc.id,
        chunk_index=0,
        content="Items may be returned within 30 days of delivery in original condition.",
        metadata_json={"section": "Return Window"},
        embedding=provider.embed_texts(
            ["Items may be returned within 30 days of delivery in original condition."]
        )[0],
        embedding_model=provider.model_name,
    )
    ref_chunk = PolicyChunk(
        document_id=ref_doc.id,
        chunk_index=0,
        content="Approved returns are refunded to the original payment method within 5 days.",
        metadata_json={"section": "Refund Method"},
        embedding=provider.embed_texts(
            ["Approved returns are refunded to the original payment method within 5 days."]
        )[0],
        embedding_model=provider.model_name,
    )
    session.add_all([ret_chunk, ref_chunk])
    session.flush()
    return ret_doc, ret_chunk, ref_doc, ref_chunk


@pytest.mark.anyio
async def test_return_policy_retrieval_assessment_citations_and_read_only(
    db_session: Session,
) -> None:
    provider = _SectionTopicProvider(model_name="pol-fake-v1", dimension=768)
    ret_doc, ret_chunk, _ref_doc, _ref_chunk = _seed_two_policies(db_session, provider)

    # Register BOTH policy tool and payment/refund tools to verify allowlist isolation
    repositories = create_repository_bundle(db_session)
    registry = ToolRegistry()
    register_policy_tools(registry, PolicyToolset(PolicyRetrievalService(db_session, provider)))
    register_payment_refund_tools(
        registry,
        PaymentRefundToolset(
            PaymentService(repositories),
            RefundCalculationService(repositories),
        ),
    )

    llm = _FakeStructuredLLM(
        {
            "assessments": [
                {
                    "policy_id": ret_doc.policy_id,
                    "applicable": True,
                    "relevant_conditions": ["Within 30 days of delivery", "Original condition"],
                    "supporting_evidence": ["Delivered 5 days ago"],
                    "contradicting_evidence": [],
                    "eligibility_interpretation": "conditional",
                    "explanation": "Delivered within 30 days; original condition not yet verified.",
                    "citations": [
                        {
                            "policy_id": ret_doc.policy_id,
                            "policy_version": ret_doc.version,
                            "chunk_id": ret_chunk.id,
                            "section": "Return Window",
                            "supporting_text": "Items may be returned within 30 days of delivery in original condition.",
                        }
                    ],
                }
            ],
            "missing_information": ["Item condition confirmation"],
            "conflicting_evidence": [],
            "uncertainty_explanation": None,
            "human_review_recommended": False,
        }
    )

    agent = PolicyAgent(llm, registry)
    assert agent.allowlisted_tool_names == ["retrieve_policy_evidence"]
    assert set(agent.allowlisted_tool_names) == set(POLICY_AGENT_TOOL_ALLOWLIST)

    executed_sql: list[str] = []

    def _rec(conn, cursor, statement, parameters, context, executemany):
        executed_sql.append(statement.strip().upper())

    event.listen(engine, "before_cursor_execute", _rec)
    try:
        res = await agent.run(
            PolicyAgentRequest(
                customer_request="I want to return my order.",
                verified_facts=["Order #101 was delivered 5 days ago."],
                requested_categories=[PolicyCategory.RETURN],
            )
        )
    finally:
        event.remove(engine, "before_cursor_execute", _rec)

    assert res.status == PolicyAgentStatus.ASSESSED
    assert len(res.assessments) == 1
    assert res.assessments[0].eligibility_interpretation == PolicyEligibilityInterpretation.CONDITIONAL
    assert len(res.supporting_citations) == 1
    assert res.supporting_citations[0].policy_id == "POL-SYN-RET-001"
    assert res.supporting_citations[0].chunk_id == ret_chunk.id
    assert res.supporting_citations[0].source_path == "data/policies/return_policy.md"
    assert len(res.retrieval_audits) == 1
    assert ret_chunk.id in res.retrieval_audits[0].evidence_chunk_ids
    assert executed_sql
    assert all(not s.startswith(("INSERT", "UPDATE", "DELETE")) for s in executed_sql)
    assert not db_session.dirty
    assert not db_session.new
    assert not db_session.deleted


@pytest.mark.anyio
async def test_multiple_categories_dedup_and_retrieval_limits(
    db_session: Session,
) -> None:
    provider = _SectionTopicProvider(model_name="pol-fake-v1", dimension=768)
    ret_doc, ret_chunk, _ref_doc, _ref_chunk = _seed_two_policies(db_session, provider)
    registry = create_policy_tool_registry(db_session, provider)

    llm = _FakeStructuredLLM(
        {
            "assessments": [
                {
                    "policy_id": ret_doc.policy_id,
                    "applicable": True,
                    "relevant_conditions": ["30-day window"],
                    "supporting_evidence": ["Delivered 5 days ago"],
                    "contradicting_evidence": [],
                    "eligibility_interpretation": "eligible",
                    "explanation": "Eligible under return policy.",
                    "citations": [
                        {
                            "policy_id": ret_doc.policy_id,
                            "policy_version": ret_doc.version,
                            "chunk_id": ret_chunk.id,
                            "section": "Return Window",
                            "supporting_text": "Items may be returned within 30 days of delivery",
                        }
                    ],
                }
            ],
            "missing_information": [],
            "conflicting_evidence": [],
            "human_review_recommended": False,
        }
    )

    # Duplicate categories in requested_categories are deduplicated; max_retrieval_calls=2 caps 3rd
    agent = PolicyAgent(llm, registry, config=PolicyAgentConfig(max_retrieval_calls=2))
    res = await agent.run(
        PolicyAgentRequest(
            customer_request="I want a return and refund for my damaged item.",
            investigation_summary="Order delivered 5 days ago.",
            requested_categories=[
                PolicyCategory.RETURN,
                PolicyCategory.RETURN,  # duplicate
                PolicyCategory.REFUND,
                PolicyCategory.DAMAGED_PRODUCT,  # exceeds max_retrieval_calls=2
            ],
        )
    )

    assert res.status == PolicyAgentStatus.ASSESSED
    assert len(res.retrieval_audits) == 2
    assert [a.category for a in res.retrieval_audits] == [
        PolicyCategory.RETURN,
        PolicyCategory.REFUND,
    ]
    assert any("max_retrieval_calls=2" in m for m in res.missing_information)


@pytest.mark.anyio
async def test_citation_validation_rejects_fabricated_or_modified_citations(
    db_session: Session,
) -> None:
    provider = _SectionTopicProvider(model_name="pol-fake-v1", dimension=768)
    ret_doc, ret_chunk, _ref_doc, _ref_chunk = _seed_two_policies(db_session, provider)
    registry = create_policy_tool_registry(db_session, provider)

    # 1. Fabricated policy_id
    bad_policy_llm = _FakeStructuredLLM(
        {
            "assessments": [
                {
                    "policy_id": "POL-FAKE-999",
                    "applicable": True,
                    "eligibility_interpretation": "eligible",
                    "explanation": "Fake policy.",
                    "citations": [
                        {
                            "policy_id": "POL-FAKE-999",
                            "policy_version": ret_doc.version,
                            "chunk_id": ret_chunk.id,
                            "section": "Return Window",
                            "supporting_text": "Items may be returned within 30 days",
                        }
                    ],
                }
            ]
        }
    )
    res1 = await PolicyAgent(bad_policy_llm, registry).run(
        PolicyAgentRequest(
            customer_request="Return item",
            verified_facts=["Delivered 5 days ago"],
            requested_categories=[PolicyCategory.RETURN],
        )
    )
    assert res1.status == PolicyAgentStatus.UNDETERMINED
    assert res1.error is not None
    assert res1.error.code == PolicyAgentErrorCode.INVALID_CITATION
    assert res1.supporting_citations == []

    # 2. Fabricated chunk_id
    bad_chunk_llm = _FakeStructuredLLM(
        {
            "assessments": [
                {
                    "policy_id": ret_doc.policy_id,
                    "applicable": True,
                    "eligibility_interpretation": "eligible",
                    "explanation": "Fake chunk.",
                    "citations": [
                        {
                            "policy_id": ret_doc.policy_id,
                            "policy_version": ret_doc.version,
                            "chunk_id": 9999999,
                            "section": "Return Window",
                            "supporting_text": "Items may be returned within 30 days",
                        }
                    ],
                }
            ]
        }
    )
    res2 = await PolicyAgent(bad_chunk_llm, registry).run(
        PolicyAgentRequest(
            customer_request="Return item",
            verified_facts=["Delivered 5 days ago"],
            requested_categories=[PolicyCategory.RETURN],
        )
    )
    assert res2.status == PolicyAgentStatus.UNDETERMINED
    assert res2.error is not None
    assert res2.error.code == PolicyAgentErrorCode.INVALID_CITATION

    # 3. Modified citation text / investigation fact presented as citation
    modified_text_llm = _FakeStructuredLLM(
        {
            "assessments": [
                {
                    "policy_id": ret_doc.policy_id,
                    "applicable": True,
                    "eligibility_interpretation": "eligible",
                    "explanation": "Modified quote.",
                    "citations": [
                        {
                            "policy_id": ret_doc.policy_id,
                            "policy_version": ret_doc.version,
                            "chunk_id": ret_chunk.id,
                            "section": "Return Window",
                            "supporting_text": "Order #101 was delivered 5 days ago.",
                        }
                    ],
                }
            ]
        }
    )
    res3 = await PolicyAgent(modified_text_llm, registry).run(
        PolicyAgentRequest(
            customer_request="Return item",
            verified_facts=["Order #101 was delivered 5 days ago."],
            requested_categories=[PolicyCategory.RETURN],
        )
    )
    assert res3.status == PolicyAgentStatus.UNDETERMINED
    assert res3.error is not None
    assert res3.error.code == PolicyAgentErrorCode.INVALID_CITATION
    assert res3.supporting_citations == []


@pytest.mark.anyio
async def test_undetermined_and_conflicting_evidence_handling(
    db_session: Session,
) -> None:
    provider = _SectionTopicProvider(model_name="pol-fake-v1", dimension=768)
    ret_doc, ret_chunk, ref_doc, ref_chunk = _seed_two_policies(db_session, provider)
    registry = create_policy_tool_registry(db_session, provider)

    # 1. Undetermined when evidence is insufficient
    undet_llm = _FakeStructuredLLM(
        {
            "assessments": [
                {
                    "policy_id": ret_doc.policy_id,
                    "applicable": True,
                    "relevant_conditions": ["Delivery date required"],
                    "eligibility_interpretation": "undetermined",
                    "explanation": "Delivery date is missing from investigation facts.",
                    "citations": [
                        {
                            "policy_id": ret_doc.policy_id,
                            "policy_version": ret_doc.version,
                            "chunk_id": ret_chunk.id,
                            "section": "Return Window",
                            "supporting_text": "within 30 days of delivery",
                        }
                    ],
                }
            ],
            "missing_information": ["Order delivery date"],
            "uncertainty_explanation": "Cannot evaluate 30-day window without delivery date.",
        }
    )
    res_undet = await PolicyAgent(undet_llm, registry).run(
        PolicyAgentRequest(
            customer_request="Can I return my order?",
            verified_facts=["Customer asked for a return."],
            requested_categories=[PolicyCategory.RETURN],
        )
    )
    assert res_undet.status == PolicyAgentStatus.UNDETERMINED
    assert res_undet.human_review_recommended is True

    # 2. Conflicting evidence
    conflict_llm = _FakeStructuredLLM(
        {
            "assessments": [
                {
                    "policy_id": ret_doc.policy_id,
                    "applicable": True,
                    "eligibility_interpretation": "conditional",
                    "contradicting_evidence": ["Return policy vs Refund policy timing"],
                    "explanation": "Conflicting clauses found.",
                    "citations": [
                        {
                            "policy_id": ref_doc.policy_id,
                            "policy_version": ref_doc.version,
                            "chunk_id": ref_chunk.id,
                            "section": "Refund Method",
                            "supporting_text": "refunded to the original payment method",
                        }
                    ],
                }
            ],
            "conflicting_evidence": ["Conflicting refund conditions"],
            "human_review_recommended": True,
        }
    )
    res_conf = await PolicyAgent(conflict_llm, registry).run(
        PolicyAgentRequest(
            customer_request="Refund my order",
            verified_facts=["Delivered 2 days ago"],
            requested_categories=[PolicyCategory.REFUND],
        )
    )
    assert res_conf.status == PolicyAgentStatus.CONFLICTING_EVIDENCE
    assert res_conf.human_review_recommended is True
    assert res_conf.error is not None
    assert res_conf.error.code == PolicyAgentErrorCode.CONFLICTING_EVIDENCE


@pytest.mark.anyio
async def test_no_relevant_evidence_and_retrieval_unavailable(
    db_session: Session,
) -> None:
    provider = _SectionTopicProvider(model_name="pol-fake-v1", dimension=768)
    # No policies seeded -> NO_RELEVANT_EVIDENCE
    registry_empty = create_policy_tool_registry(db_session, provider)
    llm = _FakeStructuredLLM({})

    res_none = await PolicyAgent(llm, registry_empty).run(
        PolicyAgentRequest(
            customer_request="unrelated_xyz query",
            verified_facts=["Order #1 exists"],
        )
    )
    assert res_none.status == PolicyAgentStatus.NO_RELEVANT_EVIDENCE
    assert res_none.error is not None
    assert res_none.error.code == PolicyAgentErrorCode.NO_RELEVANT_EVIDENCE
    assert res_none.human_review_recommended is True
    assert llm.calls == 0

    # Embedding provider outage -> RETRIEVAL_UNAVAILABLE (never NO_RELEVANT_EVIDENCE)
    failing_registry = create_policy_tool_registry(
        db_session, _FailingEmbeddingProvider(model_name="pol-fake-v1", dimension=768)
    )
    res_unavail = await PolicyAgent(llm, failing_registry).run(
        PolicyAgentRequest(
            customer_request="Return policy",
            verified_facts=["Order #1 exists"],
            requested_categories=[PolicyCategory.RETURN],
        )
    )
    assert res_unavail.status == PolicyAgentStatus.RETRIEVAL_UNAVAILABLE
    assert res_unavail.error is not None
    assert res_unavail.error.code == PolicyAgentErrorCode.RETRIEVAL_UNAVAILABLE
    assert res_unavail.human_review_recommended is True
    assert llm.calls == 0


@pytest.mark.anyio
async def test_provider_unavailable_malformed_output_and_invalid_request(
    db_session: Session,
) -> None:
    provider = _SectionTopicProvider(model_name="pol-fake-v1", dimension=768)
    _seed_two_policies(db_session, provider)
    registry = create_policy_tool_registry(db_session, provider)

    # 1. Invalid request missing investigation context
    with pytest.raises(PydanticValidationError):
        PolicyAgentRequest(customer_request="Return my item")

    # 2. LLM provider unavailable
    llm_down = _FakeStructuredLLM(LLMProviderUnavailableError("Ollama offline"))
    res_down = await PolicyAgent(llm_down, registry).run(
        PolicyAgentRequest(
            customer_request="Return my item",
            verified_facts=["Delivered 2 days ago"],
            requested_categories=[PolicyCategory.RETURN],
        )
    )
    assert res_down.status == PolicyAgentStatus.FAILED
    assert res_down.error is not None
    assert res_down.error.code == PolicyAgentErrorCode.PROVIDER_UNAVAILABLE

    # 3. Malformed structured output
    llm_bad = _FakeStructuredLLM(LLMStructuredOutputError("Invalid JSON"))
    res_bad = await PolicyAgent(llm_bad, registry).run(
        PolicyAgentRequest(
            customer_request="Return my item",
            verified_facts=["Delivered 2 days ago"],
            requested_categories=[PolicyCategory.RETURN],
        )
    )
    assert res_bad.status == PolicyAgentStatus.FAILED
    assert res_bad.error is not None
    assert res_bad.error.code == PolicyAgentErrorCode.MALFORMED_STRUCTURED_OUTPUT


@pytest.mark.anyio
async def test_reasoning_guardrails_missing_delivered_at_and_age_confusion(
    db_session: Session,
) -> None:
    provider = _SectionTopicProvider(model_name="pol-fake-v1", dimension=768)
    now = datetime.now(UTC)

    # Seed a policy matching the exact wording of POL-RET-001 (without modifying data/policies)
    ret_doc = PolicyDocument(
        policy_id="POL-SYN-GUARD-001",
        title="Standard Electronics Return Policy",
        category=PolicyCategory.RETURN,
        version="1.0.0",
        source_path="data/policies/return_policy.md",
        content=(
            "Customers may request a return within 30 calendar days from the "
            "recorded UTC delivery date (Order.delivered_at). The order must have "
            "status delivered and a valid recorded delivered_at timestamp."
        ),
        content_hash="9" * 64,
        status=PolicyStatus.PUBLISHED,
        effective_from=now - timedelta(days=30),
    )
    db_session.add(ret_doc)
    db_session.flush()

    ret_chunk = PolicyChunk(
        document_id=ret_doc.id,
        chunk_index=0,
        content=ret_doc.content,
        metadata_json={"section": "Eligibility Window"},
        embedding=provider.embed_texts([ret_doc.content])[0],
        embedding_model=provider.model_name,
    )
    db_session.add(ret_chunk)
    db_session.flush()

    registry = create_policy_tool_registry(db_session, provider)
    valid_citation = {
        "policy_id": ret_doc.policy_id,
        "policy_version": ret_doc.version,
        "chunk_id": ret_chunk.id,
        "section": "Eligibility Window",
        "supporting_text": (
            "Customers may request a return within 30 calendar days from the "
            "recorded UTC delivery date (Order.delivered_at)."
        ),
    }

    # 1. Missing delivered_at in investigation facts: even if LLM assumes eligible,
    # PolicyAgent must downgrade to UNDETERMINED.
    llm_assumed_eligible = _FakeStructuredLLM(
        {
            "assessments": [
                {
                    "policy_id": ret_doc.policy_id,
                    "applicable": True,
                    "relevant_conditions": ["Order status is delivered"],
                    "supporting_evidence": ["Order status is delivered"],
                    "eligibility_interpretation": "eligible",
                    "explanation": "Order status is delivered so return is eligible.",
                    "citations": [valid_citation],
                }
            ]
        }
    )
    res_missing_ts = await PolicyAgent(llm_assumed_eligible, registry).run(
        PolicyAgentRequest(
            customer_request="I want to return my order.",
            verified_facts=["Order #101 has status=delivered."],
            requested_categories=[PolicyCategory.RETURN],
        )
    )
    assert res_missing_ts.status == PolicyAgentStatus.UNDETERMINED
    assert res_missing_ts.human_review_recommended is True
    assert res_missing_ts.assessments[0].eligibility_interpretation == PolicyEligibilityInterpretation.UNDETERMINED
    assert any("delivered_at" in m for m in res_missing_ts.missing_information)

    # 2. LLM confuses return request age with order delivery age
    llm_age_confused = _FakeStructuredLLM(
        {
            "assessments": [
                {
                    "policy_id": ret_doc.policy_id,
                    "applicable": True,
                    "eligibility_interpretation": "eligible",
                    "explanation": "The return request is 5 days old, which is within 30 days.",
                    "citations": [valid_citation],
                }
            ]
        }
    )
    res_age_confused = await PolicyAgent(llm_age_confused, registry).run(
        PolicyAgentRequest(
            customer_request="I want to return my order.",
            verified_facts=[
                "Order #101 has status=delivered.",
                "Order #101 delivered_at=2026-11-29T10:00:00Z (delivered 5 calendar days ago).",
            ],
            requested_categories=[PolicyCategory.RETURN],
        )
    )
    assert res_age_confused.status == PolicyAgentStatus.UNDETERMINED
    assert res_age_confused.human_review_recommended is True
    assert res_age_confused.uncertainty_explanation is not None
    assert "return request" in res_age_confused.uncertainty_explanation.lower()

    # 3. LLM introduces unstated condition ("as long as the order status remains delivered")
    llm_unstated = _FakeStructuredLLM(
        {
            "assessments": [
                {
                    "policy_id": ret_doc.policy_id,
                    "applicable": True,
                    "eligibility_interpretation": "eligible",
                    "explanation": "Eligibility is valid as long as the order status remains delivered.",
                    "citations": [valid_citation],
                }
            ]
        }
    )
    res_unstated = await PolicyAgent(llm_unstated, registry).run(
        PolicyAgentRequest(
            customer_request="I want to return my order.",
            verified_facts=[
                "Order #101 has status=delivered.",
                "Order #101 delivered_at=2026-11-29T10:00:00Z (delivered 5 calendar days ago).",
            ],
            requested_categories=[PolicyCategory.RETURN],
        )
    )
    assert res_unstated.status == PolicyAgentStatus.UNDETERMINED
    assert res_unstated.human_review_recommended is True
    assert res_unstated.uncertainty_explanation is not None
    assert "unstated condition" in res_unstated.uncertainty_explanation.lower()
