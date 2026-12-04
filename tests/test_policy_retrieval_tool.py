from __future__ import annotations

from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock

import pytest
from sqlalchemy import event
from sqlalchemy.orm import Session

from app.db.models import (
    Customer,
    PolicyCategory,
    PolicyChunk,
    PolicyDocument,
    PolicyStatus,
)
from app.db.session import SessionLocal, engine
from app.policies import EmbeddingProviderError, FakeEmbeddingProvider
from app.schemas import PolicyRetrievalStatus
from app.services import (
    PolicyEmbeddingService,
    PolicyIngestionService,
    PolicyRetrievalService,
    create_repository_bundle,
)
from app.tools import (
    InvestigationToolset,
    MAX_POLICY_EVIDENCE_COUNT,
    MAX_POLICY_QUERY_LENGTH,
    PolicyToolset,
    RetrievePolicyEvidenceOutput,
    ToolRegistry,
    ToolStatus,
    create_policy_tool_registry,
    create_trusted_customer_context,
    register_investigation_tools,
    register_policy_tools,
)
from app.services.investigation_service import InvestigationService
from app.services.ticket_service import TicketLifecycleService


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
    """Deterministic fake embedding provider aligning queries with policy topics."""

    _TOPICS = ("eligibility", "refund", "damaged", "cancellation", "warranty")

    def _embed_one(self, text_val: str) -> list[float]:
        lower = text_val.lower()
        vec = [0.0] * self.dimension
        matched = False
        for idx, topic in enumerate(self._TOPICS):
            if topic in lower:
                vec[idx] = float(lower.count(topic))
                matched = True
        if "unrelated" in lower:
            vec[11] = 1.0
        elif not matched:
            vec[10] = 1.0
        norm = sum(x * x for x in vec) ** 0.5
        return [x / norm for x in vec]


class _FailingProvider(FakeEmbeddingProvider):
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        raise EmbeddingProviderError("Simulated provider outage.")


def test_retrieve_policy_evidence_success_and_citations(
    db_session: Session,
) -> None:
    provider = _SectionTopicProvider(model_name="tool-fake-v1", dimension=768)
    PolicyIngestionService(db_session).ingest_directory("data/policies")
    PolicyEmbeddingService(db_session, provider).embed_chunks()

    registry = create_policy_tool_registry(db_session, provider)
    assert registry.require_trusted_context is True

    meta = registry.list_tools()
    assert len(meta) == 1
    assert meta[0].name == "retrieve_policy_evidence"
    assert meta[0].read_only is True
    assert meta[0].requires_customer_context is False

    eval_time = datetime(2026, 6, 1, tzinfo=UTC)
    executed_statements: list[str] = []

    def record_sql(conn, cursor, statement, parameters, context, executemany):
        executed_statements.append(statement.strip().upper())

    event.listen(engine, "before_cursor_execute", record_sql)
    try:
        result = registry.invoke(
            "retrieve_policy_evidence",
            {
                "query": "damaged refund eligibility",
                "max_evidence_count": 3,
                "effective_at": eval_time.isoformat(),
            },
        )
    finally:
        event.remove(engine, "before_cursor_execute", record_sql)

    assert result.status == ToolStatus.SUCCESS
    assert result.error is None
    assert isinstance(result.data, RetrievePolicyEvidenceOutput)
    assert result.data.retrieval_status == PolicyRetrievalStatus.EVIDENCE_FOUND
    assert 1 <= result.data.total_evidence_count <= 3
    assert result.data.total_evidence_count == len(result.data.evidence)

    for ev in result.data.evidence:
        chunk = db_session.get(PolicyChunk, ev.chunk_id)
        assert chunk is not None
        assert ev.content == chunk.content
        assert ev.chunk_index == chunk.chunk_index
        assert ev.document_id == chunk.document_id
        assert ev.status == PolicyStatus.PUBLISHED
        assert ev.source_path.startswith("data/policies/")
        assert ev.section
        assert ev.policy_id
        assert ev.title
        assert ev.version
        assert ev.effective_from is not None

    assert executed_statements
    assert all(
        not stmt.startswith(("INSERT", "UPDATE", "DELETE"))
        for stmt in executed_statements
    )
    assert not db_session.dirty
    assert not db_session.new
    assert not db_session.deleted


def test_retrieve_policy_evidence_no_relevant_evidence(
    db_session: Session,
) -> None:
    provider = _SectionTopicProvider(model_name="tool-fake-v1", dimension=768)
    PolicyIngestionService(db_session).ingest_directory("data/policies")
    PolicyEmbeddingService(db_session, provider).embed_chunks()

    registry = create_policy_tool_registry(db_session, provider)
    result = registry.invoke(
        "retrieve_policy_evidence",
        {
            "query": "unrelated topic query",
            "policy_id": "POL-NONEXISTENT-999",
        },
    )

    assert result.status == ToolStatus.SUCCESS
    assert isinstance(result.data, RetrievePolicyEvidenceOutput)
    assert result.data.retrieval_status == PolicyRetrievalStatus.NO_RELEVANT_EVIDENCE
    assert result.data.evidence == []
    assert result.data.total_evidence_count == 0


def test_retrieve_policy_evidence_unavailable_does_not_fabricate(
    db_session: Session,
) -> None:
    failing_provider = _FailingProvider(model_name="tool-fake-v1", dimension=768)
    registry = create_policy_tool_registry(db_session, failing_provider)

    result = registry.invoke(
        "retrieve_policy_evidence",
        {"query": "refund policy"},
    )

    # Must NOT turn retrieval failure into ToolStatus.SUCCESS
    assert result.status == ToolStatus.INTERNAL_ERROR
    assert result.error is not None
    assert result.error.code == "retrieval_unavailable"
    assert isinstance(result.data, RetrievePolicyEvidenceOutput)
    assert result.data.retrieval_status == PolicyRetrievalStatus.RETRIEVAL_UNAVAILABLE
    assert result.data.evidence == []
    assert result.data.total_evidence_count == 0


def test_published_and_effective_filtering_excludes_drafts(
    db_session: Session,
) -> None:
    provider = _SectionTopicProvider(model_name="tool-fake-v1", dimension=768)
    now = datetime(2026, 6, 1, tzinfo=UTC)

    draft_doc = PolicyDocument(
        policy_id="POL-DRAFT-1",
        title="Draft Refund Secret Policy",
        category=PolicyCategory.REFUND,
        version="1.0.0",
        source_path="data/policies/draft.md",
        content="Draft refund rule that must never be exposed.",
        content_hash="a" * 64,
        status=PolicyStatus.DRAFT,
        effective_from=now - timedelta(days=10),
    )
    future_doc = PolicyDocument(
        policy_id="POL-FUTURE-1",
        title="Future Refund Policy",
        category=PolicyCategory.REFUND,
        version="1.0.0",
        source_path="data/policies/future.md",
        content="Future refund rule not yet effective.",
        content_hash="b" * 64,
        status=PolicyStatus.PUBLISHED,
        effective_from=now + timedelta(days=30),
    )
    published_doc = PolicyDocument(
        policy_id="POL-PUB-1",
        title="Active Refund Policy",
        category=PolicyCategory.REFUND,
        version="1.0.0",
        source_path="data/policies/active.md",
        content="Published refund rule currently effective.",
        content_hash="c" * 64,
        status=PolicyStatus.PUBLISHED,
        effective_from=now - timedelta(days=10),
    )
    db_session.add_all([draft_doc, future_doc, published_doc])
    db_session.flush()

    draft_chunk = PolicyChunk(
        document_id=draft_doc.id,
        chunk_index=0,
        content="Draft refund rule that must never be exposed.",
        metadata_json={"section": "Draft Section"},
        embedding=provider.embed_texts(["Draft refund rule that must never be exposed."])[0],
        embedding_model=provider.model_name,
    )
    future_chunk = PolicyChunk(
        document_id=future_doc.id,
        chunk_index=0,
        content="Future refund rule not yet effective.",
        metadata_json={"section": "Future Section"},
        embedding=provider.embed_texts(["Future refund rule not yet effective."])[0],
        embedding_model=provider.model_name,
    )
    pub_chunk = PolicyChunk(
        document_id=published_doc.id,
        chunk_index=0,
        content="Published refund rule currently effective.",
        metadata_json={"section": "Active Section"},
        embedding=provider.embed_texts(["Published refund rule currently effective."])[0],
        embedding_model=provider.model_name,
    )
    db_session.add_all([draft_chunk, future_chunk, pub_chunk])
    db_session.flush()

    registry = create_policy_tool_registry(db_session, provider)
    res = registry.invoke(
        "retrieve_policy_evidence",
        {
            "query": "refund rule",
            "category": "refund",
            "effective_at": now.isoformat(),
        },
    )

    assert res.status == ToolStatus.SUCCESS
    assert res.data is not None
    returned_policy_ids = {ev.policy_id for ev in res.data.evidence}
    assert "POL-DRAFT-1" not in returned_policy_ids
    assert "POL-FUTURE-1" not in returned_policy_ids
    assert "POL-PUB-1" in returned_policy_ids


def test_input_validation_and_filter_bounds(db_session: Session) -> None:
    provider = _SectionTopicProvider(model_name="tool-fake-v1", dimension=768)
    registry = create_policy_tool_registry(db_session, provider)

    # Empty / whitespace query
    assert (
        registry.invoke("retrieve_policy_evidence", {"query": ""}).status
        == ToolStatus.INVALID_INPUT
    )
    assert (
        registry.invoke("retrieve_policy_evidence", {"query": "   "}).status
        == ToolStatus.INVALID_INPUT
    )
    assert (
        registry.invoke(
            "retrieve_policy_evidence", {"query": "a" * (MAX_POLICY_QUERY_LENGTH + 1)}
        ).status
        == ToolStatus.INVALID_INPUT
    )

    # Invalid category and policy filters
    assert (
        registry.invoke(
            "retrieve_policy_evidence", {"query": "refund", "category": "invalid_cat"}
        ).status
        == ToolStatus.INVALID_INPUT
    )
    assert (
        registry.invoke(
            "retrieve_policy_evidence", {"query": "refund", "policy_id": "bad id!"}
        ).status
        == ToolStatus.INVALID_INPUT
    )
    assert (
        registry.invoke(
            "retrieve_policy_evidence", {"query": "refund", "version": "v1"}
        ).status
        == ToolStatus.INVALID_INPUT
    )

    # Unexpected / disallowed fields (e.g. include_historical or SQL filters)
    assert (
        registry.invoke(
            "retrieve_policy_evidence",
            {"query": "refund", "include_historical": True},
        ).status
        == ToolStatus.INVALID_INPUT
    )

    # max_evidence_count bounds
    assert (
        registry.invoke(
            "retrieve_policy_evidence", {"query": "refund", "max_evidence_count": 0}
        ).status
        == ToolStatus.INVALID_INPUT
    )
    assert (
        registry.invoke(
            "retrieve_policy_evidence",
            {"query": "refund", "max_evidence_count": MAX_POLICY_EVIDENCE_COUNT + 1},
        ).status
        == ToolStatus.INVALID_INPUT
    )
    assert (
        registry.invoke(
            "retrieve_policy_evidence", {"query": "refund", "max_evidence_count": True}
        ).status
        == ToolStatus.INVALID_INPUT
    )


def test_per_tool_context_requirements_preserve_customer_security(
    db_session: Session,
) -> None:
    customer = Customer(name="Policy Co-Reg User", email="policy.coreg@example.com")
    db_session.add(customer)
    db_session.flush()

    provider = _SectionTopicProvider(model_name="tool-fake-v1", dimension=768)
    repositories = create_repository_bundle(db_session)

    # Combined secure registry (require_trusted_context=True by default)
    registry = ToolRegistry()
    register_investigation_tools(
        registry,
        InvestigationToolset(
            InvestigationService(repositories),
            TicketLifecycleService(repositories),
        ),
    )
    register_policy_tools(
        registry,
        PolicyToolset(PolicyRetrievalService(db_session, provider)),
    )

    # Customer investigation tools STILL require trusted customer context
    cust_no_ctx = registry.invoke(
        "get_customer_profile", {"customer_id": customer.id}
    )
    assert cust_no_ctx.status == ToolStatus.ACCESS_DENIED

    # With trusted context, customer investigation tool succeeds
    cust_with_ctx = registry.invoke(
        "get_customer_profile",
        {"customer_id": customer.id},
        context=create_trusted_customer_context(
            customer.id, auth_source="session", authenticated=True
        ),
    )
    assert cust_with_ctx.status == ToolStatus.SUCCESS

    # Policy retrieval runs without customer context
    policy_no_ctx = registry.invoke(
        "retrieve_policy_evidence", {"query": "refund"}
    )
    assert policy_no_ctx.status == ToolStatus.SUCCESS

    # Invalid/unauthenticated context is still rejected if supplied
    unauth_ctx = create_trusted_customer_context(
        customer.id, auth_source="session", authenticated=False
    )
    policy_bad_ctx = registry.invoke(
        "retrieve_policy_evidence", {"query": "refund"}, context=unauth_ctx
    )
    assert policy_bad_ctx.status == ToolStatus.ACCESS_DENIED


def test_internal_unexpected_error_is_safe() -> None:
    mock_service = MagicMock(spec=PolicyRetrievalService)
    mock_service.retrieve_policy_evidence.side_effect = RuntimeError(
        "postgresql://admin:secret@db/resolveai"
    )
    registry = ToolRegistry()
    register_policy_tools(registry, PolicyToolset(mock_service))

    result = registry.invoke("retrieve_policy_evidence", {"query": "refund"})
    assert result.status == ToolStatus.INTERNAL_ERROR
    assert result.error is not None
    assert result.error.code == "internal_error"
    assert "secret" not in result.error.message
    assert "postgresql://" not in result.error.message
