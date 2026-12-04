from collections.abc import Generator
from pathlib import Path
from unittest.mock import patch

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import PolicyChunk, PolicyDocument, PolicyStatus
from app.db.session import SessionLocal, engine
from app.policies import (
    ChunkConfig,
    chunk_policy_document,
    estimate_token_count,
    extract_policy_document,
)
from app.repositories import PolicyRepository
from app.services import (
    BusinessRuleViolationError,
    PolicyIngestionService,
    ValidationError,
)


@pytest.fixture()
def db_session() -> Generator[Session, None, None]:
    """Provide a transactional session that rolls back all test changes."""
    connection = engine.connect()
    transaction = connection.begin()
    session = SessionLocal(bind=connection, join_transaction_mode="create_savepoint")
    try:
        yield session
    finally:
        session.close()
        transaction.rollback()
        connection.close()


def test_extract_valid_markdown_and_reject_invalid_inputs(tmp_path: Path) -> None:
    extracted = extract_policy_document("data/policies/return_policy.md")
    assert extracted.metadata.policy_id == "POL-RET-001"
    assert extracted.metadata.version == "1.0.0"
    assert extracted.metadata.status == PolicyStatus.PUBLISHED
    assert "## 1. Eligibility Window" in extracted.body
    assert len(extracted.content_hash) == 64

    # Missing file
    with pytest.raises(ValidationError):
        extract_policy_document(tmp_path / "does_not_exist.md")

    # Empty file
    empty_file = tmp_path / "empty.md"
    empty_file.write_text("   \n", encoding="utf-8")
    with pytest.raises(ValidationError):
        extract_policy_document(empty_file)

    # Missing frontmatter
    no_fm = tmp_path / "no_fm.md"
    no_fm.write_text("# Just Markdown\n\nBody text.", encoding="utf-8")
    with pytest.raises(ValidationError):
        extract_policy_document(no_fm)

    # Invalid metadata (bad version & missing category)
    bad_meta = tmp_path / "bad_meta.md"
    bad_meta.write_text(
        "---\npolicy_id: POL-BAD\ntitle: Bad\nversion: v1\n---\n\nBody.",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        extract_policy_document(bad_meta)


def test_structure_aware_chunking_determinism_overlap_and_metadata(
    tmp_path: Path,
) -> None:
    doc_path = tmp_path / "sample_policy.md"
    doc_path.write_text(
        "---\n"
        "policy_id: POL-CHK-001\n"
        "title: Sample Chunk Policy\n"
        "category: return\n"
        "version: 1.0.0\n"
        "status: draft\n"
        "effective_from: 2026-01-01T00:00:00Z\n"
        "---\n\n"
        "# Main Policy\n\n"
        "## Section Alpha\n\n"
        "First sentence in section alpha explains eligibility. "
        "Second sentence in section alpha explains delivery dates. "
        "Third sentence in section alpha explains inspection rules. "
        "Fourth sentence in section alpha explains approval.\n\n"
        "## Section Beta\n\n"
        "Short paragraph in section beta.\n",
        encoding="utf-8",
    )

    extracted = extract_policy_document(doc_path)
    cfg = ChunkConfig(max_tokens=28, overlap_tokens=8)
    chunks_a = chunk_policy_document(extracted, config=cfg)
    chunks_b = chunk_policy_document(extracted, config=cfg)

    # Deterministic output
    assert chunks_a == chunks_b
    assert len(chunks_a) >= 3

    # Ordering, non-empty, token count, and section metadata
    for idx, chunk in enumerate(chunks_a):
        assert chunk.chunk_index == idx
        assert chunk.content.strip()
        assert chunk.token_count == estimate_token_count(chunk.content)
        assert chunk.token_count > 0
        assert chunk.metadata_json["policy_id"] == "POL-CHK-001"
        assert chunk.metadata_json["version"] == "1.0.0"
        assert chunk.metadata_json["category"] == "return"
        assert chunk.metadata_json["section"] in {"Section Alpha", "Section Beta"}
        assert chunk.metadata_json["token_count_method"] == "estimated_word_punct"


def test_ingest_directory_and_repeated_idempotent_ingestion(
    db_session: Session, tmp_path: Path
) -> None:
    # Copy data/policies into tmp_path with isolated policy_id prefixes
    for src in sorted(Path("data/policies").glob("*.md")):
        text = src.read_text(encoding="utf-8").replace("POL-", "POL-ISO-")
        (tmp_path / src.name).write_text(text, encoding="utf-8")

    service = PolicyIngestionService(db_session)
    first_results = service.ingest_directory(tmp_path)
    assert len(first_results) == 5
    assert all(r.action == "created" for r in first_results)
    assert all(r.chunks_created >= 1 for r in first_results)

    chunk_count_after_first = db_session.scalar(select(func.count(PolicyChunk.id)))

    # Repeated ingestion produces zero new documents or chunks
    second_results = service.ingest_directory(tmp_path)
    assert len(second_results) == 5
    assert all(r.action == "unchanged" for r in second_results)
    assert all(r.chunks_created == 0 for r in second_results)
    assert (
        db_session.scalar(select(func.count(PolicyChunk.id)))
        == chunk_count_after_first
    )


def test_draft_reingestion_published_protection_multiple_versions_and_rollback(
    db_session: Session, tmp_path: Path
) -> None:
    service = PolicyIngestionService(db_session)
    repo = PolicyRepository(db_session)

    # 1. Draft ingestion & changed draft replacement
    draft_path = tmp_path / "draft_pol.md"
    draft_path.write_text(
        "---\n"
        "policy_id: POL-ING-TEST\n"
        "title: Ingestion Test Policy\n"
        "category: refund\n"
        "version: 1.0.0\n"
        "status: draft\n"
        "effective_from: 2026-01-01T00:00:00Z\n"
        "---\n\n"
        "## Rules\n\nInitial draft text.\n",
        encoding="utf-8",
    )
    res_1 = service.ingest_file(draft_path)
    assert res_1.action == "created"

    draft_path.write_text(
        "---\n"
        "policy_id: POL-ING-TEST\n"
        "title: Ingestion Test Policy Updated\n"
        "category: refund\n"
        "version: 1.0.0\n"
        "status: draft\n"
        "effective_from: 2026-01-01T00:00:00Z\n"
        "---\n\n"
        "## Rules\n\nUpdated draft text with more details.\n",
        encoding="utf-8",
    )
    res_2 = service.ingest_file(draft_path)
    assert res_2.action == "draft_replaced"
    chunks = repo.get_chunks_for_document(res_2.document_id)
    assert len(chunks) == 1
    assert "Updated draft text" in chunks[0].content

    # 2. Failed draft replacement rolls back without leaving deleted/partial chunks
    draft_path.write_text(
        "---\n"
        "policy_id: POL-ING-TEST\n"
        "title: Ingestion Test Policy Broken\n"
        "category: refund\n"
        "version: 1.0.0\n"
        "status: draft\n"
        "effective_from: 2026-01-01T00:00:00Z\n"
        "---\n\n"
        "## Rules\n\nTrigger failure.\n",
        encoding="utf-8",
    )
    with patch.object(
        PolicyRepository, "add_chunks", side_effect=RuntimeError("boom")
    ):
        with pytest.raises(RuntimeError):
            service.ingest_file(draft_path)

    # Previous draft chunk must still be intact after rollback
    intact_chunks = repo.get_chunks_for_document(res_2.document_id)
    assert len(intact_chunks) == 1
    assert "Updated draft text" in intact_chunks[0].content

    # 3. Published version rejects changed content, while new version succeeds
    pub_path = tmp_path / "pub_pol.md"
    pub_path.write_text(
        "---\n"
        "policy_id: POL-PUB-TEST\n"
        "title: Published Test\n"
        "category: warranty\n"
        "version: 1.0.0\n"
        "status: published\n"
        "effective_from: 2026-01-01T00:00:00Z\n"
        "---\n\n"
        "## Coverage\n\nOriginal published text.\n",
        encoding="utf-8",
    )
    service.ingest_file(pub_path)

    pub_path.write_text(
        "---\n"
        "policy_id: POL-PUB-TEST\n"
        "title: Published Test\n"
        "category: warranty\n"
        "version: 1.0.0\n"
        "status: published\n"
        "effective_from: 2026-01-01T00:00:00Z\n"
        "---\n\n"
        "## Coverage\n\nMutated published text.\n",
        encoding="utf-8",
    )
    with pytest.raises(BusinessRuleViolationError):
        service.ingest_file(pub_path)

    pub_v2_path = tmp_path / "pub_pol_v2.md"
    pub_v2_path.write_text(
        "---\n"
        "policy_id: POL-PUB-TEST\n"
        "title: Published Test\n"
        "category: warranty\n"
        "version: 2.0.0\n"
        "status: published\n"
        "effective_from: 2026-06-01T00:00:00Z\n"
        "---\n\n"
        "## Coverage\n\nNew version 2.0.0 text.\n",
        encoding="utf-8",
    )
    res_v2 = service.ingest_file(pub_v2_path)
    assert res_v2.action == "created"
    assert len(repo.list_by_policy_id("POL-PUB-TEST")) == 2
