import hashlib
from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError as PydanticValidationError
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.models import (
    PolicyCategory,
    PolicyChunk,
    PolicyDocument,
    PolicyStatus,
)
from app.db.session import SessionLocal, engine
from app.schemas import PolicyChunkMetadata, PolicyDocumentMetadata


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


def _sha256(text_val: str) -> str:
    return hashlib.sha256(text_val.encode("utf-8")).hexdigest()


def test_policy_source_markdown_files_exist() -> None:
    policy_dir = Path("data/policies")
    expected_files = {
        "return_policy.md",
        "refund_policy.md",
        "damaged_product_policy.md",
        "order_cancellation_policy.md",
        "warranty_policy.md",
    }
    actual_files = {p.name for p in policy_dir.glob("*.md")}
    assert expected_files.issubset(actual_files)


def test_policy_document_creation_and_multiple_versions(
    db_session: Session,
) -> None:
    now = datetime(2026, 1, 1, tzinfo=UTC)
    v1_text = "# Return Policy v1"
    v2_text = "# Return Policy v2"

    doc_v1 = PolicyDocument(
        policy_id="POL-TEST-RET",
        title="Return Policy",
        category=PolicyCategory.RETURN,
        version="1.0.0",
        source_path="data/policies/return_policy.md",
        content=v1_text,
        content_hash=_sha256(v1_text),
        status=PolicyStatus.ARCHIVED,
        effective_from=now,
        effective_to=now + timedelta(days=90),
    )
    doc_v2 = PolicyDocument(
        policy_id="POL-TEST-RET",
        title="Return Policy",
        category=PolicyCategory.RETURN,
        version="2.0.0",
        source_path="data/policies/return_policy.md",
        content=v2_text,
        content_hash=_sha256(v2_text),
        status=PolicyStatus.PUBLISHED,
        effective_from=now + timedelta(days=90),
        effective_to=None,
    )
    db_session.add_all([doc_v1, doc_v2])
    db_session.flush()

    assert doc_v1.id is not None
    assert doc_v2.id is not None
    assert doc_v1.id != doc_v2.id


def test_duplicate_policy_id_and_version_rejected(db_session: Session) -> None:
    now = datetime(2026, 1, 1, tzinfo=UTC)
    content = "# Refund Policy"
    d1 = PolicyDocument(
        policy_id="POL-TEST-DUP",
        title="Refund Policy",
        category=PolicyCategory.REFUND,
        version="1.0.0",
        source_path="data/policies/refund_policy.md",
        content=content,
        content_hash=_sha256(content),
        status=PolicyStatus.DRAFT,
        effective_from=now,
    )
    db_session.add(d1)
    db_session.flush()

    d2 = PolicyDocument(
        policy_id="POL-TEST-DUP",
        title="Refund Policy Duplicate",
        category=PolicyCategory.REFUND,
        version="1.0.0",
        source_path="data/policies/refund_policy.md",
        content=content,
        content_hash=_sha256(content),
        status=PolicyStatus.DRAFT,
        effective_from=now,
    )
    db_session.add(d2)
    with pytest.raises(IntegrityError):
        db_session.flush()
    db_session.rollback()


def test_effective_date_range_validation_db_and_schema(
    db_session: Session,
) -> None:
    now = datetime(2026, 1, 1, tzinfo=UTC)
    content = "# Warranty Policy"

    # Schema rejects effective_to <= effective_from
    with pytest.raises(PydanticValidationError):
        PolicyDocumentMetadata(
            policy_id="POL-TEST-WAR",
            title="Warranty Policy",
            category=PolicyCategory.WARRANTY,
            version="1.0.0",
            source_path="data/policies/warranty_policy.md",
            content_hash=_sha256(content),
            status=PolicyStatus.DRAFT,
            effective_from=now,
            effective_to=now - timedelta(days=1),
        )

    # DB CHECK constraint rejects effective_to <= effective_from
    bad_doc = PolicyDocument(
        policy_id="POL-TEST-WAR",
        title="Warranty Policy",
        category=PolicyCategory.WARRANTY,
        version="1.0.0",
        source_path="data/policies/warranty_policy.md",
        content=content,
        content_hash=_sha256(content),
        status=PolicyStatus.DRAFT,
        effective_from=now,
        effective_to=now,
    )
    db_session.add(bad_doc)
    with pytest.raises(IntegrityError):
        db_session.flush()
    db_session.rollback()


def test_policy_chunk_creation_and_duplicate_chunk_index_rejected(
    db_session: Session,
) -> None:
    now = datetime(2026, 1, 1, tzinfo=UTC)
    content = "# Cancellation Policy"
    doc = PolicyDocument(
        policy_id="POL-TEST-CAN",
        title="Cancellation Policy",
        category=PolicyCategory.CANCELLATION,
        version="1.0.0",
        source_path="data/policies/order_cancellation_policy.md",
        content=content,
        content_hash=_sha256(content),
        status=PolicyStatus.DRAFT,
        effective_from=now,
    )
    db_session.add(doc)
    db_session.flush()

    c0 = PolicyChunk(
        document_id=doc.id,
        chunk_index=0,
        content="Section 1: Pre-shipment cancellation.",
        token_count=12,
        metadata_json={"section": "pre_shipment", "policy_id": "POL-TEST-CAN"},
    )
    c1 = PolicyChunk(
        document_id=doc.id,
        chunk_index=1,
        content="Section 2: Post-shipment orders.",
        token_count=None,
        metadata_json={"section": "post_shipment"},
    )
    db_session.add_all([c0, c1])
    db_session.flush()

    assert len(doc.chunks) == 2
    assert c0.document is doc

    chunk_schema = PolicyChunkMetadata.model_validate(c0)
    assert chunk_schema.chunk_index == 0
    assert chunk_schema.metadata_json["section"] == "pre_shipment"

    # Duplicate chunk_index for same document rejected
    dup_chunk = PolicyChunk(
        document_id=doc.id,
        chunk_index=0,
        content="Duplicate index",
    )
    db_session.add(dup_chunk)
    with pytest.raises(IntegrityError):
        db_session.flush()
    db_session.rollback()


def test_published_policy_history_protection_and_draft_cascade(
    db_session: Session,
) -> None:
    now = datetime(2026, 1, 1, tzinfo=UTC)
    content = "# Published Policy"

    pub_doc = PolicyDocument(
        policy_id="POL-TEST-PUB",
        title="Published Policy",
        category=PolicyCategory.RETURN,
        version="1.0.0",
        source_path="data/policies/return_policy.md",
        content=content,
        content_hash=_sha256(content),
        status=PolicyStatus.PUBLISHED,
        effective_from=now,
    )
    draft_doc = PolicyDocument(
        policy_id="POL-TEST-DRF",
        title="Draft Policy",
        category=PolicyCategory.RETURN,
        version="1.0.0",
        source_path="data/policies/return_policy.md",
        content=content,
        content_hash=_sha256(content),
        status=PolicyStatus.DRAFT,
        effective_from=now,
    )
    db_session.add_all([pub_doc, draft_doc])
    db_session.flush()

    db_session.add(
        PolicyChunk(
            document_id=draft_doc.id,
            chunk_index=0,
            content="Draft chunk",
        )
    )
    db_session.flush()

    # ORM before_delete blocks published policy deletion
    pub_id = pub_doc.id
    with pytest.raises(ValueError):
        db_session.delete(pub_doc)
        db_session.flush()
    db_session.rollback()

    # Re-add published doc for raw SQL trigger check after rollback
    pub_doc_sql = PolicyDocument(
        policy_id="POL-TEST-PUB-SQL",
        title="Published Policy SQL",
        category=PolicyCategory.RETURN,
        version="1.0.0",
        source_path="data/policies/return_policy.md",
        content=content,
        content_hash=_sha256(content),
        status=PolicyStatus.PUBLISHED,
        effective_from=now,
    )
    draft_doc_sql = PolicyDocument(
        policy_id="POL-TEST-DRF-SQL",
        title="Draft Policy SQL",
        category=PolicyCategory.RETURN,
        version="1.0.0",
        source_path="data/policies/return_policy.md",
        content=content,
        content_hash=_sha256(content),
        status=PolicyStatus.DRAFT,
        effective_from=now,
    )
    db_session.add_all([pub_doc_sql, draft_doc_sql])
    db_session.flush()
    db_session.add(
        PolicyChunk(
            document_id=draft_doc_sql.id,
            chunk_index=0,
            content="Draft chunk",
        )
    )
    db_session.commit()

    # Raw SQL DELETE is also blocked by PostgreSQL BEFORE DELETE trigger
    with pytest.raises(IntegrityError):
        db_session.execute(
            text("DELETE FROM policy_documents WHERE id = :id"),
            {"id": pub_doc_sql.id},
        )
    db_session.rollback()

    # Draft policy CAN be deleted and cascades to its chunks
    draft_id = draft_doc_sql.id
    db_session.delete(draft_doc_sql)
    db_session.flush()
    remaining_chunks = db_session.execute(
        text("SELECT count(*) FROM policy_chunks WHERE document_id = :id"),
        {"id": draft_id},
    ).scalar_one()
    assert remaining_chunks == 0
