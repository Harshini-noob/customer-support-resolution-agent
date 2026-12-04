from collections.abc import Generator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from sqlalchemy.orm import Session

from app.db.session import SessionLocal, engine
from app.policies import (
    chunk_policy_document,
    compare_exact_vs_hnsw,
    evaluate_retrieval_configuration,
    extract_policy_document,
    hit_rate_at_k,
    load_eval_dataset,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from app.services import PolicyEmbeddingService, PolicyIngestionService
from scripts.evaluate_retrieval import BenchmarkFakeEmbeddingProvider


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


def test_retrieval_metrics_with_known_examples_and_edge_cases() -> None:
    retrieved = ["A:0", "B:1", "C:0", "D:2"]
    relevant = {"B:1", "D:2"}
    grades = {"B:1": 2, "D:2": 1}

    assert precision_at_k(retrieved, relevant, k=3) == pytest.approx(1 / 3)
    assert recall_at_k(retrieved, relevant, k=3) == pytest.approx(0.5)
    assert recall_at_k(retrieved, relevant, k=4) == pytest.approx(1.0)
    assert reciprocal_rank(retrieved, relevant) == pytest.approx(0.5)
    assert mean_reciprocal_rank([1.0, 0.5, 0.0]) == pytest.approx(0.5)
    assert hit_rate_at_k(retrieved, relevant, k=1) == 0.0
    assert hit_rate_at_k(retrieved, relevant, k=2) == 1.0
    assert 0.0 < ndcg_at_k(retrieved, grades, k=4) < 1.0
    # Ideal ordering gives NDCG@K == 1.0
    assert ndcg_at_k(["B:1", "D:2"], grades, k=2) == pytest.approx(1.0)

    # Empty results & zero relevant ground-truth chunks never divide by zero
    assert precision_at_k([], relevant, k=5) == 0.0
    assert recall_at_k([], relevant, k=5) == 0.0
    assert reciprocal_rank([], relevant) == 0.0
    assert hit_rate_at_k([], relevant, k=5) == 0.0
    assert ndcg_at_k([], grades, k=5) == 0.0
    assert precision_at_k(retrieved, set(), k=5) == 0.0
    assert recall_at_k(retrieved, set(), k=5) == 0.0
    assert ndcg_at_k(retrieved, {}, k=5) == 0.0
    assert mean_reciprocal_rank([]) == 0.0


def test_eval_dataset_completeness_and_ground_truth_validity() -> None:
    cases = load_eval_dataset("data/eval/policy_retrieval_eval.json")
    assert len(cases) >= 30

    categories = {c.query_category for c in cases}
    assert {
        "return_eligibility",
        "refund_processing",
        "damaged_product",
        "replacement_conditions",
        "order_cancellation",
        "warranty_coverage",
        "multi_policy",
        "ambiguous",
        "no_relevant_evidence",
    }.issubset(categories)

    # Every ground-truth reference must exist in actual chunked policy files
    valid_refs: set[tuple[str, str, int]] = set()
    for p in sorted(Path("data/policies").glob("*.md")):
        ex = extract_policy_document(p)
        for chunk in chunk_policy_document(ex):
            valid_refs.add(
                (
                    ex.metadata.policy_id,
                    chunk.metadata_json["section"],
                    chunk.chunk_index,
                )
            )

    for case in cases:
        for gt in case.expected_relevant:
            assert (gt.policy_id, gt.section, gt.chunk_index) in valid_refs


def test_evaluation_reproducibility_config_comparison_and_exact_vs_hnsw(
    db_session: Session,
) -> None:
    cases = load_eval_dataset("data/eval/policy_retrieval_eval.json")
    provider = BenchmarkFakeEmbeddingProvider()
    PolicyIngestionService(db_session).ingest_directory("data/policies")
    PolicyEmbeddingService(db_session, provider).embed_chunks()

    eval_time = datetime(2026, 6, 1, tzinfo=UTC)
    rep_k3 = evaluate_retrieval_configuration(
        db_session,
        provider,
        cases,
        top_k=3,
        max_cosine_distance=0.85,
        effective_at=eval_time,
    )
    rep_k5_a = evaluate_retrieval_configuration(
        db_session,
        provider,
        cases,
        top_k=5,
        max_cosine_distance=0.85,
        effective_at=eval_time,
    )
    rep_k5_b = evaluate_retrieval_configuration(
        db_session,
        provider,
        cases,
        top_k=5,
        max_cosine_distance=0.85,
        effective_at=eval_time,
    )

    # Reproducibility
    assert rep_k5_a.mrr == rep_k5_b.mrr
    assert rep_k5_a.mean_recall_at_k == rep_k5_b.mean_recall_at_k
    assert rep_k5_a.mean_ndcg_at_k == rep_k5_b.mean_ndcg_at_k
    assert rep_k5_a.mean_recall_at_k >= rep_k3.mean_recall_at_k

    # Exact vs HNSW comparison
    evh = compare_exact_vs_hnsw(
        db_session,
        provider,
        cases,
        top_k=5,
        max_cosine_distance=0.85,
        effective_at=eval_time,
    )
    assert evh.dataset_chunk_count == 12
    assert evh.queries_evaluated == len(cases)
    assert evh.exact_match_recall_at_k == pytest.approx(1.0)
