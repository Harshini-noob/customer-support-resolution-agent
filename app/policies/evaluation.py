from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.policies.embeddings import EmbeddingProvider
from app.schemas.policy import PolicyRetrievalStatus
from app.services.policy_retrieval_service import PolicyRetrievalService


class ExpectedChunkGroundTruth(BaseModel):
    """Ground-truth relevant chunk reference with graded relevance."""

    policy_id: str
    section: str
    chunk_index: int
    grade: int = 1

    @property
    def key(self) -> str:
        return f"{self.policy_id}:{self.chunk_index}"


class RetrievalEvalCase(BaseModel):
    """Single evaluation query with ground-truth relevant policy chunks."""

    query_id: str
    query_category: str
    query: str
    expected_relevant: list[ExpectedChunkGroundTruth]


class QueryEvalResult(BaseModel):
    """Per-query metric breakdown."""

    query_id: str
    query_category: str
    retrieved_keys: list[str]
    expected_keys: list[str]
    precision_at_k: float
    recall_at_k: float
    reciprocal_rank: float
    hit_rate_at_k: float
    ndcg_at_k: float
    out_of_scope_correct: bool | None = None
    status: PolicyRetrievalStatus


class EvaluationReport(BaseModel):
    """Aggregate evaluation metrics for a retrieval configuration."""

    top_k: int
    max_cosine_distance: float | None
    max_chunks_per_section: int
    total_queries: int
    in_scope_queries: int
    out_of_scope_queries: int
    mean_precision_at_k: float
    mean_recall_at_k: float
    mrr: float
    hit_rate_at_k: float
    mean_ndcg_at_k: float
    out_of_scope_rejection_rate: float
    out_of_scope_false_positive_rate: float
    elapsed_ms: float
    per_query: list[QueryEvalResult]


class ExactVsHnswComparison(BaseModel):
    """Comparison between exact pgvector scan and HNSW index scan."""

    top_k: int
    dataset_chunk_count: int
    queries_evaluated: int
    exact_match_recall_at_k: float
    identical_top_k_count: int
    exact_elapsed_ms: float
    hnsw_elapsed_ms: float


def precision_at_k(
    retrieved_ids: Sequence[str], relevant_ids: set[str], k: int
) -> float:
    """Compute Precision@K safely without division by zero."""
    if k <= 0 or not relevant_ids:
        return 0.0
    top = retrieved_ids[:k]
    hits = sum(1 for item in top if item in relevant_ids)
    return hits / k


def recall_at_k(
    retrieved_ids: Sequence[str], relevant_ids: set[str], k: int
) -> float:
    """Compute Recall@K safely without division by zero."""
    if k <= 0 or not relevant_ids:
        return 0.0
    top_set = set(retrieved_ids[:k])
    hits = len(top_set & relevant_ids)
    return hits / len(relevant_ids)


def reciprocal_rank(
    retrieved_ids: Sequence[str], relevant_ids: set[str]
) -> float:
    """Compute reciprocal rank of the first relevant item."""
    if not relevant_ids:
        return 0.0
    for idx, item in enumerate(retrieved_ids, start=1):
        if item in relevant_ids:
            return 1.0 / idx
    return 0.0


def hit_rate_at_k(
    retrieved_ids: Sequence[str], relevant_ids: set[str], k: int
) -> float:
    """Return 1.0 if at least one relevant item appears in top K, else 0.0."""
    if k <= 0 or not relevant_ids:
        return 0.0
    return 1.0 if (set(retrieved_ids[:k]) & relevant_ids) else 0.0


def ndcg_at_k(
    retrieved_ids: Sequence[str], relevance_grades: dict[str, int], k: int
) -> float:
    """Compute Normalized Discounted Cumulative Gain (NDCG@K) with graded relevance."""
    if k <= 0 or not relevance_grades:
        return 0.0

    dcg = 0.0
    for idx, item in enumerate(retrieved_ids[:k], start=1):
        rel = relevance_grades.get(item, 0)
        if rel > 0:
            dcg += (2**rel - 1) / math.log2(idx + 1)

    ideal_grades = sorted(
        (g for g in relevance_grades.values() if g > 0), reverse=True
    )[:k]
    idcg = sum(
        (2**rel - 1) / math.log2(idx + 1)
        for idx, rel in enumerate(ideal_grades, start=1)
    )
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def mean_reciprocal_rank(ranks: Sequence[float]) -> float:
    """Compute MRR across a sequence of reciprocal rank values."""
    if not ranks:
        return 0.0
    return sum(ranks) / len(ranks)


def load_eval_dataset(
    path: Path | str = "data/eval/policy_retrieval_eval.json",
) -> list[RetrievalEvalCase]:
    """Load and validate the ground-truth retrieval evaluation dataset."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [RetrievalEvalCase.model_validate(item) for item in raw]


def evaluate_retrieval_configuration(
    session: Session,
    provider: EmbeddingProvider,
    cases: Sequence[RetrievalEvalCase],
    *,
    top_k: int = 5,
    max_cosine_distance: float | None = 0.85,
    max_chunks_per_section: int = 1,
    effective_at: datetime | None = None,
) -> EvaluationReport:
    """Run deterministic retrieval evaluation across all cases for one config."""
    service = PolicyRetrievalService(
        session,
        provider,
        max_evidence_count=top_k,
        max_chunks_per_section=max_chunks_per_section,
    )

    per_query: list[QueryEvalResult] = []
    in_scope_results: list[QueryEvalResult] = []
    out_of_scope_results: list[QueryEvalResult] = []

    t0 = time.perf_counter()
    for case in cases:
        response = service.retrieve_policy_evidence(
            case.query,
            max_evidence_count=top_k,
            max_cosine_distance=max_cosine_distance,
            effective_at=effective_at,
        )
        retrieved_keys = [
            f"{ev.policy_id}:{ev.chunk_index}" for ev in response.evidence
        ]
        expected_keys = [gt.key for gt in case.expected_relevant]
        relevant_set = set(expected_keys)
        grades = {gt.key: gt.grade for gt in case.expected_relevant}

        if relevant_set:
            p_k = precision_at_k(retrieved_keys, relevant_set, top_k)
            r_k = recall_at_k(retrieved_keys, relevant_set, top_k)
            rr = reciprocal_rank(retrieved_keys, relevant_set)
            hr = hit_rate_at_k(retrieved_keys, relevant_set, top_k)
            ndcg = ndcg_at_k(retrieved_keys, grades, top_k)
            q_res = QueryEvalResult(
                query_id=case.query_id,
                query_category=case.query_category,
                retrieved_keys=retrieved_keys,
                expected_keys=expected_keys,
                precision_at_k=p_k,
                recall_at_k=r_k,
                reciprocal_rank=rr,
                hit_rate_at_k=hr,
                ndcg_at_k=ndcg,
                out_of_scope_correct=None,
                status=response.status,
            )
            in_scope_results.append(q_res)
        else:
            oos_ok = response.status == PolicyRetrievalStatus.NO_RELEVANT_EVIDENCE
            q_res = QueryEvalResult(
                query_id=case.query_id,
                query_category=case.query_category,
                retrieved_keys=retrieved_keys,
                expected_keys=[],
                precision_at_k=0.0,
                recall_at_k=0.0,
                reciprocal_rank=0.0,
                hit_rate_at_k=0.0,
                ndcg_at_k=0.0,
                out_of_scope_correct=oos_ok,
                status=response.status,
            )
            out_of_scope_results.append(q_res)

        per_query.append(q_res)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    n_in = len(in_scope_results)
    n_oos = len(out_of_scope_results)
    return EvaluationReport(
        top_k=top_k,
        max_cosine_distance=max_cosine_distance,
        max_chunks_per_section=max_chunks_per_section,
        total_queries=len(cases),
        in_scope_queries=n_in,
        out_of_scope_queries=n_oos,
        mean_precision_at_k=(
            sum(q.precision_at_k for q in in_scope_results) / n_in if n_in else 0.0
        ),
        mean_recall_at_k=(
            sum(q.recall_at_k for q in in_scope_results) / n_in if n_in else 0.0
        ),
        mrr=mean_reciprocal_rank([q.reciprocal_rank for q in in_scope_results]),
        hit_rate_at_k=(
            sum(q.hit_rate_at_k for q in in_scope_results) / n_in if n_in else 0.0
        ),
        mean_ndcg_at_k=(
            sum(q.ndcg_at_k for q in in_scope_results) / n_in if n_in else 0.0
        ),
        out_of_scope_rejection_rate=(
            sum(1 for q in out_of_scope_results if q.out_of_scope_correct) / n_oos
            if n_oos
            else 0.0
        ),
        out_of_scope_false_positive_rate=(
            sum(1 for q in out_of_scope_results if not q.out_of_scope_correct) / n_oos
            if n_oos
            else 0.0
        ),
        elapsed_ms=elapsed_ms,
        per_query=per_query,
    )


def compare_exact_vs_hnsw(
    session: Session,
    provider: EmbeddingProvider,
    cases: Sequence[RetrievalEvalCase],
    *,
    top_k: int = 5,
    max_cosine_distance: float | None = 0.85,
    effective_at: datetime | None = None,
) -> ExactVsHnswComparison:
    """Compare exact sequential scan vs HNSW index scan in PostgreSQL."""
    chunk_count = int(
        session.execute(
            text("SELECT count(*) FROM policy_chunks WHERE embedding IS NOT NULL")
        ).scalar_one()
    )
    service = PolicyRetrievalService(session, provider, max_evidence_count=top_k)

    # 1. Exact search (disable index scans within current transaction)
    session.execute(text("SET LOCAL enable_indexscan = off"))
    session.execute(text("SET LOCAL enable_bitmapscan = off"))
    session.execute(text("SET LOCAL enable_seqscan = on"))
    exact_results: list[list[str]] = []
    t_exact = time.perf_counter()
    for case in cases:
        res = service.retrieve_policy_evidence(
            case.query,
            max_evidence_count=top_k,
            max_cosine_distance=max_cosine_distance,
            effective_at=effective_at,
        )
        exact_results.append([f"{e.policy_id}:{e.chunk_index}" for e in res.evidence])
    exact_ms = (time.perf_counter() - t_exact) * 1000.0

    # 2. HNSW index search (disable sequential scan within current transaction)
    session.execute(text("SET LOCAL enable_indexscan = on"))
    session.execute(text("SET LOCAL enable_bitmapscan = on"))
    session.execute(text("SET LOCAL enable_seqscan = off"))
    hnsw_results: list[list[str]] = []
    t_hnsw = time.perf_counter()
    for case in cases:
        res = service.retrieve_policy_evidence(
            case.query,
            max_evidence_count=top_k,
            max_cosine_distance=max_cosine_distance,
            effective_at=effective_at,
        )
        hnsw_results.append([f"{e.policy_id}:{e.chunk_index}" for e in res.evidence])
    hnsw_ms = (time.perf_counter() - t_hnsw) * 1000.0

    # Reset planner flags
    session.execute(text("SET LOCAL enable_seqscan = on"))

    recalls: list[float] = []
    identical = 0
    for exact_keys, hnsw_keys in zip(exact_results, hnsw_results, strict=True):
        if exact_keys == hnsw_keys:
            identical += 1
        if exact_keys:
            recalls.append(len(set(hnsw_keys) & set(exact_keys)) / len(exact_keys))
        else:
            recalls.append(1.0 if not hnsw_keys else 0.0)

    return ExactVsHnswComparison(
        top_k=top_k,
        dataset_chunk_count=chunk_count,
        queries_evaluated=len(cases),
        exact_match_recall_at_k=sum(recalls) / len(recalls) if recalls else 0.0,
        identical_top_k_count=identical,
        exact_elapsed_ms=exact_ms,
        hnsw_elapsed_ms=hnsw_ms,
    )
