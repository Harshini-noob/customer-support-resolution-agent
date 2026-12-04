from __future__ import annotations

import json
import math
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.db.session import SessionLocal, engine  # noqa: E402
from app.policies import (  # noqa: E402
    FakeEmbeddingProvider,
    compare_exact_vs_hnsw,
    evaluate_retrieval_configuration,
    load_eval_dataset,
)
from app.services import PolicyEmbeddingService, PolicyIngestionService  # noqa: E402


class BenchmarkFakeEmbeddingProvider(FakeEmbeddingProvider):
    """Deterministic lexical-hash projection provider for offline benchmarking.

    Maps normalized tokens into a fixed 1536-dimensional vector using a
    deterministic hash projection so semantically overlapping terms align
    without calling external paid embedding APIs.
    """

    _TOKEN_RE = re.compile(r"[a-z0-9]+")

    def __init__(self, *, model_name: str = "benchmark-lexical-v1") -> None:
        super().__init__(model_name=model_name, dimension=768)

    def _embed_one(self, text: str) -> list[float]:
        tokens = self._TOKEN_RE.findall(text.lower())
        if not tokens:
            return super()._embed_one(text)

        vec = [0.0] * self.dimension
        for tok in tokens:
            # Simple stem normalization for plurals
            stem = tok[:-1] if len(tok) > 4 and tok.endswith("s") else tok
            bucket = int.from_bytes(
                stem.encode("utf-8"), "big", signed=False
            ) % self.dimension
            vec[bucket] += 1.0

        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]


def run_benchmark(
    output_path: Path = Path("data/eval/results/retrieval_benchmark.json"),
) -> dict:
    """Execute retrieval benchmark inside a rollback-isolated PostgreSQL transaction."""
    cases = load_eval_dataset("data/eval/policy_retrieval_eval.json")
    provider = BenchmarkFakeEmbeddingProvider()
    eval_time = datetime(2026, 6, 1, tzinfo=UTC)

    connection = engine.connect()
    transaction = connection.begin()
    session = SessionLocal(bind=connection, join_transaction_mode="create_savepoint")
    try:
        PolicyIngestionService(session).ingest_directory("data/policies")
        PolicyEmbeddingService(session, provider).embed_chunks()

        configs = [
            ("k3_default", {"top_k": 3, "max_cosine_distance": 0.85, "max_chunks_per_section": 1}),
            ("k5_default", {"top_k": 5, "max_cosine_distance": 0.85, "max_chunks_per_section": 1}),
            ("k10_default", {"top_k": 10, "max_cosine_distance": 0.85, "max_chunks_per_section": 1}),
            ("k5_strict_060", {"top_k": 5, "max_cosine_distance": 0.60, "max_chunks_per_section": 1}),
            ("k5_permissive_120", {"top_k": 5, "max_cosine_distance": 1.20, "max_chunks_per_section": 1}),
            ("k5_dedup_3", {"top_k": 5, "max_cosine_distance": 0.85, "max_chunks_per_section": 3}),
        ]

        reports = {}
        for name, params in configs:
            rep = evaluate_retrieval_configuration(
                session,
                provider,
                cases,
                top_k=params["top_k"],
                max_cosine_distance=params["max_cosine_distance"],
                max_chunks_per_section=params["max_chunks_per_section"],
                effective_at=eval_time,
            )
            reports[name] = rep.model_dump(mode="json")

        exact_vs_hnsw = compare_exact_vs_hnsw(
            session,
            provider,
            cases,
            top_k=5,
            max_cosine_distance=0.85,
            effective_at=eval_time,
        ).model_dump(mode="json")

        payload = {
            "generated_at": datetime.now(UTC).isoformat(),
            "provider_model": provider.model_name,
            "dimension": provider.dimension,
            "dataset_size": len(cases),
            "configurations": reports,
            "exact_vs_hnsw": exact_vs_hnsw,
        }

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload
    finally:
        session.close()
        transaction.rollback()
        connection.close()


if __name__ == "__main__":
    result = run_benchmark()
    for cfg_name, cfg in result["configurations"].items():
        print(
            f"{cfg_name}: P@K={cfg['mean_precision_at_k']:.3f} "
            f"R@K={cfg['mean_recall_at_k']:.3f} "
            f"MRR={cfg['mrr']:.3f} "
            f"HR@K={cfg['hit_rate_at_k']:.3f} "
            f"NDCG@K={cfg['mean_ndcg_at_k']:.3f} "
            f"OOS={cfg['out_of_scope_rejection_rate']:.3f} "
            f"ms={cfg['elapsed_ms']:.1f}"
        )
    evh = result["exact_vs_hnsw"]
    print(
        f"exact_vs_hnsw: chunks={evh['dataset_chunk_count']} "
        f"recall={evh['exact_match_recall_at_k']:.3f} "
        f"identical={evh['identical_top_k_count']}/{evh['queries_evaluated']} "
        f"exact_ms={evh['exact_elapsed_ms']:.1f} hnsw_ms={evh['hnsw_elapsed_ms']:.1f}"
    )
