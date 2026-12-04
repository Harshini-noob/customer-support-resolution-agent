from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.db.session import SessionLocal  # noqa: E402
from app.policies import (  # noqa: E402
    OllamaEmbeddingProvider,
    compare_exact_vs_hnsw,
    evaluate_retrieval_configuration,
    load_eval_dataset,
)


def run_ollama_evaluation(
    output_path: Path = Path("data/eval/results/ollama_retrieval_benchmark.json"),
) -> dict:
    """Evaluate persisted 768-dim Ollama embeddings against the 32-query dataset."""
    cases = load_eval_dataset("data/eval/policy_retrieval_eval.json")
    provider = OllamaEmbeddingProvider()
    eval_time = datetime(2026, 6, 1, tzinfo=UTC)

    configs = [
        ("k3_default", {"top_k": 3, "max_cosine_distance": 0.85, "max_chunks_per_section": 1}),
        ("k5_default", {"top_k": 5, "max_cosine_distance": 0.85, "max_chunks_per_section": 1}),
        ("k10_default", {"top_k": 10, "max_cosine_distance": 0.85, "max_chunks_per_section": 1}),
        ("k5_strict_060", {"top_k": 5, "max_cosine_distance": 0.60, "max_chunks_per_section": 1}),
        ("k5_strict_045", {"top_k": 5, "max_cosine_distance": 0.45, "max_chunks_per_section": 1}),
        ("k5_dedup_3", {"top_k": 5, "max_cosine_distance": 0.85, "max_chunks_per_section": 3}),
    ]

    with SessionLocal() as session:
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
        session.rollback()

    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "provider": "ollama",
        "provider_model": provider.model_name,
        "dimension": provider.dimension,
        "dataset_size": len(cases),
        "configurations": reports,
        "exact_vs_hnsw": exact_vs_hnsw,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    result = run_ollama_evaluation()
    for cfg_name, cfg in result["configurations"].items():
        print(
            f"{cfg_name}: P@K={cfg['mean_precision_at_k']:.3f} "
            f"R@K={cfg['mean_recall_at_k']:.3f} "
            f"MRR={cfg['mrr']:.3f} "
            f"HR@K={cfg['hit_rate_at_k']:.3f} "
            f"NDCG@K={cfg['mean_ndcg_at_k']:.3f} "
            f"OOS_FP={cfg['out_of_scope_false_positive_rate']:.3f} "
            f"ms={cfg['elapsed_ms']:.1f}"
        )
    evh = result["exact_vs_hnsw"]
    print(
        f"exact_vs_hnsw: chunks={evh['dataset_chunk_count']} "
        f"recall={evh['exact_match_recall_at_k']:.3f} "
        f"identical={evh['identical_top_k_count']}/{evh['queries_evaluated']} "
        f"exact_ms={evh['exact_elapsed_ms']:.1f} hnsw_ms={evh['hnsw_elapsed_ms']:.1f}"
    )
