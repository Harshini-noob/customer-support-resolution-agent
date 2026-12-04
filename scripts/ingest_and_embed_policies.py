from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.db.session import SessionLocal  # noqa: E402
from app.policies import create_embedding_provider  # noqa: E402
from app.services import PolicyEmbeddingService, PolicyIngestionService  # noqa: E402


def main() -> None:
    provider = create_embedding_provider()
    with SessionLocal() as session:
        ingestion_results = PolicyIngestionService(session).ingest_directory(
            "data/policies"
        )
        embedding_result = PolicyEmbeddingService(session, provider).embed_chunks()

    print(
        f"Policy ingestion: files={len(ingestion_results)}, "
        f"created={sum(1 for r in ingestion_results if r.action == 'created')}, "
        f"unchanged={sum(1 for r in ingestion_results if r.action == 'unchanged')}"
    )
    print(
        f"Embedding complete ({embedding_result.embedding_model}, "
        f"dim={embedding_result.embedding_dimension}): "
        f"total_chunks={embedding_result.total_chunks_inspected}, "
        f"embedded={embedding_result.chunks_embedded}, "
        f"skipped={embedding_result.chunks_skipped}, "
        f"batches={embedding_result.batches_processed}"
    )


if __name__ == "__main__":
    main()
