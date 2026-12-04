# ResolveAI Policy Semantic Similarity Retrieval (T4.4)

## 1. Query Embedding Flow
- `PolicyRetriever.embed_query(query)` (`app/policies/retriever.py`) validates that `query` is a non-empty string, calls the injected `EmbeddingProvider.embed_texts([cleaned_query])` (using the same model and `1536` dimension as stored chunks), and validates the vector dimension and finite float values via `validate_embedding_vectors(...)`.
- Provider failures raise `EmbeddingProviderError` without exposing API credentials.

## 2. Cosine Distance & Score Interpretation
- Retrieval executes inside PostgreSQL using pgvector's cosine distance operator (`<=>` via SQLAlchemy `PolicyChunk.embedding.cosine_distance(...)`).
- **Cosine distance** ranges from `0.0` (identical direction) to `2.0` (opposite direction).
- **`similarity_score`** is reported as `1.0 - cosine_distance` (`-1.0` to `1.0`, higher is more similar).
- **Similarity threshold (`max_cosine_distance`):** Configured in **cosine distance** (default `Settings.POLICY_RETRIEVAL_MAX_DISTANCE = 0.85`). Results with `cosine_distance > max_cosine_distance` are excluded in SQL.

## 3. Metadata Filtering & Active Policy Version Selection
- `PolicyRepository.search_similar_chunks(...)` supports filtering by `category`, `policy_id`, `version`, `status`, `effective_at`, and `embedding_model`.
- **Normal customer-facing retrieval (`include_historical=False`, default):**
  - Strictly enforces `PolicyDocument.status == PolicyStatus.PUBLISHED`.
  - Enforces UTC timezone-aware effective date window: `effective_from <= effective_at` and `(effective_to IS NULL OR effective_to > effective_at)`.
  - Excludes `draft`, `archived`, expired, future-effective, and unembedded (`embedding IS NULL`) chunks.
- **Administrative/evaluation retrieval (`include_historical=True`):**
  - Allows explicit querying of `draft` or `archived` policy versions.

## 4. Top-K & Vector Index Configuration
- `top_k` defaults to `Settings.POLICY_RETRIEVAL_TOP_K` (`5`) and is validated to `1 <= top_k <= 50`.
- Migration `cb40bd8916e7` creates an HNSW index `ix_policy_chunks_embedding_hnsw` on `policy_chunks(embedding vector_cosine_ops)` with `m = 16, ef_construction = 64`.

## 5. Known Limitations
- On small datasets (e.g., the 5 synthetic policy documents), PostgreSQL's planner may prefer a sequential scan over the HNSW index due to lower estimated cost; HNSW benefits become meaningful as the chunk corpus grows.
- HNSW is an approximate nearest-neighbor index; exact vs. indexed rankings can differ slightly at large scale.
