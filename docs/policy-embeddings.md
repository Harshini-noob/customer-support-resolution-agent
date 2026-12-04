# ResolveAI Policy Embeddings & pgvector Storage (T4.3 / T4.7)

## 1. Selected Providers, Models & Dimensions
- **Default Local Provider:** `OllamaEmbeddingProvider` (`app/policies/embeddings.py`) using Ollama's `/api/embed` endpoint (`OLLAMA_BASE_URL=http://localhost:11434`), model `nomic-embed-text`, dimension `768`.
- **Optional Cloud Provider:** `OpenAIEmbeddingProvider` (`text-embedding-3-small`), configurable via `EMBEDDING_PROVIDER=openai`, `EMBEDDING_MODEL`, `EMBEDDING_DIMENSION`, and `EMBEDDING_API_KEY`.
- **Factory:** `create_embedding_provider()` constructs the configured provider (`"ollama"` or `"openai"`).
- **Testing:** `FakeEmbeddingProvider` generates deterministic unit-normalized 768-dimensional vectors with zero external API calls.

## 2. Provider Abstraction & Validation
- `EmbeddingProvider` (`Protocol`) defines `model_name`, `dimension`, and `embed_texts(texts) -> list[list[float]]`.
- `validate_embedding_vectors(...)` enforces exact vector count, exact dimension (`768`), numeric types (rejecting `bool`), and finite values (rejecting `NaN`, `+inf`, `-inf`) before any database write.
- Connection errors, timeouts, HTTP errors, and malformed responses raise `EmbeddingProviderError` explicitly (never falling back to fake embeddings).

## 3. pgvector Column Design (`768`-dim)
`PolicyChunk` (`app/db/models/policy_chunk.py`) stores:
- `embedding`: `VECTOR(768)`, nullable (migrated from `1536` to `768` in `aad07709310f`)
- `embedding_model`: `VARCHAR(128)`, nullable, indexed
- `embedding_dimension`: `INTEGER`, nullable (`> 0` check constraint)
- `content_hash`: `VARCHAR(64)`, nullable (SHA-256 of `PolicyChunk.content` at embedding time)
- `embedded_at`: `TIMESTAMP WITH TIME ZONE`, nullable
- HNSW index: `ix_policy_chunks_embedding_hnsw` on `policy_chunks(embedding vector_cosine_ops)`.

## 4. Repeatable Ingestion & Re-Embedding
Run:
```powershell
.\venv\Scripts\python.exe scripts/ingest_and_embed_policies.py
```
- Idempotent across repeated runs: skips unchanged published documents and already-embedded chunks matching `(embedding_model, embedding_dimension, content_hash)`.
- Batch failures roll back via `BaseService.transaction()` without marking failed chunks as embedded.
