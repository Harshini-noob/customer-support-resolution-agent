# ResolveAI Policy Extraction & Chunking (T4.2)

## 1. Extraction Pipeline (`app/policies/extractor.py`)
- Source policy documents live in `data/policies/*.md` with YAML frontmatter delimited by `---`.
- Required frontmatter fields: `policy_id`, `title`, `category`, `version` (`X.Y.Z`), `status`, `effective_from` (optional `effective_to`).
- `extract_policy_document(file_path)` normalizes line endings (`\r\n` → `\n`), computes a deterministic SHA-256 `content_hash`, validates metadata against `PolicyDocumentMetadata`, and separates the Markdown body from frontmatter.
- Missing files, malformed YAML, empty bodies, or invalid metadata raise `ValidationError`.

## 2. Structure-Aware Chunking (`app/policies/chunker.py`)
- Splits the Markdown body by heading hierarchy (`#`, `##`, `###`, ...) into section blocks, then by paragraph boundaries (`\n\n`).
- Oversized paragraphs split on sentence boundaries (`(?<=[.!?])\s+`) and fall back to word boundaries only when a single sentence exceeds the budget.
- Every chunk is prefixed with its section heading (`## <section>`) and stores `policy_id`, `title`, `category`, `version`, `section`, `heading_path`, and `token_count_method` in `PolicyChunk.metadata_json`.
- Configurable via `Settings.POLICY_CHUNK_MAX_TOKENS` (default `180`) and `Settings.POLICY_CHUNK_OVERLAP_TOKENS` (default `30`), or `ChunkConfig(max_tokens, overlap_tokens)`.

## 3. Token-Count Strategy
- `estimate_token_count(text)` uses a deterministic regex unit count (`\w+|[^\w\s]`), which approximates word/punctuation tokens without requiring an external tokenizer dependency.
- This is explicitly an **estimated** token count (tagged `token_count_method="estimated_word_punct"` in `metadata_json`) and not an exact model-specific BPE count.

## 4. Persistence, Idempotency & Versioning (`app/services/policy_ingestion_service.py`)
- `PolicyIngestionService.ingest_file(path)` runs inside `BaseService.transaction()`:
  - **New `(policy_id, version)`:** creates `PolicyDocument` and `PolicyChunk` rows (`action="created"`).
  - **Existing `published` or `archived` version with identical `content_hash`:** no-op (`action="unchanged"`, zero duplicate chunks).
  - **Existing `published` or `archived` version with changed `content_hash`:** rejected with `BusinessRuleViolationError` (must publish a new version).
  - **Existing `draft` version with changed content:** atomically replaces chunks and updates metadata inside the transaction (`action="draft_replaced"`). Any error rolls back without leaving partial chunks.

## 5. Known Limitations
- Token counts are estimated rather than exact model-specific BPE counts; exact tokenizers can replace `estimate_token_count` when embedding/LLM providers are integrated in T4.3+.
- Vector embeddings and similarity search are out of scope for T4.2 and will be added in T4.3.
