# ResolveAI Policy-Grounded Retrieval Service (T4.5)

## 1. Architecture & Retrieval Flow
`PolicyRetrievalService` (`app/services/policy_retrieval_service.py`) coordinates query validation, pgvector retrieval via `PolicyRetriever`, section-level deduplication, and provenance verification without mutating the database or generating LLM answers:
1. Validate non-empty query, `max_evidence_count` (`1..20`), and `max_cosine_distance` (`0.0..2.0`).
2. Over-fetch `min(50, max_evidence_count * 3)` candidates from `PolicyRetriever.retrieve(...)` (which enforces `PUBLISHED` status and UTC effective dates by default).
3. Verify provenance fields (`source_path`, `section`, `content`) and deduplicate overlapping chunks per `(policy_id, version, section)`.
4. Return `PolicyRetrievalResult` with explicit `PolicyRetrievalStatus`.

## 2. Evidence & Citation Format
Each `PolicyEvidence` item is directly traceable to a persisted `PolicyChunk` and `PolicyDocument`:
- `policy_id`, `title`, `category`, `version`, `status`
- `source_path`, `section`, `chunk_index`, `chunk_id`, `document_id`
- `content` (exact retrieved chunk text, never merged or fabricated)
- `cosine_distance`, `similarity_score` (`1.0 - cosine_distance`)
- `effective_from`, `effective_to`

## 3. Deduplication Strategy & Tradeoffs
- Candidates remain ordered by ascending `cosine_distance`.
- Up to `max_chunks_per_section` (default `1`) chunk is kept per `(policy_id, version, section)` so multiple overlapping chunks from one long section do not crowd out relevant evidence from other sections or policies.
- **Tradeoff:** If a single section contains multiple distinct rules split across chunks, `max_chunks_per_section=1` keeps only the highest-scoring chunk from that section; callers can raise `max_chunks_per_section` if needed.

## 4. No-Result vs. Failure Behavior
- `evidence_found`: at least one traceable evidence item matched.
- `no_relevant_evidence`: retrieval succeeded but zero chunks satisfied filters/threshold.
- `retrieval_unavailable`: `EmbeddingProviderError` or `SQLAlchemyError` occurred; logged safely without credentials or stack traces and never disguised as an empty success.

## 5. Example Response
```json
{
  "query": "Can I return damaged headphones within 30 days?",
  "retrieved_at": "2026-12-03T13:25:00Z",
  "status": "evidence_found",
  "total_evidence_count": 1,
  "evidence": [
    {
      "chunk_id": 1,
      "document_id": 1,
      "policy_id": "POL-RET-001",
      "title": "Standard Electronics Return Policy",
      "category": "return",
      "version": "1.0.0",
      "source_path": "data/policies/return_policy.md",
      "section": "1. Eligibility Window",
      "chunk_index": 0,
      "content": "## 1. Eligibility Window\n\n...",
      "cosine_distance": 0.12,
      "similarity_score": 0.88,
      "effective_from": "2026-01-01T00:00:00Z",
      "effective_to": null,
      "status": "published"
    }
  ],
  "diagnostics": {
    "embedding_model": "text-embedding-3-small",
    "candidates_evaluated": 3,
    "max_cosine_distance": 0.85
  }
}
```
