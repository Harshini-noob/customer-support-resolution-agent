# Policy Retrieval Evaluation & Benchmarking (T4.6)

## 1. Evaluation Dataset & Ground-Truth Methodology
- **Dataset:** [data/eval/policy_retrieval_eval.json](file:///d:/customer-support-resolution-agent/data/eval/policy_retrieval_eval.json) (`32` queries: `28` in-scope across 8 categories + `4` out-of-scope `no_relevant_evidence` queries).
- **Categories covered:** `return_eligibility` (5), `refund_processing` (5), `damaged_product` (4), `replacement_conditions` (3), `order_cancellation` (3), `warranty_coverage` (3), `multi_policy` (3), `ambiguous` (2), `no_relevant_evidence` (4).
- **Ground-truth methodology:** Derived directly from the 12 persisted chunks of the 5 Markdown files in `data/policies/`. Each in-scope query references exact `(policy_id, section, chunk_index)` tuples with graded relevance (`2` = primary direct answer, `1` = supporting context).

## 2. Metric Definitions
Implemented in `app/policies/evaluation.py`:
- **Precision@K:** Relevant retrieved items in top `K` divided by `K` (`0.0` if `k <= 0` or no ground truth).
- **Recall@K:** Relevant retrieved items in top `K` divided by total ground-truth relevant items.
- **MRR:** Mean of `1 / rank` for the first relevant item across in-scope queries (`0.0` if none retrieved).
- **Hit Rate@K:** Fraction of in-scope queries with at least one relevant item in top `K`.
- **NDCG@K:** Normalized Discounted Cumulative Gain using graded relevance (`2` and `1`).
- **Out-of-Scope Rejection Rate (OOS):** Fraction of `no_relevant_evidence` queries returning `PolicyRetrievalStatus.NO_RELEVANT_EVIDENCE`.

## 3. Experimental Configurations & Measured Results
Measured against PostgreSQL (`12` embedded chunks from `data/policies/`) using deterministic `BenchmarkFakeEmbeddingProvider` (`dimension=1536`, zero paid API calls; results saved in `data/eval/results/retrieval_benchmark.json`):

| Config | top_k | max_dist | max_per_sec | P@K | R@K | MRR | HR@K | NDCG@K | OOS | Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `k3_default` | 3 | 0.85 | 1 | 0.274 | 0.649 | 0.631 | 0.750 | 0.610 | 0.000 | 409.4 |
| `k5_default` | 5 | 0.85 | 1 | 0.207 | 0.810 | 0.656 | 0.857 | 0.671 | 0.000 | 699.2 |
| `k10_default` | 10 | 0.85 | 1 | 0.129 | 0.952 | 0.671 | 0.964 | 0.718 | 0.000 | 725.6 |
| `k5_strict_060` | 5 | 0.60 | 1 | 0.157 | 0.631 | 0.568 | 0.714 | 0.567 | 0.500 | 542.9 |
| `k5_permissive_120` | 5 | 1.20 | 1 | 0.207 | 0.810 | 0.656 | 0.857 | 0.671 | 0.000 | 649.9 |
| `k5_dedup_3` | 5 | 0.85 | 3 | 0.207 | 0.810 | 0.656 | 0.857 | 0.671 | 0.000 | 877.3 |

## 4. Failure Analysis (`k5_default`)
- **Lexical/semantic mismatch (`EVAL-012`, `EVAL-015`, `EVAL-026`):** Under the offline lexical-hash embedder, shared generic words (`"return"`, `"refund"`, `"a"`, `"for"`) ranked `POL-RET-001` and `POL-CAN-001` ahead of `POL-DMG-001:1` and `POL-WAR-001:0`.
- **Ambiguous phrasing (`EVAL-027`):** `"Can I get my money back?"` uses colloquial phrasing not present verbatim in `POL-REF-001`, causing a miss under lexical hashing.
- **Out-of-scope false positives (`EVAL-029`–`EVAL-032`):** At `max_cosine_distance=0.85`, stop-word overlap allowed all 4 out-of-scope queries to pass the threshold (`OOS=0.000`). Tightening to `0.60` improved `OOS` to `0.500` while reducing `R@5` from `0.810` to `0.631`.
- **Deduplication (`max_chunks_per_section` 1 vs 3):** Identical metrics because every section in the 5 current policies fits in 1 chunk.

## 5. Exact vs. HNSW Comparison
Measured on `12` embedded chunks (`top_k=5`, `max_cosine_distance=0.85`, `32` queries):
- **Exact match recall@5:** `1.000` (`32 / 32` identical top-K results)
- **Exact scan latency:** `728.8 ms` vs **HNSW scan latency:** `667.9 ms`

## 6. Limitations & Recommended Configuration
- **Limitation:** Offline evaluation uses `BenchmarkFakeEmbeddingProvider` (lexical-hash projection) rather than live OpenAI `text-embedding-3-small` embeddings; semantic synonyms (`"money back"` ↔ `"refund"`) and stop-word rejection are expected to improve with dense neural embeddings, which should be benchmarked once an API key is configured.
- **Recommended configuration:** Keep `top_k=5`, `max_cosine_distance=0.85` (for `text-embedding-3-small`), and `max_chunks_per_section=1` as defaults (`R@5=0.810`, `HR@5=0.857`), and calibrate `max_cosine_distance` against live `text-embedding-3-small` scores before tuning thresholds.

---

# Real Semantic Retrieval Evaluation — Ollama `nomic-embed-text` (T4.8)

## 7. Real-Embedding Setup & Metric Clarification
- **Provider & Storage:** Live `OllamaEmbeddingProvider` (`nomic-embed-text`, `dimension=768`) against PostgreSQL `policy_chunks` (`12` chunks, `12/12` embedded, `min_dim=768`, `max_dim=768`, `embedding_model='nomic-embed-text'`).
- **Reproducible Results:** Saved in [data/eval/results/ollama_retrieval_benchmark.json](file:///d:/customer-support-resolution-agent/data/eval/results/ollama_retrieval_benchmark.json) via [scripts/evaluate_ollama_retrieval.py](file:///d:/customer-support-resolution-agent/scripts/evaluate_ollama_retrieval.py).
- **Out-of-Scope Metric Clarification:** T4.6 reported `OOS` as `out_of_scope_rejection_rate` (higher is better: fraction of `no_relevant_evidence` queries rejected). To eliminate ambiguity, `EvaluationReport` in [app/policies/evaluation.py](file:///d:/customer-support-resolution-agent/app/policies/evaluation.py) now explicitly reports both:
  - `out_of_scope_rejection_rate`: fraction of out-of-scope queries returning `no_relevant_evidence`.
  - `out_of_scope_false_positive_rate`: `1.0 - out_of_scope_rejection_rate` (lower is better: fraction of out-of-scope queries that erroneously return `evidence_found`).

## 8. Live Ollama `nomic-embed-text` Results (`32` Queries)

| Config | top_k | max_dist | max_per_sec | P@K | R@K | MRR | HR@K | NDCG@K | OOS Reject | OOS FP | Elapsed (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `k3_default` | 3 | 0.85 | 1 | 0.357 | 0.863 | 0.946 | 1.000 | 0.886 | 0.000 | 1.000 | 81791.5 |
| `k5_default` | 5 | 0.85 | 1 | 0.257 | 0.958 | 0.946 | 1.000 | 0.930 | 0.000 | 1.000 | 80849.8 |
| `k10_default` | 10 | 0.85 | 1 | 0.139 | 1.000 | 0.946 | 1.000 | 0.937 | 0.000 | 1.000 | 79911.0 |
| `k5_strict_060` | 5 | 0.60 | 1 | 0.257 | 0.958 | 0.946 | 1.000 | 0.930 | 0.000 | 1.000 | 79634.2 |
| `k5_strict_045` | 5 | 0.45 | 1 | 0.250 | 0.940 | 0.946 | 1.000 | 0.920 | 0.500 | 0.500 | 80163.7 |
| `k5_dedup_3` | 5 | 0.85 | 3 | 0.257 | 0.958 | 0.946 | 1.000 | 0.930 | 0.000 | 1.000 | 79737.1 |

### Comparison vs. T4.6 `BenchmarkFakeEmbeddingProvider` (`k5_default`)
- **Recall@5:** `0.810` → `0.958` (`+0.148`)
- **MRR:** `0.656` → `0.946` (`+0.290`)
- **Hit Rate@5:** `0.857` → `1.000` (`+0.143`; every in-scope query now retrieves at least one relevant chunk in top-5)
- **NDCG@5:** `0.671` → `0.930` (`+0.259`)
- **Latency:** `~699.2 ms` (in-process hash) → `~80849.8 ms` for 32 queries (`~2.53 s/query` average, dominated by sequential HTTP `/api/embed` calls to local Ollama).

## 9. Failure, Deduplication & Threshold Analysis (`k5_default`)
- **Rank-1 misses (`RR = 0.500`):**
  - `EVAL-019` (*"Can I cancel my order after it has already been shipped?"*): expected `POL-CAN-001:1`; retrieved `POL-CAN-001:0` at rank 1 and `POL-CAN-001:1` at rank 2.
  - `EVAL-028` (*"There is a problem with my recent electronics order."*): expected `POL-RET-001:0`, `POL-DMG-001:0`; retrieved `POL-CAN-001:1` at rank 1, `POL-DMG-001:0` at rank 2, `POL-RET-001:0` at rank 4.
- **Missing secondary policies in multi-policy queries (`R@5 < 1.0`):**
  - `EVAL-024` (expected `POL-DMG-001:1`, `POL-REF-001:2`, `POL-RET-001:0`): retrieved `POL-DMG-001:1` (#1) and `POL-REF-001:2` (#4), while `POL-RET-001:0` was displaced by `POL-RET-001:2` at #5 (`R@5 = 0.667`).
  - `EVAL-025` (expected `POL-CAN-001:1`, `POL-RET-001:0`, `POL-REF-001:2`): retrieved `POL-CAN-001:1` (#2) and `POL-RET-001:0` (#4), missing `POL-REF-001:2` (`R@5 = 0.667`, `RR = 0.500`).
  - `EVAL-026` (expected `POL-WAR-001:0`, `POL-RET-001:2`): retrieved `POL-WAR-001:0` (#1) and `POL-RET-001:0` (#3), missing `POL-RET-001:2` (`R@5 = 0.500`).
  - All 3 missed secondary chunks are recovered at `top_k=10` (`k10_default` achieves `R@10 = 1.000`).
- **Section deduplication (`max_chunks_per_section` 1 vs. 3):** `k5_default` and `k5_dedup_3` produce identical metrics across all 32 queries because every persisted chunk in `policy_chunks` already has a unique `(policy_id, section)` pair (`12` chunks across `12` distinct sections).
- **Cosine-distance threshold `0.85` appropriateness:** Measured `nomic-embed-text` cosine distances show:
  - In-scope top-1 distances: `0.1406` to `0.4470` (max expected relevant distance in top-5: `0.4792`).
  - Out-of-scope (`EVAL-029`–`EVAL-032`) top-1 distances: `0.3853` (`EVAL-029`), `0.4433` (`EVAL-032`), `0.4822` (`EVAL-031`), `0.5103` (`EVAL-030`).
  - Therefore, `0.85` (and even `0.60`) is **too permissive** for `nomic-embed-text`, yielding `out_of_scope_false_positive_rate = 1.000` (`4/4` false positives). Tightening to `0.45` (`k5_strict_045`) halves false positives (`OOS FP = 0.500`, rejecting `EVAL-030` and `EVAL-031`) at a minor recall cost (`R@5: 0.958 → 0.940`). Because the in-scope (`0.1406`–`0.4792`) and out-of-scope (`0.3853`–`0.5103`) distance bands overlap, cosine distance alone cannot cleanly separate all out-of-scope queries; downstream LLM grounding verification is required.

## 10. Exact vs. HNSW Search Comparison & Corpus Limitations
- Measured with `OllamaEmbeddingProvider` on the `12` persisted chunks (`top_k=5`, `max_cosine_distance=0.85`, `32` queries):
  - **Exact-match recall@5:** `1.000` (`32 / 32` identical top-K results)
  - **Exact scan elapsed:** `79946.1 ms` vs. **HNSW scan elapsed:** `80130.5 ms`
- **12-chunk dataset limitation:** With only `12` rows in `policy_chunks`, HNSW graph traversal degenerates to visiting essentially the entire tiny graph, so approximate search exhibits zero recall loss (`1.000`) and no meaningful ANN speedup over sequential scan. End-to-end elapsed time (`~80 s` per 32-query sweep) is overwhelmingly dominated by local Ollama `/api/embed` HTTP inference rather than pgvector index lookup. HNSW recall/latency trade-offs should be re-evaluated once the policy corpus scales to hundreds or thousands of chunks.
