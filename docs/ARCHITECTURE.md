# Architecture

```mermaid
flowchart LR
  UI[React UI] -->|REST| API[FastAPI]
  API --> ING[Ingestion: validate, SHA-256 dedupe, per-page extract, chunk]
  ING --> EMB[Embedder] --> QD[(Qdrant: vectors + payload)]
  ING --> DB[(SQLite: docs, chunks, index_status, eval_runs)]
  API --> RET[Retrieval pipeline]
  RET --> QD
  RET --> BM[BM25 in-memory] --> FUS[RRF fusion]
  QD --> FUS --> RR[Cross-encoder rerank] --> GATE{Relevance gate}
  GATE -->|pass| LLM[LLM: grounded prompt] --> CIT[Citation mapping]
  GATE -->|fail| REF[Refuse, no LLM call]
  API --> EV[Evaluation runner] --> RET
  EV --> DB
```

## Query flow (`/ask`)
1. Resolve document filter (default: all user uploads). Lazily index any documents missing under this config's `index_key`.
2. Embed query (BGE query prefix) → dense top-N from Qdrant, filtered by `doc_id`.
3. Hybrid: BM25 top-N → Reciprocal Rank Fusion (k=60).
4. Rerank: cross-encoder scores (query, chunk) pairs; reorder; keep top-K.
5. Gate: best rerank score (or cosine without reranking) vs threshold → refuse without calling the LLM.
6. Prompt with numbered chunks; model must cite `[n]` or reply `INSUFFICIENT_CONTEXT`.
7. Parse `[n]` → document + page citations. Response also carries all chunks, scores, ranks, per-stage timings.

## Key decisions
- **Index key = embedding model + chunker + size + overlap** → one Qdrant collection each; comparisons need no re-upload.
- **Chunks never cross pages** → exact page citations. Chunk offsets are relative to page text.
- **Relevance by evidence-span overlap** (≥50% of evidence chars) → one dataset valid for all chunkers.
- **Retrieval separate from generation** → evaluation needs no LLM calls and is deterministic.
- **One OpenAI-compatible LLM client** → Groq, Ollama, Gemini-compat, OpenAI by changing 3 env vars.
- **SQLite + Qdrant embedded** → zero infrastructure; Docker Compose swaps in a Qdrant server.
