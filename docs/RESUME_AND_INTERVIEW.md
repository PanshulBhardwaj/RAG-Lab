# Resume bullets
Fill the bracketed numbers from your own `EVAL_REPORT.md`; do not claim numbers you have not measured.

- Built a from-scratch RAG system (FastAPI, Qdrant, sentence-transformers) with hybrid BM25 + dense retrieval fused via Reciprocal Rank Fusion and cross-encoder reranking, without LangChain/LlamaIndex.
- Designed a reproducible retrieval-evaluation harness (Recall@K, Precision@K, MRR, Hit@5, p50/p95 latency) using chunker-independent evidence-span labels; reranking changed Hit@5 from [X] to [Y] and MRR from [A] to [B] on [N] labelled questions.
- Implemented context-grounded answering with numbered citations (document + page), a calibrated relevance gate that refuses unanswerable questions ([Z]% correct refusals), and per-stage retrieval debugging.
- Shipped duplicate/invalid-file handling, lazy multi-config indexing for chunking and embedding comparisons, pytest suite, Docker Compose deployment, and a React dashboard.

# Interview questions
**Why did you label evidence spans instead of chunk IDs?** Chunk IDs change whenever chunking changes, so ID labels can't compare chunkers. Span overlap makes the dataset independent of the chunker.

**Why RRF instead of weighting scores?** BM25 scores and cosine similarities live on different scales; RRF uses only ranks, so no normalisation or tuning is needed and it is robust.

**Bi-encoder vs cross-encoder?** Bi-encoders embed query and passage separately (fast, precomputable, lossy). Cross-encoders read them jointly (more accurate, O(candidates) model calls per query), so they rerank only the top-N.

**How do you reduce hallucination?** Retrieve-then-answer with a strict prompt, mandatory citations, a score-based gate that skips generation when evidence is weak, and a sentinel the model emits when context is insufficient.

**How do you pick the refusal threshold?** Compare gate-score distributions for answerable vs unanswerable eval questions and place the threshold between them, trading rejection accuracy against false rejections.

**Recall@K vs Precision@K vs MRR?** Recall: did we find the needed evidence. Precision: how much of the context is useful (matters for LLM noise/cost). MRR: how early the first relevant result appears.

**Why is latency measured after a warm-up and excluding index builds?** Model loading and one-time indexing would dominate and misrepresent steady-state query latency.

**What would you improve next?** Larger, harder dataset with multi-evidence questions; LLM-judged answer faithfulness metrics; query rewriting; ANN/BM25 at scale (Qdrant sparse vectors); async eval jobs; auth.
