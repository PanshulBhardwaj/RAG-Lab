---
title: RAG Lab
emoji: 🔎
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
---
# RAG Lab

Document Q&A with **hybrid retrieval, cross-encoder reranking, cited answers, refusal of unanswerable questions, and a reproducible
retrieval-evaluation framework**. No LangChain/LlamaIndex: every pipeline stage is written explicitly and swappable.

- Architecture & data flow: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Evaluation report: generate with the CLI below → `docs/EVAL_REPORT.md` (not pre-filled: numbers must come from *your* runs)
- Resume bullets & interview Q&A: [docs/RESUME_AND_INTERVIEW.md](docs/RESUME_AND_INTERVIEW.md)
- API docs: Swagger UI at http://localhost:8000/docs (auto-generated from the Pydantic schemas)

## Quick start (local)

```bash
cd backend
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp ../.env.example .env                                   # add LLM_API_KEY (free Groq key: console.groq.com)
uvicorn app.main:app --reload                             # http://localhost:8000/docs
```
```bash
cd frontend && npm install && npm run dev                 # http://localhost:5173
```
First run downloads the embedding (~130 MB) and reranker (~90 MB) models. Qdrant runs **embedded** (stored in `backend/data/qdrant`)
unless `QDRANT_URL` is set. Retrieval/eval need **no LLM key**; only `/ask` does.

**Docker:** `cp .env.example backend/.env && docker compose up --build` → UI http://localhost:8080, API http://localhost:8000/docs

## Tests
```bash
cd backend && pytest -q
```
Unit tests cover chunkers (exact offsets, size bounds, coverage), metrics, RRF and dataset validity. `tests/test_api.py` runs the whole
API offline using the built-in `fake` embedder/reranker (test-only; never use for real numbers).

## Evaluation
```bash
cd backend
python -m app.evaluation.cli --presets baseline rerank hybrid hybrid_rerank --out ../docs/EVAL_REPORT.md
python -m app.evaluation.cli --presets baseline chunk_fixed_400 chunk_fixed_800 chunk_sentence_400 chunk_recursive_400   # chunking
python -m app.evaluation.cli --presets baseline embed_minilm embed_bge_base                                              # embeddings
```
Metrics: Recall@{1,3,5,10}, Precision@{1,3,5,10}, MRR, **Hit@5** (correct chunk in top 5), p50/p95 latency + per-stage means,
rejection accuracy on unanswerable questions, false-rejection rate. Relevance is judged by **evidence-span overlap**, so one labelled
dataset works for every chunker (see `backend/eval_data/README.md`). Every run stores its full `RetrievalConfig` + per-question details
(`GET /eval/runs/{id}`), and the dashboard tab runs and charts presets.

> The bundled dataset (16 answerable + 4 unanswerable, 2 short TXT files) validates the pipeline but is too small/easy for firm
> conclusions. Add real PDFs and 50+ questions before quoting numbers.

## API
| Method | Path | Purpose |
|---|---|---|
| POST | `/documents` | Upload PDF/TXT (409 duplicate, 422 invalid) |
| GET / DELETE | `/documents`, `/documents/{id}` | List / delete (removes vectors + file) |
| POST | `/search` | Retrieval only; per-stage ranks, scores, timings |
| POST | `/ask` | Retrieval + grounded answer, citations, refusal |
| GET | `/configs/presets` | Named pipeline variants |
| POST / GET | `/eval/runs`, `/eval/runs/{id}` | Run / inspect evaluations |

`RetrievalConfig` (request body `config`): `embedding_model, chunker (fixed|recursive|sentence), chunk_size, chunk_overlap, hybrid, rerank, reranker_model, top_k, candidates`.
Indexes are built lazily per (embedding model, chunking) combination, so switching configs never needs re-uploading.

## Calibrating the refusal gate
`/ask` refuses when the best reranker score (or best cosine similarity without reranking) is below `MIN_RERANK_SCORE` / `MIN_DENSE_SCORE`.
The defaults are starting points. Run the eval, look at `gate_score` for answerable vs unanswerable questions in the run details, and set
thresholds between the two distributions. The LLM is also instructed to reply `INSUFFICIENT_CONTEXT`, a second line of defence.

## Known limitations
- Scanned PDFs (no text layer) are rejected; there is no OCR. Chunks never span pages (keeps page citations exact).
- BM25 index is in-memory, rebuilt lazily after ingest/delete. Fine for thousands of chunks, not millions.
- `/eval/runs` is synchronous; first run per config builds indexes and can take a minute.
- No authentication; do not expose publicly as-is.
