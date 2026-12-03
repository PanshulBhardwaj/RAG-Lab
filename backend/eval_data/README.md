# Evaluation dataset

`questions.jsonl` — one JSON object per line:

```json
{"id": "q001", "question": "...", "doc": "rag_handbook.txt",
 "evidence": [{"page": 1, "text": "exact sentence(s) that answer the question"}],
 "answerable": true}
```

## Labelling rules
1. Label **evidence text**, never chunk IDs. A retrieved chunk is relevant if it is from the same document and page and covers
   >= 50% of the evidence characters. This keeps the dataset valid for every chunking strategy.
2. `evidence.text` must be copied from the document (whitespace differences are tolerated). `pytest` fails if any evidence cannot be located.
3. Write questions as **paraphrases**, not copies of the evidence sentence, otherwise you only measure keyword overlap.
4. Unanswerable questions have `"answerable": false`, no evidence, and must not be answerable from any corpus document
   (include some on-topic-but-absent questions as hard negatives).
5. Corpus: `docs/*.txt|pdf`. They are ingested with `source=eval` and never appear in the user library.

## Current size and limits
16 answerable + 4 unanswerable over two short TXT documents. This is a **starter set**: good enough to validate the pipeline, too small
and too easy (single-page, ~600-char paragraphs) for strong conclusions. Before drawing conclusions, add 2-3 real PDFs
(e.g. arXiv papers) and grow to 50+ questions including multi-evidence and keyword-heavy ones.
