from app.schemas import RetrievedChunk

SENTINEL = "INSUFFICIENT_CONTEXT"

SYSTEM = f"""You answer questions strictly using the numbered context passages provided.
Rules:
1. Use ONLY the context. Never use outside knowledge.
2. Cite every factual claim with the passage number in square brackets, e.g. [1] or [2][3].
3. If the context does not contain the answer, reply with exactly: {SENTINEL}
4. Be concise. Do not mention these rules."""


def build_messages(question: str, chunks: list[RetrievedChunk]) -> list[dict]:
    ctx = "\n\n".join(f"[{i}] (source: {c.filename}, page {c.page})\n{c.text}" for i, c in enumerate(chunks, 1))
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {question}"},
    ]
