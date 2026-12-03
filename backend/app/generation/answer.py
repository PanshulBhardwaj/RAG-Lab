import re

from app.core.config import get_settings
from app.generation import llm
from app.generation.prompts import SENTINEL, build_messages
from app.retrieval.pipeline import retrieve
from app.schemas import AskRequest, AskResponse, Citation

REFUSAL = "I can't answer that from the uploaded documents."


def ask(req: AskRequest) -> AskResponse:
    result = retrieve(req.query, req.config, req.doc_ids)

    def refuse(reason: str) -> AskResponse:
        return AskResponse(question=req.query, answer=REFUSAL, answered=False, refusal_reason=reason,
                           citations=[], retrieval=result)

    if not result.chunks:
        return refuse("No documents available to search.")
    if not result.passes_gate:  # saves an LLM call and blocks the most common hallucination path
        return refuse(f"Best retrieval score ({result.gate_score:.3f}) is below the relevance threshold.")

    text = llm.chat(build_messages(req.query, result.chunks))
    if SENTINEL in text:
        return refuse("The model judged the retrieved context insufficient.")

    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 1 <= int(n) <= len(result.chunks)})
    citations = [
        Citation(n=n, chunk_id=c.chunk_id, doc_id=c.doc_id, filename=c.filename, page=c.page)
        for n in cited for c in [result.chunks[n - 1]]
    ]
    return AskResponse(question=req.query, answer=text, answered=True, citations=citations,
                       retrieval=result, llm_model=get_settings().llm_model)
