"""End-to-end API test using the offline 'fake' embedder/reranker (no model downloads, no LLM).
Skipped automatically if the full dependency set is not installed."""
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("qdrant_client")
pytest.importorskip("rank_bm25")
pytest.importorskip("fitz")


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    import os

    os.environ.update(DATA_DIR=str(tmp_path_factory.mktemp("data")), DEFAULT_EMBEDDING_MODEL="fake",
                      DEFAULT_RERANKER_MODEL="fake", MIN_DENSE_SCORE="0.2", MIN_RERANK_SCORE="0.3")
    from fastapi.testclient import TestClient

    from app.main import create_app

    return TestClient(create_app())


DOC = (b"Qdrant is a vector database written in Rust.\n\n"
       b"Bananas are rich in potassium and grow in tropical climates.\n\n"
       b"BM25 ranks documents using term frequency and inverse document frequency.")


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_upload_duplicate_and_invalid(client):
    r = client.post("/documents", files={"file": ("notes.txt", DOC, "text/plain")})
    assert r.status_code == 201 and r.json()["n_pages"] == 1
    assert client.post("/documents", files={"file": ("copy.txt", DOC, "text/plain")}).status_code == 409
    assert client.post("/documents", files={"file": ("x.exe", b"abc", "application/octet-stream")}).status_code == 422
    assert client.post("/documents", files={"file": ("e.txt", b"", "text/plain")}).status_code == 422
    assert client.post("/documents", files={"file": ("f.pdf", b"not a pdf", "application/pdf")}).status_code == 422
    assert len(client.get("/documents").json()) == 1


@pytest.mark.parametrize("extra", [{}, {"hybrid": True}, {"rerank": True}, {"hybrid": True, "rerank": True}])
def test_search_configs_find_the_right_chunk(client, extra):
    cfg = {"chunker": "recursive", "chunk_size": 100, "chunk_overlap": 10, "top_k": 3, **extra}
    r = client.post("/search", json={"query": "what language is Qdrant written in", "config": cfg}).json()
    assert "Rust" in r["chunks"][0]["text"]
    assert r["timings_ms"]["total"] >= 0


def test_unanswerable_is_refused_without_llm(client):
    r = client.post("/ask", json={"query": "zzz quantum entanglement spaghetti", "config": {"rerank": True}}).json()
    assert r["answered"] is False and r["citations"] == []


def test_delete(client):
    doc_id = client.get("/documents").json()[0]["id"]
    assert client.delete(f"/documents/{doc_id}").status_code == 204
    assert client.get("/documents").json() == []
    assert client.delete(f"/documents/{doc_id}").status_code == 404
