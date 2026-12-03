from app.schemas import RetrievalConfig

PRESETS: dict[str, dict] = {
    "baseline": {},
    "rerank": {"rerank": True},
    "hybrid": {"hybrid": True},
    "hybrid_rerank": {"hybrid": True, "rerank": True},
    "chunk_fixed_400": {"chunker": "fixed", "chunk_size": 400, "chunk_overlap": 50},
    "chunk_fixed_800": {"chunker": "fixed", "chunk_size": 800, "chunk_overlap": 100},
    "chunk_sentence_400": {"chunker": "sentence", "chunk_size": 400, "chunk_overlap": 100},
    "chunk_recursive_400": {"chunker": "recursive", "chunk_size": 400, "chunk_overlap": 50},
    "embed_minilm": {"embedding_model": "sentence-transformers/all-MiniLM-L6-v2"},
    "embed_bge_base": {"embedding_model": "BAAI/bge-base-en-v1.5"},
}


def preset_config(name: str) -> RetrievalConfig:
    if name not in PRESETS:
        raise KeyError(f"Unknown preset '{name}'. Available: {', '.join(PRESETS)}")
    return RetrievalConfig(**PRESETS[name])
