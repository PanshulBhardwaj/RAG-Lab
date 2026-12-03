from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env", extra="ignore")

    data_dir: Path = BASE_DIR / "data"
    eval_dir: Path = BASE_DIR / "eval_data"
    log_level: str = "INFO"
    max_upload_mb: int = 25
    qdrant_url: str = ""
    default_embedding_model: str = "BAAI/bge-small-en-v1.5"
    default_reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_api_key: str = ""
    llm_model: str = "llama-3.1-8b-instant"
    min_dense_score: float = 0.45
    min_rerank_score: float = 0.05
    cors_origins: str = "http://localhost:5173"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "rag.sqlite"

    @property
    def qdrant_path(self) -> Path:
        return self.data_dir / "qdrant"


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.data_dir.mkdir(parents=True, exist_ok=True)
    s.uploads_dir.mkdir(parents=True, exist_ok=True)
    return s
