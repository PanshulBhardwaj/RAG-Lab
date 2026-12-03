import logging

import httpx

from app.core.config import get_settings
from app.core.errors import LLMError

log = logging.getLogger(__name__)


def chat(messages: list[dict], temperature: float = 0.0) -> str:
    """Any OpenAI-compatible /chat/completions endpoint (Groq, Ollama, Gemini-compat, OpenAI)."""
    s = get_settings()
    if not s.llm_api_key:
        raise LLMError("LLM_API_KEY is not set. Configure backend/.env (see .env.example).")
    try:
        r = httpx.post(
            f"{s.llm_base_url.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {s.llm_api_key}"},
            json={"model": s.llm_model, "messages": messages, "temperature": temperature},
            timeout=60,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()
    except httpx.HTTPStatusError as e:
        raise LLMError(f"LLM provider returned {e.response.status_code}: {e.response.text[:200]}") from e
    except (httpx.HTTPError, KeyError, ValueError) as e:
        raise LLMError(f"LLM request failed: {e}") from e
