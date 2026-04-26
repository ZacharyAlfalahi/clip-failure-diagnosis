""" Ollama LLM client (OpenAI-compatible API)."""

import re
import time

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

OLLAMA_BASE_URL = "http://localhost:11434/v1"
OLLAMA_API_KEY = "ollama"
DEFAULT_MODEL = "llama3.2"
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_DELAY_SECONDS = 2.0


def _get_client() -> OpenAI:
    """Create a client pointing at the local Ollama OpenAI-compatible API."""
    return OpenAI(base_url=OLLAMA_BASE_URL, api_key=OLLAMA_API_KEY)


def _extract_retry_delay_seconds(exc: Exception) -> float | None:
    """Parse OpenAI-compatible rate-limit messages for a suggested retry delay."""
    text = str(exc)
    match = re.search(r"try again in\s+([0-9]+(?:\.[0-9]+)?)s", text, flags=re.IGNORECASE)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            return None
    return None


def _is_retryable_rate_limit(exc: Exception) -> bool:
    """Return True when an exception looks like a transient 429."""
    status_code = getattr(exc, "status_code", None)
    if status_code == 429:
        return True
    response = getattr(exc, "response", None)
    if response is not None and getattr(response, "status_code", None) == 429:
        return True
    text = str(exc).lower()
    return "rate limit" in text or "429" in text


def generate(
    prompt: str,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_delay_seconds: float = DEFAULT_RETRY_DELAY_SECONDS,
) -> str:
    """Call Ollama chat completions and return the response text.

    Uses response_format=json_object to force valid JSON output.

    Raises:
        Exception: If Ollama is not running, the model is unavailable, or the request fails.
    """
    client = _get_client()
    attempts = max(1, max_retries)

    for attempt in range(1, attempts + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "You are a dataset analysis assistant. Respond only with valid JSON."},
                    {"role": "user", "content": prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
            )
            return response.choices[0].message.content
        except Exception as exc:
            if attempt >= attempts or not _is_retryable_rate_limit(exc):
                raise
            retry_after = _extract_retry_delay_seconds(exc)
            sleep_seconds = retry_after if retry_after is not None else retry_delay_seconds * attempt
            time.sleep(max(sleep_seconds, 0.0))

    raise RuntimeError("LLM generation failed unexpectedly without returning or raising.")


def check_model_available(model: str = DEFAULT_MODEL) -> bool:
    """Check whether the local Ollama endpoint is reachable."""
    try:
        client = _get_client()
        client.models.list()
        return True
    except Exception:
        return False
