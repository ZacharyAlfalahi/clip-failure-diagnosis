""" Groq LLM client (OpenAI-compatible API)."""

import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

DEFAULT_MODEL = "llama-3.3-70b-versatile"


def _get_client() -> OpenAI:
    """ Create a client pointing at the Groq API."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not set. Add it to your .env file.")
    return OpenAI(base_url="https://api.groq.com/openai/v1", api_key=api_key)


def generate(prompt: str, model: str = DEFAULT_MODEL, temperature: float = 0.2, max_tokens: int = 1024) -> str:
    """ Call Groq chat completions and return the response text.

    Uses response_format=json_object to force valid JSON output.

    Raises:
        RuntimeError: If GROQ_API_KEY is not set or the request fails.
    """
    client = _get_client()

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


def check_model_available(model: str = DEFAULT_MODEL) -> bool:
    """ Check if Groq API key is configured."""
    try:
        _get_client()
        return True
    except RuntimeError:
        return False
