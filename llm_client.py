""" Ollama LLM client for local Llama inference (OpenAI-compatible API)."""

from openai import OpenAI

DEFAULT_MODEL = "llama3.2"


def _get_client():
    """ Create a client pointing at the local Ollama server."""
    return OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")


def generate(prompt, model=DEFAULT_MODEL, temperature=0.2, max_tokens=1024):
    """
    Call Ollama chat completions and return the response text.

    Uses response_format=json_object to force valid JSON output.

    Raises:
        RuntimeError: If Ollama is not running or the request fails.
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


def check_model_available(model=DEFAULT_MODEL):
    """ Check if Ollama is reachable."""
    try:
        client = _get_client()
        client.models.list()
        return True
    except Exception:
        return False
