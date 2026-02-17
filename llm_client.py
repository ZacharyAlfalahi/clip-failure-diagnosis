""" OpenAI API client for LLM generation."""

import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

DEFAULT_MODEL = "gpt-4o-mini"


def _get_client():
    """ Create an OpenAI client using the OPENAI_API_KEY env variable."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY environment variable is not set. "
            "Set it with: export OPENAI_API_KEY='your-key-here'"
        )
    return OpenAI(api_key=api_key)


def generate(prompt, model=DEFAULT_MODEL, temperature=0.2, max_tokens=1024):
    """
    Call OpenAI chat completions and return the response text.

    Uses response_format=json_object to force valid JSON output.

    Raises:
        RuntimeError: If the API key is missing or the request fails.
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
    """ Check if the API key is set and the client can be created."""
    try:
        _get_client()
        return True
    except RuntimeError:
        return False
