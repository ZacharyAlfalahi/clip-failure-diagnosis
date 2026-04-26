"""Tests for llm_client retry behavior."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from inference import llm_client


class DummyRateLimitError(Exception):
    """Small stand-in for an API 429 error."""

    def __init__(self, message: str, status_code: int = 429) -> None:
        super().__init__(message)
        self.status_code = status_code


class TestRetryHelpers:

    def test_extract_retry_delay_seconds(self) -> None:
        exc = DummyRateLimitError("Please try again in 8.074999999s.")
        assert llm_client._extract_retry_delay_seconds(exc) == pytest.approx(8.074999999)

    def test_is_retryable_rate_limit(self) -> None:
        exc = DummyRateLimitError("Rate limit reached")
        assert llm_client._is_retryable_rate_limit(exc) is True


class TestGenerate:

    def test_retries_on_rate_limit_and_returns_content(self, monkeypatch) -> None:
        monkeypatch.setenv("GROQ_API_KEY", "test-key")

        response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))]
        )
        create = MagicMock(side_effect=[
            DummyRateLimitError("Please try again in 0.25s."),
            response,
        ])
        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )

        monkeypatch.setattr(llm_client, "_get_client", lambda: fake_client)
        sleep_calls = []
        monkeypatch.setattr(llm_client.time, "sleep", lambda secs: sleep_calls.append(secs))

        result = llm_client.generate("hello", max_retries=2)

        assert result == '{"ok": true}'
        assert create.call_count == 2
        assert sleep_calls == [pytest.approx(0.25)]

    def test_raises_after_exhausting_rate_limit_retries(self, monkeypatch) -> None:
        monkeypatch.setenv("GROQ_API_KEY", "test-key")

        create = MagicMock(side_effect=[
            DummyRateLimitError("Rate limit reached"),
            DummyRateLimitError("Rate limit reached"),
        ])
        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )

        monkeypatch.setattr(llm_client, "_get_client", lambda: fake_client)
        monkeypatch.setattr(llm_client.time, "sleep", lambda secs: None)

        with pytest.raises(DummyRateLimitError):
            llm_client.generate("hello", max_retries=2, retry_delay_seconds=0.01)
