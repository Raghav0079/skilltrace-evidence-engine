"""Offline tests for hosted OpenAI-compatible provider support."""

from types import SimpleNamespace

import httpx
import pytest
from openai import RateLimitError
from pydantic import BaseModel

from skilltrace.backends.hosted_openai import (
    HostedOpenAIBackend,
    create_hosted_backend,
)
from skilltrace.config import HostedBackendConfig, HostedProviderConfig


class ReplyPayload(BaseModel):
    """Structured output used by hosted backend tests."""

    answer: str


def hosted_config(
    *,
    provider: str = "nvidia",
    model: str = "test-model",
    min_delay_s: float | None = 0,
) -> HostedBackendConfig:
    """Build provider settings without loading project credentials."""
    settings = HostedProviderConfig(
        base_url="https://api.example.test/v1",
        api_key_env="TEST_PROVIDER_API_KEY",
        model=model,
        min_delay_s=min_delay_s,
    )
    return HostedBackendConfig(
        provider=provider,
        gemini=settings,
        groq=settings,
        nvidia=settings,
    )


def completion(content: str) -> SimpleNamespace:
    """Build an OpenAI-compatible completion with usage metrics."""
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(prompt_tokens=17, completion_tokens=5),
    )


class FakeOpenAIClient:
    """Minimal compatible client with a queue of results and exceptions."""

    def __init__(self, results: list[object]) -> None:
        self.results = iter(results)
        self.calls: list[dict[str, object]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        result = next(self.results)
        if isinstance(result, Exception):
            raise result
        return result


def test_hosted_backend_uses_json_mode_and_validates_schema() -> None:
    """Requests ask for JSON and Pydantic validates returned model content."""
    client = FakeOpenAIClient([completion('{"answer":"ok"}')])
    backend = HostedOpenAIBackend(
        "nvidia",
        hosted_config().nvidia,
        "not-a-real-key",
        client=client,
    )

    result, metrics = backend.generate("system", "user", ReplyPayload)

    assert result.answer == "ok"
    assert metrics.model == "test-model"
    assert metrics.tokens_in == 17
    assert metrics.tokens_out == 5
    assert backend.backend == "hosted:nvidia"
    assert client.calls[0]["response_format"] == {"type": "json_object"}
    assert "JSON Schema" in client.calls[0]["messages"][0]["content"]


def test_hosted_backend_honors_retry_after_on_429() -> None:
    """A 429 retries after the provider's Retry-After value."""
    request = httpx.Request("POST", "https://api.example.test/v1/chat/completions")
    response = httpx.Response(429, headers={"retry-after": "3"}, request=request)
    error = RateLimitError("rate limited", response=response, body={"error": "limited"})
    client = FakeOpenAIClient([error, completion('{"answer":"recovered"}')])
    sleeps: list[float] = []
    backend = HostedOpenAIBackend(
        "groq",
        hosted_config(provider="groq").groq,
        "not-a-real-key",
        client=client,
        min_delay_s=0,
        sleep=sleeps.append,
    )

    result, metrics = backend.generate("system", "user", ReplyPayload)

    assert result.answer == "recovered"
    assert metrics.retries == 1
    assert sleeps == [3.0]
    assert len(client.calls) == 2


def test_hosted_backend_uses_exponential_backoff_without_retry_after() -> None:
    """A 429 without Retry-After uses bounded exponential retries."""
    request = httpx.Request("POST", "https://api.example.test/v1/chat/completions")
    response = httpx.Response(429, request=request)
    error = RateLimitError("rate limited", response=response, body={"error": "limited"})
    client = FakeOpenAIClient([error, error, completion('{"answer":"recovered"}')])
    sleeps: list[float] = []
    backend = HostedOpenAIBackend(
        "gemini",
        hosted_config(provider="gemini").gemini,
        "not-a-real-key",
        client=client,
        min_delay_s=0,
        max_retries=2,
        sleep=sleeps.append,
    )

    result, metrics = backend.generate("system", "user", ReplyPayload)

    assert result.answer == "recovered"
    assert metrics.retries == 2
    assert sleeps == [1, 2]


def test_hosted_backend_enforces_minimum_spacing_between_calls() -> None:
    """Configured provider delay is applied between hosted request starts."""
    client = FakeOpenAIClient([completion('{"answer":"first"}'), completion('{"answer":"second"}')])
    now = 0.0
    sleeps: list[float] = []

    def clock() -> float:
        return now

    def sleep(seconds: float) -> None:
        nonlocal now
        sleeps.append(seconds)
        now += seconds

    backend = HostedOpenAIBackend(
        "nvidia",
        hosted_config(min_delay_s=0.5).nvidia,
        "not-a-real-key",
        client=client,
        sleep=sleep,
        clock=clock,
    )

    backend.generate("system", "first", ReplyPayload)
    backend.generate("system", "second", ReplyPayload)

    assert sleeps == [0.5]


def test_factory_uses_selected_provider_environment_key(monkeypatch) -> None:
    """The selected provider controls its endpoint, model, and API-key variable."""
    settings = HostedProviderConfig(
        base_url="https://integrate.api.nvidia.com/v1",
        api_key_env="NVIDIA_API_KEY",
        model="nvidia/nemotron-test",
        min_delay_s=1.5,
    )
    config = HostedBackendConfig(
        provider="nvidia",
        gemini=settings,
        groq=settings,
        nvidia=settings,
    )
    monkeypatch.setenv("NVIDIA_API_KEY", "test-token")
    client = FakeOpenAIClient([])

    backend = create_hosted_backend(config, client=client)

    assert backend.provider == "nvidia"
    assert backend.model == "nvidia/nemotron-test"
    assert backend.min_delay_s == 1.5


def test_factory_reports_missing_api_key_without_secret(monkeypatch) -> None:
    """Missing credentials fail explicitly and identify only the env-var name."""
    monkeypatch.delenv("TEST_PROVIDER_API_KEY", raising=False)
    monkeypatch.setattr("skilltrace.backends.hosted_openai.load_dotenv", lambda: False)
    config = hosted_config(provider="nvidia")

    with pytest.raises(RuntimeError, match="TEST_PROVIDER_API_KEY"):
        create_hosted_backend(config)
