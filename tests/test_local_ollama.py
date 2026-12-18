"""Offline tests for structured Ollama requests, retries, and fallback."""

from types import SimpleNamespace

from ollama import ResponseError
from pydantic import BaseModel

from skilltrace.backends.local_ollama import OllamaBackend
from skilltrace.config import LocalBackendConfig


class ReplyPayload(BaseModel):
    """Small structured response used by Ollama backend tests."""

    answer: str


class FakeOllamaClient:
    """Minimal Ollama client fake that returns queued responses."""

    def __init__(self, responses: list[object]) -> None:
        self.responses = iter(responses)
        self.calls: list[dict[str, object]] = []

    def chat(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


def make_response(content: str) -> SimpleNamespace:
    """Build a minimal Ollama response carrying usage counts."""
    return SimpleNamespace(
        message=SimpleNamespace(content=content),
        prompt_eval_count=3,
        eval_count=2,
    )


def test_invalid_json_retries_then_validates() -> None:
    """Malformed model output is retried and token usage is accumulated."""
    client = FakeOllamaClient([make_response("not json"), make_response('{"answer":"ok"}')])
    backend = OllamaBackend(
        LocalBackendConfig(
            model="qwen2.5-coder:7b",
            fallback_model="qwen2.5-coder:3b",
            num_ctx=4096,
        ),
        client=client,
    )

    result, metrics = backend.generate("system", "user", ReplyPayload)

    assert result.answer == "ok"
    assert metrics.retries == 1
    assert metrics.tokens_in == 6
    assert metrics.tokens_out == 4
    assert len(client.calls) == 2
    assert client.calls[0]["format"] == ReplyPayload.model_json_schema()
    assert client.calls[0]["options"] == {
        "num_ctx": 4096,
        "temperature": 0.0,
    }


def test_ollama_output_limit_is_forwarded_to_generation() -> None:
    """Configured output limits prevent unbounded local generations."""
    client = FakeOllamaClient([make_response('{"answer":"ok"}')])
    backend = OllamaBackend(
        LocalBackendConfig(
            model="qwen2.5-coder:3b",
            num_ctx=4096,
            num_predict=2048,
        ),
        client=client,
    )

    backend.generate("system", "user", ReplyPayload)

    assert client.calls[0]["options"] == {
        "num_ctx": 4096,
        "temperature": 0.0,
        "num_predict": 2048,
    }


def test_ollama_response_error_uses_configured_fallback() -> None:
    """A primary model response error triggers the configured smaller model."""
    client = FakeOllamaClient(
        [
            ResponseError("primary unavailable", status_code=404),
            make_response('{"answer":"fallback"}'),
        ]
    )
    backend = OllamaBackend(
        LocalBackendConfig(
            model="qwen2.5-coder:7b",
            fallback_model="qwen2.5-coder:3b",
        ),
        client=client,
    )

    result, metrics = backend.generate("system", "user", ReplyPayload)

    assert result.answer == "fallback"
    assert metrics.model == "qwen2.5-coder:3b"
    assert metrics.retries == 1
    assert client.calls[0]["model"] == "qwen2.5-coder:7b"
    assert client.calls[1]["model"] == "qwen2.5-coder:3b"
