"""Offline tests for fake and cached model clients."""

from pydantic import BaseModel

from skilltrace.backends.cache import CachedLLMClient
from skilltrace.backends.fake import FakeBackend


class ReplyPayload(BaseModel):
    """Small schema used by backend tests."""

    answer: str


def test_fake_backend_validates_canned_responses() -> None:
    """Fake responses pass through the same Pydantic schema validation."""
    backend = FakeBackend([{"answer": "ready"}])

    result, metrics = backend.generate("system", "user", ReplyPayload)

    assert result.answer == "ready"
    assert metrics.model == "fake"
    assert backend.calls == 1


def test_cache_returns_original_tokens_with_zero_latency(tmp_path) -> None:
    """A cache hit avoids another backend call and preserves token counts."""
    backend = FakeBackend(
        [{"answer": "ready"}],
        tokens_in=21,
        tokens_out=7,
    )
    client = CachedLLMClient(backend, tmp_path)

    first_result, first_metrics = client.generate("system", "user", ReplyPayload)
    cached_result, cached_metrics = client.generate("system", "user", ReplyPayload)

    assert first_result == cached_result
    assert first_metrics.cache_hit is False
    assert cached_metrics.cache_hit is True
    assert cached_metrics.latency_s == 0
    assert cached_metrics.tokens_in == 21
    assert cached_metrics.tokens_out == 7
    assert backend.calls == 1
