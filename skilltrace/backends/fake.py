"""Deterministic backend for offline tests."""

from collections.abc import Iterable

from pydantic import BaseModel

from skilltrace.backends.base import CallMetrics, ResponseT

FakeResponse = BaseModel | dict[str, object] | str | Exception


class FakeBackend:
    """Return queued, schema-validated responses without making network calls."""

    backend = "fake"

    def __init__(
        self,
        responses: Iterable[FakeResponse],
        *,
        model: str = "fake",
        tokens_in: int = 0,
        tokens_out: int = 0,
    ) -> None:
        self.model = model
        self._responses = iter(responses)
        self._tokens_in = tokens_in
        self._tokens_out = tokens_out
        self.calls = 0

    def generate(
        self,
        system: str,
        user: str,
        schema: type[ResponseT],
        temperature: float = 0.0,
    ) -> tuple[ResponseT, CallMetrics]:
        """Consume and validate the next canned response."""
        del system, user, temperature
        self.calls += 1
        try:
            response = next(self._responses)
        except StopIteration as exc:
            raise RuntimeError("FakeBackend has no more canned responses") from exc

        if isinstance(response, Exception):
            raise response
        if isinstance(response, str):
            result = schema.model_validate_json(response)
        elif isinstance(response, BaseModel):
            result = schema.model_validate(response.model_dump(mode="python"))
        else:
            result = schema.model_validate(response)

        metrics = CallMetrics(
            model=self.model,
            latency_s=0,
            tokens_in=self._tokens_in,
            tokens_out=self._tokens_out,
        )
        return result, metrics
