"""Shared interface, metrics, and structured response errors for LLM backends."""

from typing import Protocol, TypeVar

from pydantic import BaseModel, Field, ValidationError

ResponseT = TypeVar("ResponseT", bound=BaseModel)


class CallMetrics(BaseModel):
    """Usage and latency recorded for a single generation request."""

    model: str
    latency_s: float = Field(ge=0)
    tokens_in: int = Field(ge=0)
    tokens_out: int = Field(ge=0)
    retries: int = Field(default=0, ge=0)
    cache_hit: bool = False


class LLMClient(Protocol):
    """Common contract implemented by real and fake model clients."""

    backend: str
    model: str

    def generate(
        self,
        system: str,
        user: str,
        schema: type[ResponseT],
        temperature: float = 0.0,
    ) -> tuple[ResponseT, CallMetrics]:
        """Return a schema-validated response and its usage metrics."""


class InvalidStructuredResponse(ValueError):
    """Raised when a model's response cannot be validated against its schema."""

    def __init__(
        self,
        message: str,
        *,
        retries: int = 0,
        tokens_in: int = 0,
        tokens_out: int = 0,
    ) -> None:
        super().__init__(message)
        self.retries = retries
        self.tokens_in = tokens_in
        self.tokens_out = tokens_out


def parse_structured_response(content: str, schema: type[ResponseT]) -> ResponseT:
    """Parse JSON content into the requested Pydantic response model."""
    try:
        return schema.model_validate_json(content)
    except ValidationError as exc:
        raise InvalidStructuredResponse(
            f"Model response did not match {schema.__name__}: {exc}"
        ) from exc
