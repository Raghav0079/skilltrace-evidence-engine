"""Local Ollama backend with structured output retries and configured fallback."""

from time import perf_counter

from ollama import Client, ResponseError

from skilltrace.backends.base import (
    CallMetrics,
    InvalidStructuredResponse,
    ResponseT,
    parse_structured_response,
)
from skilltrace.config import LocalBackendConfig


class OllamaBackend:
    """Generate structured responses from the configured local Ollama model."""

    backend = "ollama"

    def __init__(
        self,
        config: LocalBackendConfig,
        *,
        client: Client | None = None,
        max_retries: int = 2,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        self.model = config.model
        self.fallback_model = config.fallback_model
        self.num_ctx = config.num_ctx
        self.num_predict = config.num_predict
        self.client = client or Client(host="http://localhost:11434")
        self.max_retries = max_retries

    def generate(
        self,
        system: str,
        user: str,
        schema: type[ResponseT],
        temperature: float = 0.0,
    ) -> tuple[ResponseT, CallMetrics]:
        """Generate typed output, using the configured fallback after primary failure."""
        started = perf_counter()
        retries = 0
        tokens_in = 0
        tokens_out = 0
        used_model = self.model

        try:
            result, call_retries, call_tokens_in, call_tokens_out = self._generate_for_model(
                self.model, system, user, schema, temperature
            )
            retries += call_retries
            tokens_in += call_tokens_in
            tokens_out += call_tokens_out
        except (ResponseError, InvalidStructuredResponse) as primary_error:
            if not self.fallback_model or self.fallback_model == self.model:
                raise

            retries += 1
            if isinstance(primary_error, InvalidStructuredResponse):
                retries += primary_error.retries
                tokens_in += primary_error.tokens_in
                tokens_out += primary_error.tokens_out
            used_model = self.fallback_model
            try:
                result, call_retries, call_tokens_in, call_tokens_out = self._generate_for_model(
                    self.fallback_model, system, user, schema, temperature
                )
            except (ResponseError, InvalidStructuredResponse) as fallback_error:
                if isinstance(fallback_error, InvalidStructuredResponse):
                    tokens_in += fallback_error.tokens_in
                    tokens_out += fallback_error.tokens_out
                    retries += fallback_error.retries
                raise fallback_error from primary_error
            retries += call_retries
            tokens_in += call_tokens_in
            tokens_out += call_tokens_out

        metrics = CallMetrics(
            model=used_model,
            latency_s=perf_counter() - started,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            retries=retries,
        )
        return result, metrics

    def _generate_for_model(
        self,
        model: str,
        system: str,
        user: str,
        schema: type[ResponseT],
        temperature: float,
    ) -> tuple[ResponseT, int, int, int]:
        retries = 0
        tokens_in = 0
        tokens_out = 0
        retry_user = user
        options: dict[str, int | float] = {
            "num_ctx": self.num_ctx,
            "temperature": temperature,
        }
        if self.num_predict is not None:
            options["num_predict"] = self.num_predict

        while True:
            response = self.client.chat(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": retry_user},
                ],
                format=schema.model_json_schema(),
                options=options,
            )
            tokens_in += response.prompt_eval_count or 0
            tokens_out += response.eval_count or 0

            try:
                result = parse_structured_response(response.message.content or "", schema)
            except InvalidStructuredResponse as exc:
                if retries >= self.max_retries:
                    raise InvalidStructuredResponse(
                        str(exc),
                        retries=retries,
                        tokens_in=tokens_in,
                        tokens_out=tokens_out,
                    ) from exc
                retries += 1
                retry_user = (
                    f"{user}\n\nYour previous response was invalid. "
                    "Return a corrected response matching the requested JSON schema only."
                )
                continue

            return result, retries, tokens_in, tokens_out
