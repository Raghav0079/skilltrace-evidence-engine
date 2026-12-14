"""Hosted OpenAI-compatible clients for Gemini, Groq, and NVIDIA NIM."""

import json
import os
import threading
import time
from email.utils import parsedate_to_datetime
from time import perf_counter
from typing import Callable

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError
from openai.types.chat import ChatCompletion

from skilltrace.backends.base import (
    CallMetrics,
    InvalidStructuredResponse,
    ResponseT,
    parse_structured_response,
)
from skilltrace.config import HostedBackendConfig, HostedProviderConfig


class HostedOpenAIBackend:
    """Call a hosted OpenAI-compatible endpoint with rate-limit-aware retries."""

    backend = "hosted"

    def __init__(
        self,
        provider: str,
        config: HostedProviderConfig,
        api_key: str,
        *,
        client: OpenAI | None = None,
        min_delay_s: float | None = None,
        max_retries: int = 2,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not api_key:
            raise ValueError("api_key must not be empty")
        configured_delay = min_delay_s if min_delay_s is not None else config.min_delay_s
        if configured_delay is None:
            configured_delay = 2.0
        if configured_delay < 0:
            raise ValueError("min_delay_s must be non-negative")
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")

        self.provider = provider
        self.backend = f"hosted:{provider}"
        self.model = config.model
        self.min_delay_s = configured_delay
        self.max_retries = max_retries
        self.client = client or OpenAI(
            api_key=api_key,
            base_url=str(config.base_url),
            max_retries=0,
        )
        self._sleep = sleep
        self._clock = clock
        self._last_request_at: float | None = None
        self._request_lock = threading.Lock()

    def generate(
        self,
        system: str,
        user: str,
        schema: type[ResponseT],
        temperature: float = 0.0,
    ) -> tuple[ResponseT, CallMetrics]:
        """Return a parsed model response, retrying HTTP 429 responses."""
        schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
        structured_system = (
            f"{system}\n\nReturn only a JSON object matching this JSON Schema:\n{schema_json}"
        )
        started = perf_counter()
        retries = 0

        while True:
            try:
                response = self._chat_completion(
                    structured_system,
                    user,
                    temperature,
                )
                break
            except RateLimitError as exc:
                if retries >= self.max_retries:
                    raise
                retry_delay = self._retry_after_seconds(exc, retries)
                self._sleep(retry_delay)
                retries += 1

        content = response.choices[0].message.content or ""
        try:
            result = parse_structured_response(content, schema)
        except InvalidStructuredResponse as exc:
            raise InvalidStructuredResponse(
                str(exc),
                retries=retries,
                tokens_in=response.usage.prompt_tokens if response.usage else 0,
                tokens_out=response.usage.completion_tokens if response.usage else 0,
            ) from exc

        metrics = CallMetrics(
            model=self.model,
            latency_s=perf_counter() - started,
            tokens_in=response.usage.prompt_tokens if response.usage else 0,
            tokens_out=response.usage.completion_tokens if response.usage else 0,
            retries=retries,
        )
        return result, metrics

    def _chat_completion(
        self,
        system: str,
        user: str,
        temperature: float,
    ) -> ChatCompletion:
        """Serialize calls and enforce a minimum delay between request starts."""
        with self._request_lock:
            now = self._clock()
            if self._last_request_at is not None:
                wait = self.min_delay_s - (now - self._last_request_at)
                if wait > 0:
                    self._sleep(wait)
            self._last_request_at = self._clock()
            return self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                response_format={"type": "json_object"},
                temperature=temperature,
            )

    @staticmethod
    def _retry_after_seconds(error: RateLimitError, retries: int) -> float:
        """Read Retry-After headers, falling back to exponential backoff."""
        headers = error.response.headers
        retry_after_ms = headers.get("retry-after-ms")
        if retry_after_ms is not None:
            try:
                return max(float(retry_after_ms) / 1000, 0)
            except ValueError:
                pass

        retry_after = headers.get("retry-after")
        if retry_after is not None:
            try:
                return max(float(retry_after), 0)
            except ValueError:
                try:
                    retry_at = parsedate_to_datetime(retry_after).timestamp()
                    return max(retry_at - time.time(), 0)
                except (TypeError, ValueError, OverflowError):
                    pass

        return 2**retries


def create_hosted_backend(
    config: HostedBackendConfig,
    *,
    client: OpenAI | None = None,
    max_retries: int = 2,
) -> HostedOpenAIBackend:
    """Build the selected hosted client using its configured environment key."""
    load_dotenv()
    provider_config = config.selected
    api_key = os.getenv(provider_config.api_key_env)
    if not api_key:
        raise RuntimeError(
            f"Missing API key: set {provider_config.api_key_env} in the environment or .env"
        )
    return HostedOpenAIBackend(
        provider=config.provider,
        config=provider_config,
        api_key=api_key,
        client=client,
        min_delay_s=(
            provider_config.min_delay_s if provider_config.min_delay_s is not None else 2.0
        ),
        max_retries=max_retries,
    )
