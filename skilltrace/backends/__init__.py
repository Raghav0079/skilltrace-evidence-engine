"""LLM backend implementations and shared interfaces."""

from skilltrace.backends.base import LLMClient
from skilltrace.backends.hosted_openai import create_hosted_backend
from skilltrace.backends.local_ollama import OllamaBackend
from skilltrace.config import AppConfig


def create_backend(config: AppConfig) -> LLMClient:
    """Create the configured local or hosted language-model client."""
    if config.backend == "local":
        return OllamaBackend(config.local)
    return create_hosted_backend(config.hosted)
