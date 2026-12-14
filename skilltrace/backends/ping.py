"""Send a structured test request to the configured local Ollama model."""

import json

from pydantic import BaseModel

from skilltrace.backends.hosted_openai import create_hosted_backend
from skilltrace.backends.local_ollama import OllamaBackend
from skilltrace.config import load_config


class PingResponse(BaseModel):
    """Expected structured response from the ping request."""

    ok: bool
    message: str


def main() -> None:
    """Run one structured request against the configured backend."""
    config = load_config()
    backend = (
        OllamaBackend(config.local)
        if config.backend == "local"
        else create_hosted_backend(config.hosted)
    )
    result, metrics = backend.generate(
        system="Return a short response matching the requested JSON schema.",
        user='Return {"ok": true, "message": "Ollama is ready"}.',
        schema=PingResponse,
    )
    print(json.dumps({"response": result.model_dump(), "metrics": metrics.model_dump()}, indent=2))


if __name__ == "__main__":
    main()
