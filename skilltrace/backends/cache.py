"""Disk cache wrapper for LLM backend responses."""

import hashlib
import json
from pathlib import Path

from pydantic import BaseModel

from skilltrace.backends.base import CallMetrics, LLMClient, ResponseT


class CachedLLMClient:
    """Cache validated responses under a key derived from request inputs."""

    def __init__(
        self,
        client: LLMClient,
        cache_dir: str | Path = ".cache/llm",
    ) -> None:
        self.client = client
        self.backend = client.backend
        self.model = client.model
        self.cache_dir = Path(cache_dir)

    def generate(
        self,
        system: str,
        user: str,
        schema: type[ResponseT],
        temperature: float = 0.0,
    ) -> tuple[ResponseT, CallMetrics]:
        """Return a cached response or call the wrapped backend and save it."""
        key = self._cache_key(system, user, schema, temperature)
        cache_path = self.cache_dir / f"{key}.json"
        if cache_path.exists():
            return self._load(cache_path, schema)

        result, metrics = self.client.generate(system, user, schema, temperature)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(
                {
                    "response": result.model_dump(mode="json"),
                    "metrics": metrics.model_dump(mode="json"),
                },
                ensure_ascii=False,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        return result, metrics

    def _cache_key(
        self,
        system: str,
        user: str,
        schema: type[BaseModel],
        temperature: float,
    ) -> str:
        request = {
            "backend": self.backend,
            "model": self.model,
            "system": system,
            "user": user,
            "temperature": temperature,
            "schema_json": schema.model_json_schema(),
        }
        content = json.dumps(request, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    @staticmethod
    def _load(cache_path: Path, schema: type[ResponseT]) -> tuple[ResponseT, CallMetrics]:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        result = schema.model_validate(cached["response"])
        stored_metrics = CallMetrics.model_validate(cached["metrics"])
        metrics = stored_metrics.model_copy(
            update={"latency_s": 0.0, "retries": 0, "cache_hit": True}
        )
        return result, metrics
