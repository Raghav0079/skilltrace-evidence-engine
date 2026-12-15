"""Coordinate the end-to-end skill evidence pipeline."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from time import perf_counter
from typing import Literal

from pydantic import ValidationError

from skilltrace.backends import create_backend
from skilltrace.backends.base import CallMetrics, InvalidStructuredResponse, LLMClient, ResponseT
from skilltrace.backends.cache import CachedLLMClient
from skilltrace.config import AppConfig, load_config, load_taxonomy
from skilltrace.ingest import ingest_repo
from skilltrace.judge import judge_skill
from skilltrace.merge import merge_skills
from skilltrace.resume import parse_resume
from skilltrace.retrieve import retrieve_candidates
from skilltrace.schemas import Profile
from skilltrace.verify import verify_result


class _MetricsClient:
    """Capture cache and model usage while preserving the common client contract."""

    def __init__(self, client: LLMClient) -> None:
        self.client = client
        self.backend = client.backend
        self.model = client.model
        self.calls: list[CallMetrics] = []

    def generate(
        self,
        system: str,
        user: str,
        schema: type[ResponseT],
        temperature: float = 0.0,
    ) -> tuple[ResponseT, CallMetrics]:
        """Forward generation and retain successful call metrics."""
        started = perf_counter()
        try:
            result, metrics = self.client.generate(system, user, schema, temperature)
        except InvalidStructuredResponse as error:
            self.calls.append(
                CallMetrics(
                    model=self.model,
                    latency_s=perf_counter() - started,
                    tokens_in=error.tokens_in,
                    tokens_out=error.tokens_out,
                    retries=error.retries,
                )
            )
            raise
        except ValidationError:
            self.calls.append(
                CallMetrics(
                    model=self.model, latency_s=perf_counter() - started, tokens_in=0, tokens_out=0
                )
            )
            raise
        self.calls.append(metrics)
        return result, metrics


def run_pipeline(
    repo_urls: Sequence[str | Path],
    resume_pdf: str | Path,
    *,
    config_path: str | Path = "config.yaml",
    taxonomy_path: str | Path = "taxonomy.yaml",
    repo_revisions: Mapping[str, str] | None = None,
    backend: Literal["local", "hosted"] | None = None,
    cache_dir: str | Path = ".cache/llm",
    client: LLMClient | None = None,
) -> Profile:
    """Build a skill profile from public repositories and a resume PDF."""
    started = perf_counter()
    repositories = list(repo_urls)
    if not repositories:
        raise ValueError("At least one public repository URL is required")

    config = load_config(config_path)
    if backend is not None:
        config = AppConfig.model_validate({**config.model_dump(), "backend": backend})
    taxonomy = load_taxonomy(taxonomy_path)
    claimed_skills = parse_resume(resume_pdf, taxonomy)

    repo_metadata = []
    chunks = []
    for repo_url in repositories:
        repo_meta, repo_chunks = ingest_repo(
            repo_url,
            chunk_lines=config.chunk_lines,
            chunk_overlap=config.chunk_overlap,
            revision=(repo_revisions or {}).get(str(repo_url)),
        )
        repo_metadata.append(repo_meta)
        chunks.extend(repo_chunks)

    raw_client = client or create_backend(config)
    cached_client = CachedLLMClient(raw_client, cache_dir)
    metrics_client = _MetricsClient(cached_client)

    verified_results = []
    for skill in taxonomy.values():
        candidates = retrieve_candidates(chunks, skill, top_k=config.top_k)
        if not candidates:
            continue
        judge_result = judge_skill(metrics_client, skill, candidates)
        verified_results.append(verify_result(metrics_client, skill, judge_result, candidates))

    skills = merge_skills(taxonomy, claimed_skills, verified_results)
    calls = metrics_client.calls
    models = list(dict.fromkeys(call.model for call in calls))
    model = ", ".join(models) if models else raw_client.model
    return Profile(
        repos=repo_metadata,
        skills=skills,
        metrics={
            "backend": raw_client.backend,
            "model": model,
            "latency_s": perf_counter() - started,
            "tokens_in": sum(call.tokens_in for call in calls),
            "tokens_out": sum(call.tokens_out for call in calls),
            "llm_calls": sum(1 + call.retries for call in calls if not call.cache_hit),
            "cache_hits": sum(call.cache_hit for call in calls),
            "retries": sum(call.retries for call in calls),
        },
    )
