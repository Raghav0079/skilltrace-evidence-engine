"""Coordinate pinned-repository evaluation runs."""

from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import pymupdf
import yaml
from pydantic import BaseModel, ConfigDict, Field

from eval.metrics import (
    CitationMetrics,
    EvaluationMetrics,
    LevelMetrics,
    RepoLabel,
    evaluate_predictions,
    score_skill_presence,
)
from skilltrace.backends import create_backend
from skilltrace.backends.base import CallMetrics, LLMClient, ResponseT
from skilltrace.backends.cache import CachedLLMClient
from skilltrace.config import AppConfig, SkillDefinition, load_config, load_taxonomy
from skilltrace.ingest import ingest_repo
from skilltrace.judge import judge_skill
from skilltrace.pipeline import run_pipeline
from skilltrace.retrieve import retrieve_candidates
from skilltrace.resume import parse_resume
from skilltrace.schemas import EvidenceItem, Level, Profile


class RepoSpec(BaseModel):
    """Public repository and immutable commit used in one evaluation."""

    model_config = ConfigDict(extra="forbid")

    repo: str = Field(pattern=r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
    url: str = Field(min_length=1)
    commit: str = Field(pattern=r"^[0-9a-fA-F]{40}$")


class RepoCollection(BaseModel):
    """The repository list loaded from the evaluation manifest."""

    model_config = ConfigDict(extra="forbid")

    repos: list[RepoSpec] = Field(min_length=1)


class _MetricsClient:
    """Collect LLM metrics for verifier-ablation judge calls."""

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
        result, metrics = self.client.generate(system, user, schema, temperature)
        self.calls.append(metrics)
        return result, metrics


def _read_yaml(path: Path) -> object:
    """Read YAML and report filesystem or parser failures with the path."""
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ValueError(f"Unable to read evaluation YAML {path}: {error}") from error


def load_evaluation_data(
    repos_path: str | Path,
    labels_dir: str | Path,
    taxonomy_names: set[str],
) -> list[tuple[RepoSpec, RepoLabel]]:
    """Load repository specs and matching hand labels, rejecting mismatched snapshots."""
    collection = RepoCollection.model_validate(_read_yaml(Path(repos_path)))
    root = Path(labels_dir)
    data: list[tuple[RepoSpec, RepoLabel]] = []
    seen_repositories: set[str] = set()

    for spec in collection.repos:
        if spec.repo in seen_repositories:
            raise ValueError(f"Duplicate repository in evaluation manifest: {spec.repo}")
        seen_repositories.add(spec.repo)
        label_path = root / f"{spec.repo.replace('/', '_')}.yaml"
        label = RepoLabel.model_validate(_read_yaml(label_path))
        if label.repo != spec.repo or label.commit.casefold() != spec.commit.casefold():
            raise ValueError(f"Repository or commit mismatch in label file {label_path}")
        if set(label.skills) != taxonomy_names:
            raise ValueError(f"Skill labels in {label_path} do not match the current taxonomy")
        data.append((spec, label))
    return data


def _write_resume(path: Path, skills: Sequence[str]) -> None:
    """Write a synthetic PDF used only to exercise resume parsing."""
    with pymupdf.open() as document:
        if skills:
            for skill in skills:
                page = document.new_page()
                page.insert_text((72, 72), f"Skills: {skill}")
        else:
            page = document.new_page()
            page.insert_text(
                (72, 72), "Synthetic assessment document with no self-reported skills."
            )
        document.save(path)


def _profile_predictions(
    profile: Profile,
) -> dict[str, tuple[Level | None, Sequence[EvidenceItem]]]:
    """Extract evidence-backed predictions from the fully verified pipeline profile."""
    return {entry.skill: (entry.level, entry.evidence) for entry in profile.skills}


def _prediction_summary(
    predictions: Mapping[str, tuple[Level | None, Sequence[EvidenceItem]]],
) -> dict[str, object]:
    """Serialize predictions without persisting quoted source text."""
    return {
        skill: {
            "level": level,
            "evidence": [
                {"file": evidence.file, "lines": [evidence.start_line, evidence.end_line]}
                for evidence in evidence_items
            ],
        }
        for skill, (level, evidence_items) in sorted(predictions.items())
    }


def _run_without_verifier(
    spec: RepoSpec,
    backend: Literal["local", "hosted"],
    config_path: Path,
    taxonomy: Mapping[str, SkillDefinition],
    cache_dir: Path,
) -> tuple[dict[str, tuple[Level | None, Sequence[EvidenceItem]]], dict[str, object]]:
    """Run the same retrieval and judge stages, deliberately omitting verification."""
    config = load_config(config_path)
    config = AppConfig.model_validate({**config.model_dump(), "backend": backend})
    metadata, chunks = ingest_repo(
        spec.url,
        chunk_lines=config.chunk_lines,
        chunk_overlap=config.chunk_overlap,
        revision=spec.commit,
    )
    if metadata.commit_sha.casefold() != spec.commit.casefold():
        raise ValueError(f"Expected {spec.commit}, ingested {metadata.commit_sha}")

    raw_client = CachedLLMClient(create_backend(config), cache_dir)
    metrics_client = _MetricsClient(raw_client)
    predictions: dict[str, tuple[Level | None, Sequence[EvidenceItem]]] = {}
    for skill in taxonomy.values():
        candidates = retrieve_candidates(chunks, skill, top_k=config.top_k)
        if candidates:
            result = judge_skill(metrics_client, skill, candidates)
            predictions[result.skill] = (result.level, result.evidence)

    calls = metrics_client.calls
    usage = {
        "backend": raw_client.backend,
        "model": raw_client.model,
        "tokens_in": sum(call.tokens_in for call in calls),
        "tokens_out": sum(call.tokens_out for call in calls),
        "llm_calls": sum(1 + call.retries for call in calls if not call.cache_hit),
        "cache_hits": sum(call.cache_hit for call in calls),
        "retries": sum(call.retries for call in calls),
    }
    return predictions, usage


def _resume_only_baseline(
    labels: RepoLabel,
    taxonomy: Mapping[str, SkillDefinition],
    resume_dir: Path,
) -> dict[str, object]:
    """Score the explicitly illustrative label-derived synthetic resume."""
    positive_skills = sorted(
        skill for skill, label in labels.skills.items() if label.level is not None
    )
    resume_path = resume_dir / "resume-only.pdf"
    _write_resume(resume_path, positive_skills)
    claimed_skills = set(parse_resume(resume_path, taxonomy))
    if claimed_skills != set(positive_skills):
        raise ValueError(
            "Synthetic resume did not reproduce its expected skill claims: "
            f"{sorted(claimed_skills)} != {positive_skills}"
        )
    skill_metrics = score_skill_presence(labels.skills, claimed_skills)
    return {
        "source": "synthetic resume generated from ground-truth labels; illustrative only",
        "claimed_skills": sorted(claimed_skills),
        "metrics": EvaluationMetrics(
            skill_detection=skill_metrics,
            levels=LevelMetrics(compared=0),
            citations=CitationMetrics(cited_spans=0, matching_label_spans=0),
        ).model_dump(mode="json"),
    }


def _run_verified(
    spec: RepoSpec,
    backend: Literal["local", "hosted"],
    resume_path: Path,
    config_path: Path,
    taxonomy_path: Path,
    cache_dir: Path,
) -> Profile:
    """Run the production pipeline against the repository's pinned commit."""
    profile = run_pipeline(
        [spec.url],
        resume_path,
        config_path=config_path,
        taxonomy_path=taxonomy_path,
        repo_revisions={spec.url: spec.commit},
        backend=backend,
        cache_dir=cache_dir,
    )
    if len(profile.repos) != 1 or profile.repos[0].commit_sha.casefold() != spec.commit.casefold():
        raise ValueError(f"Pipeline result did not use the pinned commit for {spec.repo}")
    return profile


def run_evaluation(
    *,
    repos_path: str | Path,
    labels_dir: str | Path,
    config_path: str | Path,
    taxonomy_path: str | Path,
    cache_dir: str | Path,
    backends: Sequence[Literal["local", "hosted"]] = ("local", "hosted"),
    repo_filter: set[str] | None = None,
    progress: Callable[[str], None] = print,
) -> dict[str, object]:
    """Run verified, verifier-ablation, and illustrative resume-only evaluations."""
    config_file = Path(config_path)
    taxonomy_file = Path(taxonomy_path)
    taxonomy = load_taxonomy(taxonomy_file)
    dataset = load_evaluation_data(
        repos_path,
        labels_dir,
        {skill.name for skill in taxonomy.values()},
    )
    if repo_filter:
        dataset = [(spec, label) for spec, label in dataset if spec.repo in repo_filter]
        missing = repo_filter - {spec.repo for spec, _ in dataset}
        if missing:
            raise ValueError(f"Unknown evaluation repositories: {', '.join(sorted(missing))}")
    if not dataset:
        raise ValueError("No repositories selected for evaluation")

    cache_path = Path(cache_dir)
    results: list[dict[str, object]] = []
    with TemporaryDirectory(prefix="skilltrace-eval-") as temporary_directory:
        resume_dir = Path(temporary_directory)
        neutral_resume = resume_dir / "neutral-resume.pdf"
        _write_resume(neutral_resume, [])
        if parse_resume(neutral_resume, taxonomy):
            raise ValueError("Neutral synthetic resume unexpectedly contains taxonomy skills")

        for spec, label in dataset:
            baseline = _resume_only_baseline(label, taxonomy, resume_dir)
            for backend in backends:
                progress(f"{spec.repo}@{spec.commit[:8]} ({backend}): verified pipeline")
                profile = _run_verified(
                    spec,
                    backend,
                    neutral_resume,
                    config_file,
                    taxonomy_file,
                    cache_path,
                )
                verified_predictions = _profile_predictions(profile)
                progress(f"{spec.repo}@{spec.commit[:8]} ({backend}): verifier ablation")
                raw_predictions, ablation_usage = _run_without_verifier(
                    spec,
                    backend,
                    config_file,
                    taxonomy,
                    cache_path,
                )
                results.append(
                    {
                        "repo": spec.repo,
                        "commit": spec.commit,
                        "backend": backend,
                        "resume_only_baseline": baseline,
                        "verified": {
                            "metrics": evaluate_predictions(
                                label.skills, verified_predictions
                            ).model_dump(mode="json"),
                            "predictions": _prediction_summary(verified_predictions),
                            "usage": profile.metrics.model_dump(mode="json"),
                        },
                        "verifier_ablation": {
                            "metrics": evaluate_predictions(
                                label.skills, raw_predictions
                            ).model_dump(mode="json"),
                            "predictions": _prediction_summary(raw_predictions),
                            "usage": ablation_usage,
                        },
                    }
                )

    return {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "protocol": {
            "repository_snapshot": "Pinned to eval/repos.yaml commit SHAs.",
            "skill_detection": "Counts only predictions with at least one evidence citation.",
            "citation_metric": (
                "Label-span overlap proxy; non-overlap is not conclusive proof of hallucination."
            ),
            "resume_only_baseline": (
                "Illustrative only: synthetic resume claims are derived from ground-truth labels "
                "and are not an independent accuracy baseline."
            ),
        },
        "results": results,
    }
