"""Coordinate pinned-repository evaluation runs."""

from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Literal

import pymupdf
import yaml
from ollama import ResponseError
from openai import OpenAIError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from eval.metrics import (
    CitationMetrics,
    EvaluationMetrics,
    LevelMetrics,
    RepoLabel,
    evaluate_predictions,
    score_skill_presence,
)
from skilltrace.backends import create_backend
from skilltrace.backends.base import (
    CallMetrics,
    InvalidStructuredResponse,
    LLMClient,
    ResponseT,
)
from skilltrace.backends.cache import CachedLLMClient
from skilltrace.config import AppConfig, SkillDefinition, load_config, load_taxonomy
from skilltrace.ingest import ingest_repo
from skilltrace.judge import judge_skill
from skilltrace.merge import merge_skills
from skilltrace.resume import parse_resume
from skilltrace.retrieve import retrieve_candidates
from skilltrace.schemas import EvidenceItem, Level, Profile, RunMetrics
from skilltrace.verify import verify_result

_RUN_ERRORS = (OpenAIError, ResponseError, OSError, RuntimeError, ValueError)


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
                    model=self.model,
                    latency_s=perf_counter() - started,
                    tokens_in=0,
                    tokens_out=0,
                )
            )
            raise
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


def _failure_summary(
    labels: RepoLabel,
    predictions: Mapping[str, tuple[Level | None, Sequence[EvidenceItem]]],
) -> dict[str, object]:
    """List closed-set skill misses, extra predictions, and level mismatches."""
    expected = {
        skill: label.level for skill, label in labels.skills.items() if label.level is not None
    }
    evidence_predictions = {
        skill: level for skill, (level, evidence) in predictions.items() if evidence
    }
    return {
        "false_positive_skills": sorted(set(evidence_predictions) - set(expected)),
        "missed_ground_truth_skills": sorted(set(expected) - set(evidence_predictions)),
        "level_mismatches": [
            {
                "skill": skill,
                "expected": expected[skill],
                "predicted": evidence_predictions[skill],
            }
            for skill in sorted(set(expected) & set(evidence_predictions))
            if evidence_predictions[skill] is not None
            and evidence_predictions[skill] != expected[skill]
        ],
    }


def _failed_run(error: Exception) -> dict[str, str]:
    """Keep backend failures explicit in the evaluation artifact."""
    return {"status": "failed", "error_type": type(error).__name__, "error": str(error)}


def _skill_error(skill: str, stage: str, error: Exception) -> dict[str, str]:
    """Describe one failed skill without aborting other independent assessments."""
    return {
        "skill": skill,
        "stage": stage,
        "error_type": type(error).__name__,
        "error": str(error),
    }


def _load_backend_config(
    config_path: Path,
    backend: Literal["local", "hosted"],
    local_model: str | None,
    local_output_tokens: int | None,
) -> AppConfig:
    """Apply evaluation-only local model settings without editing config.yaml."""
    config = load_config(config_path)
    values = config.model_dump()
    values["backend"] = backend
    if backend == "local":
        if local_model is not None:
            values["local"]["model"] = local_model
        if local_output_tokens is not None:
            values["local"]["num_predict"] = local_output_tokens
    elif local_model is not None or local_output_tokens is not None:
        raise ValueError("Local model overrides require the local backend")
    return AppConfig.model_validate(values)


def _run_without_verifier(
    spec: RepoSpec,
    backend: Literal["local", "hosted"],
    config_path: Path,
    taxonomy: Mapping[str, SkillDefinition],
    cache_dir: Path,
    known_judge_failures: Mapping[str, dict[str, str]] | None = None,
    *,
    local_model: str | None = None,
    local_output_tokens: int | None = None,
    progress: Callable[[str], None] = print,
) -> tuple[
    dict[str, tuple[Level | None, Sequence[EvidenceItem]]],
    dict[str, object],
    list[dict[str, str]],
]:
    """Run the same retrieval and judge stages, deliberately omitting verification."""
    config = _load_backend_config(
        config_path,
        backend,
        local_model,
        local_output_tokens,
    )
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
    errors: list[dict[str, str]] = []
    for skill in taxonomy.values():
        candidates = retrieve_candidates(chunks, skill, top_k=config.top_k)
        if not candidates:
            continue
        progress(f"{spec.repo}: {skill.name} judge (verifier ablation)")
        if known_judge_failures and skill.name in known_judge_failures:
            errors.append(known_judge_failures[skill.name])
            continue
        try:
            result = judge_skill(metrics_client, skill, candidates)
        except _RUN_ERRORS as error:
            errors.append(_skill_error(skill.name, "judge", error))
            progress(f"{spec.repo}: {skill.name} judge failed")
        else:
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
    return predictions, usage, errors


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
    *,
    local_model: str | None = None,
    local_output_tokens: int | None = None,
    progress: Callable[[str], None] = print,
) -> tuple[Profile, list[dict[str, str]]]:
    """Run the production stages with per-skill failure isolation for evaluation."""
    started = perf_counter()
    config = _load_backend_config(
        config_path,
        backend,
        local_model,
        local_output_tokens,
    )
    taxonomy = load_taxonomy(taxonomy_path)
    claimed_skills = parse_resume(resume_path, taxonomy)
    repo_metadata, chunks = ingest_repo(
        spec.url,
        chunk_lines=config.chunk_lines,
        chunk_overlap=config.chunk_overlap,
        revision=spec.commit,
    )
    if repo_metadata.commit_sha.casefold() != spec.commit.casefold():
        raise ValueError(f"Pipeline result did not use the pinned commit for {spec.repo}")

    raw_client = create_backend(config)
    metrics_client = _MetricsClient(CachedLLMClient(raw_client, cache_dir))
    verified_results = []
    errors: list[dict[str, str]] = []
    for skill in taxonomy.values():
        candidates = retrieve_candidates(chunks, skill, top_k=config.top_k)
        if not candidates:
            continue
        progress(f"{spec.repo}: {skill.name} judge and verifier")
        try:
            judge_result = judge_skill(metrics_client, skill, candidates)
        except _RUN_ERRORS as error:
            errors.append(_skill_error(skill.name, "judge", error))
            progress(f"{spec.repo}: {skill.name} judge failed")
            continue
        try:
            verified_results.append(verify_result(metrics_client, skill, judge_result, candidates))
        except _RUN_ERRORS as error:
            errors.append(_skill_error(skill.name, "verifier", error))
            progress(f"{spec.repo}: {skill.name} verifier failed")

    calls = metrics_client.calls
    models = list(dict.fromkeys(call.model for call in calls))
    profile = Profile(
        repos=[repo_metadata],
        skills=merge_skills(taxonomy, claimed_skills, verified_results),
        metrics=RunMetrics(
            backend=raw_client.backend,
            model=", ".join(models) if models else raw_client.model,
            latency_s=perf_counter() - started,
            tokens_in=sum(call.tokens_in for call in calls),
            tokens_out=sum(call.tokens_out for call in calls),
            llm_calls=sum(1 + call.retries for call in calls if not call.cache_hit),
            cache_hits=sum(call.cache_hit for call in calls),
            retries=sum(call.retries for call in calls),
        ),
    )
    return profile, errors


def _result_key(result: Mapping[str, object]) -> tuple[str, str, str]:
    """Return the stable identity for one repository/backend evaluation."""
    return str(result["repo"]), str(result["commit"]).casefold(), str(result["backend"])


def run_evaluation(
    *,
    repos_path: str | Path,
    labels_dir: str | Path,
    config_path: str | Path,
    taxonomy_path: str | Path,
    cache_dir: str | Path,
    backends: Sequence[Literal["local", "hosted"]] = ("local", "hosted"),
    repo_filter: set[str] | None = None,
    local_model: str | None = None,
    local_output_tokens: int | None = None,
    resume_results: Sequence[dict[str, object]] = (),
    run_signature: Mapping[str, object] | None = None,
    progress: Callable[[str], None] = print,
    on_checkpoint: Callable[[dict[str, object]], None] | None = None,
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
    if local_model is not None or local_output_tokens is not None:
        if "local" not in backends:
            raise ValueError("Local model overrides require the local backend")

    cache_path = Path(cache_dir)
    selected_keys = {
        (spec.repo, spec.commit.casefold(), backend)
        for spec, _ in dataset
        for backend in backends
    }
    results_by_key = {
        _result_key(result): result
        for result in resume_results
        if _result_key(result) in selected_keys
    }

    def ordered_results() -> list[dict[str, object]]:
        return [
            results_by_key[(spec.repo, spec.commit.casefold(), backend)]
            for spec, _ in dataset
            for backend in backends
            if (spec.repo, spec.commit.casefold(), backend) in results_by_key
        ]

    with TemporaryDirectory(prefix="skilltrace-eval-") as temporary_directory:
        resume_dir = Path(temporary_directory)
        neutral_resume = resume_dir / "neutral-resume.pdf"
        _write_resume(neutral_resume, [])
        if parse_resume(neutral_resume, taxonomy):
            raise ValueError("Neutral synthetic resume unexpectedly contains taxonomy skills")

        for spec, label in dataset:
            for backend in backends:
                key = (spec.repo, spec.commit.casefold(), backend)
                previous = results_by_key.get(key)
                if (
                    previous is not None
                    and previous["verified"]["status"] == "completed"
                    and previous["verifier_ablation"]["status"] == "completed"
                ):
                    progress(f"{spec.repo}@{spec.commit[:8]} ({backend}): already complete")
                    continue

                baseline = (
                    previous["resume_only_baseline"]
                    if previous is not None
                    else _resume_only_baseline(label, taxonomy, resume_dir)
                )
                verified_run = previous.get("verified") if previous else None
                if verified_run is None or verified_run["status"] != "completed":
                    progress(f"{spec.repo}@{spec.commit[:8]} ({backend}): verified pipeline")
                    try:
                        profile, verified_errors = _run_verified(
                            spec,
                            backend,
                            neutral_resume,
                            config_file,
                            taxonomy_file,
                            cache_path,
                            local_model=local_model,
                            local_output_tokens=local_output_tokens,
                            progress=progress,
                        )
                    except _RUN_ERRORS as error:
                        verified_run = _failed_run(error)
                        prior_judge_failures: dict[str, dict[str, str]] = {}
                    else:
                        verified_predictions = _profile_predictions(profile)
                        prior_judge_failures = {
                            error["skill"]: error
                            for error in verified_errors
                            if error["stage"] == "judge"
                        }
                        verified_run = {
                            "status": "partial" if verified_errors else "completed",
                            "metrics": evaluate_predictions(
                                label.skills, verified_predictions
                            ).model_dump(mode="json"),
                            "predictions": _prediction_summary(verified_predictions),
                            "failures": _failure_summary(label, verified_predictions),
                            "skill_errors": verified_errors,
                            "usage": profile.metrics.model_dump(mode="json"),
                        }
                else:
                    prior_judge_failures = {}

                ablation_run = previous.get("verifier_ablation") if previous else None
                if ablation_run is None or ablation_run["status"] != "completed":
                    progress(f"{spec.repo}@{spec.commit[:8]} ({backend}): verifier ablation")
                    try:
                        raw_predictions, ablation_usage, ablation_errors = _run_without_verifier(
                            spec,
                            backend,
                            config_file,
                            taxonomy,
                            cache_path,
                            known_judge_failures=prior_judge_failures,
                            local_model=local_model,
                            local_output_tokens=local_output_tokens,
                            progress=progress,
                        )
                    except _RUN_ERRORS as error:
                        ablation_run = _failed_run(error)
                    else:
                        ablation_run = {
                            "status": "partial" if ablation_errors else "completed",
                            "metrics": evaluate_predictions(
                                label.skills, raw_predictions
                            ).model_dump(mode="json"),
                            "predictions": _prediction_summary(raw_predictions),
                            "failures": _failure_summary(label, raw_predictions),
                            "skill_errors": ablation_errors,
                            "usage": ablation_usage,
                        }

                result = {
                    "repo": spec.repo,
                    "commit": spec.commit,
                    "backend": backend,
                    "resume_only_baseline": baseline,
                    "verified": verified_run,
                    "verifier_ablation": ablation_run,
                }
                results_by_key[key] = result
                if on_checkpoint is not None:
                    on_checkpoint(
                        {
                            "schema_version": 1,
                            "generated_at": datetime.now(UTC).isoformat(),
                            "status": "in_progress",
                            "run_signature": dict(run_signature or {}),
                            "protocol": {
                                "repository_snapshot": "Pinned to eval/repos.yaml commit SHAs.",
                                "skill_detection": (
                                    "Counts only predictions with at least one evidence citation."
                                ),
                                "citation_metric": (
                                    "Label-span overlap proxy; non-overlap is not conclusive "
                                    "proof of hallucination."
                                ),
                                "resume_only_baseline": (
                                    "Illustrative only: synthetic resume claims are derived from "
                                    "ground-truth labels and are not an independent accuracy "
                                    "baseline."
                                ),
                            },
                            "results": ordered_results(),
                        }
                    )

    results = ordered_results()
    return {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "run_signature": dict(run_signature or {}),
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
        "status": (
            "partial"
            if any(
                result[condition]["status"] != "completed"
                for result in results
                for condition in ("verified", "verifier_ablation")
            )
            else "complete"
        ),
        "results": results,
    }
