"""Run repository evaluations and write per-run results."""

import argparse
import hashlib
import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import cast

from eval.metrics import EvaluationMetrics
from eval.runner import run_evaluation

PROJECT_ROOT = Path(__file__).parents[1]
BACKENDS = ("local", "hosted")
CONDITIONS = ("verified", "verifier_ablation")


def _arguments() -> argparse.Namespace:
    """Parse evaluation paths and run selection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repos",
        type=Path,
        default=PROJECT_ROOT / "eval" / "repos.yaml",
        help="Repository and commit manifest.",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=PROJECT_ROOT / "eval" / "labels",
        help="Directory containing hand-labelled YAML files.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config.yaml",
        help="Backend and pipeline configuration.",
    )
    parser.add_argument(
        "--taxonomy",
        type=Path,
        default=PROJECT_ROOT / "taxonomy.yaml",
        help="Skill taxonomy and rubrics.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=PROJECT_ROOT / ".cache" / "eval-llm",
        help="LLM response cache directory shared across evaluation conditions.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="JSON output path (default: eval/results/evaluation_<timestamp>.json).",
    )
    parser.add_argument(
        "--backends",
        nargs="+",
        choices=BACKENDS,
        default=list(BACKENDS),
        help="Backends to compare; defaults to local and hosted.",
    )
    parser.add_argument(
        "--local-model",
        help="Override the local model for this evaluation without editing config.yaml.",
    )
    parser.add_argument(
        "--local-output-tokens",
        type=int,
        default=2048,
        help="Maximum Ollama output tokens per call during evaluation (default: 2048).",
    )
    parser.add_argument(
        "--repo",
        action="append",
        dest="repos_filter",
        help="Evaluate only this owner/repo (repeatable). Defaults to all manifest repos.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from an existing --output JSON checkpoint.",
    )
    return parser.parse_args()


def _file_hash(path: Path) -> str:
    """Return a stable digest for an evaluation input file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_signature(args: argparse.Namespace) -> dict[str, object]:
    """Identify the exact inputs and model settings used by a run."""
    label_hashes = {path.name: _file_hash(path) for path in sorted(args.labels.glob("*.yaml"))}
    source_files = sorted(
        [*(PROJECT_ROOT / "eval").rglob("*.py"), *(PROJECT_ROOT / "skilltrace").rglob("*.py")]
    )
    return {
        "backends": list(args.backends),
        "repos_filter": sorted(args.repos_filter or []),
        "local_model": args.local_model,
        "local_output_tokens": args.local_output_tokens,
        "inputs": {
            "repos": _file_hash(args.repos),
            "labels": label_hashes,
            "config": _file_hash(args.config),
            "taxonomy": _file_hash(args.taxonomy),
            "code": {
                path.relative_to(PROJECT_ROOT).as_posix(): _file_hash(path) for path in source_files
            },
        },
    }


def _macro_averages(results: list[dict[str, object]]) -> dict[str, object]:
    """Summarize per-repository rates without hiding the individual results."""
    aggregates: dict[str, object] = {}
    for backend in BACKENDS:
        backend_results = [result for result in results if result["backend"] == backend]
        for condition in CONDITIONS:
            metrics = [
                EvaluationMetrics.model_validate(result[condition]["metrics"])
                for result in backend_results
                if result[condition]["status"] in {"completed", "partial"}
            ]
            if not metrics:
                continue
            detection = [item.skill_detection for item in metrics]
            exact = [item.levels.exact_accuracy for item in metrics]
            within_one = [item.levels.within_one_accuracy for item in metrics]
            spans = [item.citations.label_span_match_rate for item in metrics]
            aggregates[f"{backend}:{condition}"] = {
                "repositories": len(metrics),
                "macro_precision": mean(item.precision for item in detection),
                "macro_recall": mean(item.recall for item in detection),
                "macro_f1": mean(item.f1 for item in detection),
                "macro_exact_level_accuracy": mean(value for value in exact if value is not None)
                if any(value is not None for value in exact)
                else None,
                "macro_within_one_level_accuracy": mean(
                    value for value in within_one if value is not None
                )
                if any(value is not None for value in within_one)
                else None,
                "macro_label_span_match_rate": mean(value for value in spans if value is not None)
                if any(value is not None for value in spans)
                else None,
            }
    return aggregates


def _markdown_report(document: dict[str, object]) -> str:
    """Render a concise human-readable report from the machine-readable results."""
    results = cast(list[dict[str, object]], document["results"])
    lines = [
        "# SkillTrace Evaluation",
        "",
        f"Generated: {document['generated_at']}",
        "",
        f"Run status: {document['status']}",
        "",
        "The resume-only baseline is illustrative: synthetic resume claims were derived from "
        "ground-truth labels. It is not an independent accuracy comparison.",
        "",
        "Label-span match is a citation-overlap proxy, not conclusive proof of hallucination.",
        "",
        (
            "| Repository | Backend | Condition | P | R | F1 | Exact level | "
            "Within one | Span match | Result |"
        ),
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for result in results:
        for condition in CONDITIONS:
            run = result[condition]
            if run["status"] == "failed":
                lines.append(
                    f"| {result['repo']} | {result['backend']} | {condition} | — | — | — | — | "
                    f"— | — | failed: {run['error_type']} |"
                )
                continue
            if run["status"] == "pending":
                lines.append(
                    f"| {result['repo']} | {result['backend']} | {condition} | — | — | — | — | "
                    "— | — | pending |"
                )
                continue
            metrics = EvaluationMetrics.model_validate(result[condition]["metrics"])
            values = (
                metrics.skill_detection.precision,
                metrics.skill_detection.recall,
                metrics.skill_detection.f1,
                metrics.levels.exact_accuracy,
                metrics.levels.within_one_accuracy,
                metrics.citations.label_span_match_rate,
            )
            rendered = [f"{value:.3f}" if value is not None else "—" for value in values]
            lines.append(
                f"| {result['repo']} | {result['backend']} | {condition} | "
                + " | ".join(rendered)
                + f" | {run['status']} |"
            )

    aggregates = cast(dict[str, dict[str, object]], document["macro_averages"])
    lines.extend(
        [
            "",
            "## Macro averages",
            "",
            "| Backend / condition | Repositories | P | R | F1 |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, aggregate in aggregates.items():
        lines.append(
            f"| {name} | {aggregate['repositories']} | "
            f"{aggregate['macro_precision']:.3f} | {aggregate['macro_recall']:.3f} | "
            f"{aggregate['macro_f1']:.3f} |"
        )

    lines.extend(["", "## Resume-only baseline", ""])
    seen_repositories: set[str] = set()
    for result in results:
        repo = str(result["repo"])
        if repo in seen_repositories:
            continue
        seen_repositories.add(repo)
        baseline = cast(dict[str, object], result["resume_only_baseline"])
        skill_metrics = EvaluationMetrics.model_validate(baseline["metrics"]).skill_detection
        lines.append(
            f"- **{repo}:** P={skill_metrics.precision:.3f}, "
            f"R={skill_metrics.recall:.3f}, F1={skill_metrics.f1:.3f} "
            "(illustrative, label-derived claims)"
        )

    lines.extend(["", "## Failure analysis", ""])
    for result in results:
        for condition in CONDITIONS:
            run = result[condition]
            if run["status"] == "failed":
                lines.append(
                    f"- **{result['repo']} / {result['backend']} / {condition}:** "
                    f"evaluation failed with {run['error_type']}: {run['error']}"
                )
                continue
            if run["status"] == "pending":
                lines.append(f"- **{result['repo']} / {result['backend']} / {condition}:** pending")
                continue
            failures = cast(dict[str, object], run["failures"])
            lines.append(
                f"- **{result['repo']} / {result['backend']} / {condition}:** "
                f"false positives={failures['false_positive_skills']}; "
                f"missed={failures['missed_ground_truth_skills']}; "
                f"level mismatches={failures['level_mismatches']}"
            )
            for error in run.get("skill_errors", []):
                lines.append(
                    f"  - {error['skill']} ({error['stage']}): "
                    f"{error['error_type']}: {error['error']}"
                )
    return "\n".join(lines) + "\n"


def _write_outputs(document: dict[str, object], output: Path) -> None:
    """Persist JSON and Markdown artifacts, including interrupted-run checkpoints."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with_macro_averages = {
        **document,
        "macro_averages": _macro_averages(document["results"]),
    }
    _atomic_write(
        output,
        json.dumps(with_macro_averages, indent=2, ensure_ascii=False) + "\n",
    )
    _atomic_write(output.with_suffix(".md"), _markdown_report(with_macro_averages))


def _atomic_write(path: Path, content: str) -> None:
    """Replace one output only after its complete contents have been written."""
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(content)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _validate_checkpoint_results(results: list[dict[str, object]]) -> None:
    """Reject malformed or duplicate repository/backend entries before resuming."""
    seen: set[tuple[str, str, str]] = set()
    allowed_statuses = {"completed", "partial", "failed", "pending"}
    for index, result in enumerate(results):
        if not all(isinstance(result.get(field), str) for field in ("repo", "commit", "backend")):
            raise ValueError(f"Checkpoint result {index} is missing its repository identity")
        key = (result["repo"], result["commit"].casefold(), result["backend"])
        if key in seen:
            raise ValueError(f"Checkpoint contains duplicate results for {key[0]} ({key[2]})")
        seen.add(key)
        for condition in CONDITIONS:
            run = result.get(condition)
            if not isinstance(run, dict) or run.get("status") not in allowed_statuses:
                raise ValueError(f"Checkpoint result {index} has an invalid {condition} condition")


def _load_checkpoint(path: Path, signature: dict[str, object]) -> list[dict[str, object]]:
    """Load a compatible JSON checkpoint for a resumable run."""
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Unable to read evaluation checkpoint {path}: {error}") from error
    if not isinstance(document, dict) or document.get("run_signature") != signature:
        raise ValueError(
            "Checkpoint inputs or model settings do not match this run; choose a new --output "
            "path or use the matching options."
        )
    results = document.get("results")
    if not isinstance(results, list) or not all(isinstance(item, dict) for item in results):
        raise ValueError(f"Evaluation checkpoint {path} has an invalid results list")
    _validate_checkpoint_results(results)
    return results


def main() -> int:
    """Execute selected evaluation runs and persist JSON and Markdown outputs."""
    args = _arguments()
    if args.local_output_tokens <= 0:
        raise SystemExit("--local-output-tokens must be greater than zero")
    if args.local_model and "local" not in args.backends:
        raise SystemExit("--local-model requires --backends local")
    if args.resume and args.output is None:
        raise SystemExit("--resume requires an explicit --output path")

    signature = _run_signature(args)
    output = args.output or (
        PROJECT_ROOT
        / "eval"
        / "results"
        / f"evaluation_{datetime.now(UTC).strftime('%Y%m%dT%H%M%S')}.json"
    )
    try:
        resume_results = _load_checkpoint(output, signature) if args.resume else []
    except ValueError as error:
        raise SystemExit(str(error)) from error

    document = run_evaluation(
        repos_path=args.repos,
        labels_dir=args.labels,
        config_path=args.config,
        taxonomy_path=args.taxonomy,
        cache_dir=args.cache_dir,
        backends=tuple(args.backends),
        repo_filter=set(args.repos_filter) if args.repos_filter else None,
        local_model=args.local_model,
        local_output_tokens=args.local_output_tokens,
        resume_results=resume_results,
        run_signature=signature,
        progress=lambda message: print(message, flush=True),
        on_checkpoint=lambda checkpoint: _write_outputs(checkpoint, output),
    )
    _write_outputs(document, output)
    report_path = output.with_suffix(".md")
    print(f"JSON results: {output}")
    print(f"Markdown report: {report_path}")
    return 0 if document["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
