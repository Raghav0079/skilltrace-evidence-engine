"""Run repository evaluations and write per-run results."""

import argparse
import json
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
        "--repo",
        action="append",
        dest="repos_filter",
        help="Evaluate only this owner/repo (repeatable). Defaults to all manifest repos.",
    )
    return parser.parse_args()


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


def main() -> int:
    """Execute selected evaluation runs and persist JSON and Markdown outputs."""
    args = _arguments()
    document = run_evaluation(
        repos_path=args.repos,
        labels_dir=args.labels,
        config_path=args.config,
        taxonomy_path=args.taxonomy,
        cache_dir=args.cache_dir,
        backends=tuple(args.backends),
        repo_filter=set(args.repos_filter) if args.repos_filter else None,
        progress=lambda message: print(message, flush=True),
    )
    document["macro_averages"] = _macro_averages(document["results"])

    output = args.output or (
        PROJECT_ROOT
        / "eval"
        / "results"
        / f"evaluation_{document['generated_at'].replace(':', '').replace('-', '')[:15]}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report_path = output.with_suffix(".md")
    report_path.write_text(_markdown_report(document), encoding="utf-8")
    print(f"JSON results: {output}")
    print(f"Markdown report: {report_path}")
    return 0 if document["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
