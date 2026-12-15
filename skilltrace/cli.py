"""Command-line interface for generating a skill profile."""

import argparse
from pathlib import Path
from typing import Sequence

from skilltrace.merge import render_markdown_report
from skilltrace.pipeline import run_pipeline


def _build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser."""
    parser = argparse.ArgumentParser(description="Build a skill profile from public GitHub repos.")
    parser.add_argument(
        "--repo",
        action="append",
        required=True,
        help="Public GitHub repository URL; repeat for additional repositories.",
    )
    parser.add_argument("--resume", required=True, type=Path, help="Path to a resume PDF.")
    parser.add_argument("--backend", choices=("local", "hosted"))
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--taxonomy", type=Path, default=Path("taxonomy.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("skilltrace-output"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the profile pipeline and write JSON and Markdown outputs."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        profile = run_pipeline(
            args.repo,
            args.resume,
            config_path=args.config,
            taxonomy_path=args.taxonomy,
            backend=args.backend,
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        json_path = args.output_dir / "profile.json"
        report_path = args.output_dir / "report.md"
        json_path.write_text(profile.model_dump_json(indent=2), encoding="utf-8")
        report_path.write_text(render_markdown_report(profile), encoding="utf-8")
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))

    print(f"Profile JSON: {json_path}")
    print(f"Markdown report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
