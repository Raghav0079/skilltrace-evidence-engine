"""Offline end-to-end tests for profile generation and CLI output."""

import subprocess
from pathlib import Path

import pymupdf

from skilltrace.backends.fake import FakeBackend
from skilltrace.cli import main
from skilltrace.pipeline import run_pipeline
from skilltrace.schemas import Profile, RunMetrics

PROJECT_ROOT = Path(__file__).parents[1]
SOURCE_LINES = [
    "from fastapi import FastAPI",
    "",
    "app = FastAPI()",
    "",
    '@app.get("/items")',
    "def list_items():",
    '    return ["ok"]',
]


def _create_repo(path: Path) -> Path:
    """Create a small committed repository for the offline pipeline."""
    path.mkdir()
    (path / "src").mkdir()
    (path / "src" / "main.py").write_text("\n".join(SOURCE_LINES), encoding="utf-8")
    (path / "README.md").write_text("# Sample repository\n", encoding="utf-8")
    subprocess.run(["git", "init", str(path)], check=True, capture_output=True, text=True)
    subprocess.run(
        ["git", "-C", str(path), "config", "user.name", "Fixture Author"],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "-C", str(path), "config", "user.email", "fixture@example.test"],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "-C", str(path), "add", "."],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "-C", str(path), "commit", "-m", "fixture"],
        check=True,
        capture_output=True,
        text=True,
    )
    return path


def _create_resume(path: Path) -> Path:
    """Create a synthetic resume PDF with two claimed skills."""
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((72, 72), "Experience with FastAPI and SQL.")
        document.save(path)
    return path


def _evidence(skill: str) -> dict[str, object]:
    """Return a structured evidence item referencing the fixture source."""
    return {
        "chunk_id": "repo:src/main.py:1-7",
        "repo": "repo",
        "file": "src/main.py",
        "start_line": 1,
        "end_line": 1,
        "quote": SOURCE_LINES[0],
        "rationale": f"The source demonstrates {skill}.",
    }


def _judge_response(skill: str, level: str) -> dict[str, object]:
    """Create a deterministic judge response for a fixture skill."""
    return {
        "skill": skill,
        "level": level,
        "evidence": [_evidence(skill)],
        "confidence": 0.9,
    }


def test_pipeline_runs_offline_and_merges_all_three_statuses(tmp_path: Path) -> None:
    """The full pipeline produces verified, claimed, and evidence-only skills."""
    repo = _create_repo(tmp_path / "repo")
    resume = _create_resume(tmp_path / "resume.pdf")
    backend = FakeBackend(
        [
            _judge_response("Python", "Beginner"),
            {"supports_skill": True, "supports_level": True, "reason": "supported"},
            _judge_response("APIs / Backend", "Intermediate"),
            {"supports_skill": True, "supports_level": True, "reason": "supported"},
        ],
        tokens_in=10,
        tokens_out=4,
    )

    profile = run_pipeline(
        [repo.as_uri()],
        resume,
        config_path=PROJECT_ROOT / "config.yaml",
        taxonomy_path=PROJECT_ROOT / "taxonomy.yaml",
        cache_dir=tmp_path / "cache",
        client=backend,
    )

    assert [(entry.skill, entry.status) for entry in profile.skills] == [
        ("Python", "evidence_only"),
        ("SQL / Databases", "claimed_not_verified"),
        ("APIs / Backend", "verified"),
    ]
    assert profile.repos[0].commit_count == 1
    assert profile.metrics.backend == "fake"
    assert profile.metrics.llm_calls == 4
    assert profile.metrics.tokens_in == 40
    assert profile.metrics.tokens_out == 16
    assert backend.calls == 4

    cached_backend = FakeBackend([])
    cached_profile = run_pipeline(
        [repo.as_uri()],
        resume,
        config_path=PROJECT_ROOT / "config.yaml",
        taxonomy_path=PROJECT_ROOT / "taxonomy.yaml",
        cache_dir=tmp_path / "cache",
        client=cached_backend,
    )

    assert cached_profile.metrics.llm_calls == 0
    assert cached_profile.metrics.cache_hits == 4
    assert cached_backend.calls == 0


def test_cli_writes_profile_json_and_markdown_report(tmp_path: Path, monkeypatch) -> None:
    """The CLI writes both documented artifacts to its output directory."""
    profile = Profile(
        repos=[],
        skills=[],
        metrics=RunMetrics(
            backend="fake",
            model="fake",
            latency_s=0,
            tokens_in=0,
            tokens_out=0,
            llm_calls=0,
            cache_hits=0,
            retries=0,
        ),
    )
    monkeypatch.setattr("skilltrace.cli.run_pipeline", lambda *args, **kwargs: profile)
    output_dir = tmp_path / "profile-output"

    exit_code = main(
        [
            "--repo",
            "https://github.com/example/repo",
            "--resume",
            str(tmp_path / "resume.pdf"),
            "--output-dir",
            str(output_dir),
        ]
    )

    assert exit_code == 0
    profile_json = (output_dir / "profile.json").read_text(encoding="utf-8")
    assert Profile.model_validate_json(profile_json) == profile
    assert (output_dir / "report.md").read_text(encoding="utf-8").startswith("# Skill Profile")
