"""Tests for public repository ingestion using a local Git fixture."""

import json
import subprocess
from pathlib import Path

import pytest

from skilltrace.ingest import ingest_repo


def _write(path: Path, content: str | bytes) -> None:
    """Create a fixture file and any parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")


def _create_fixture_repo(root: Path) -> tuple[Path, str]:
    """Create and commit a small repository with kept and skipped files."""
    repo = root / "fixture-repo"
    repo.mkdir()
    source = "\n".join(f"line {line}" for line in range(1, 126)) + "\n"
    _write(repo / "src" / "main.py", source)
    _write(repo / "tests" / "test_app.py", "def test_fixture():\n    assert True\n")
    _write(repo / "README.md", "# Fixture repository\n")
    _write(repo / "Dockerfile", "FROM python:3.11\n")
    _write(repo / ".github" / "workflows" / "ci.yml", "name: CI\n")
    _write(repo / "bundle.min.js", "var minified=true;\n")
    _write(repo / "package-lock.json", '{"lockfileVersion": 3}\n')
    _write(repo / "src" / "binary.png", b"\x89PNG\x00binary")
    _write(repo / "src" / "large.py", b"x" * (200 * 1024 + 1))
    for directory in ("node_modules", ".venv", "dist", "build", "__pycache__"):
        _write(repo / directory / "ignored.py", "must not appear\n")

    notebook = {
        "cells": [
            {"cell_type": "markdown", "source": ["Documentation only\n"]},
            {"cell_type": "code", "source": ["x = 1\n", "print(x)\n"]},
        ],
        "metadata": {"language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    _write(repo / "analysis.ipynb", json.dumps(notebook))

    subprocess.run(["git", "init", str(repo)], check=True, capture_output=True, text=True)
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.name", "Fixture Author"],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.email", "fixture@example.test"],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "-C", str(repo), "add", "."],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "-C", str(repo), "commit", "-m", "fixture"],
        check=True,
        capture_output=True,
        text=True,
    )
    commit_sha = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    return repo, commit_sha


def test_ingest_clones_filters_chunks_and_records_repository_metadata(tmp_path: Path) -> None:
    """Ingestion preserves source line ranges while excluding irrelevant files."""
    fixture_repo, commit_sha = _create_fixture_repo(tmp_path)

    metadata, chunks = ingest_repo(fixture_repo.as_uri(), chunk_lines=60, chunk_overlap=10)

    assert metadata.repo == "fixture-repo"
    assert metadata.commit_sha == commit_sha
    assert metadata.commit_count == 1
    assert metadata.contributor_count == 1
    assert metadata.languages[".py"] == 2
    assert metadata.languages[".ipynb"] == 1
    assert metadata.has_tests
    assert metadata.has_dockerfile
    assert metadata.has_ci

    source_chunks = [chunk for chunk in chunks if chunk.file == "src/main.py"]
    assert [(chunk.start_line, chunk.end_line) for chunk in source_chunks] == [
        (1, 60),
        (51, 110),
        (101, 125),
    ]
    assert source_chunks[0].text.splitlines()[-10:] == source_chunks[1].text.splitlines()[:10]
    assert source_chunks[0].chunk_id == "fixture-repo:src/main.py:1-60"
    assert source_chunks[0].language == "python"

    notebook_chunks = [chunk for chunk in chunks if chunk.file == "analysis.ipynb::cell2"]
    assert len(notebook_chunks) == 1
    assert notebook_chunks[0].start_line == 1
    assert notebook_chunks[0].end_line == 2
    assert notebook_chunks[0].language == "python"

    included_files = {chunk.file.split("::", maxsplit=1)[0] for chunk in chunks}
    assert "README.md" in included_files
    assert ".github/workflows/ci.yml" in included_files
    assert not any(
        name.startswith(("node_modules/", ".venv/", "dist/", "build/", "__pycache__/"))
        for name in included_files
    )
    assert not any(
        name.endswith(("bundle.min.js", "package-lock.json", "binary.png", "large.py"))
        for name in included_files
    )


def test_ingest_rejects_invalid_chunking_before_cloning() -> None:
    """Chunk overlap cannot consume the complete chunk."""
    with pytest.raises(ValueError, match="chunk_overlap"):
        ingest_repo(
            "https://github.com/example/repository",
            chunk_lines=10,
            chunk_overlap=10,
        )


def test_ingest_checks_out_requested_commit(tmp_path: Path) -> None:
    """Pinned ingestion returns files and metadata from the requested commit."""
    fixture_repo, initial_commit = _create_fixture_repo(tmp_path)
    source_path = fixture_repo / "src" / "main.py"
    source_path.write_text(
        source_path.read_text(encoding="utf-8") + "later change\n", encoding="utf-8"
    )
    subprocess.run(
        ["git", "-C", str(fixture_repo), "add", "."],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "-C", str(fixture_repo), "commit", "-m", "later change"],
        check=True,
        capture_output=True,
        text=True,
    )

    metadata, chunks = ingest_repo(fixture_repo.as_uri(), revision=initial_commit)

    assert metadata.commit_sha == initial_commit
    assert metadata.commit_count == 1
    assert all("later change" not in chunk.text for chunk in chunks)


def test_ingest_rejects_credentials_embedded_in_repository_urls() -> None:
    """Public repository URLs must not embed user credentials or tokens."""
    with pytest.raises(ValueError, match="credentials"):
        ingest_repo("https://user:token@github.com/example/repository")
