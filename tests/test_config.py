"""Tests for application and taxonomy YAML loading."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from skilltrace.config import load_config, load_taxonomy

PROJECT_ROOT = Path(__file__).parents[1]


def test_load_config() -> None:
    """The checked-in configuration validates against the application schema."""
    config = load_config(PROJECT_ROOT / "config.yaml")

    assert config.backend == "local"
    assert config.top_k == 5
    assert config.chunk_lines == 60
    assert config.chunk_overlap == 10
    assert config.local.model == "qwen2.5-coder:7b"
    assert config.local.fallback_model == "qwen2.5-coder:3b"
    assert config.hosted.provider == "nvidia"
    assert config.hosted.gemini.model == "gemini-3.8-flash"
    assert config.hosted.groq.model == "qwen/qwen3.8-27b"
    assert config.hosted.nvidia.model == "nvidia/nemotron-3.5-super-vl-120b-a12b"


def test_load_config_rejects_invalid_backend(tmp_path: Path) -> None:
    """Unknown backend names fail schema validation."""
    config_file = tmp_path / "config.yaml"
    config_file.write_text("backend: unsupported\n", encoding="utf-8")

    with pytest.raises(ValidationError):
        load_config(config_file)


def test_load_config_rejects_invalid_chunk_overlap(tmp_path: Path) -> None:
    """Chunk overlap cannot equal or exceed chunk size."""
    config_file = PROJECT_ROOT / "config.yaml"
    contents = config_file.read_text(encoding="utf-8").replace(
        "chunk_overlap: 10", "chunk_overlap: 60"
    )
    invalid_config = tmp_path / "config.yaml"
    invalid_config.write_text(contents, encoding="utf-8")

    with pytest.raises(ValidationError, match="chunk_overlap"):
        load_config(invalid_config)


def test_load_taxonomy() -> None:
    """The taxonomy contains the planned skill set and all level rubrics."""
    taxonomy = load_taxonomy(PROJECT_ROOT / "taxonomy.yaml")

    assert len(taxonomy) == 11
    assert taxonomy["llm_applications"].name == "LLM Applications"
    assert set(taxonomy["python"].rubric) == {"Beginner", "Intermediate", "Advanced"}


def test_load_taxonomy_rejects_incomplete_rubric(tmp_path: Path) -> None:
    """A taxonomy entry must define a description for each proficiency level."""
    taxonomy_file = tmp_path / "taxonomy.yaml"
    taxonomy_file.write_text(
        """
python:
  name: Python
  aliases: [python]
  signals:
    imports: []
    files: []
    keywords: []
  rubric:
    Beginner: DRAFT
""",
        encoding="utf-8",
    )

    with pytest.raises(ValidationError):
        load_taxonomy(taxonomy_file)
