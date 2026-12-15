"""Tests for taxonomy-driven repository evidence retrieval."""

from pathlib import Path

import pytest

from skilltrace.config import SkillDefinition, Taxonomy, load_taxonomy
from skilltrace.retrieve import retrieve_candidates
from skilltrace.schemas import Chunk

PROJECT_ROOT = Path(__file__).parents[1]


def _chunk(file: str, text: str, line: int = 1) -> Chunk:
    """Create a small source chunk for retrieval tests."""
    return Chunk(
        chunk_id=f"owner/repo:{file}:{line}-{line}",
        repo="owner/repo",
        file=file,
        start_line=line,
        end_line=line,
        text=text,
        language="python",
    )


@pytest.fixture
def taxonomy() -> Taxonomy:
    """Load project skill signals for retrieval tests."""
    return load_taxonomy(PROJECT_ROOT / "taxonomy.yaml")


def test_retrieves_fastapi_and_omits_unmatched_sql(taxonomy) -> None:
    """FastAPI code is retrieved while SQL has no candidates in the same fixture."""
    chunks = [
        _chunk(
            "src/main.py",
            "from fastapi import FastAPI\napp = FastAPI()\n@app.get('/items')",
        ),
        _chunk("src/other.py", "print('unrelated')"),
    ]

    candidates = retrieve_candidates(chunks, taxonomy["apis_backend"])

    assert [chunk.file for chunk in candidates] == ["src/main.py"]
    assert retrieve_candidates(chunks, taxonomy["sql_databases"]) == []


def test_retrieval_uses_positive_signals_and_respects_top_k(taxonomy) -> None:
    """Signal matches rank first, zero-score chunks are removed, and top_k is honored."""
    chunks = [
        _chunk("src/other.py", "print('unrelated')"),
        _chunk("src/handler.py", "from fastapi import FastAPI\n"),
        _chunk("src/routes.py", "from fastapi import APIRouter\n"),
    ]

    candidates = retrieve_candidates(chunks, taxonomy["apis_backend"], top_k=1)

    assert len(candidates) == 1
    assert candidates[0].file == "src/routes.py"


def test_bm25_keyword_retrieval_works_without_other_signals() -> None:
    """BM25 can surface a relevant chunk even without explicit signal matches."""
    skill = SkillDefinition.model_validate(
        {
            "name": "Example",
            "aliases": [],
            "signals": {"imports": [], "files": [], "keywords": ["retriever", "embedding"]},
            "rubric": {
                "Beginner": "Beginner rubric",
                "Intermediate": "Intermediate rubric",
                "Advanced": "Advanced rubric",
            },
        }
    )
    relevant = _chunk("module.py", "The retriever returns one embedding vector.")
    unrelated = _chunk("other.py", "This function formats a string.")

    assert retrieve_candidates([unrelated, relevant], skill) == [relevant]


def test_retrieval_empty_input_and_invalid_top_k(taxonomy) -> None:
    """Empty repositories yield no candidates and invalid top_k is rejected."""
    assert retrieve_candidates([], taxonomy["python"]) == []

    with pytest.raises(ValueError, match="top_k"):
        retrieve_candidates([_chunk("main.py", "import python")], taxonomy["python"], top_k=0)


def test_retrieval_handles_chunks_without_tokens(taxonomy) -> None:
    """Empty source text does not break BM25 tokenization or scoring."""
    assert retrieve_candidates([_chunk("blank.py", "")], taxonomy["python"]) == []


def test_import_signal_requires_an_import_statement(taxonomy) -> None:
    """Mentioning a library without importing it is not an import signal."""
    chunk = _chunk("src/other.py", "The application is built with FastAPI.")

    assert retrieve_candidates([chunk], taxonomy["apis_backend"]) == []
