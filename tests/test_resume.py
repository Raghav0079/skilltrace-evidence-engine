"""Tests for local resume PDF extraction and alias matching."""

from pathlib import Path

import pdfplumber
import pymupdf
import pytest

from skilltrace.config import Taxonomy, load_taxonomy
from skilltrace.resume import extract_resume_text, match_claimed_skills, parse_resume

PROJECT_ROOT = Path(__file__).parents[1]


def _create_pdf(path: Path, text: str) -> None:
    """Create a small text PDF for parser tests."""
    with pymupdf.open() as document:
        page = document.new_page()
        if text:
            page.insert_text((72, 72), text)
        document.save(path)


@pytest.fixture
def taxonomy() -> Taxonomy:
    """Load the project taxonomy for alias-matching tests."""
    return load_taxonomy(PROJECT_ROOT / "taxonomy.yaml")


def test_parse_resume_extracts_text_and_matches_aliases(tmp_path: Path, taxonomy: Taxonomy) -> None:
    """PDF text matches aliases case-insensitively and avoids SQL substrings."""
    pdf_path = tmp_path / "resume.pdf"
    _create_pdf(pdf_path, "PYTHON, python3, FastAPI, CI/CD, RAG, SQLAlchemy")

    assert parse_resume(pdf_path, taxonomy) == [
        "Python",
        "LLM Applications",
        "APIs / Backend",
        "Cloud / DevOps",
    ]


def test_aliases_do_not_match_partial_words(taxonomy: Taxonomy) -> None:
    """Aliases only match when adjacent characters are not word characters."""
    assert match_claimed_skills("Python3D and SQLAlchemy", taxonomy) == []


def test_extract_resume_text_falls_back_to_pymupdf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pdfplumber failure falls back to local PyMuPDF extraction."""
    pdf_path = tmp_path / "fallback.pdf"
    _create_pdf(pdf_path, "Fallback resume text")

    def fail_pdfplumber_open(*args: object, **kwargs: object) -> None:
        raise OSError("synthetic primary parser failure")

    monkeypatch.setattr(pdfplumber, "open", fail_pdfplumber_open)

    assert "Fallback resume text" in extract_resume_text(pdf_path)


def test_extract_resume_text_reports_scanned_or_blank_pdf(tmp_path: Path) -> None:
    """A PDF with no embedded text is reported rather than silently accepted."""
    pdf_path = tmp_path / "blank.pdf"
    _create_pdf(pdf_path, "")

    with pytest.raises(ValueError, match="No extractable text"):
        extract_resume_text(pdf_path)
