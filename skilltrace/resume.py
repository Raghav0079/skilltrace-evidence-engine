"""Extract resume text and identify claimed skills."""

import re
from pathlib import Path

from skilltrace.config import Taxonomy


def extract_resume_text(pdf_path: str | Path) -> str:
    """Extract text locally, preferring pdfplumber and falling back to PyMuPDF."""
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"Resume PDF not found: {path}")

    primary_error: Exception | None = None
    try:
        import pdfplumber

        with pdfplumber.open(path) as pdf:
            text = "\n".join(page_text for page in pdf.pages if (page_text := page.extract_text()))
    except Exception as error:
        primary_error = error
    else:
        if text.strip():
            return text

    try:
        import pymupdf

        with pymupdf.open(path) as document:
            fallback_text = "\n".join(page.get_text() for page in document)
    except Exception as error:
        raise ValueError("Unable to extract text from the resume PDF") from error

    if fallback_text.strip():
        return fallback_text
    if primary_error is not None:
        raise ValueError("Unable to extract text from the resume PDF") from primary_error
    raise ValueError("No extractable text found in the resume PDF")


def match_claimed_skills(resume_text: str, taxonomy: Taxonomy) -> list[str]:
    """Return skill names whose aliases occur as whole words in the resume."""
    normalized_text = resume_text.casefold()
    claimed_skills = []
    for skill in taxonomy.values():
        for alias in skill.aliases:
            normalized_alias = alias.strip().casefold()
            if normalized_alias and re.search(
                rf"(?<!\w){re.escape(normalized_alias)}(?!\w)",
                normalized_text,
            ):
                claimed_skills.append(skill.name)
                break
    return claimed_skills


def parse_resume(pdf_path: str | Path, taxonomy: Taxonomy) -> list[str]:
    """Extract a resume PDF and return the matched taxonomy skill names."""
    return match_claimed_skills(extract_resume_text(pdf_path), taxonomy)
