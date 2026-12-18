"""Tests for core profile schema validation."""

import pytest
from pydantic import ValidationError

from skilltrace.schemas import Chunk, EvidenceItem, JudgeResult, Profile


def test_chunk_requires_an_ordered_positive_line_range() -> None:
    """Chunk citations use 1-based inclusive, ordered line ranges."""
    with pytest.raises(ValidationError):
        Chunk(
            chunk_id="owner/repo:file.py:5-2",
            repo="owner/repo",
            file="file.py",
            start_line=5,
            end_line=2,
            text="code",
            language="python",
        )


def test_evidence_quote_is_limited_to_five_lines() -> None:
    """Evidence quotes longer than five lines are rejected."""
    with pytest.raises(ValidationError, match="1 and 5 lines"):
        EvidenceItem(
            chunk_id="owner/repo:file.py:1-6",
            repo="owner/repo",
            file="file.py",
            start_line=1,
            end_line=6,
            quote="one\ntwo\nthree\nfour\nfive\nsix",
            rationale="Long fabricated quote",
        )


def test_evidence_quote_schema_exposes_five_line_limit_to_models() -> None:
    """Hosted structured-output providers receive the quote line limit as JSON Schema."""
    quote_schema = EvidenceItem.model_json_schema()["properties"]["quote"]

    assert quote_schema["pattern"] == r"^(?:[^\r\n]*(?:\r\n|\r|\n)){0,4}[^\r\n]*$"


def test_judge_confidence_is_bounded() -> None:
    """Judge confidence must be a probability in the inclusive range 0..1."""
    with pytest.raises(ValidationError):
        JudgeResult(skill="Python", level="Advanced", evidence=[], confidence=1.1)


def test_profile_schema_serializes_nested_models() -> None:
    """A minimal profile validates and serializes through Pydantic."""
    profile = Profile.model_validate(
        {
            "repos": [],
            "skills": [],
            "metrics": {
                "backend": "fake",
                "model": "fake",
                "latency_s": 0,
                "tokens_in": 0,
                "tokens_out": 0,
                "llm_calls": 0,
                "cache_hits": 0,
                "retries": 0,
            },
        }
    )

    assert profile.model_dump()["metrics"]["backend"] == "fake"
