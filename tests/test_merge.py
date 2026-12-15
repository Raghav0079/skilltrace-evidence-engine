"""Tests for profile skill merging and Markdown report rendering."""

from pathlib import Path

from skilltrace.config import load_taxonomy
from skilltrace.merge import merge_skills, render_markdown_report
from skilltrace.schemas import EvidenceItem, Profile, RunMetrics, VerifiedResult

PROJECT_ROOT = Path(__file__).parents[1]


def _verified_result(skill: str, *, evidence: bool = True) -> VerifiedResult:
    """Create a verified or empty result for a taxonomy skill."""
    items = (
        [
            EvidenceItem(
                chunk_id="owner/repo:main.py:1-1",
                repo="owner/repo",
                file="main.py",
                start_line=1,
                end_line=1,
                quote="print('ok')",
                rationale="Prints a value.",
            )
        ]
        if evidence
        else []
    )
    return VerifiedResult(
        skill=skill,
        level="Beginner" if evidence else None,
        evidence=items,
        confidence=0.8 if evidence else None,
    )


def test_merge_produces_all_three_statuses_and_omits_absent_skills() -> None:
    """Claims and verifier results resolve to their specified profile statuses."""
    taxonomy = load_taxonomy(PROJECT_ROOT / "taxonomy.yaml")
    results = [
        _verified_result("Python"),
        _verified_result("APIs / Backend"),
        _verified_result("SQL / Databases", evidence=False),
    ]

    skills = merge_skills(
        taxonomy,
        ["Python", "SQL / Databases"],
        results,
    )

    assert [(entry.skill, entry.status) for entry in skills] == [
        ("Python", "verified"),
        ("SQL / Databases", "claimed_not_verified"),
        ("APIs / Backend", "evidence_only"),
    ]


def test_markdown_report_shows_status_location_and_quote() -> None:
    """The report uses the display label and cites evidence with its verbatim quote."""
    taxonomy = load_taxonomy(PROJECT_ROOT / "taxonomy.yaml")
    skills = merge_skills(
        taxonomy,
        ["SQL / Databases"],
        [
            _verified_result("SQL / Databases", evidence=False),
            _verified_result("Python"),
        ],
    )
    profile = Profile(
        repos=[],
        skills=skills,
        metrics=RunMetrics(
            backend="fake",
            model="fake",
            latency_s=0,
            tokens_in=1,
            tokens_out=2,
            llm_calls=1,
            cache_hits=0,
            retries=0,
        ),
    )

    report = render_markdown_report(profile)

    assert "| SQL / Databases | — | Claimed - not verified |" in report
    assert "`owner/repo/main.py:1-1`" in report
    assert "print('ok')" in report
    assert "## Run metrics" in report
