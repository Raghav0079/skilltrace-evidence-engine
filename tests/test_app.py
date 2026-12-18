"""Streamlit page tests for profile rendering."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from skilltrace.schemas import EvidenceItem, Profile, RepoMeta, RunMetrics, SkillEntry

PROJECT_ROOT = Path(__file__).parents[1]
APP_PATH = PROJECT_ROOT / "app" / "main.py"


def _profile_with_all_statuses() -> Profile:
    """Create a representative profile for the results view."""
    evidence = EvidenceItem(
        chunk_id="repo:src/main.py:1-1",
        repo="example/repo",
        file="src/main.py",
        start_line=1,
        end_line=1,
        quote="print('evidence')",
        rationale="The source demonstrates the skill.",
    )
    return Profile(
        repos=[
            RepoMeta(
                repo="example/repo",
                languages={"Python": 1},
                has_tests=True,
                has_dockerfile=False,
                has_ci=True,
                commit_count=1,
                contributor_count=1,
                commit_sha="abc123",
            )
        ],
        skills=[
            SkillEntry(
                skill="Verified skill",
                status="verified",
                level="Intermediate",
                evidence=[evidence],
                confidence=0.9,
            ),
            SkillEntry(
                skill="Claimed skill",
                status="claimed_not_verified",
                level=None,
                evidence=[],
                confidence=None,
            ),
            SkillEntry(
                skill="Evidence-only skill",
                status="evidence_only",
                level="Beginner",
                evidence=[evidence],
                confidence=0.8,
            ),
        ],
        metrics=RunMetrics(
            backend="fake",
            model="fake",
            latency_s=0,
            tokens_in=14,
            tokens_out=7,
            llm_calls=2,
            cache_hits=0,
            retries=0,
        ),
    )


def test_app_starts_with_assessment_form() -> None:
    """The Streamlit entry point loads without an exception."""
    app = AppTest.from_file(str(APP_PATH)).run()

    assert not app.exception
    assert app.title[0].value == "SkillTrace Evidence Engine"
    assert app.button[0].label == "Generate profile"


def test_app_renders_all_skill_statuses_and_verified_citations() -> None:
    """The results view presents all statuses and evidence locations."""
    app = AppTest.from_file(str(APP_PATH)).run()
    app.session_state["profiles"] = {"local": _profile_with_all_statuses().model_dump(mode="json")}
    app.run()

    assert not app.exception
    table_content = "\n".join(str(table.value) for table in app.table)
    assert "Verified" in table_content
    assert "Claimed - not verified" in table_content
    assert "Evidence only" in table_content
    assert any("example/repo/src/main.py:1-1" in str(caption.value) for caption in app.caption)


def test_status_filter_limits_the_skill_table() -> None:
    """The results status filter narrows the findings without changing the profile."""
    app = AppTest.from_file(str(APP_PATH)).run()
    app.session_state["profiles"] = {"local": _profile_with_all_statuses().model_dump(mode="json")}
    app.run()

    app.selectbox[0].set_value("Claimed - not verified").run()

    table_content = "\n".join(str(table.value) for table in app.table)
    assert "Claimed skill" in table_content
    assert "Verified skill" not in table_content
