"""Offline tests for evaluation runner failure isolation."""

from pathlib import Path

from eval.runner import RepoSpec, _run_verified, _run_without_verifier
from skilltrace.backends.fake import FakeBackend
from skilltrace.schemas import Chunk, JudgeResult, RepoMeta

PROJECT_ROOT = Path(__file__).parents[1]
COMMIT = "a" * 40
SPEC = RepoSpec(repo="owner/repo", url="https://github.com/owner/repo", commit=COMMIT)
METADATA = RepoMeta(
    repo="owner/repo",
    languages={"py": 1},
    has_tests=False,
    has_dockerfile=False,
    has_ci=False,
    commit_count=1,
    contributor_count=1,
    commit_sha=COMMIT,
)
CHUNK = Chunk(
    chunk_id="owner/repo:main.py:1-1",
    repo="owner/repo",
    file="main.py",
    start_line=1,
    end_line=1,
    text="print('fixture')",
    language="python",
)


def _judge_result(skill: str) -> JudgeResult:
    """Return a valid judge result that does not require verifier calls."""
    return JudgeResult(skill=skill, level="Beginner", evidence=[], confidence=0.5)


def test_verified_evaluation_continues_after_a_skill_error(tmp_path: Path, monkeypatch) -> None:
    """A malformed prediction for one skill does not discard other skills."""
    import eval.runner as runner

    monkeypatch.setattr(runner, "ingest_repo", lambda *args, **kwargs: (METADATA, [CHUNK]))
    monkeypatch.setattr(runner, "create_backend", lambda config: FakeBackend([]))
    monkeypatch.setattr(runner, "retrieve_candidates", lambda *args, **kwargs: [CHUNK])

    def judge(client, skill, candidates):
        if skill.name == "Python":
            raise RuntimeError("invalid judge response")
        return _judge_result(skill.name)

    monkeypatch.setattr(runner, "judge_skill", judge)
    resume = tmp_path / "neutral.pdf"
    runner._write_resume(resume, [])

    profile, errors = _run_verified(
        SPEC,
        "local",
        resume,
        PROJECT_ROOT / "config.yaml",
        PROJECT_ROOT / "taxonomy.yaml",
        tmp_path / "cache",
    )

    assert profile.repos[0].commit_sha == COMMIT
    assert errors == [
        {
            "skill": "Python",
            "stage": "judge",
            "error_type": "RuntimeError",
            "error": "invalid judge response",
        }
    ]


def test_verifier_ablation_reuses_known_judge_failures(tmp_path: Path, monkeypatch) -> None:
    """A judge failure from the verified run is not repeated in the ablation."""
    import eval.runner as runner

    monkeypatch.setattr(runner, "ingest_repo", lambda *args, **kwargs: (METADATA, [CHUNK]))
    monkeypatch.setattr(runner, "create_backend", lambda config: FakeBackend([]))
    monkeypatch.setattr(runner, "retrieve_candidates", lambda *args, **kwargs: [CHUNK])
    judged_skills: list[str] = []

    def judge(client, skill, candidates):
        judged_skills.append(skill.name)
        return _judge_result(skill.name)

    monkeypatch.setattr(runner, "judge_skill", judge)
    known_failure = {
        "skill": "Python",
        "stage": "judge",
        "error_type": "RuntimeError",
        "error": "invalid judge response",
    }

    predictions, _, errors = _run_without_verifier(
        SPEC,
        "local",
        PROJECT_ROOT / "config.yaml",
        runner.load_taxonomy(PROJECT_ROOT / "taxonomy.yaml"),
        tmp_path / "cache",
        known_judge_failures={"Python": known_failure},
    )

    assert "Python" not in judged_skills
    assert known_failure in errors
    assert set(predictions) == set(judged_skills)
