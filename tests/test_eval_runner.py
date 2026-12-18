"""Offline tests for evaluation runner failure isolation."""

from pathlib import Path
from types import SimpleNamespace

from eval.metrics import RepoLabel
from eval.runner import (
    RepoSpec,
    _load_backend_config,
    _run_verified,
    _run_without_verifier,
    run_evaluation,
)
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


def test_evaluation_local_overrides_do_not_change_project_config() -> None:
    """Local model and output limits apply only to the evaluation config instance."""
    config_path = PROJECT_ROOT / "config.yaml"
    original_model = _load_backend_config(config_path, "local", None, None).local.model

    config = _load_backend_config(config_path, "local", "qwen2.5-coder:3b", 2048)

    assert config.local.model == "qwen2.5-coder:3b"
    assert config.local.num_predict == 2048
    assert _load_backend_config(config_path, "local", None, None).local.model == original_model


def test_evaluation_checkpoints_after_each_condition_and_resumes_completed_work(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """A completed verified condition is checkpointed before verifier ablation begins."""
    import eval.runner as runner

    label = RepoLabel(repo=SPEC.repo, commit=COMMIT, skills={})
    monkeypatch.setattr(runner, "load_taxonomy", lambda _: {})
    monkeypatch.setattr(runner, "load_evaluation_data", lambda *args: [(SPEC, label)])
    monkeypatch.setattr(runner, "_write_resume", lambda path, skills: path.touch())
    monkeypatch.setattr(runner, "parse_resume", lambda *args: {})
    monkeypatch.setattr(runner, "_resume_only_baseline", lambda *args: {})
    monkeypatch.setattr(runner, "_profile_predictions", lambda profile: {})
    monkeypatch.setattr(
        runner,
        "_run_verified",
        lambda *args, **kwargs: (
            SimpleNamespace(metrics=SimpleNamespace(model_dump=lambda mode: {})),
            [],
        ),
    )
    monkeypatch.setattr(runner, "_run_without_verifier", lambda *args, **kwargs: ({}, {}, []))
    checkpoints: list[dict[str, object]] = []

    result = run_evaluation(
        repos_path=tmp_path / "repos.yaml",
        labels_dir=tmp_path,
        config_path=tmp_path / "config.yaml",
        taxonomy_path=tmp_path / "taxonomy.yaml",
        cache_dir=tmp_path / "cache",
        backends=("local",),
        progress=lambda _: None,
        on_checkpoint=checkpoints.append,
    )

    assert result["status"] == "complete"
    assert len(checkpoints) == 2
    assert checkpoints[0]["results"][0]["verified"]["status"] == "completed"
    assert checkpoints[0]["results"][0]["verifier_ablation"]["status"] == "pending"
    assert checkpoints[1]["results"][0]["verifier_ablation"]["status"] == "completed"

    def unexpected_verified_run(*args, **kwargs):
        raise AssertionError("completed verified condition should not run again")

    monkeypatch.setattr(runner, "_run_verified", unexpected_verified_run)
    resumed = run_evaluation(
        repos_path=tmp_path / "repos.yaml",
        labels_dir=tmp_path,
        config_path=tmp_path / "config.yaml",
        taxonomy_path=tmp_path / "taxonomy.yaml",
        cache_dir=tmp_path / "cache",
        backends=("local",),
        resume_results=[
            {
                **checkpoints[0]["results"][0],
                "verifier_ablation": {"status": "pending"},
            }
        ],
        progress=lambda _: None,
    )

    assert resumed["status"] == "complete"
