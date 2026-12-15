"""Tests for ground-truth validation and evaluation metrics."""

from pathlib import Path

import yaml

from eval.metrics import RepoLabel, SkillLabel, evaluate_predictions, score_skill_presence
from eval.runner import _resume_only_baseline, load_evaluation_data
from skilltrace.config import load_taxonomy
from skilltrace.schemas import EvidenceItem

PROJECT_ROOT = Path(__file__).parents[1]


def test_repository_label_files_match_the_evaluation_schema() -> None:
    """All five checked-in label files validate against the shared contract."""
    for path in sorted((PROJECT_ROOT / "eval" / "labels").glob("*.yaml")):
        raw_label = yaml.safe_load(path.read_text(encoding="utf-8"))
        label = RepoLabel.model_validate(raw_label)
        assert label.skills


def test_metrics_score_presence_levels_and_label_span_overlap() -> None:
    """Metrics distinguish skill detection, level accuracy, and cited-span match."""
    labels = {
        "Python": SkillLabel(
            level="Intermediate",
            evidence=[{"file": "src/main.py", "lines": [10, 20]}],
        ),
        "Machine Learning": SkillLabel(
            level="Advanced",
            evidence=[{"file": "model.py", "lines": [30, 40]}],
        ),
        "Frontend": SkillLabel(level=None),
    }
    predictions = {
        "Python": (
            "Intermediate",
            [
                EvidenceItem(
                    chunk_id="repo:src/main.py:1-25",
                    repo="repo",
                    file="src/main.py",
                    start_line=11,
                    end_line=12,
                    quote="python evidence",
                    rationale="Supports the skill.",
                )
            ],
        ),
        "Machine Learning": (
            "Beginner",
            [
                EvidenceItem(
                    chunk_id="repo:other.py:1-5",
                    repo="repo",
                    file="other.py",
                    start_line=1,
                    end_line=2,
                    quote="model evidence",
                    rationale="Supports the skill.",
                )
            ],
        ),
        "Frontend": (
            None,
            [
                EvidenceItem(
                    chunk_id="repo:ui.tsx:1-3",
                    repo="repo",
                    file="ui.tsx",
                    start_line=1,
                    end_line=2,
                    quote="ui evidence",
                    rationale="Unsupported skill.",
                )
            ],
        ),
    }

    metrics = evaluate_predictions(labels, predictions)

    assert metrics.skill_detection.true_positives == 2
    assert metrics.skill_detection.false_positives == 1
    assert metrics.skill_detection.precision == 2 / 3
    assert metrics.skill_detection.recall == 1
    assert metrics.levels.compared == 2
    assert metrics.levels.exact_accuracy == 0.5
    assert metrics.levels.within_one_accuracy == 0.5
    assert metrics.citations.cited_spans == 3
    assert metrics.citations.matching_label_spans == 1
    assert metrics.citations.label_span_match_rate == 1 / 3


def test_claim_only_baseline_can_be_scored_without_evidence() -> None:
    """Resume claims use skill presence metrics without suggesting evidence."""
    labels = {
        "Python": SkillLabel(level="Beginner", evidence=[{"file": "main.py", "lines": [1, 2]}]),
        "Testing": SkillLabel(level="Advanced", evidence=[{"file": "test.py", "lines": [1, 2]}]),
    }

    metrics = score_skill_presence(labels, {"Python"})

    assert metrics.precision == 1
    assert metrics.recall == 0.5
    assert metrics.false_negatives == 1


def test_synthetic_resume_baselines_reproduce_each_repository_label(tmp_path: Path) -> None:
    """The explicitly illustrative baseline contains only label-positive skills."""
    taxonomy = load_taxonomy(PROJECT_ROOT / "taxonomy.yaml")
    dataset = load_evaluation_data(
        PROJECT_ROOT / "eval" / "repos.yaml",
        PROJECT_ROOT / "eval" / "labels",
        {skill.name for skill in taxonomy.values()},
    )

    for _, label in dataset:
        result = _resume_only_baseline(label, taxonomy, tmp_path)
        metrics = result["metrics"]["skill_detection"]
        assert result["claimed_skills"] == sorted(
            skill for skill, skill_label in label.skills.items() if skill_label.level is not None
        )
        assert metrics["precision"] == 1
        assert metrics["recall"] == 1
