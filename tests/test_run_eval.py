"""Offline tests for evaluation checkpoint validation and artifact writing."""

import json
from argparse import Namespace
from pathlib import Path

import pytest

from eval.run_eval import _load_checkpoint, _run_signature, _write_outputs

COMMIT = "a" * 40
SIGNATURE = {"inputs": {"config": "abc123"}, "backends": ["local"]}
PENDING_RESULT = {
    "repo": "owner/repo",
    "commit": COMMIT,
    "backend": "local",
    "verified": {"status": "completed"},
    "verifier_ablation": {"status": "pending"},
}


def test_checkpoint_load_requires_matching_signature_and_valid_conditions(
    tmp_path: Path,
) -> None:
    """Compatible checkpoints preserve pending conditions for later resumption."""
    path = tmp_path / "checkpoint.json"
    path.write_text(
        json.dumps({"run_signature": SIGNATURE, "results": [PENDING_RESULT]}),
        encoding="utf-8",
    )

    assert _load_checkpoint(path, SIGNATURE) == [PENDING_RESULT]
    with pytest.raises(ValueError, match="do not match"):
        _load_checkpoint(path, {"backends": ["hosted"]})


def test_run_signature_covers_model_settings_and_pipeline_code() -> None:
    """A changed local model or evaluator implementation cannot reuse old results."""
    project_root = Path(__file__).parents[1]
    args = Namespace(
        backends=["local"],
        repos_filter=None,
        local_model="qwen2.5-coder:3b",
        local_output_tokens=2048,
        repos=project_root / "eval" / "repos.yaml",
        labels=project_root / "eval" / "labels",
        config=project_root / "config.yaml",
        taxonomy=project_root / "taxonomy.yaml",
    )

    signature = _run_signature(args)

    assert signature["local_model"] == "qwen2.5-coder:3b"
    assert signature["local_output_tokens"] == 2048
    assert "eval/runner.py" in signature["inputs"]["code"]


def test_checkpoint_rejects_duplicate_repository_backend_results(tmp_path: Path) -> None:
    """Duplicate records cannot silently replace one another during resume."""
    path = tmp_path / "checkpoint.json"
    path.write_text(
        json.dumps(
            {
                "run_signature": SIGNATURE,
                "results": [PENDING_RESULT, PENDING_RESULT],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate results"):
        _load_checkpoint(path, SIGNATURE)


def test_output_writer_atomically_renders_pending_checkpoint(tmp_path: Path) -> None:
    """A checkpoint with one pending condition remains readable and reportable."""
    empty_metrics = {
        "skill_detection": {
            "true_positives": 0,
            "false_positives": 0,
            "false_negatives": 0,
            "precision": 0,
            "recall": 0,
            "f1": 0,
        },
        "levels": {"compared": 0, "exact_accuracy": None, "within_one_accuracy": None},
        "citations": {
            "cited_spans": 0,
            "matching_label_spans": 0,
            "label_span_match_rate": None,
        },
    }
    document = {
        "generated_at": "2026-12-18T00:00:00+00:00",
        "status": "in_progress",
        "results": [
            {
                **PENDING_RESULT,
                "resume_only_baseline": {"metrics": empty_metrics},
                "verified": {
                    "status": "completed",
                    "metrics": empty_metrics,
                    "failures": {
                        "false_positive_skills": [],
                        "missed_ground_truth_skills": [],
                        "level_mismatches": [],
                    },
                },
            }
        ],
    }
    output = tmp_path / "checkpoint.json"

    _write_outputs(document, output)

    assert json.loads(output.read_text(encoding="utf-8"))["status"] == "in_progress"
    assert "pending" in output.with_suffix(".md").read_text(encoding="utf-8")
    assert not list(tmp_path.glob("*.tmp"))
