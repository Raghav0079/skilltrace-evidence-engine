"""Tests for programmatic citation and LLM evidence verification."""

from pathlib import Path

import pytest

from skilltrace.backends.fake import FakeBackend
from skilltrace.config import SkillDefinition, load_taxonomy
from skilltrace.schemas import Chunk, EvidenceItem, JudgeResult
from skilltrace.verify import verify_result

PROJECT_ROOT = Path(__file__).parents[1]


@pytest.fixture
def python_skill() -> SkillDefinition:
    """Load the Python skill rubric from the project taxonomy."""
    return load_taxonomy(PROJECT_ROOT / "taxonomy.yaml")["python"]


def _chunk() -> Chunk:
    """Create a candidate chunk with explicit source line numbers."""
    return Chunk(
        chunk_id="owner/repo:main.py:10-12",
        repo="owner/repo",
        file="main.py",
        start_line=10,
        end_line=12,
        text="def greet():\n    return 'hello'\nprint(greet())",
        language="python",
    )


def _evidence(
    *,
    chunk_id: str = "owner/repo:main.py:10-12",
    repo: str = "owner/repo",
    file: str = "main.py",
    start_line: int = 10,
    end_line: int = 11,
    quote: str = "def greet(): return 'hello'",
) -> EvidenceItem:
    """Create an evidence citation, allowing invalid fields for verifier tests."""
    return EvidenceItem(
        chunk_id=chunk_id,
        repo=repo,
        file=file,
        start_line=start_line,
        end_line=end_line,
        quote=quote,
        rationale="The snippet defines and calls a Python function.",
    )


def _judge_result(*evidence: EvidenceItem) -> JudgeResult:
    """Build an Advanced Python claim for evidence verification."""
    return JudgeResult(
        skill="Python",
        level="Advanced",
        evidence=list(evidence),
        confidence=0.9,
    )


def _verdict(supports_skill: bool, supports_level: bool) -> dict[str, object]:
    """Build a structured support-check response."""
    return {
        "supports_skill": supports_skill,
        "supports_level": supports_level,
        "reason": "Synthetic verifier decision.",
    }


def test_invalid_citations_are_dropped_without_llm_calls(
    python_skill: SkillDefinition,
) -> None:
    """Unknown chunks, out-of-range lines, and fabricated quotes fail programmatically."""
    candidates = [_chunk()]
    evidence = [
        _evidence(chunk_id="missing:main.py:1-2"),
        _evidence(start_line=9, end_line=10),
        _evidence(quote="This fabricated code is not present."),
        _evidence(quote="   "),
        _evidence(file="other.py"),
    ]
    backend = FakeBackend([])

    result = verify_result(backend, python_skill, _judge_result(*evidence), candidates)

    assert result.evidence == []
    assert result.dropped_evidence == evidence
    assert result.level is None
    assert backend.calls == 0


def test_whitespace_normalized_quote_is_sent_to_support_check(
    python_skill: SkillDefinition,
) -> None:
    """A quote with different whitespace is retained when the model supports it."""
    backend = FakeBackend([_verdict(True, True)])

    result = verify_result(
        backend,
        python_skill,
        _judge_result(_evidence(quote="def greet():\nreturn 'hello'")),
        [_chunk()],
    )

    assert len(result.evidence) == 1
    assert result.dropped_evidence == []
    assert result.level == "Advanced"
    assert backend.calls == 1


def test_supports_skill_false_drops_evidence(python_skill: SkillDefinition) -> None:
    """A citation that does not support the skill is rejected."""
    evidence = _evidence()
    backend = FakeBackend([_verdict(False, False)])

    result = verify_result(backend, python_skill, _judge_result(evidence), [_chunk()])

    assert result.evidence == []
    assert result.dropped_evidence == [evidence]
    assert result.level is None


def test_supporting_skill_but_not_level_downgrades_to_beginner(
    python_skill: SkillDefinition,
) -> None:
    """Skill support without level support resolves conservatively to Beginner."""
    backend = FakeBackend([_verdict(True, False)])

    result = verify_result(
        backend,
        python_skill,
        _judge_result(_evidence()),
        [_chunk()],
    )

    assert result.level == "Beginner"
    assert len(result.evidence) == 1


def test_any_level_support_preserves_judged_level(python_skill: SkillDefinition) -> None:
    """One evidence item supporting the claimed level keeps the judge's level."""
    first = _evidence()
    second = _evidence(
        start_line=12,
        end_line=12,
        quote="print(greet())",
    )
    backend = FakeBackend([_verdict(True, False), _verdict(True, True)])

    result = verify_result(
        backend,
        python_skill,
        _judge_result(first, second),
        [_chunk()],
    )

    assert result.level == "Advanced"
    assert result.evidence == [first, second]
