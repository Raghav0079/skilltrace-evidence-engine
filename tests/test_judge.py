"""Tests for bounded, structured skill judging."""

from pathlib import Path

import pytest

from skilltrace.backends.fake import FakeBackend
from skilltrace.config import SkillDefinition, load_taxonomy
from skilltrace.judge import JudgeError, judge_skill
from skilltrace.prompts import (
    MAX_PROMPT_TOKENS,
    PromptBudgetError,
    build_judge_prompt,
    estimate_prompt_tokens,
)
from skilltrace.schemas import Chunk

PROJECT_ROOT = Path(__file__).parents[1]


@pytest.fixture
def python_skill() -> SkillDefinition:
    """Load the Python skill rubric from the project taxonomy."""
    return load_taxonomy(PROJECT_ROOT / "taxonomy.yaml")["python"]


def _chunk(text: str, *, chunk_id: str = "owner/repo:main.py:1-3") -> Chunk:
    """Create one candidate chunk for judging."""
    return Chunk(
        chunk_id=chunk_id,
        repo="owner/repo",
        file="main.py",
        start_line=1,
        end_line=3,
        text=text,
        language="python",
    )


def _judge_response(skill: str = "Python") -> dict[str, object]:
    """Return a valid judge response with a quote copied from the candidate."""
    return {
        "skill": skill,
        "level": "Beginner",
        "evidence": [
            {
                "chunk_id": "owner/repo:main.py:1-3",
                "repo": "owner/repo",
                "file": "main.py",
                "start_line": 1,
                "end_line": 3,
                "quote": "def greet():\n    return 'hello'",
                "rationale": "Defines a basic Python function.",
            }
        ],
        "confidence": 0.8,
    }


def test_judge_returns_valid_structured_result(python_skill: SkillDefinition) -> None:
    """A valid fake response is validated as a JudgeResult."""
    backend = FakeBackend([_judge_response()])

    result = judge_skill(
        backend,
        python_skill,
        [_chunk("def greet():\n    return 'hello'\n")],
    )

    assert result.skill == "Python"
    assert result.evidence[0].quote == "def greet():\n    return 'hello'"
    assert backend.calls == 1


def test_judge_retries_invalid_json_then_recovers(python_skill: SkillDefinition) -> None:
    """Malformed structured output is retried and the valid response is returned."""
    backend = FakeBackend(["not json", _judge_response()])

    result = judge_skill(
        backend,
        python_skill,
        [_chunk("def greet():\n    return 'hello'\n")],
    )

    assert result.skill == "Python"
    assert backend.calls == 2


def test_judge_repairs_overlong_evidence_quotes_on_retry(
    python_skill: SkillDefinition,
) -> None:
    """A schema retry tells the model how to correct quotes that exceed five lines."""
    invalid_response = _judge_response()
    invalid_response["evidence"][0]["quote"] = "\n".join(f"line {number}" for number in range(6))
    backend = FakeBackend([invalid_response, _judge_response()])
    request_users: list[str] = []
    generate = backend.generate

    def record_request(system, user, schema, temperature=0.0):
        request_users.append(user)
        return generate(system, user, schema, temperature)

    backend.generate = record_request

    result = judge_skill(
        backend,
        python_skill,
        [_chunk("def greet():\n    return 'hello'\n")],
    )

    assert result.skill == "Python"
    assert backend.calls == 2
    assert "Correction: the previous JSON failed schema validation." in request_users[1]
    assert "verbatim, contiguous excerpt of 1-5 lines" in request_users[1]


def test_judge_records_failure_after_two_retries(python_skill: SkillDefinition) -> None:
    """Persistent invalid output raises a failure containing the attempt count."""
    backend = FakeBackend(["not json", "still not json", "also not json"])

    with pytest.raises(JudgeError, match="Python") as error:
        judge_skill(backend, python_skill, [_chunk("def greet():\n")])

    assert error.value.skill == "Python"
    assert error.value.attempts == 3
    assert backend.calls == 3


def test_prompt_budget_drops_oversized_chunks_without_truncating(
    python_skill: SkillDefinition,
) -> None:
    """Whole chunks exceeding the budget are dropped while later fitting chunks remain."""
    first = _chunk("def first():\n    return 1\n", chunk_id="first")
    oversized = _chunk("x" * (MAX_PROMPT_TOKENS * 4), chunk_id="oversized")
    last = _chunk("def last():\n    return 2\n", chunk_id="last")

    system, user = build_judge_prompt(python_skill, [first, oversized, last])

    assert "chunk_id: first" in user
    assert "chunk_id: oversized" not in user
    assert "chunk_id: last" in user
    assert estimate_prompt_tokens(system, user) <= MAX_PROMPT_TOKENS
    assert "verbatim quote of 1-5 lines" in system


def test_prompt_budget_error_when_no_candidate_fits(python_skill: SkillDefinition) -> None:
    """A prompt that cannot fit any complete chunk fails before calling a model."""
    with pytest.raises(PromptBudgetError):
        build_judge_prompt(python_skill, [_chunk("x" * 1000)], token_budget=10)
