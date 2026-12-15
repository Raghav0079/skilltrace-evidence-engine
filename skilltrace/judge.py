"""Assess candidate evidence against skill rubrics."""

from pydantic import ValidationError
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt

from skilltrace.backends.base import InvalidStructuredResponse, LLMClient
from skilltrace.config import SkillDefinition
from skilltrace.prompts import MAX_PROMPT_TOKENS, build_judge_prompt
from skilltrace.schemas import Chunk, JudgeResult

MAX_RETRIES = 2


class JudgeError(RuntimeError):
    """Raised when judging a skill fails after structured-output retries."""

    def __init__(self, skill: str, attempts: int) -> None:
        self.skill = skill
        self.attempts = attempts
        super().__init__(f"Judge failed for {skill!r} after {attempts} attempts")


def judge_skill(
    client: LLMClient,
    skill: SkillDefinition,
    candidates: list[Chunk],
    *,
    token_budget: int = MAX_PROMPT_TOKENS,
) -> JudgeResult:
    """Judge one skill using bounded candidate evidence and structured output."""
    system, user = build_judge_prompt(skill, candidates, token_budget=token_budget)
    attempts = 0

    def generate() -> JudgeResult:
        nonlocal attempts
        attempts += 1
        result, _ = client.generate(system, user, JudgeResult, temperature=0.0)
        if result.skill != skill.name:
            raise InvalidStructuredResponse(
                f"Expected skill {skill.name!r}, received {result.skill!r}"
            )
        return result

    retrying = Retrying(
        stop=stop_after_attempt(MAX_RETRIES + 1),
        retry=retry_if_exception_type((InvalidStructuredResponse, ValidationError)),
        reraise=True,
    )
    try:
        return retrying(generate)
    except (InvalidStructuredResponse, ValidationError) as error:
        raise JudgeError(skill.name, attempts) from error
