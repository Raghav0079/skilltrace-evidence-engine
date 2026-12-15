"""Verify evidence citations and their support for skill claims."""

import re
from collections.abc import Sequence

from skilltrace.backends.base import LLMClient
from skilltrace.config import SkillDefinition
from skilltrace.prompts import build_support_prompt
from skilltrace.schemas import (
    Chunk,
    EvidenceItem,
    JudgeResult,
    SupportVerdict,
    VerifiedResult,
)


def _normalize_whitespace(text: str) -> str:
    """Collapse all whitespace runs for quote matching."""
    return re.sub(r"\s+", " ", text).strip()


def _verified_chunk(
    evidence: EvidenceItem,
    candidates: dict[str, Chunk],
) -> Chunk | None:
    """Return the matching candidate only when citation metadata and quote agree."""
    chunk = candidates.get(evidence.chunk_id)
    if chunk is None or evidence.repo != chunk.repo or evidence.file != chunk.file:
        return None
    if not chunk.start_line <= evidence.start_line <= evidence.end_line <= chunk.end_line:
        return None

    lines = chunk.text.splitlines()
    start = evidence.start_line - chunk.start_line
    end = evidence.end_line - chunk.start_line + 1
    cited_text = "\n".join(lines[start:end])
    normalized_quote = _normalize_whitespace(evidence.quote)
    if not normalized_quote or normalized_quote not in _normalize_whitespace(cited_text):
        return None
    return chunk


def verify_result(
    client: LLMClient,
    skill: SkillDefinition,
    judge_result: JudgeResult,
    candidates: Sequence[Chunk],
) -> VerifiedResult:
    """Programmatically validate citations, then check support for each survivor."""
    if judge_result.skill != skill.name:
        raise ValueError(f"Judge result skill {judge_result.skill!r} does not match {skill.name!r}")

    candidates_by_id = {chunk.chunk_id: chunk for chunk in candidates}
    if len(candidates_by_id) != len(candidates):
        raise ValueError("Candidate chunk IDs must be unique for citation verification")

    verified_evidence: list[EvidenceItem] = []
    dropped_evidence: list[EvidenceItem] = []
    supported_levels: list[bool] = []

    for evidence in judge_result.evidence:
        chunk = _verified_chunk(evidence, candidates_by_id)
        if chunk is None:
            dropped_evidence.append(evidence)
            continue

        system, user = build_support_prompt(skill, judge_result.level, evidence, chunk)
        verdict, _ = client.generate(system, user, SupportVerdict, temperature=0.0)
        if not verdict.supports_skill:
            dropped_evidence.append(evidence)
            continue

        verified_evidence.append(evidence)
        supported_levels.append(verdict.supports_level)

    if not verified_evidence:
        level = None
    elif any(supported_levels):
        level = judge_result.level
    else:
        level = "Beginner"

    return VerifiedResult(
        skill=skill.name,
        level=level,
        evidence=verified_evidence,
        dropped_evidence=dropped_evidence,
        confidence=judge_result.confidence,
    )
