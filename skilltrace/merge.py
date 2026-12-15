"""Merge verified evidence with skills claimed on the resume."""

import re
from collections.abc import Sequence

from skilltrace.config import Taxonomy
from skilltrace.schemas import Profile, SkillEntry, VerifiedResult


def merge_skills(
    taxonomy: Taxonomy,
    claimed_skills: Sequence[str],
    verified_results: Sequence[VerifiedResult],
) -> list[SkillEntry]:
    """Combine resume claims and verified evidence into profile skill entries."""
    claimed = set(claimed_skills)
    verified_by_skill: dict[str, VerifiedResult] = {}
    taxonomy_names = {definition.name for definition in taxonomy.values()}

    for result in verified_results:
        if result.skill not in taxonomy_names:
            raise ValueError(f"Verified result refers to unknown skill {result.skill!r}")
        if result.skill in verified_by_skill:
            raise ValueError(f"Multiple verified results for skill {result.skill!r}")
        verified_by_skill[result.skill] = result

    entries = []
    for definition in taxonomy.values():
        result = verified_by_skill.get(definition.name)
        evidence = result.evidence if result else []
        dropped_evidence = result.dropped_evidence if result else []

        if evidence:
            if result is None or result.level is None:
                raise ValueError(f"Verified evidence for {definition.name!r} has no level")
            entries.append(
                SkillEntry(
                    skill=definition.name,
                    status="verified" if definition.name in claimed else "evidence_only",
                    level=result.level,
                    evidence=evidence,
                    dropped_evidence=dropped_evidence,
                    confidence=result.confidence,
                )
            )
        elif definition.name in claimed:
            entries.append(
                SkillEntry(
                    skill=definition.name,
                    status="claimed_not_verified",
                    level=None,
                    evidence=[],
                    dropped_evidence=dropped_evidence,
                    confidence=None,
                )
            )

    return entries


def _code_fence(text: str) -> str:
    """Choose a Markdown code fence longer than any run in the evidence quote."""
    longest_run = max((len(run) for run in re.findall(r"`+", text)), default=0)
    return "`" * max(3, longest_run + 1)


def render_markdown_report(profile: Profile) -> str:
    """Render a profile as a Markdown skill and evidence report."""
    skills = profile.skills
    metrics = profile.metrics
    lines = [
        "# Skill Profile",
        "",
        "| Skill | Level | Status |",
        "| --- | --- | --- |",
    ]
    for entry in skills:
        level = entry.level or "—"
        status = (
            "Claimed - not verified"
            if entry.status == "claimed_not_verified"
            else entry.status
        )
        lines.append(f"| {entry.skill} | {level} | {status} |")

    for entry in skills:
        if not entry.evidence:
            continue
        lines.extend(["", f"## {entry.skill}"])
        for evidence in entry.evidence:
            location = (
                f"{evidence.repo}/{evidence.file}:"
                f"{evidence.start_line}-{evidence.end_line}"
            )
            fence = _code_fence(evidence.quote)
            lines.extend(
                [
                    "",
                    f"- Evidence: `{location}`",
                    "",
                    f"  {fence}text",
                    *[f"  {line}" for line in evidence.quote.splitlines()],
                    f"  {fence}",
                    f"  Rationale: {evidence.rationale}",
                ]
            )

    lines.extend(
        [
            "",
            "## Run metrics",
            "",
            f"- Backend: {metrics.backend}",
            f"- Model: {metrics.model}",
            f"- Latency: {metrics.latency_s:.2f}s",
            f"- Tokens in/out: {metrics.tokens_in}/{metrics.tokens_out}",
            f"- LLM calls: {metrics.llm_calls}",
            f"- Cache hits: {metrics.cache_hits}",
            f"- Retries: {metrics.retries}",
        ]
    )
    return "\n".join(lines) + "\n"
