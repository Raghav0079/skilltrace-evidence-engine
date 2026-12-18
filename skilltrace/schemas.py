"""Pydantic schemas shared across pipeline stages."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Level = Literal["Beginner", "Intermediate", "Advanced"]
Status = Literal["verified", "claimed_not_verified", "evidence_only"]


class SchemaModel(BaseModel):
    """Base model that rejects fields not defined by the project schema."""

    model_config = ConfigDict(extra="forbid")


class Chunk(SchemaModel):
    """A line-numbered piece of repository source."""

    chunk_id: str
    repo: str
    file: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    text: str
    language: str | None

    @model_validator(mode="after")
    def validate_line_range(self) -> "Chunk":
        """Ensure the inclusive range is ordered."""
        if self.end_line < self.start_line:
            raise ValueError("end_line must be greater than or equal to start_line")
        return self


class RepoMeta(SchemaModel):
    """Repository-level metadata collected during ingestion."""

    repo: str
    languages: dict[str, int]
    has_tests: bool
    has_dockerfile: bool
    has_ci: bool
    commit_count: int
    contributor_count: int
    commit_sha: str


class EvidenceItem(SchemaModel):
    """A quoted source span proposed as evidence for a skill."""

    chunk_id: str
    repo: str
    file: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    quote: str = Field(
        min_length=1,
        json_schema_extra={
            "description": "Verbatim contiguous source text containing between one and five lines.",
            "pattern": r"^(?:[^\r\n]*(?:\r\n|\r|\n)){0,4}[^\r\n]*$",
        },
    )
    rationale: str

    @model_validator(mode="after")
    def validate_evidence_span(self) -> "EvidenceItem":
        """Enforce an ordered line range and a concise, one-to-five-line quote."""
        if self.end_line < self.start_line:
            raise ValueError("end_line must be greater than or equal to start_line")
        if not 1 <= len(self.quote.splitlines()) <= 5:
            raise ValueError("quote must contain between 1 and 5 lines")
        return self


class JudgeResult(SchemaModel):
    """Structured skill assessment returned by the judge."""

    skill: str
    level: Level
    evidence: list[EvidenceItem]
    confidence: float = Field(ge=0, le=1)


class VerifiedResult(SchemaModel):
    """A judge result after evidence verification and level resolution."""

    skill: str
    level: Level | None
    evidence: list[EvidenceItem]
    dropped_evidence: list[EvidenceItem] = Field(default_factory=list)
    confidence: float | None = Field(ge=0, le=1)


class SupportVerdict(SchemaModel):
    """LLM assessment of whether a citation supports a skill and level."""

    supports_skill: bool
    supports_level: bool
    reason: str


class SkillEntry(SchemaModel):
    """A skill and its surviving and rejected evidence."""

    skill: str
    status: Status
    level: Level | None
    evidence: list[EvidenceItem]
    dropped_evidence: list[EvidenceItem] = Field(default_factory=list)
    confidence: float | None = Field(ge=0, le=1)


class RunMetrics(SchemaModel):
    """Aggregate backend usage and performance for a profile run."""

    backend: str
    model: str
    latency_s: float = Field(ge=0)
    tokens_in: int = Field(ge=0)
    tokens_out: int = Field(ge=0)
    llm_calls: int = Field(ge=0)
    cache_hits: int = Field(ge=0)
    retries: int = Field(ge=0)


class Profile(SchemaModel):
    """Complete assessment output for one or more repositories."""

    repos: list[RepoMeta]
    skills: list[SkillEntry]
    metrics: RunMetrics
