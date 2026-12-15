"""Validate hand labels and compute skill, level, and citation metrics."""

from collections.abc import Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator

from skilltrace.schemas import EvidenceItem, Level


class LabelEvidence(BaseModel):
    """A hand-labelled evidence span in a repository snapshot."""

    model_config = ConfigDict(extra="forbid")

    file: str = Field(min_length=1)
    lines: tuple[int, int]

    @model_validator(mode="after")
    def validate_line_range(self) -> "LabelEvidence":
        """Require one-based, inclusive, ordered line numbers."""
        if self.lines[0] < 1 or self.lines[1] < self.lines[0]:
            raise ValueError("evidence lines must be a positive, ordered range")
        return self


class SkillLabel(BaseModel):
    """Ground-truth level and evidence for one taxonomy skill."""

    model_config = ConfigDict(extra="forbid")

    level: Level | None
    evidence: list[LabelEvidence] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_evidence(self) -> "SkillLabel":
        """Require evidence for positive labels and forbid it for negative labels."""
        if (self.level is None) == bool(self.evidence):
            raise ValueError("positive labels need evidence and negative labels must not have it")
        return self


class RepoLabel(BaseModel):
    """Approved hand labels tied to an exact repository commit."""

    model_config = ConfigDict(extra="forbid")

    repo: str = Field(min_length=1)
    commit: str = Field(pattern=r"^[0-9a-fA-F]{40}$")
    skills: dict[str, SkillLabel]


class SkillDetectionMetrics(BaseModel):
    """Binary evidence-backed skill detection metrics."""

    true_positives: int = Field(ge=0)
    false_positives: int = Field(ge=0)
    false_negatives: int = Field(ge=0)
    precision: float = Field(ge=0, le=1)
    recall: float = Field(ge=0, le=1)
    f1: float = Field(ge=0, le=1)


class LevelMetrics(BaseModel):
    """Proficiency-level agreement for correctly detected positive skills."""

    compared: int = Field(ge=0)
    exact_accuracy: float | None = Field(default=None, ge=0, le=1)
    within_one_accuracy: float | None = Field(default=None, ge=0, le=1)


class CitationMetrics(BaseModel):
    """Agreement between cited spans and hand-labelled evidence spans."""

    cited_spans: int = Field(ge=0)
    matching_label_spans: int = Field(ge=0)
    label_span_match_rate: float | None = Field(default=None, ge=0, le=1)


class EvaluationMetrics(BaseModel):
    """Combined evaluation results for one repository and run condition."""

    skill_detection: SkillDetectionMetrics
    levels: LevelMetrics
    citations: CitationMetrics


def score_skill_presence(
    labels: Mapping[str, SkillLabel],
    predicted_skills: Sequence[str] | set[str],
) -> SkillDetectionMetrics:
    """Compute precision, recall, and F1 for a set of predicted skill names."""
    expected = {skill for skill, label in labels.items() if label.level is not None}
    predicted = set(predicted_skills)
    true_positives = len(expected & predicted)
    false_positives = len(predicted - expected)
    false_negatives = len(expected - predicted)
    precision = true_positives / len(predicted) if predicted else 0.0
    recall = true_positives / len(expected) if expected else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return SkillDetectionMetrics(
        true_positives=true_positives,
        false_positives=false_positives,
        false_negatives=false_negatives,
        precision=precision,
        recall=recall,
        f1=f1,
    )


def evaluate_predictions(
    labels: Mapping[str, SkillLabel],
    predictions: Mapping[str, tuple[Level | None, Sequence[EvidenceItem]]],
) -> EvaluationMetrics:
    """Score only evidence-backed predictions against the hand-labelled set."""
    evidence_backed = {
        skill: (level, evidence) for skill, (level, evidence) in predictions.items() if evidence
    }
    detection = score_skill_presence(labels, set(evidence_backed))
    expected = {skill for skill, label in labels.items() if label.level is not None}
    correctly_detected = expected & set(evidence_backed)

    compared_levels = [
        (labels[skill].level, evidence_backed[skill][0])
        for skill in correctly_detected
        if evidence_backed[skill][0] is not None
    ]
    level_order = {"Beginner": 0, "Intermediate": 1, "Advanced": 2}
    exact = sum(
        expected_level == predicted_level for expected_level, predicted_level in compared_levels
    )
    within_one = sum(
        abs(level_order[expected_level] - level_order[predicted_level]) <= 1
        for expected_level, predicted_level in compared_levels
    )
    levels = LevelMetrics(
        compared=len(compared_levels),
        exact_accuracy=exact / len(compared_levels) if compared_levels else None,
        within_one_accuracy=within_one / len(compared_levels) if compared_levels else None,
    )

    cited_spans = 0
    matching_label_spans = 0
    for skill, (_, evidence_items) in predictions.items():
        label_spans = labels.get(skill)
        for evidence in evidence_items:
            cited_spans += 1
            if label_spans is None:
                continue
            if any(
                evidence.file == expected_span.file
                and evidence.start_line <= expected_span.lines[1]
                and expected_span.lines[0] <= evidence.end_line
                for expected_span in label_spans.evidence
            ):
                matching_label_spans += 1

    citations = CitationMetrics(
        cited_spans=cited_spans,
        matching_label_spans=matching_label_spans,
        label_span_match_rate=(matching_label_spans / cited_spans if cited_spans else None),
    )
    return EvaluationMetrics(skill_detection=detection, levels=levels, citations=citations)
