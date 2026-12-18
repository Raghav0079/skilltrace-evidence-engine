"""Load and validate application configuration."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from skilltrace.schemas import Level


class ConfigModel(BaseModel):
    """Base model that rejects unknown configuration keys."""

    model_config = ConfigDict(extra="forbid")


class LocalBackendConfig(ConfigModel):
    """Settings for local Ollama inference."""

    model: str = Field(min_length=1)
    fallback_model: str | None = None
    num_ctx: int = Field(default=8192, gt=0)
    num_predict: int | None = Field(default=None, gt=0)


class HostedProviderConfig(ConfigModel):
    """Connection settings for one hosted OpenAI-compatible provider."""

    base_url: AnyHttpUrl
    api_key_env: str = Field(min_length=1)
    model: str = Field(min_length=1)
    min_delay_s: float | None = Field(default=None, ge=0)


class HostedBackendConfig(ConfigModel):
    """Provider selection and settings for hosted inference."""

    provider: Literal["gemini", "groq", "nvidia"]
    gemini: HostedProviderConfig
    groq: HostedProviderConfig
    nvidia: HostedProviderConfig

    @property
    def selected(self) -> HostedProviderConfig:
        """Return the configuration for the selected provider."""
        return getattr(self, self.provider)


class AppConfig(ConfigModel):
    """Validated application configuration loaded from YAML."""

    backend: Literal["local", "hosted"] = "hosted"
    top_k: int = Field(default=5, gt=0)
    chunk_lines: int = Field(default=60, gt=0)
    chunk_overlap: int = Field(default=10, ge=0)
    min_delay_s: float = Field(default=2.0, ge=0)
    local: LocalBackendConfig
    hosted: HostedBackendConfig

    @model_validator(mode="after")
    def validate_chunk_overlap(self) -> "AppConfig":
        """Require overlap to be smaller than the chunk size."""
        if self.chunk_overlap >= self.chunk_lines:
            raise ValueError("chunk_overlap must be smaller than chunk_lines")
        return self


class SkillSignals(ConfigModel):
    """Deterministic retrieval signals for a taxonomy skill."""

    imports: list[str]
    files: list[str]
    keywords: list[str]


class SkillDefinition(ConfigModel):
    """Aliases, retrieval signals, and level rubric for one skill."""

    name: str = Field(min_length=1)
    aliases: list[str]
    signals: SkillSignals
    rubric: dict[Level, str]

    @model_validator(mode="after")
    def validate_rubric(self) -> "SkillDefinition":
        """Require rubric descriptions for every supported proficiency level."""
        if set(self.rubric) != {"Beginner", "Intermediate", "Advanced"}:
            raise ValueError("rubric must define Beginner, Intermediate, and Advanced")
        if any(not description.strip() for description in self.rubric.values()):
            raise ValueError("rubric descriptions must not be empty")
        return self


Taxonomy = dict[str, SkillDefinition]
_TAXONOMY_ADAPTER = TypeAdapter(Taxonomy)


def _read_yaml(path: Path) -> object:
    """Read a YAML document and report file/parser failures with its path."""
    try:
        with path.open(encoding="utf-8") as file:
            return yaml.safe_load(file)
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Unable to load YAML file {path}: {exc}") from exc


def load_config(path: str | Path = "config.yaml") -> AppConfig:
    """Load and validate application settings from a YAML file."""
    return AppConfig.model_validate(_read_yaml(Path(path)))


def load_taxonomy(path: str | Path = "taxonomy.yaml") -> Taxonomy:
    """Load and validate taxonomy skills keyed by their stable identifier."""
    data = _read_yaml(Path(path))
    if not isinstance(data, dict):
        raise ValueError(f"Taxonomy file {path} must contain a mapping of skill identifiers")
    return _TAXONOMY_ADAPTER.validate_python(data)
