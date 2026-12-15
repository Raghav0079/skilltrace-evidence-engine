"""Clone public repositories and extract line-numbered code chunks."""

import json
import os
import re
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from urllib.parse import unquote, urlparse

from skilltrace.schemas import Chunk, RepoMeta

_CLONE_DEPTH = "200"
_MAX_FILE_BYTES = 200 * 1024
_SKIP_DIRS = {
    ".git",
    "node_modules",
    "venv",
    ".venv",
    "dist",
    "build",
    "__pycache__",
}
_LOCK_FILES = {
    "cargo.lock",
    "gemfile.lock",
    "npm-shrinkwrap.json",
    "package-lock.json",
    "pipfile.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "uv.lock",
    "yarn.lock",
}
_DEPENDENCY_FILES = {
    "build.gradle",
    "build.gradle.kts",
    "build.sbt",
    "cargo.toml",
    "composer.json",
    "environment.yml",
    "gemfile",
    "go.mod",
    "package.json",
    "pipfile",
    "pom.xml",
    "pyproject.toml",
    "requirements.txt",
    "setup.cfg",
}
_LANGUAGES: dict[str, str | None] = {
    ".c": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".cs": "csharp",
    ".css": "css",
    ".go": "go",
    ".h": "c",
    ".hpp": "cpp",
    ".html": "html",
    ".ipynb": None,
    ".java": "java",
    ".js": "javascript",
    ".jsx": "javascript",
    ".kt": "kotlin",
    ".php": "php",
    ".py": "python",
    ".rb": "ruby",
    ".rs": "rust",
    ".scala": "scala",
    ".scss": "scss",
    ".sh": "shell",
    ".sql": "sql",
    ".swift": "swift",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".vue": "vue",
    ".svelte": "svelte",
    ".yaml": "yaml",
    ".yml": "yaml",
}


def _validate_chunking(chunk_lines: int, chunk_overlap: int) -> None:
    """Reject invalid chunk sizes before any repository is cloned."""
    if chunk_lines <= 0:
        raise ValueError("chunk_lines must be greater than zero")
    if chunk_overlap < 0 or chunk_overlap >= chunk_lines:
        raise ValueError("chunk_overlap must be non-negative and smaller than chunk_lines")


def _repository_id(source: str | Path) -> str:
    """Return owner/name for GitHub URLs or the directory name for local sources."""
    value = str(source)
    parsed = urlparse(value)
    if parsed.username or parsed.password:
        raise ValueError("Repository URLs must not contain credentials")
    if parsed.scheme in {"http", "https"}:
        if parsed.hostname not in {"github.com", "www.github.com"}:
            raise ValueError("Only public GitHub repository URLs are supported")
        parts = [part for part in parsed.path.strip("/").split("/") if part]
        if len(parts) != 2:
            raise ValueError("GitHub repository URL must have the form owner/name")
        return f"{parts[0]}/{parts[1].removesuffix('.git')}"

    local_path = unquote(parsed.path) if parsed.scheme == "file" else value
    name = Path(local_path).name.removesuffix(".git")
    if not name:
        raise ValueError("Repository source must identify a repository")
    return name


def _is_ci_file(relative_path: Path) -> bool:
    """Identify common continuous-integration configuration paths."""
    parts = [part.casefold() for part in relative_path.parts]
    name = relative_path.name.casefold()
    has_github_workflows = any(
        parts[index : index + 2] == [".github", "workflows"] for index in range(len(parts) - 1)
    )
    return (
        has_github_workflows
        or name in {".gitlab-ci.yml", ".travis.yml", "azure-pipelines.yml", "jenkinsfile"}
        or (".circleci" in parts and name in {"config.yml", "config.yaml"})
    )


def _is_relevant_file(relative_path: Path) -> bool:
    """Keep source, tests, repository configuration, dependencies, and README files."""
    name = relative_path.name.casefold()
    if name in _LOCK_FILES or name.endswith(".lock") or ".min." in name:
        return False
    if name == "readme" or name.startswith("readme."):
        return True
    if name == "dockerfile" or name.startswith("dockerfile."):
        return True
    if name.startswith("docker-compose.") or name in _DEPENDENCY_FILES:
        return True
    if name.startswith("requirements") and relative_path.suffix.casefold() == ".txt":
        return True
    return relative_path.suffix.casefold() in _LANGUAGES or _is_ci_file(relative_path)


def _repository_files(root: Path) -> list[tuple[Path, Path]]:
    """Return relevant files in stable repository-relative order."""
    files: list[tuple[Path, Path]] = []
    for current, directories, filenames in os.walk(root):
        current_path = Path(current)
        directories[:] = sorted(
            name
            for name in directories
            if name.casefold() not in _SKIP_DIRS and not (current_path / name).is_symlink()
        )
        for filename in sorted(filenames):
            path = current_path / filename
            relative_path = path.relative_to(root)
            if path.is_symlink() or not _is_relevant_file(relative_path):
                continue
            if path.stat().st_size > _MAX_FILE_BYTES:
                continue
            files.append((relative_path, path))
    return files


def _read_text(path: Path) -> str | None:
    """Read UTF-8 text, skipping binary or undecodable files."""
    contents = path.read_bytes()
    if b"\0" in contents or len(contents) > _MAX_FILE_BYTES:
        return None
    try:
        return contents.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _make_chunks(
    repo: str,
    file: str,
    text: str,
    language: str | None,
    chunk_lines: int,
    chunk_overlap: int,
) -> list[Chunk]:
    """Split text into overlapping chunks with original 1-based line numbers."""
    lines = text.splitlines()
    if not lines:
        return []

    chunks: list[Chunk] = []
    step = chunk_lines - chunk_overlap
    for start_index in range(0, len(lines), step):
        start_line = start_index + 1
        end_index = min(start_index + chunk_lines, len(lines))
        end_line = end_index
        chunks.append(
            Chunk(
                chunk_id=f"{repo}:{file}:{start_line}-{end_line}",
                repo=repo,
                file=file,
                start_line=start_line,
                end_line=end_line,
                text="\n".join(lines[start_index:end_index]),
                language=language,
            )
        )
    return chunks


def _notebook_chunks(
    repo: str,
    file: str,
    text: str,
    chunk_lines: int,
    chunk_overlap: int,
) -> list[Chunk]:
    """Extract code cells using their original 1-based notebook cell indexes."""
    notebook = json.loads(text)
    cells = notebook.get("cells", [])
    metadata = notebook.get("metadata", {})
    language = metadata.get("language_info", {}).get("name") or metadata.get("kernelspec", {}).get(
        "language"
    )
    if not isinstance(language, str):
        language = None
    elif language:
        language = language.casefold()
    chunks: list[Chunk] = []
    for cell_index, cell in enumerate(cells, start=1):
        if cell.get("cell_type") != "code":
            continue
        source = cell.get("source", "")
        cell_text = "".join(source) if isinstance(source, list) else source
        if not isinstance(cell_text, str):
            continue
        virtual_file = f"{file}::cell{cell_index}"
        chunks.extend(
            _make_chunks(
                repo,
                virtual_file,
                cell_text,
                language,
                chunk_lines,
                chunk_overlap,
            )
        )
    return chunks


def _git_output(directory: Path, *arguments: str) -> str:
    """Run a git query against the cloned repository."""
    return subprocess.check_output(
        ["git", "-C", str(directory), *arguments],
        text=True,
        stderr=subprocess.PIPE,
    ).strip()


def ingest_repo(
    repo_url: str | Path,
    *,
    chunk_lines: int = 60,
    chunk_overlap: int = 10,
    revision: str | None = None,
) -> tuple[RepoMeta, list[Chunk]]:
    """Clone a public GitHub repository and return its metadata and code chunks.

    The shallow clone retains up to 200 commits, so commit and contributor counts
    reflect the available history and may be lower than lifetime totals.
    """
    _validate_chunking(chunk_lines, chunk_overlap)
    if revision is not None and not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        raise ValueError("revision must be a full 40-character commit SHA")
    repo = _repository_id(repo_url)
    with tempfile.TemporaryDirectory(prefix="skilltrace-") as temporary_directory:
        checkout = Path(temporary_directory) / "repository"
        try:
            subprocess.run(
                [
                    "git",
                    "-c",
                    "credential.helper=",
                    "-c",
                    "core.askPass=",
                    "clone",
                    "--depth",
                    _CLONE_DEPTH,
                    "--no-tags",
                    str(repo_url),
                    str(checkout),
                ],
                check=True,
                capture_output=True,
                text=True,
                env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
            )
        except subprocess.CalledProcessError as error:
            detail = error.stderr.strip() or "no additional details"
            message = f"git clone failed with exit code {error.returncode}: {detail}"
            raise RuntimeError(message) from error

        if revision is not None:
            _checkout_revision(checkout, revision)

        chunks: list[Chunk] = []
        language_counts: Counter[str] = Counter()
        has_tests = False
        has_dockerfile = False
        has_ci = False

        for relative_path, path in _repository_files(checkout):
            text = _read_text(path)
            if text is None:
                continue

            relative_name = relative_path.as_posix()
            suffix = relative_path.suffix.casefold()
            if suffix:
                language_counts[suffix] += 1
            has_tests |= _is_test_path(relative_path)
            has_dockerfile |= relative_path.name.casefold().startswith("dockerfile")
            has_ci |= _is_ci_file(relative_path)

            if suffix == ".ipynb":
                try:
                    chunks.extend(
                        _notebook_chunks(
                            repo,
                            relative_name,
                            text,
                            chunk_lines,
                            chunk_overlap,
                        )
                    )
                except (json.JSONDecodeError, AttributeError, TypeError) as error:
                    raise ValueError(f"Invalid notebook {relative_name}: {error}") from error
            else:
                chunks.extend(
                    _make_chunks(
                        repo,
                        relative_name,
                        text,
                        _LANGUAGES.get(suffix),
                        chunk_lines,
                        chunk_overlap,
                    )
                )

        authors = _git_output(checkout, "log", "--format=%ae").splitlines()
        meta = RepoMeta(
            repo=repo,
            languages=dict(sorted(language_counts.items())),
            has_tests=has_tests,
            has_dockerfile=has_dockerfile,
            has_ci=has_ci,
            commit_count=int(_git_output(checkout, "rev-list", "--count", "HEAD")),
            contributor_count=len(set(authors)),
            commit_sha=_git_output(checkout, "rev-parse", "HEAD"),
        )
        return meta, chunks


def _checkout_revision(checkout: Path, revision: str) -> None:
    """Check out the requested commit, fetching it if it is outside the clone depth."""
    try:
        subprocess.run(
            ["git", "-C", str(checkout), "checkout", "--detach", revision],
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError:
        try:
            subprocess.run(
                ["git", "-C", str(checkout), "fetch", "--depth", "1", "origin", revision],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                ["git", "-C", str(checkout), "checkout", "--detach", revision],
                check=True,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError as error:
            detail = error.stderr.strip() or "no additional details"
            raise RuntimeError(
                f"Unable to check out repository commit {revision}: {detail}"
            ) from error

    actual_revision = _git_output(checkout, "rev-parse", "HEAD")
    if actual_revision.casefold() != revision.casefold():
        raise RuntimeError(
            f"Requested repository commit {revision}, but checked out {actual_revision}"
        )


def _is_test_path(relative_path: Path) -> bool:
    """Return whether a path is conventionally identified as a test."""
    parts = [part.casefold() for part in relative_path.parts]
    name = relative_path.name.casefold()
    suffix = relative_path.suffix.casefold()
    return (
        any(part in {"test", "tests"} for part in parts[:-1])
        or name.startswith("test_")
        or ".test." in name
        or (suffix in _LANGUAGES and name.endswith(f"_test{suffix}"))
    )
