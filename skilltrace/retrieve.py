"""Retrieve candidate code evidence for taxonomy skills."""

import re
from collections.abc import Sequence

from rank_bm25 import BM25Okapi

from skilltrace.config import SkillDefinition
from skilltrace.schemas import Chunk

_TOKEN_PATTERN = re.compile(r"[a-z0-9_]+")
_IMPORT_LINE = re.compile(
    r"(?im)^\s*(?:(?:from|import|using|require)\b|#\s*include\b|.*\brequire\s*\()"
)
_IMPORT_WEIGHT = 3.0
_FILE_WEIGHT = 2.0
_KEYWORD_WEIGHT = 1.0


def _tokens(text: str) -> list[str]:
    """Split text into case-insensitive word tokens for BM25."""
    return _TOKEN_PATTERN.findall(text.casefold())


def _contains_term(text: str, term: str) -> bool:
    """Check for a whole import or keyword signal, allowing punctuation in the term."""
    return re.search(rf"(?<!\w){re.escape(term.casefold())}(?!\w)", text.casefold()) is not None


def _signal_score(chunk: Chunk, skill: SkillDefinition) -> float:
    """Score explicit imports, file names, and keyword signals."""
    text = chunk.text.casefold()
    import_text = "\n".join(
        line for line in chunk.text.splitlines() if _IMPORT_LINE.search(line)
    ).casefold()
    file_name = chunk.file.casefold()
    imports = sum(_contains_term(import_text, signal) for signal in skill.signals.imports)
    files = sum(signal.casefold() in file_name for signal in skill.signals.files)
    keywords = sum(_contains_term(text, signal) for signal in skill.signals.keywords)
    return imports * _IMPORT_WEIGHT + files * _FILE_WEIGHT + keywords * _KEYWORD_WEIGHT


def retrieve_candidates(
    chunks: Sequence[Chunk],
    skill: SkillDefinition,
    top_k: int = 5,
) -> list[Chunk]:
    """Return up to ``top_k`` positive-scoring chunks for one taxonomy skill."""
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")
    if not chunks:
        return []

    documents = [_tokens(chunk.text) for chunk in chunks]
    query = _tokens(" ".join(skill.signals.keywords))
    bm25_scores = [0.0] * len(chunks)
    populated_documents = [
        (index, document) for index, document in enumerate(documents) if document
    ]
    if query and populated_documents:
        corpus_indices, corpus = zip(*populated_documents)
        corpus_scores = BM25Okapi(list(corpus)).get_scores(query)
        for index, score in zip(corpus_indices, corpus_scores, strict=True):
            bm25_scores[index] = float(score)

    scored_chunks = []
    for index, chunk in enumerate(chunks):
        score = _signal_score(chunk, skill) + max(0.0, bm25_scores[index])
        if score > 0:
            scored_chunks.append((index, score, chunk))

    scored_chunks.sort(key=lambda result: (-result[1], result[0]))
    return [chunk for _, _, chunk in scored_chunks[:top_k]]
