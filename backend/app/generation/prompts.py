import re
from collections.abc import Sequence
from dataclasses import dataclass

from app.retrieval.config import RetrievedChunk

ABSTENTION_PHRASE = "Insufficient evidence in the retrieved papers to answer this question."
SYSTEM_PROMPT = (
    "You are Solomon, a research assistant that answers questions strictly using the provided "
    "arXiv paper excerpts labeled [C1], [C2], and so on. Cite every factual claim inline using "
    "its exact marker (for example [C1] or [C1][C2]). Never fabricate facts or citation markers "
    "that are not present in the provided sources. If the retrieved excerpts do not contain "
    f"enough evidence to answer the question, respond with exactly: {ABSTENTION_PHRASE}"
)

_BRACKET_PATTERN = re.compile(r"\[([^\[\]]+)\]")
_MARKER_GROUP_PATTERN = re.compile(r"^C([1-9]\d*)(?:\s*,\s*C([1-9]\d*))*$")
_SINGLE_MARKER_PATTERN = re.compile(r"C([1-9]\d*)")
_DEFAULT_EXCERPT_CHARS = 240
_PUNCTUATION_SPACE_PATTERN = re.compile(r"\s+([.,!?;:])")


@dataclass(frozen=True)
class CitationRecord:
    marker: str
    paper_id: str
    arxiv_id: str
    title: str
    page_number: int
    section_title: str
    passage_id: str
    excerpt: str


def format_citation_marker(index: int) -> str:
    if index < 1:
        raise ValueError("Citation marker index must be >= 1")
    return f"[C{index}]"


def _make_excerpt(text: str, max_chars: int = _DEFAULT_EXCERPT_CHARS) -> str:
    compact = " ".join(text.split())
    if len(compact) <= max_chars:
        return compact
    return f"{compact[:max_chars]}..."


def format_context_block(chunks: Sequence[RetrievedChunk]) -> str:
    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        marker = format_citation_marker(idx)
        arxiv_id = chunk.arxiv_id.strip() or "Unknown"
        title = chunk.title.strip() or "Untitled"
        section = chunk.section_title.strip() or "Unknown"
        header = (
            f"{marker} arXiv: {arxiv_id} | Title: {title} | "
            f"Page: {chunk.page_number} | Section: {section}"
        )
        blocks.append(f"{header}\n{chunk.text.strip()}")
    return "\n\n".join(blocks)


def build_rag_messages(
    query: str,
    chunks: Sequence[RetrievedChunk],
) -> list[dict[str, str]]:
    context = format_context_block(chunks)
    user_content = (
        f"Question: {query.strip()}\n\n"
        f"Sources:\n{context}\n\n"
        "Answer using only the sources above with inline citations ([C1], [C2], ...). "
        f"If the sources do not answer the question, respond with exactly: {ABSTENTION_PHRASE}"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def is_abstention_text(text: str) -> bool:
    normalized = " ".join(text.lower().split())
    return ABSTENTION_PHRASE.lower() in normalized


def extract_cited_markers(text: str) -> list[str]:
    markers: list[str] = []
    seen: set[str] = set()
    for bracket_match in _BRACKET_PATTERN.finditer(text):
        inner = bracket_match.group(1).strip()
        if not _MARKER_GROUP_PATTERN.match(inner):
            continue
        for marker_match in _SINGLE_MARKER_PATTERN.finditer(inner):
            normalized = f"[C{int(marker_match.group(1))}]"
            if normalized not in seen:
                seen.add(normalized)
                markers.append(normalized)
    return markers


def strip_citation_markers(text: str) -> str:
    def _replace(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        if _MARKER_GROUP_PATTERN.match(inner):
            return " "
        return match.group(0)

    stripped = _BRACKET_PATTERN.sub(_replace, text)
    compact = " ".join(stripped.split())
    return _PUNCTUATION_SPACE_PATTERN.sub(r"\1", compact).strip()


def build_citations_from_answer(
    answer_text: str,
    chunks: Sequence[RetrievedChunk],
    *,
    max_excerpt_chars: int = _DEFAULT_EXCERPT_CHARS,
) -> list[CitationRecord]:
    citations: list[CitationRecord] = []
    for marker in extract_cited_markers(answer_text):
        idx = int(marker[2:-1])
        if idx < 1 or idx > len(chunks):
            continue
        chunk = chunks[idx - 1]
        citations.append(
            CitationRecord(
                marker=marker,
                paper_id=chunk.paper_id,
                arxiv_id=chunk.arxiv_id,
                title=chunk.title,
                page_number=chunk.page_number,
                section_title=chunk.section_title,
                passage_id=chunk.passage_id,
                excerpt=_make_excerpt(chunk.text, max_chars=max_excerpt_chars),
            )
        )
    return citations
