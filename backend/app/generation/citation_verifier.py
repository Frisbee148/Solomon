import asyncio
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

from app.generation.prompts import (
    CitationRecord,
    build_citations_from_answer,
    extract_cited_markers,
    is_abstention_text,
    strip_citation_markers,
)
from app.retrieval.config import RetrievedChunk
from app.retrieval.reranker import RerankerProtocol

_HORIZONTAL_RULE_PATTERN = re.compile(r"^[-*_]{3,}$")
_LIST_PREFIX_PATTERN = re.compile(r"^(?:[-*•]\s+|\d+[.)]\s+)")
_TRAILING_MARKERS_PATTERN = re.compile(r"(?:\s*\[C[1-9]\d*(?:\s*,\s*C[1-9]\d*)*\])+")
_WORD_BEFORE_DOT_PATTERN = re.compile(r"([A-Za-z]+(?:\.[A-Za-z]+)*)$")
_CONTENT_TOKEN_PATTERN = re.compile(r"[a-z0-9_]+(?:\.[0-9]+)*")
_REFUSAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^(?:i\s+(?:cannot|can't|am unable to)\s+answer|unable to answer)\b"),
    re.compile(r"^insufficient\s+evidence\b"),
    re.compile(r"^not\s+enough\s+(?:evidence|information)\b"),
    re.compile(
        r"^(?:the\s+)?(?:provided|retrieved)\s+(?:papers|excerpts|sources|context)\s+"
        r"do(?:es)?\s+not\s+(?:contain|provide|mention|include)\s+"
        r"(?:enough|sufficient)\s+(?:evidence|information)\b"
    ),
    re.compile(
        r"^there\s+is\s+(?:insufficient|not\s+enough)\s+(?:evidence|information)\s+"
        r"in\s+the\s+(?:provided|retrieved)\b"
    ),
    re.compile(r"^cannot\s+be\s+determined\s+from\s+the\s+(?:provided|retrieved)\b"),
)
_ABBREVIATIONS: frozenset[str] = frozenset(
    {
        "al",
        "approx",
        "cf",
        "dr",
        "e.g",
        "eq",
        "eqs",
        "etc",
        "fig",
        "figs",
        "i.e",
        "jr",
        "mr",
        "mrs",
        "no",
        "pp",
        "prof",
        "ref",
        "refs",
        "resp",
        "sec",
        "secs",
        "sr",
        "st",
        "vol",
        "vs",
    }
)
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "also",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "might",
        "more",
        "most",
        "no",
        "not",
        "of",
        "on",
        "or",
        "other",
        "our",
        "should",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "these",
        "they",
        "this",
        "those",
        "to",
        "us",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "whose",
        "why",
        "will",
        "with",
        "would",
    }
)


@dataclass(frozen=True)
class ClaimVerification:
    claim_text: str
    cited_markers: list[str]
    supported: bool
    entailment_score: float | None
    invalid_markers: list[str]


@dataclass(frozen=True)
class CitationVerificationReport:
    claims: list[ClaimVerification]
    citations: list[CitationRecord]
    citation_precision: float | None
    citation_coverage: float | None
    citation_recall: float | None
    unsupported_claim_rate: float | None
    abstained: bool


def _content_tokens(text: str) -> set[str]:
    tokens: set[str] = set()
    for match in _CONTENT_TOKEN_PATTERN.findall(text.lower()):
        if match in _STOPWORDS:
            continue
        if len(match) >= 2 or match.isdigit():
            tokens.add(match)
    return tokens


def _lexical_overlap(claim_text: str, passage_text: str) -> float:
    claim_tokens = _content_tokens(claim_text)
    passage_tokens = _content_tokens(passage_text)
    if not claim_tokens or not passage_tokens:
        return 0.0
    return len(claim_tokens & passage_tokens) / len(claim_tokens)


def _is_standalone_header(line: str) -> bool:
    if line.startswith("#") or _HORIZONTAL_RULE_PATTERN.match(line):
        return True
    cleaned = line.strip("*_ ").strip()
    return cleaned.endswith(":") and not extract_cited_markers(line)


def _is_sentence_boundary(line: str, idx: int) -> bool:
    ch = line[idx]
    if ch not in ".!?":
        return False
    prev_char = line[idx - 1] if idx > 0 else ""
    next_char = line[idx + 1] if idx + 1 < len(line) else ""
    if ch == ".":
        if prev_char.isdigit() and next_char.isdigit():
            return False
        word_match = _WORD_BEFORE_DOT_PATTERN.search(line[:idx])
        if word_match is not None:
            raw_word = word_match.group(1)
            word = raw_word.lower()
            if word in _ABBREVIATIONS or word.split(".")[-1] in _ABBREVIATIONS:
                return False
            if len(word) == 1 and word.isalpha() and next_char == " ":
                rest = line[idx + 1 :].lstrip()
                if rest and (rest[0].islower() or raw_word.isupper()):
                    return False
    if idx + 1 == len(line) or next_char.isspace():
        return True
    if next_char == "[" and _TRAILING_MARKERS_PATTERN.match(line[idx + 1 :]):
        return True
    return False


def _split_line_sentences(line: str) -> list[str]:
    segments: list[str] = []
    start = 0
    idx = 0
    length = len(line)
    while idx < length:
        if not _is_sentence_boundary(line, idx):
            idx += 1
            continue
        end = idx + 1
        while end < length and line[end] in ".!?":
            end += 1
        marker_match = _TRAILING_MARKERS_PATTERN.match(line[end:])
        if marker_match is not None:
            end += marker_match.end()
        if end < length and not line[end].isspace():
            idx = end
            continue
        segment = line[start:end].strip()
        if segment:
            segments.append(segment)
        while end < length and line[end].isspace():
            end += 1
        start = end
        idx = end
    tail = line[start:].strip()
    if tail:
        segments.append(tail)
    return segments


def split_into_claims(answer_text: str) -> list[str]:
    claims: list[str] = []
    for raw_line in answer_text.splitlines():
        line = raw_line.strip()
        if not line or _is_standalone_header(line):
            continue
        line = _LIST_PREFIX_PATTERN.sub("", line).strip()
        if not line:
            continue
        for sentence in _split_line_sentences(line):
            for clause in sentence.split(";"):
                cleaned = clause.strip()
                if not cleaned:
                    continue
                if _CONTENT_TOKEN_PATTERN.search(strip_citation_markers(cleaned).lower()):
                    claims.append(cleaned)
    return claims


def _has_valid_marker(text: str, chunk_count: int) -> bool:
    for marker in extract_cited_markers(text):
        idx = int(marker[2:-1])
        if 1 <= idx <= chunk_count:
            return True
    return False


def _detect_abstention(
    answer_text: str,
    chunk_count: int,
    *,
    explicit_abstained: bool = False,
) -> bool:
    if explicit_abstained or is_abstention_text(answer_text):
        return True
    normalized = " ".join(answer_text.lower().split())
    if not normalized or _has_valid_marker(answer_text, chunk_count):
        return False
    return any(pattern.search(normalized) for pattern in _REFUSAL_PATTERNS)


def _normalize_expected_ids(expected_paper_ids: Sequence[str] | None) -> set[str]:
    if not expected_paper_ids:
        return set()
    return {pid.strip() for pid in expected_paper_ids if pid and pid.strip()}


def _chunk_matches_expected(chunk: RetrievedChunk, expected_id: str) -> bool:
    return expected_id == chunk.paper_id or expected_id == chunk.arxiv_id


class ClaimVerifier:
    def __init__(
        self,
        reranker: RerankerProtocol | None = None,
        *,
        entailment_threshold: float = 0.0,
        lexical_overlap_threshold: float = 0.25,
    ) -> None:
        self._reranker = reranker
        self._entailment_threshold = entailment_threshold
        self._lexical_overlap_threshold = lexical_overlap_threshold

    def _score_claim_passages(
        self,
        clean_claim: str,
        cited_chunks: list[RetrievedChunk],
    ) -> list[tuple[float | None, bool]]:
        if not cited_chunks:
            return []
        passages = [chunk.text for chunk in cited_chunks]
        if self._reranker is None:
            results: list[tuple[float | None, bool]] = []
            for passage in passages:
                overlap = _lexical_overlap(clean_claim, passage)
                results.append((overlap, overlap >= self._lexical_overlap_threshold))
            return results
        raw_scores = self._reranker.score_pairs(clean_claim, passages)
        if len(raw_scores) != len(passages):
            raise ValueError(
                f"Reranker returned {len(raw_scores)} scores for {len(passages)} cited passages"
            )
        results = []
        for raw_score in raw_scores:
            score_val = float(raw_score)
            if not math.isfinite(score_val):
                results.append((None, False))
            else:
                results.append((score_val, score_val >= self._entailment_threshold))
        return results

    def verify(
        self,
        answer_text: str,
        chunks: list[RetrievedChunk],
        expected_paper_ids: list[str] | None = None,
        is_unanswerable: bool = False,
        *,
        explicit_abstained: bool = False,
    ) -> CitationVerificationReport:
        _ = is_unanswerable
        if _detect_abstention(
            answer_text,
            len(chunks),
            explicit_abstained=explicit_abstained,
        ):
            return CitationVerificationReport(
                claims=[],
                citations=[],
                citation_precision=None,
                citation_coverage=None,
                citation_recall=None,
                unsupported_claim_rate=None,
                abstained=True,
            )

        raw_claims = split_into_claims(answer_text)
        claim_results: list[ClaimVerification] = []
        total_pairs = 0
        supported_pairs = 0
        supported_chunks: list[RetrievedChunk] = []

        for claim_text in raw_claims:
            valid_markers: list[str] = []
            invalid_markers: list[str] = []
            cited_chunks: list[RetrievedChunk] = []
            for marker in extract_cited_markers(claim_text):
                idx = int(marker[2:-1])
                if 1 <= idx <= len(chunks):
                    valid_markers.append(marker)
                    cited_chunks.append(chunks[idx - 1])
                else:
                    invalid_markers.append(marker)

            total_pairs += len(valid_markers) + len(invalid_markers)
            clean_claim = strip_citation_markers(claim_text)
            pair_outcomes = self._score_claim_passages(clean_claim, cited_chunks)
            finite_scores: list[float] = []
            claim_supported = False
            for chunk, (score, pair_ok) in zip(cited_chunks, pair_outcomes, strict=True):
                if score is not None:
                    finite_scores.append(score)
                if pair_ok:
                    supported_pairs += 1
                    claim_supported = True
                    supported_chunks.append(chunk)

            entailment_score = max(finite_scores) if finite_scores else None
            claim_results.append(
                ClaimVerification(
                    claim_text=claim_text,
                    cited_markers=valid_markers,
                    supported=claim_supported,
                    entailment_score=entailment_score,
                    invalid_markers=invalid_markers,
                )
            )

        total_claims = len(claim_results)
        supported_claims = sum(1 for claim in claim_results if claim.supported)
        citation_precision = supported_pairs / total_pairs if total_pairs > 0 else None
        citation_coverage = supported_claims / total_claims if total_claims > 0 else None
        unsupported_claim_rate = (
            (total_claims - supported_claims) / total_claims if total_claims > 0 else None
        )

        expected_ids = _normalize_expected_ids(expected_paper_ids)
        if expected_ids:
            matched_count = sum(
                1
                for exp_id in expected_ids
                if any(_chunk_matches_expected(chunk, exp_id) for chunk in supported_chunks)
            )
            citation_recall: float | None = matched_count / len(expected_ids)
        else:
            citation_recall = None

        citations = build_citations_from_answer(answer_text, chunks)
        return CitationVerificationReport(
            claims=claim_results,
            citations=citations,
            citation_precision=citation_precision,
            citation_coverage=citation_coverage,
            citation_recall=citation_recall,
            unsupported_claim_rate=unsupported_claim_rate,
            abstained=False,
        )

    async def verify_async(
        self,
        answer_text: str,
        chunks: list[RetrievedChunk],
        expected_paper_ids: list[str] | None = None,
        is_unanswerable: bool = False,
        *,
        explicit_abstained: bool = False,
    ) -> CitationVerificationReport:
        if self._reranker is None:
            return self.verify(
                answer_text,
                chunks,
                expected_paper_ids=expected_paper_ids,
                is_unanswerable=is_unanswerable,
                explicit_abstained=explicit_abstained,
            )
        return await asyncio.to_thread(
            self.verify,
            answer_text,
            chunks,
            expected_paper_ids,
            is_unanswerable,
            explicit_abstained=explicit_abstained,
        )


def score_abstention_accuracy(abstained: bool, is_unanswerable: bool) -> float:
    return 1.0 if bool(abstained) == bool(is_unanswerable) else 0.0


def score_multi_hop_accuracy(
    report: CitationVerificationReport,
    expected_paper_ids: list[str],
    answer_correct: bool | None = None,
) -> float | None:
    expected_ids = _normalize_expected_ids(expected_paper_ids)
    if len(expected_ids) < 2:
        return None
    if report.abstained or answer_correct is False:
        return 0.0
    if report.citation_recall is not None and report.citation_recall < 1.0:
        return 0.0
    citation_keys_by_marker: dict[str, set[str]] = {
        citation.marker: {citation.paper_id, citation.arxiv_id} for citation in report.citations
    }
    single_marker_keys: set[str] = set()
    any_supported_keys: set[str] = set()
    for claim in report.claims:
        if not claim.supported:
            continue
        is_single = len(claim.cited_markers) == 1
        for marker in claim.cited_markers:
            keys = citation_keys_by_marker.get(marker, set())
            any_supported_keys.update(keys)
            if is_single:
                single_marker_keys.update(keys)
    if not all(exp_id in any_supported_keys for exp_id in expected_ids):
        return 0.0
    if report.citation_recall is not None:
        return 1.0
    if all(exp_id in single_marker_keys for exp_id in expected_ids):
        return 1.0
    return None
