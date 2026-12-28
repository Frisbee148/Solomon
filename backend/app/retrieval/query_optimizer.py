import re
from dataclasses import dataclass

from app.retrieval.config import normalize_arxiv_filter_item

ACRONYM_EXPANSIONS: dict[str, str] = {
    "RAG": "retrieval augmented generation",
    "LoRA": "low rank adaptation",
    "RRF": "reciprocal rank fusion",
    "LLM": "large language model",
    "NLP": "natural language processing",
    "RLHF": "reinforcement learning from human feedback",
    "DPO": "direct preference optimization",
    "MoE": "mixture of experts",
    "ViT": "vision transformer",
    "PEFT": "parameter efficient fine tuning",
    "KV": "key value",
    "CoT": "chain of thought",
}

NEW_ARXIV_ID_PATTERN = re.compile(r"\b\d{4}\.\d{4,5}(?:v\d+)?\b", re.IGNORECASE)
OLD_ARXIV_ID_PATTERN = re.compile(
    r"\b(?:[a-z-]+(?:\.[a-z]{2})?/\d{7}(?:v\d+)?)\b",
    re.IGNORECASE,
)
CATEGORY_PATTERN = re.compile(
    r"\b("
    r"(?:cs|stat|math|physics|eess|q-bio|q-fin|econ|astro-ph|cond-mat|hep-ex|hep-lat|hep-ph|hep-th)"
    r"\.[a-z]{2}|quant-ph"
    r")\b",
    re.IGNORECASE,
)
YEAR_EXPLICIT_PATTERN = re.compile(
    r"\b(?:since|after|from|in or after)\s+(199\d|20[0-3]\d)\b"
    r"|(?<![.\d/])(199\d|20[0-3]\d)(?:\+(?!\w)|\s+onwards\b)",
    re.IGNORECASE,
)
EXCLUDED_YEAR_PATTERN = re.compile(
    r"\b(?:before|until|prior to)\s+(199\d|20[0-3]\d)\b",
    re.IGNORECASE,
)
STANDALONE_YEAR_PATTERN = re.compile(r"(?<![.\d/])(199\d|20[0-3]\d)(?![.\d])")


def _canonicalize_category(raw: str) -> str:
    if "." not in raw:
        return raw.lower()
    prefix, suffix = raw.split(".", maxsplit=1)
    return f"{prefix.lower()}.{suffix.upper()}"


@dataclass
class OptimizedQuery:
    original_query: str
    rewritten_query: str
    category_filter: list[str] | None
    year_from: int | None
    arxiv_id_filter: list[str] | None
    expanded_terms: list[str]


class QueryOptimizer:
    def optimize(self, query: str) -> OptimizedQuery:
        cleaned = " ".join(query.strip().split())
        arxiv_ids = self._extract_arxiv_ids(cleaned)
        categories = self._extract_categories(cleaned)
        year_from = self._extract_year_from(cleaned)
        expanded_terms = self._expand_acronyms(cleaned)

        rewritten = cleaned
        if expanded_terms:
            rewritten = f"{cleaned} {' '.join(expanded_terms)}".strip()

        return OptimizedQuery(
            original_query=cleaned,
            rewritten_query=rewritten,
            category_filter=categories or None,
            year_from=year_from,
            arxiv_id_filter=arxiv_ids or None,
            expanded_terms=expanded_terms,
        )

    def _extract_arxiv_ids(self, text: str) -> list[str]:
        matches = [
            *NEW_ARXIV_ID_PATTERN.findall(text),
            *OLD_ARXIV_ID_PATTERN.findall(text),
        ]
        normalized = sorted({normalize_arxiv_filter_item(item) for item in matches})
        return normalized

    def _extract_categories(self, text: str) -> list[str]:
        matches = CATEGORY_PATTERN.findall(text)
        return sorted({_canonicalize_category(item) for item in matches})

    def _extract_year_from(self, text: str) -> int | None:
        stripped = NEW_ARXIV_ID_PATTERN.sub(" ", text)
        stripped = OLD_ARXIV_ID_PATTERN.sub(" ", stripped)

        explicit_match = YEAR_EXPLICIT_PATTERN.search(stripped)
        if explicit_match:
            year_str = explicit_match.group(1) or explicit_match.group(2)
            return int(year_str)

        stripped_excluded = EXCLUDED_YEAR_PATTERN.sub(" ", stripped)
        standalone_match = STANDALONE_YEAR_PATTERN.search(stripped_excluded)
        if standalone_match:
            return int(standalone_match.group(1))
        return None

    def _expand_acronyms(self, text: str) -> list[str]:
        lowered = " ".join(re.findall(r"[a-z0-9]+", text.lower()))
        additions: list[str] = []
        for acronym, expansion in ACRONYM_EXPANSIONS.items():
            pattern = rf"\b{re.escape(acronym)}\b"
            if re.search(pattern, text, re.IGNORECASE) and expansion not in lowered:
                additions.append(expansion)
        return additions
