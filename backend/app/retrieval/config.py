import json
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from app.ingestion.arxiv_client import normalize_arxiv_id

STAGE_LATENCY_KEYS: tuple[str, ...] = (
    "query_embedding",
    "bm25",
    "vector",
    "fusion",
    "rerank",
)


class RetrievalMode(StrEnum):
    BM25 = "bm25"
    DENSE = "dense"
    HYBRID = "hybrid"
    HYBRID_RRF = "hybrid_rrf"
    HYBRID_RERANK = "hybrid_rerank"
    OPTIMIZED = "optimized"


def zero_stage_latencies() -> dict[str, float]:
    return dict.fromkeys(STAGE_LATENCY_KEYS, 0.0)


def normalize_arxiv_filter_item(raw: str) -> str:
    cleaned = raw.strip()
    try:
        return normalize_arxiv_id(cleaned)
    except ValueError:
        return cleaned


def normalize_filter_values(
    category_filter: list[str] | None,
    year_from: int | None,
    arxiv_id_filter: list[str] | None,
) -> tuple[list[str] | None, int | None, list[str] | None]:
    categories: list[str] | None = None
    if category_filter:
        cleaned_cats = sorted({item.strip() for item in category_filter if item.strip()})
        categories = cleaned_cats or None

    arxiv_ids: list[str] | None = None
    if arxiv_id_filter:
        cleaned_ids = sorted(
            {normalize_arxiv_filter_item(item) for item in arxiv_id_filter if item.strip()}
        )
        arxiv_ids = cleaned_ids or None

    return categories, year_from, arxiv_ids


def build_applied_filters_dict(
    category_filter: list[str] | None,
    year_from: int | None,
    arxiv_id_filter: list[str] | None,
) -> dict[str, Any]:
    applied: dict[str, Any] = {}
    if category_filter:
        applied["category_filter"] = list(category_filter)
    if year_from is not None:
        applied["year_from"] = year_from
    if arxiv_id_filter:
        applied["arxiv_id_filter"] = list(arxiv_id_filter)
    return applied


@dataclass
class RetrievalConfig:
    mode: RetrievalMode
    top_k: int = 10
    candidate_k: int = 50
    rrf_k: int = 60
    alpha: float = 0.5
    use_reranker: bool = True
    use_metadata_filter: bool = False
    use_query_expansion: bool = False
    use_llm_rewrite: bool = False
    category_filter: list[str] | None = None
    year_from: int | None = None
    arxiv_id_filter: list[str] | None = None

    def __post_init__(self) -> None:
        self.mode = RetrievalMode(self.mode)
        if self.top_k < 1:
            raise ValueError("top_k must be >= 1")
        if self.candidate_k < 1:
            raise ValueError("candidate_k must be >= 1")
        if self.rrf_k < 1:
            raise ValueError("rrf_k must be >= 1")
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError("alpha must be between 0.0 and 1.0")
        if self.year_from is not None and not 1900 <= self.year_from <= 2100:
            raise ValueError("year_from must be between 1900 and 2100")

    def canonical_key(self) -> str:
        categories, year_from, arxiv_ids = normalize_filter_values(
            self.category_filter,
            self.year_from,
            self.arxiv_id_filter,
        )
        payload = {
            "mode": self.mode.value,
            "top_k": self.top_k,
            "candidate_k": self.candidate_k,
            "rrf_k": self.rrf_k,
            "alpha": round(float(self.alpha), 12),
            "use_reranker": self.use_reranker,
            "use_metadata_filter": self.use_metadata_filter,
            "use_query_expansion": self.use_query_expansion,
            "use_llm_rewrite": self.use_llm_rewrite,
            "category_filter": categories,
            "year_from": year_from,
            "arxiv_id_filter": arxiv_ids,
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))


@dataclass
class RetrievedChunk:
    passage_id: str
    paper_id: str
    arxiv_id: str
    title: str
    page_number: int
    section_title: str
    text: str
    score: float
    rank: int
    metadata: dict[str, Any] = field(default_factory=dict)


def clone_chunk(
    chunk: RetrievedChunk,
    *,
    score: float | None = None,
    rank: int | None = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        passage_id=chunk.passage_id,
        paper_id=chunk.paper_id,
        arxiv_id=chunk.arxiv_id,
        title=chunk.title,
        page_number=chunk.page_number,
        section_title=chunk.section_title,
        text=chunk.text,
        score=chunk.score if score is None else float(score),
        rank=chunk.rank if rank is None else int(rank),
        metadata=dict(chunk.metadata),
    )


@dataclass
class RetrievalResult:
    chunks: list[RetrievedChunk]
    stage_latencies_ms: dict[str, float]
    cache_hit: bool
    applied_filters: dict[str, Any]
    rewritten_query: str


def clone_retrieval_result(
    result: RetrievalResult,
    *,
    cache_hit: bool,
    zero_latencies: bool = False,
) -> RetrievalResult:
    latencies = zero_stage_latencies() if zero_latencies else dict(result.stage_latencies_ms)
    return RetrievalResult(
        chunks=[clone_chunk(chunk) for chunk in result.chunks],
        stage_latencies_ms=latencies,
        cache_hit=cache_hit,
        applied_filters={
            key: list(value) if isinstance(value, list) else value
            for key, value in result.applied_filters.items()
        },
        rewritten_query=result.rewritten_query,
    )
