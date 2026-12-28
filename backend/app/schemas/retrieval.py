from typing import Any

from pydantic import BaseModel, Field, field_validator

from app.retrieval.config import RetrievalConfig, RetrievalMode


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    mode: RetrievalMode = RetrievalMode.HYBRID_RERANK
    top_k: int = Field(default=10, ge=1, le=100)
    candidate_k: int = Field(default=50, ge=1, le=500)
    rrf_k: int = Field(default=60, ge=1, le=1000)
    alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    use_reranker: bool = True
    use_metadata_filter: bool = False
    use_query_expansion: bool = False
    use_llm_rewrite: bool = False
    category_filter: list[str] | None = None
    year_from: int | None = Field(default=None, ge=1900, le=2100)
    arxiv_id_filter: list[str] | None = None

    @field_validator("query")
    @classmethod
    def validate_non_blank_query(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("query must not be blank")
        return stripped

    def to_retrieval_config(self) -> RetrievalConfig:
        return RetrievalConfig(
            mode=self.mode,
            top_k=self.top_k,
            candidate_k=self.candidate_k,
            rrf_k=self.rrf_k,
            alpha=self.alpha,
            use_reranker=self.use_reranker,
            use_metadata_filter=self.use_metadata_filter,
            use_query_expansion=self.use_query_expansion,
            use_llm_rewrite=self.use_llm_rewrite,
            category_filter=self.category_filter,
            year_from=self.year_from,
            arxiv_id_filter=self.arxiv_id_filter,
        )


class RetrievedChunkResponse(BaseModel):
    passage_id: str
    paper_id: str
    arxiv_id: str
    title: str
    page_number: int
    section_title: str
    text: str
    score: float
    rank: int
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrieveResponse(BaseModel):
    query: str
    mode: RetrievalMode
    chunks: list[RetrievedChunkResponse]
    stage_latencies_ms: dict[str, float]
    cache_hit: bool
    applied_filters: dict[str, Any]
    rewritten_query: str
