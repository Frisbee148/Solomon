from typing import Any

from pydantic import BaseModel, Field

from app.retrieval.config import RetrievalMode
from app.schemas.retrieval import RetrieveRequest


class QueryRequest(RetrieveRequest):
    max_tokens: int = Field(default=1024, ge=1, le=8192)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    timeout_s: float | None = Field(default=None, gt=0.0, le=300.0)
    stream: bool = False


class CitationSchema(BaseModel):
    marker: str
    paper_id: str
    arxiv_id: str
    title: str
    page_number: int
    section_title: str
    passage_id: str
    excerpt: str


class ClaimVerificationSchema(BaseModel):
    claim_text: str
    cited_markers: list[str]
    supported: bool
    entailment_score: float | None = None
    invalid_markers: list[str]


class CitationVerificationReportSchema(BaseModel):
    claims: list[ClaimVerificationSchema]
    citations: list[CitationSchema]
    citation_precision: float | None = None
    citation_coverage: float | None = None
    citation_recall: float | None = None
    unsupported_claim_rate: float | None = None
    abstained: bool


class QueryResponse(BaseModel):
    query: str
    mode: RetrievalMode
    answer: str
    citations: list[CitationSchema]
    abstained: bool
    stage_latencies_ms: dict[str, float | None]
    input_tokens: int
    output_tokens: int
    model: str | None = None
    provider: str | None = None
    cache_hit: bool
    applied_filters: dict[str, Any]
    rewritten_query: str
    verification: CitationVerificationReportSchema | None = None
