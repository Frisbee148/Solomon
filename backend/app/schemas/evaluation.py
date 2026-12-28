from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.retrieval.config import RetrievalConfig, RetrievalMode
from app.schemas.telemetry import CostSummary, TelemetrySummary, TokenTotals


class ExperimentRunRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    config_id: str = Field(..., min_length=1, max_length=128)
    dataset_version: str = Field(..., min_length=1, max_length=64)
    dataset_split: Literal["dev", "test"] = "test"
    retrieval_mode: RetrievalMode = RetrievalMode.HYBRID_RERANK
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
    run_generation: bool = True
    run_citations: bool = True
    run_ragas: bool = True
    sample_limit: int | None = Field(default=None, ge=1)
    stratified: bool = True
    resume_experiment_id: UUID | None = None
    llm_model: str | None = None
    max_tokens: int = Field(default=1024, ge=1, le=4096)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    timeout_s: float | None = Field(default=None, gt=0.0)

    @field_validator("name", "config_id", "dataset_version")
    @classmethod
    def validate_non_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("field must not be blank")
        return stripped

    @field_validator("llm_model")
    @classmethod
    def normalize_llm_model(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    def to_retrieval_config(self) -> RetrievalConfig:
        return RetrievalConfig(
            mode=self.retrieval_mode,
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


class ExperimentSampleResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    experiment_id: UUID
    sample_id: str
    category: str
    question: str
    retrieved_passage_ids: list[str]
    generated_answer: str | None = None
    citations: list[dict[str, Any]] | None = None
    abstained: bool | None = None
    metrics_json: dict[str, Any] | None = None
    stage_latencies_ms: dict[str, Any] | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    estimated_cost_usd: float | None = None


class ExperimentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    config_id: str
    dataset_version: str
    dataset_split: str
    config_json: dict[str, Any]
    retrieval_metrics: dict[str, Any] | None = None
    generation_metrics: dict[str, Any] | None = None
    latency_metrics: dict[str, Any] | None = None
    cost_metrics: dict[str, Any] | None = None
    status: str
    created_at: datetime
    completed_at: datetime | None = None
    sample_count: int = Field(default=0, ge=0)
    samples: list[ExperimentSampleResponse] | None = None


class ExperimentListResponse(BaseModel):
    items: list[ExperimentResponse]
    total: int = Field(ge=0)
    page: int = Field(ge=1)
    page_size: int = Field(ge=1)


class MetricDelta(BaseModel):
    value_a: float | None = None
    value_b: float | None = None
    absolute_delta: float | None = None
    relative_delta: float | None = None


class ExperimentComparisonSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    config_id: str
    dataset_version: str
    dataset_split: str
    status: str
    config_json: dict[str, Any]
    created_at: datetime
    completed_at: datetime | None = None


class ExperimentComparison(BaseModel):
    experiment_a: ExperimentComparisonSummary
    experiment_b: ExperimentComparisonSummary
    retrieval: dict[str, MetricDelta]
    generation: dict[str, MetricDelta]
    latency: dict[str, MetricDelta]
    cost: dict[str, MetricDelta]


class DashboardOverview(BaseModel):
    total_papers: int = Field(ge=0)
    indexed_papers: int = Field(ge=0)
    failed_papers: int = Field(ge=0)
    total_chunks: int = Field(ge=0)
    corpus_version: int = Field(ge=0)
    total_experiments: int = Field(ge=0)
    completed_experiments: int = Field(ge=0)
    partial_experiments: int = Field(ge=0)
    total_queries_logged: int = Field(ge=0)
    latest_experiment_id: UUID | None = None
    latest_experiment_name: str | None = None
    latest_experiment_config_id: str | None = None
    latest_experiment_status: str | None = None
    latest_dataset_version: str | None = None
    headline_metrics: dict[str, float | None]
    label_status_counts: dict[str, int] | None = None


class DashboardRetrievalModeMetrics(BaseModel):
    experiment_id: UUID
    name: str
    config_id: str
    dataset_version: str
    dataset_split: str
    status: str
    retrieval_mode: str | None = None
    metrics: dict[str, float | None]
    created_at: datetime


class DashboardRetrievalSection(BaseModel):
    modes: list[DashboardRetrievalModeMetrics]
    best_recall_at_10: float | None = None
    best_ndcg_at_10: float | None = None
    best_mrr_at_10: float | None = None
    best_config_id: str | None = None


class DashboardGenerationSection(BaseModel):
    latest_experiment_id: UUID | None = None
    latest_config_id: str | None = None
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    answer_correctness: float | None = None
    context_precision: float | None = None
    context_recall: float | None = None
    citation_precision: float | None = None
    citation_coverage: float | None = None
    citation_recall: float | None = None
    unsupported_claim_rate: float | None = None
    abstention_accuracy: float | None = None
    multi_hop_accuracy: float | None = None
    ragas_error: str | None = None
    label_provenance: dict[str, Any] | None = None
    by_experiment: list[dict[str, Any]]


class DashboardSystemSection(BaseModel):
    telemetry: TelemetrySummary
    latest_experiment_latency: dict[str, Any] | None = None


class DashboardCostSection(BaseModel):
    live_cost: CostSummary
    live_tokens: TokenTotals
    experiment_total_cost_usd: float | None = None
    experiment_avg_cost_per_query_usd: float | None = None
    experiment_estimated_cost_per_1k_queries_usd: float | None = None
    experiment_total_input_tokens: int | None = None
    experiment_total_output_tokens: int | None = None
    by_experiment: list[dict[str, Any]]


class DashboardSummary(BaseModel):
    overview: DashboardOverview
    retrieval: DashboardRetrievalSection
    generation: DashboardGenerationSection
    system: DashboardSystemSection
    cost: DashboardCostSection
    experiments: list[ExperimentResponse]
    generated_at: datetime
