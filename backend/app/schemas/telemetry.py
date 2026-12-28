from datetime import datetime

from pydantic import BaseModel, Field


class LatencyPercentiles(BaseModel):
    p50: float | None = None
    p95: float | None = None
    p99: float | None = None
    count: int = Field(default=0, ge=0)


class TokenTotals(BaseModel):
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    embedding_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)


class CostSummary(BaseModel):
    total_cost_usd: float | None = None
    cost_per_query_usd: float | None = None
    estimated_cost_per_1k_queries_usd: float | None = None
    priced_request_count: int = Field(default=0, ge=0)
    unpriced_request_count: int = Field(default=0, ge=0)


class ModeTelemetrySummary(BaseModel):
    request_count: int = Field(default=0, ge=0)
    cache_hit_rate: float | None = None
    end_to_end_ms: LatencyPercentiles
    ttft_ms: LatencyPercentiles
    total_cost_usd: float | None = None
    estimated_cost_per_1k_queries_usd: float | None = None


class TelemetrySummary(BaseModel):
    window_hours: int = Field(ge=1)
    cold_start_filter: bool | None = None
    total_requests: int = Field(default=0, ge=0)
    rps: float = Field(default=0.0, ge=0.0)
    error_count: int = Field(default=0, ge=0)
    error_rate: float | None = None
    timeout_count: int = Field(default=0, ge=0)
    timeout_rate: float | None = None
    cache_hits: int = Field(default=0, ge=0)
    cache_hit_rate: float | None = None
    cold_start_count: int = Field(default=0, ge=0)
    warm_count: int = Field(default=0, ge=0)
    end_to_end_ms: LatencyPercentiles
    ttft_ms: LatencyPercentiles
    cold_start_end_to_end_ms: LatencyPercentiles
    warm_end_to_end_ms: LatencyPercentiles
    stage_latencies_ms: dict[str, LatencyPercentiles]
    by_mode: dict[str, ModeTelemetrySummary]
    tokens: TokenTotals
    cost: CostSummary
    generated_at: datetime
