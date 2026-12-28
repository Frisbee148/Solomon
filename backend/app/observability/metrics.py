import math
import threading
from collections.abc import Mapping

import psutil
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from app.observability.cost import CostBreakdown

MILLISECOND_BUCKETS: tuple[float, ...] = (
    1.0,
    2.5,
    5.0,
    10.0,
    25.0,
    50.0,
    100.0,
    250.0,
    500.0,
    1000.0,
    2500.0,
    5000.0,
    10000.0,
    30000.0,
    60000.0,
)

ALLOWED_ENDPOINTS: frozenset[str] = frozenset(
    {
        "/health",
        "/ready",
        "/metrics",
        "/api/v1/health",
        "/api/v1/ready",
        "/api/v1/papers",
        "/api/v1/papers/",
        "/api/v1/papers/ingest/arxiv",
        "/api/v1/papers/ingest/upload",
        "/api/v1/papers/jobs/{job_id}",
        "/api/v1/papers/{arxiv_id:path}",
        "/api/v1/retrieve",
        "/api/v1/retrieve/",
        "/api/v1/query",
        "/api/v1/query/",
        "/api/v1/query/stream",
        "/api/v1/telemetry/summary",
    }
)

ALLOWED_METHODS: frozenset[str] = frozenset(
    {"GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"}
)

ALLOWED_RETRIEVAL_MODES: frozenset[str] = frozenset(
    {"bm25", "dense", "hybrid", "hybrid_rrf", "hybrid_rerank", "optimized", "none"}
)

ALLOWED_STAGES: frozenset[str] = frozenset(
    {
        "query_embedding",
        "bm25",
        "vector",
        "fusion",
        "rerank",
        "context_construction",
        "llm_ttft",
        "llm_generation",
        "end_to_end",
    }
)

ALLOWED_DB_OPERATIONS: frozenset[str] = frozenset(
    {"health_check", "telemetry_write", "telemetry_summary", "papers", "retrieve", "query", "other"}
)

ALLOWED_ERROR_TYPES: frozenset[str] = frozenset(
    {
        "timeout",
        "rate_limited",
        "circuit_open",
        "llm_config",
        "llm_provider",
        "http_4xx",
        "http_5xx",
        "internal",
        "none",
    }
)

ALLOWED_LABEL_KEYS: frozenset[str] = frozenset(
    {
        "endpoint",
        "method",
        "status_class",
        "retrieval_mode",
        "cache_hit",
        "cold_start",
        "stage",
        "operation",
        "error_type",
        "token_type",
        "cost_type",
        "le",
    }
)


def normalize_endpoint(endpoint: str | None) -> str:
    if not endpoint:
        return "other"
    if endpoint in ALLOWED_ENDPOINTS:
        if endpoint.endswith("/") and len(endpoint) > 1:
            return endpoint.rstrip("/")
        return endpoint
    stripped = endpoint.rstrip("/")
    if stripped in ALLOWED_ENDPOINTS:
        return stripped
    return "other"


def normalize_method(method: str | None) -> str:
    upper = (method or "").upper()
    return upper if upper in ALLOWED_METHODS else "OTHER"


def normalize_status_class(status_code: int) -> str:
    if 100 <= status_code < 600:
        return f"{status_code // 100}xx"
    return "5xx"


def normalize_retrieval_mode(mode: str | None) -> str:
    if not mode:
        return "none"
    lowered = mode.lower()
    return lowered if lowered in ALLOWED_RETRIEVAL_MODES else "none"


def normalize_bool_label(value: bool) -> str:
    return "true" if value else "false"


def normalize_error_type(error_type: str | None, status_code: int) -> str:
    if error_type:
        lowered = error_type.lower()
        if "timeout" in lowered or status_code == 504:
            return "timeout"
        if "circuit" in lowered:
            return "circuit_open"
        if "config" in lowered:
            return "llm_config"
        if "rate" in lowered or status_code == 429:
            return "rate_limited"
        if "provider" in lowered or "llm" in lowered:
            return "llm_provider"
        if lowered in ALLOWED_ERROR_TYPES:
            return lowered
    if status_code == 504:
        return "timeout"
    if status_code == 429:
        return "rate_limited"
    if 400 <= status_code < 500:
        return "http_4xx"
    if status_code >= 500:
        return "http_5xx"
    return "internal"


def required_components_for_mode(
    retrieval_mode: str,
    *,
    includes_llm: bool = False,
) -> tuple[str, ...]:
    mode = normalize_retrieval_mode(retrieval_mode)
    components: list[str] = []
    if mode != "dense":
        components.append("bm25")
    if mode != "bm25":
        components.append("embedder")
    if mode in ("hybrid_rerank", "optimized"):
        components.append("reranker")
    if includes_llm:
        components.append("llm")
    return tuple(components)


class ColdStartTracker:
    def __init__(self) -> None:
        self._warm_components: set[str] = set()
        self._lock = threading.Lock()

    def claim(
        self,
        retrieval_mode: str,
        *,
        includes_llm: bool = False,
        cache_hit: bool = False,
        succeeded: bool = True,
    ) -> bool:
        components: list[str] = []
        if not cache_hit:
            components.extend(required_components_for_mode(retrieval_mode, includes_llm=False))
        if includes_llm:
            components.append("llm")
        if not components:
            return False
        with self._lock:
            is_cold = any(component not in self._warm_components for component in components)
            if succeeded:
                self._warm_components.update(components)
            return is_cold


class MetricsRegistry:
    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry if registry is not None else CollectorRegistry()
        self._process = psutil.Process()
        self._process.cpu_percent(interval=None)
        self._system_lock = threading.Lock()

        self.requests_total = Counter(
            "solomon_requests_total",
            "Total HTTP requests processed",
            labelnames=("endpoint", "method", "status_class"),
            registry=self.registry,
        )
        self.request_duration_ms = Histogram(
            "solomon_request_duration_ms",
            "HTTP request duration in milliseconds",
            labelnames=("endpoint", "status_class", "cold_start"),
            buckets=MILLISECOND_BUCKETS,
            registry=self.registry,
        )
        self.active_requests = Gauge(
            "solomon_active_requests",
            "In-flight HTTP requests",
            registry=self.registry,
        )
        self.errors_total = Counter(
            "solomon_errors_total",
            "Total error responses by bounded category",
            labelnames=("endpoint", "error_type"),
            registry=self.registry,
        )
        self.timeouts_total = Counter(
            "solomon_timeouts_total",
            "Total request timeouts",
            labelnames=("endpoint",),
            registry=self.registry,
        )
        self.pipeline_requests_total = Counter(
            "solomon_pipeline_requests_total",
            "Total retrieval and generation pipeline requests",
            labelnames=("endpoint", "retrieval_mode", "status_class", "cache_hit", "cold_start"),
            registry=self.registry,
        )
        self.stage_latency_ms = Histogram(
            "solomon_stage_latency_ms",
            "Pipeline stage duration in milliseconds",
            labelnames=("stage", "retrieval_mode", "cold_start"),
            buckets=MILLISECOND_BUCKETS,
            registry=self.registry,
        )
        self.ttft_ms = Histogram(
            "solomon_ttft_ms",
            "Time to first token in milliseconds",
            labelnames=("retrieval_mode", "cold_start"),
            buckets=MILLISECOND_BUCKETS,
            registry=self.registry,
        )
        self.end_to_end_latency_ms = Histogram(
            "solomon_end_to_end_latency_ms",
            "End-to-end pipeline latency in milliseconds",
            labelnames=("retrieval_mode", "cache_hit", "cold_start"),
            buckets=MILLISECOND_BUCKETS,
            registry=self.registry,
        )
        self.cache_requests_total = Counter(
            "solomon_cache_requests_total",
            "Pipeline cache lookup outcomes",
            labelnames=("retrieval_mode", "cache_hit"),
            registry=self.registry,
        )
        self.db_query_duration_ms = Histogram(
            "solomon_db_query_duration_ms",
            "Database operation latency in milliseconds",
            labelnames=("operation",),
            buckets=MILLISECOND_BUCKETS,
            registry=self.registry,
        )
        self.tokens_total = Counter(
            "solomon_tokens_total",
            "Tokens processed by retrieval mode and token type",
            labelnames=("retrieval_mode", "token_type"),
            registry=self.registry,
        )
        self.estimated_cost_usd_total = Counter(
            "solomon_estimated_cost_usd_total",
            "Estimated USD cost by retrieval mode and cost category",
            labelnames=("retrieval_mode", "cost_type"),
            registry=self.registry,
        )
        self.process_cpu_percent = Gauge(
            "solomon_process_cpu_percent",
            "Process CPU utilization percentage",
            registry=self.registry,
        )
        self.process_memory_rss_bytes = Gauge(
            "solomon_process_memory_rss_bytes",
            "Process resident set size memory in bytes",
            registry=self.registry,
        )
        self.system_memory_percent = Gauge(
            "solomon_system_memory_percent",
            "Host virtual memory utilization percentage",
            registry=self.registry,
        )

    def observe_http_request(
        self,
        *,
        endpoint: str,
        method: str,
        status_code: int,
        duration_ms: float,
        cold_start: bool = False,
        error_type: str | None = None,
    ) -> None:
        safe_endpoint = normalize_endpoint(endpoint)
        safe_method = normalize_method(method)
        status_class = normalize_status_class(status_code)
        cold_label = normalize_bool_label(cold_start)
        self.requests_total.labels(
            endpoint=safe_endpoint,
            method=safe_method,
            status_class=status_class,
        ).inc()
        if math.isfinite(duration_ms) and duration_ms >= 0.0:
            self.request_duration_ms.labels(
                endpoint=safe_endpoint,
                status_class=status_class,
                cold_start=cold_label,
            ).observe(duration_ms)
        if status_code >= 400 or error_type is not None:
            safe_error = normalize_error_type(error_type, status_code)
            self.errors_total.labels(endpoint=safe_endpoint, error_type=safe_error).inc()
            if safe_error == "timeout":
                self.timeouts_total.labels(endpoint=safe_endpoint).inc()

    def observe_db_query(self, operation: str, duration_ms: float) -> None:
        if not math.isfinite(duration_ms) or duration_ms < 0.0:
            return
        safe_op = operation if operation in ALLOWED_DB_OPERATIONS else "other"
        self.db_query_duration_ms.labels(operation=safe_op).observe(duration_ms)

    def observe_pipeline(
        self,
        *,
        endpoint: str,
        retrieval_mode: str,
        status_code: int,
        cache_hit: bool,
        cold_start: bool,
        end_to_end_ms: float,
        stage_latencies_ms: Mapping[str, float | None],
        ttft_ms: float | None = None,
        input_tokens: int | None = 0,
        output_tokens: int | None = 0,
        embedding_tokens: int = 0,
        cost: CostBreakdown | None = None,
    ) -> None:
        safe_endpoint = normalize_endpoint(endpoint)
        safe_mode = normalize_retrieval_mode(retrieval_mode)
        status_class = normalize_status_class(status_code)
        cache_label = normalize_bool_label(cache_hit)
        cold_label = normalize_bool_label(cold_start)

        self.pipeline_requests_total.labels(
            endpoint=safe_endpoint,
            retrieval_mode=safe_mode,
            status_class=status_class,
            cache_hit=cache_label,
            cold_start=cold_label,
        ).inc()
        self.cache_requests_total.labels(
            retrieval_mode=safe_mode,
            cache_hit=cache_label,
        ).inc()
        if math.isfinite(end_to_end_ms) and end_to_end_ms >= 0.0:
            self.end_to_end_latency_ms.labels(
                retrieval_mode=safe_mode,
                cache_hit=cache_label,
                cold_start=cold_label,
            ).observe(end_to_end_ms)
        if ttft_ms is not None and math.isfinite(ttft_ms) and ttft_ms >= 0.0:
            self.ttft_ms.labels(
                retrieval_mode=safe_mode,
                cold_start=cold_label,
            ).observe(ttft_ms)
        for stage, value in stage_latencies_ms.items():
            if stage not in ALLOWED_STAGES or stage == "end_to_end" or value is None:
                continue
            if math.isfinite(value) and value >= 0.0:
                self.stage_latency_ms.labels(
                    stage=stage,
                    retrieval_mode=safe_mode,
                    cold_start=cold_label,
                ).observe(value)

        if input_tokens is not None and input_tokens > 0:
            self.tokens_total.labels(retrieval_mode=safe_mode, token_type="input").inc(
                input_tokens
            )
        if output_tokens is not None and output_tokens > 0:
            self.tokens_total.labels(retrieval_mode=safe_mode, token_type="output").inc(
                output_tokens
            )
        if embedding_tokens > 0:
            self.tokens_total.labels(retrieval_mode=safe_mode, token_type="embedding").inc(
                embedding_tokens
            )

        if cost is not None:
            for cost_type, amount in (
                ("llm_input", cost.llm_input_cost_usd),
                ("llm_output", cost.llm_output_cost_usd),
                ("embedding", cost.embedding_cost_usd),
                ("rerank", cost.rerank_cost_usd),
            ):
                if amount is not None and math.isfinite(amount) and amount >= 0.0:
                    self.estimated_cost_usd_total.labels(
                        retrieval_mode=safe_mode,
                        cost_type=cost_type,
                    ).inc(amount)

    def refresh_system_metrics(self) -> None:
        with self._system_lock:
            self.process_cpu_percent.set(self._process.cpu_percent(interval=None))
            self.process_memory_rss_bytes.set(float(self._process.memory_info().rss))
            self.system_memory_percent.set(float(psutil.virtual_memory().percent))

    def render_prometheus(self) -> tuple[bytes, str]:
        self.refresh_system_metrics()
        return generate_latest(self.registry), CONTENT_TYPE_LATEST
