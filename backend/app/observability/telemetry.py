import logging
import math
import time
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractAsyncContextManager, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import numpy as np
from fastapi import FastAPI, Request
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
)
from opentelemetry.trace import Tracer, use_span
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import QueryTelemetry
from app.observability.cost import CostBreakdown, CostCalculator, estimate_token_count
from app.observability.logging import get_request_id
from app.observability.metrics import (
    ALLOWED_STAGES,
    ColdStartTracker,
    MetricsRegistry,
    normalize_retrieval_mode,
)
from app.schemas.telemetry import (
    CostSummary,
    LatencyPercentiles,
    ModeTelemetrySummary,
    TelemetrySummary,
    TokenTotals,
)

PIPELINE_SPAN_NAMES: dict[str, str] = {
    "query_embedding": "query_embedding",
    "bm25": "bm25_retrieval",
    "vector": "vector_retrieval",
    "fusion": "hybrid_fusion",
    "rerank": "cross_encoder_rerank",
    "context_construction": "context_construction",
    "llm_ttft": "llm_ttft",
    "llm_generation": "llm_generation",
}

SessionFactory = Callable[[], AbstractAsyncContextManager[AsyncSession]]

_logger = logging.getLogger("solomon")


def configure_tracing(
    *,
    service_name: str = "solomon-api",
    exporter: Literal["none", "console"] = "none",
    span_exporter: SpanExporter | None = None,
    instrument_app: FastAPI | None = None,
) -> TracerProvider:
    resource = Resource.create({"service.name": service_name})
    provider = TracerProvider(resource=resource)
    if span_exporter is not None:
        provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    elif exporter == "console":
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))

    if instrument_app is not None:
        FastAPIInstrumentor.instrument_app(
            instrument_app,
            tracer_provider=provider,
            excluded_urls="/health,/ready,/metrics,/api/v1/health,/api/v1/ready",
        )
    return provider


@contextmanager
def start_stage_span(
    tracer: Tracer,
    stage_key: str,
    attributes: Mapping[str, str | int | float | bool] | None = None,
) -> Iterator[None]:
    span_name = PIPELINE_SPAN_NAMES.get(stage_key, stage_key)
    with tracer.start_as_current_span(span_name) as span:
        span.set_attribute("pipeline.stage", stage_key)
        if attributes:
            for key, value in attributes.items():
                span.set_attribute(key, value)
        yield


def record_stage_spans(
    tracer: Tracer,
    parent_name: str,
    stage_latencies_ms: Mapping[str, float | None],
    *,
    retrieval_mode: str,
    cache_hit: bool,
    cold_start: bool,
    status_code: int,
) -> None:
    safe_mode = normalize_retrieval_mode(retrieval_mode)
    base_ns = time.time_ns()
    parent = tracer.start_span(parent_name, start_time=base_ns)
    parent.set_attribute("solomon.retrieval_mode", safe_mode)
    parent.set_attribute("solomon.cache_hit", cache_hit)
    parent.set_attribute("solomon.cold_start", cold_start)
    parent.set_attribute("http.status_code", status_code)

    cursor_ns = base_ns
    with use_span(parent, end_on_exit=False):
        for stage_key, span_name in PIPELINE_SPAN_NAMES.items():
            duration_ms = stage_latencies_ms.get(stage_key)
            if duration_ms is None or not math.isfinite(duration_ms) or duration_ms <= 0.0:
                continue
            duration_ns = max(1, int(duration_ms * 1_000_000))
            span = tracer.start_span(span_name, start_time=cursor_ns)
            span.set_attribute("pipeline.stage", stage_key)
            span.set_attribute("pipeline.duration_ms", float(duration_ms))
            span.set_attribute("solomon.retrieval_mode", safe_mode)
            span.end(end_time=cursor_ns + duration_ns)
            cursor_ns += duration_ns
    parent.end(end_time=max(cursor_ns, time.time_ns()))


def _is_valid_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    number = float(value)
    return math.isfinite(number) and number >= 0.0


def _sanitize_stage_latencies(
    stage_latencies_ms: Mapping[str, float | None] | None,
) -> dict[str, float | None]:
    if not stage_latencies_ms:
        return {}
    sanitized: dict[str, float | None] = {}
    for key, value in stage_latencies_ms.items():
        if key not in ALLOWED_STAGES:
            continue
        if value is None:
            sanitized[key] = None
        elif _is_valid_number(value):
            sanitized[key] = float(value)
    return sanitized


def filter_executed_stage_latencies(
    retrieval_mode: str,
    stage_latencies_ms: Mapping[str, float | None],
    *,
    cache_hit: bool,
) -> dict[str, float | None]:
    if cache_hit:
        return {
            key: float(value)
            for key, value in stage_latencies_ms.items()
            if key in ("context_construction", "llm_ttft", "llm_generation")
            and value is not None
            and _is_valid_number(value)
            and value > 0.0
        }
    mode = normalize_retrieval_mode(retrieval_mode)
    allowed_for_mode = {"context_construction", "llm_ttft", "llm_generation"}
    if mode != "dense":
        allowed_for_mode.add("bm25")
    if mode != "bm25":
        allowed_for_mode.add("query_embedding")
        allowed_for_mode.add("vector")
    if mode not in ("bm25", "dense"):
        allowed_for_mode.add("fusion")
    if mode in ("hybrid_rerank", "optimized"):
        allowed_for_mode.add("rerank")

    filtered: dict[str, float | None] = {}
    for key, value in stage_latencies_ms.items():
        if key not in allowed_for_mode:
            continue
        if value is None:
            continue
        if _is_valid_number(value) and value > 0.0:
            filtered[key] = float(value)
    return filtered


def _compute_percentiles(values: list[float]) -> LatencyPercentiles:
    if not values:
        return LatencyPercentiles(p50=None, p95=None, p99=None, count=0)
    p50, p95, p99 = np.percentile(np.asarray(values, dtype=np.float64), [50, 95, 99])
    return LatencyPercentiles(
        p50=float(p50),
        p95=float(p95),
        p99=float(p99),
        count=len(values),
    )


def _is_timeout_row(status_code: int, error_type: str | None) -> bool:
    if status_code == 504:
        return True
    return error_type is not None and "timeout" in error_type.lower()


def _summarize_cost(rows: list[QueryTelemetry]) -> CostSummary:
    if not rows:
        return CostSummary(
            total_cost_usd=None,
            cost_per_query_usd=None,
            estimated_cost_per_1k_queries_usd=None,
            priced_request_count=0,
            unpriced_request_count=0,
        )
    priced = [
        float(row.estimated_cost_usd)
        for row in rows
        if row.estimated_cost_usd is not None and math.isfinite(float(row.estimated_cost_usd))
    ]
    unpriced_count = len(rows) - len(priced)
    if not priced:
        return CostSummary(
            total_cost_usd=None,
            cost_per_query_usd=None,
            estimated_cost_per_1k_queries_usd=None,
            priced_request_count=0,
            unpriced_request_count=unpriced_count,
        )
    total_cost = float(sum(priced))
    per_query = total_cost / len(priced)
    return CostSummary(
        total_cost_usd=total_cost,
        cost_per_query_usd=per_query,
        estimated_cost_per_1k_queries_usd=per_query * 1000.0,
        priced_request_count=len(priced),
        unpriced_request_count=unpriced_count,
    )


class TelemetryRecorder:
    def __init__(
        self,
        session: AsyncSession,
        cost_calculator: CostCalculator | None = None,
        metrics: MetricsRegistry | None = None,
    ) -> None:
        self._session = session
        self._cost_calculator = cost_calculator
        self._metrics = metrics

    async def record_query(
        self,
        *,
        request_id: str,
        retrieval_mode: str,
        status_code: int,
        end_to_end_ms: float,
        stage_latencies_ms: Mapping[str, float | None] | None = None,
        cache_hit: bool = False,
        cold_start: bool = False,
        error_type: str | None = None,
        ttft_ms: float | None = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        embedding_tokens: int | None = None,
        rerank_calls: int = 0,
        estimated_cost_usd: float | None = None,
        llm_model: str | None = None,
        commit: bool = True,
    ) -> QueryTelemetry:
        safe_mode = normalize_retrieval_mode(retrieval_mode)
        sanitized_stages = _sanitize_stage_latencies(stage_latencies_ms)
        safe_e2e = float(end_to_end_ms) if _is_valid_number(end_to_end_ms) else 0.0
        safe_ttft = float(ttft_ms) if ttft_ms is not None and _is_valid_number(ttft_ms) else None

        resolved_cost = estimated_cost_usd
        if resolved_cost is None and self._cost_calculator is not None and status_code < 400:
            breakdown = self._cost_calculator.estimate(
                model=llm_model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                embedding_tokens=embedding_tokens or 0,
                rerank_calls=rerank_calls,
            )
            resolved_cost = breakdown.total_cost_usd

        record = QueryTelemetry(
            request_id=request_id[:128],
            retrieval_mode=safe_mode,
            cache_hit=bool(cache_hit),
            cold_start=bool(cold_start),
            status_code=int(status_code),
            error_type=error_type[:128] if error_type else None,
            ttft_ms=safe_ttft,
            end_to_end_ms=safe_e2e,
            stage_latencies_ms=sanitized_stages,
            input_tokens=int(input_tokens) if input_tokens is not None else None,
            output_tokens=int(output_tokens) if output_tokens is not None else None,
            embedding_tokens=int(embedding_tokens) if embedding_tokens is not None else None,
            estimated_cost_usd=float(resolved_cost) if resolved_cost is not None else None,
            llm_model=llm_model[:128] if llm_model else None,
        )

        db_start = time.perf_counter()
        self._session.add(record)
        if commit:
            await self._session.commit()
            await self._session.refresh(record)
        else:
            await self._session.flush()
        if self._metrics is not None:
            self._metrics.observe_db_query(
                "telemetry_write", (time.perf_counter() - db_start) * 1000.0
            )
        return record

    async def summarize(
        self,
        window_hours: int = 24,
        cold_start: bool | None = None,
    ) -> TelemetrySummary:
        if window_hours < 1:
            raise ValueError("window_hours must be >= 1")

        cutoff = datetime.now(UTC) - timedelta(hours=window_hours)
        stmt = select(QueryTelemetry).where(QueryTelemetry.created_at >= cutoff)
        if cold_start is not None:
            stmt = stmt.where(QueryTelemetry.cold_start == cold_start)

        db_start = time.perf_counter()
        rows = list((await self._session.execute(stmt)).scalars().all())
        if self._metrics is not None:
            self._metrics.observe_db_query(
                "telemetry_summary", (time.perf_counter() - db_start) * 1000.0
            )

        total_requests = len(rows)
        e2e_values = [
            float(row.end_to_end_ms) for row in rows if _is_valid_number(row.end_to_end_ms)
        ]
        ttft_values = [
            float(row.ttft_ms)
            for row in rows
            if row.ttft_ms is not None and _is_valid_number(row.ttft_ms)
        ]
        cold_e2e = [
            float(row.end_to_end_ms)
            for row in rows
            if row.cold_start and _is_valid_number(row.end_to_end_ms)
        ]
        warm_e2e = [
            float(row.end_to_end_ms)
            for row in rows
            if not row.cold_start and _is_valid_number(row.end_to_end_ms)
        ]

        stage_buckets: dict[str, list[float]] = defaultdict(list)
        mode_rows: dict[str, list[QueryTelemetry]] = defaultdict(list)
        error_count = 0
        timeout_count = 0
        cache_hits = 0
        cold_count = 0
        input_tokens = 0
        output_tokens = 0
        embedding_tokens = 0

        for row in rows:
            mode_rows[row.retrieval_mode].append(row)
            if row.status_code >= 400:
                error_count += 1
            if _is_timeout_row(row.status_code, row.error_type):
                timeout_count += 1
            if row.cache_hit:
                cache_hits += 1
            if row.cold_start:
                cold_count += 1
            input_tokens += row.input_tokens or 0
            output_tokens += row.output_tokens or 0
            embedding_tokens += row.embedding_tokens or 0

            if isinstance(row.stage_latencies_ms, Mapping):
                for stage_key, stage_value in row.stage_latencies_ms.items():
                    if stage_value is not None and _is_valid_number(stage_value):
                        stage_buckets[str(stage_key)].append(float(stage_value))

        by_mode: dict[str, ModeTelemetrySummary] = {}
        for mode_name, subset in sorted(mode_rows.items()):
            subset_e2e = [
                float(item.end_to_end_ms) for item in subset if _is_valid_number(item.end_to_end_ms)
            ]
            subset_ttft = [
                float(item.ttft_ms)
                for item in subset
                if item.ttft_ms is not None and _is_valid_number(item.ttft_ms)
            ]
            subset_hits = sum(1 for item in subset if item.cache_hit)
            subset_cost = _summarize_cost(subset)
            by_mode[mode_name] = ModeTelemetrySummary(
                request_count=len(subset),
                cache_hit_rate=subset_hits / len(subset) if subset else None,
                end_to_end_ms=_compute_percentiles(subset_e2e),
                ttft_ms=_compute_percentiles(subset_ttft),
                total_cost_usd=subset_cost.total_cost_usd,
                estimated_cost_per_1k_queries_usd=subset_cost.estimated_cost_per_1k_queries_usd,
            )

        return TelemetrySummary(
            window_hours=window_hours,
            cold_start_filter=cold_start,
            total_requests=total_requests,
            rps=total_requests / (window_hours * 3600.0),
            error_count=error_count,
            error_rate=error_count / total_requests if total_requests > 0 else None,
            timeout_count=timeout_count,
            timeout_rate=timeout_count / total_requests if total_requests > 0 else None,
            cache_hits=cache_hits,
            cache_hit_rate=cache_hits / total_requests if total_requests > 0 else None,
            cold_start_count=cold_count,
            warm_count=total_requests - cold_count,
            end_to_end_ms=_compute_percentiles(e2e_values),
            ttft_ms=_compute_percentiles(ttft_values),
            cold_start_end_to_end_ms=_compute_percentiles(cold_e2e),
            warm_end_to_end_ms=_compute_percentiles(warm_e2e),
            stage_latencies_ms={
                stage_key: _compute_percentiles(values)
                for stage_key, values in sorted(stage_buckets.items())
            },
            by_mode=by_mode,
            tokens=TokenTotals(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                embedding_tokens=embedding_tokens,
                total_tokens=input_tokens + output_tokens + embedding_tokens,
            ),
            cost=_summarize_cost(rows),
            generated_at=datetime.now(UTC),
        )


@dataclass
class TelemetryContext:
    metrics: MetricsRegistry
    cost_calculator: CostCalculator
    tracer: Tracer
    cold_start_tracker: ColdStartTracker
    session_factory: SessionFactory | None = None

    async def record_event(
        self,
        request: Request,
        *,
        endpoint: str,
        retrieval_mode: str,
        status_code: int,
        end_to_end_ms: float,
        stage_latencies_ms: Mapping[str, float | None],
        cache_hit: bool,
        includes_llm: bool,
        rewritten_query: str = "",
        error_type: str | None = None,
        ttft_ms: float | None = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        llm_model: str | None = None,
    ) -> None:
        safe_mode = normalize_retrieval_mode(retrieval_mode)
        succeeded = status_code < 400
        cold_start = self.cold_start_tracker.claim(
            safe_mode,
            includes_llm=includes_llm,
            cache_hit=cache_hit,
            succeeded=succeeded,
        )
        request.state.cold_start = cold_start

        filtered_stages = filter_executed_stage_latencies(
            safe_mode,
            stage_latencies_ms,
            cache_hit=cache_hit,
        )
        embedding_executed = (
            not cache_hit
            and safe_mode != "bm25"
            and succeeded
            and (filtered_stages.get("query_embedding") or 0.0) > 0.0
        )
        embedding_tokens = estimate_token_count(rewritten_query) if embedding_executed else 0
        rerank_executed = (
            not cache_hit
            and safe_mode in ("hybrid_rerank", "optimized")
            and (filtered_stages.get("rerank") or 0.0) > 0.0
        )
        rerank_calls = 1 if rerank_executed else 0

        if includes_llm:
            if not succeeded or input_tokens is None or output_tokens is None:
                resolved_input_tokens: int | None = None
                resolved_output_tokens: int | None = None
                cost: CostBreakdown | None = None
                resolved_cost_usd: float | None = None
            else:
                resolved_input_tokens = input_tokens
                resolved_output_tokens = output_tokens
                cost = self.cost_calculator.estimate(
                    model=llm_model,
                    input_tokens=resolved_input_tokens,
                    output_tokens=resolved_output_tokens,
                    embedding_tokens=embedding_tokens,
                    rerank_calls=rerank_calls,
                )
                resolved_cost_usd = cost.total_cost_usd
        else:
            resolved_input_tokens = None
            resolved_output_tokens = None
            if not succeeded:
                cost = None
                resolved_cost_usd = None
            else:
                cost = self.cost_calculator.estimate(
                    model=None,
                    input_tokens=0,
                    output_tokens=0,
                    embedding_tokens=embedding_tokens,
                    rerank_calls=rerank_calls,
                )
                resolved_cost_usd = cost.total_cost_usd

        self.metrics.observe_pipeline(
            endpoint=endpoint,
            retrieval_mode=safe_mode,
            status_code=status_code,
            cache_hit=cache_hit,
            cold_start=cold_start,
            end_to_end_ms=end_to_end_ms,
            stage_latencies_ms=filtered_stages,
            ttft_ms=ttft_ms,
            input_tokens=resolved_input_tokens,
            output_tokens=resolved_output_tokens,
            embedding_tokens=embedding_tokens,
            cost=cost,
        )

        record_stage_spans(
            self.tracer,
            endpoint,
            filtered_stages,
            retrieval_mode=safe_mode,
            cache_hit=cache_hit,
            cold_start=cold_start,
            status_code=status_code,
        )

        if self.session_factory is None:
            return

        request_id = getattr(request.state, "request_id", None) or get_request_id() or "unknown"
        try:
            async with self.session_factory() as session:
                recorder = TelemetryRecorder(
                    session,
                    cost_calculator=self.cost_calculator,
                    metrics=self.metrics,
                )
                await recorder.record_query(
                    request_id=request_id,
                    retrieval_mode=safe_mode,
                    status_code=status_code,
                    end_to_end_ms=end_to_end_ms,
                    stage_latencies_ms=filtered_stages,
                    cache_hit=cache_hit,
                    cold_start=cold_start,
                    error_type=error_type,
                    ttft_ms=ttft_ms,
                    input_tokens=resolved_input_tokens,
                    output_tokens=resolved_output_tokens,
                    embedding_tokens=embedding_tokens,
                    rerank_calls=rerank_calls,
                    estimated_cost_usd=resolved_cost_usd,
                    llm_model=llm_model,
                    commit=True,
                )
        except (SQLAlchemyError, OSError) as exc:
            _logger.warning(
                "telemetry_write_failed",
                extra={
                    "event": "telemetry_write_failed",
                    "endpoint": endpoint,
                    "retrieval_mode": safe_mode,
                    "error_type": type(exc).__name__,
                },
            )


def get_telemetry_context(request: Request) -> TelemetryContext | None:
    return getattr(request.app.state, "telemetry_context", None)
