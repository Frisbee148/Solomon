import asyncio
import io
import json
import logging
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
import yaml
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from prometheus_client.parser import text_string_to_metric_families
from sqlalchemy import select

from app.api.v1.health import get_database_manager
from app.api.v1.papers import get_db_session
from app.api.v1.query import get_rag_generation_service
from app.api.v1.retrieve import get_retrieval_orchestrator
from app.config import Settings
from app.db.models import QueryTelemetry
from app.generation.llm_client import LLMProviderError, LLMResponse, LLMTimeoutError, StreamEvent
from app.generation.service import RAGGenerationService
from app.observability.cost import CostCalculator, load_pricing_table
from app.observability.logging import configure_json_logging, set_request_id
from app.observability.metrics import ALLOWED_LABEL_KEYS, ColdStartTracker, MetricsRegistry
from app.observability.telemetry import TelemetryRecorder, filter_executed_stage_latencies
from app.retrieval.config import RetrievalResult, RetrievedChunk

REPO_ROOT = Path(__file__).resolve().parents[2]


class _FakeDatabaseManager:
    def __init__(self, healthy: bool) -> None:
        self._healthy = healthy

    async def check_connection(self) -> bool:
        return self._healthy

    async def close(self) -> None:
        return None


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _FakeRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self._chunks = chunks
        self.calls = 0

    async def retrieve(self, query: str, config: Any) -> RetrievalResult:
        _ = query
        self.calls += 1
        cache_hit = self.calls > 1
        latencies = (
            {
                "query_embedding": 0.0,
                "bm25": 0.0,
                "vector": 0.0,
                "fusion": 0.0,
                "rerank": 0.0,
            }
            if cache_hit
            else {
                "query_embedding": 12.0,
                "bm25": 8.0,
                "vector": 15.0,
                "fusion": 2.0,
                "rerank": 25.0,
            }
        )
        return RetrievalResult(
            chunks=list(self._chunks),
            stage_latencies_ms=latencies,
            cache_hit=cache_hit,
            applied_filters={},
            rewritten_query="attention mechanism",
        )


class _FakeReranker:
    def score_pairs(self, query: str, passages: list[str]) -> list[float]:
        _ = query
        return [1.0 for _ in passages]


class _FakeLLMClient:
    async def complete(
        self,
        messages: Any,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        timeout_s: float | None = None,
    ) -> LLMResponse:
        _ = (messages, max_tokens, temperature, timeout_s)
        return LLMResponse(
            text="Transformers use self-attention [C1].",
            input_tokens=120,
            output_tokens=30,
            ttft_ms=None,
            generation_ms=40.0,
            model="Qwen/Qwen2.5-7B-Instruct",
            provider="huggingface",
        )

    async def stream(
        self,
        messages: Any,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        timeout_s: float | None = None,
    ) -> Any:
        _ = (messages, max_tokens, temperature, timeout_s)
        yield StreamEvent(event_type="token", delta="Transformers use ")
        yield StreamEvent(event_type="token", delta="self-attention [C1].")
        yield StreamEvent(
            event_type="done",
            response=LLMResponse(
                text="Transformers use self-attention [C1].",
                input_tokens=100,
                output_tokens=20,
                ttft_ms=18.5,
                generation_ms=52.0,
                model="Qwen/Qwen2.5-7B-Instruct",
                provider="huggingface",
            ),
        )


def _sample_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        passage_id="1706.03762:p1:c0",
        paper_id="paper-uuid-1",
        arxiv_id="1706.03762",
        title="Attention Is All You Need",
        page_number=1,
        section_title="1 Introduction",
        text="Transformers dispense with recurrence and rely on self-attention.",
        score=0.91,
        rank=1,
        metadata={"categories": ["cs.CL"]},
    )


async def test_independent_latency_percentiles_and_empty_window(db_session) -> None:
    recorder = TelemetryRecorder(db_session)
    now = datetime.now(UTC)
    bm25_values = [100.0, 95.0, 90.0, 85.0, 80.0, 10.0, 15.0, 20.0, 25.0, 30.0]
    vector_values = [10.0, 15.0, 20.0, 25.0, 30.0, 100.0, 95.0, 90.0, 85.0, 80.0]
    e2e_values = [110.0, 112.0, 114.0, 116.0, 118.0, 120.0, 122.0, 124.0, 126.0, 128.0]

    for idx, (bm25_ms, vector_ms, e2e_ms) in enumerate(
        zip(bm25_values, vector_values, e2e_values, strict=True)
    ):
        row = await recorder.record_query(
            request_id=f"req-pct-{idx}",
            retrieval_mode="hybrid",
            status_code=200,
            end_to_end_ms=e2e_ms,
            stage_latencies_ms={"bm25": bm25_ms, "vector": vector_ms},
            cache_hit=(idx % 2 == 0),
            cold_start=False,
            ttft_ms=None,
            input_tokens=100,
            output_tokens=20,
            embedding_tokens=10,
            estimated_cost_usd=0.002,
            llm_model="gpt-4o",
            commit=False,
        )
        row.created_at = now - timedelta(minutes=idx + 1)
    await db_session.commit()

    summary = await recorder.summarize(window_hours=24, cold_start=None)
    assert summary.total_requests == 10
    assert summary.cache_hits == 5
    assert summary.cache_hit_rate == pytest.approx(0.5)
    assert summary.error_count == 0
    assert summary.error_rate == pytest.approx(0.0)
    assert summary.timeout_count == 0
    assert summary.timeout_rate == pytest.approx(0.0)

    expected_e2e_p50, expected_e2e_p95, expected_e2e_p99 = np.percentile(
        e2e_values, [50, 95, 99]
    )
    expected_bm25_p95 = float(np.percentile(bm25_values, 95))
    expected_vector_p95 = float(np.percentile(vector_values, 95))

    assert summary.end_to_end_ms.p50 == pytest.approx(float(expected_e2e_p50))
    assert summary.end_to_end_ms.p95 == pytest.approx(float(expected_e2e_p95))
    assert summary.end_to_end_ms.p99 == pytest.approx(float(expected_e2e_p99))
    assert summary.stage_latencies_ms["bm25"].p95 == pytest.approx(expected_bm25_p95)
    assert summary.stage_latencies_ms["vector"].p95 == pytest.approx(expected_vector_p95)
    assert (
        summary.stage_latencies_ms["bm25"].p95 + summary.stage_latencies_ms["vector"].p95
        != pytest.approx(summary.end_to_end_ms.p95)
    )
    assert summary.ttft_ms.p50 is None
    assert summary.ttft_ms.p95 is None
    assert summary.ttft_ms.p99 is None
    assert summary.ttft_ms.count == 0
    assert "rerank" not in summary.stage_latencies_ms
    assert summary.cost.total_cost_usd == pytest.approx(0.02)
    assert summary.cost.cost_per_query_usd == pytest.approx(0.002)
    assert summary.cost.estimated_cost_per_1k_queries_usd == pytest.approx(2.0)

    empty = await recorder.summarize(window_hours=24, cold_start=True)
    assert empty.total_requests == 0
    assert empty.end_to_end_ms.p50 is None
    assert empty.end_to_end_ms.p95 is None
    assert empty.end_to_end_ms.p99 is None
    assert empty.error_rate is None
    assert empty.timeout_rate is None
    assert empty.cache_hit_rate is None
    assert empty.cost.total_cost_usd is None
    assert empty.cost.cost_per_query_usd is None
    assert empty.cost.estimated_cost_per_1k_queries_usd is None


async def test_cold_start_and_warm_segmentation(db_session) -> None:
    recorder = TelemetryRecorder(db_session)
    for idx, latency in enumerate([800.0, 1200.0]):
        await recorder.record_query(
            request_id=f"cold-{idx}",
            retrieval_mode="hybrid_rerank",
            status_code=200,
            end_to_end_ms=latency,
            ttft_ms=latency * 0.5,
            stage_latencies_ms={"rerank": latency * 0.7},
            cold_start=True,
            commit=False,
        )
    for idx, latency in enumerate([40.0, 60.0, 80.0]):
        await recorder.record_query(
            request_id=f"warm-{idx}",
            retrieval_mode="hybrid_rerank",
            status_code=504 if idx == 2 else 200,
            error_type="LLMTimeoutError" if idx == 2 else None,
            end_to_end_ms=latency,
            ttft_ms=latency * 0.25 if idx < 2 else None,
            stage_latencies_ms={"rerank": latency * 0.5},
            cold_start=False,
            commit=False,
        )
    await db_session.commit()

    cold = await recorder.summarize(window_hours=24, cold_start=True)
    warm = await recorder.summarize(window_hours=24, cold_start=False)
    combined = await recorder.summarize(window_hours=24, cold_start=None)

    assert cold.total_requests == 2
    assert cold.end_to_end_ms.p50 == pytest.approx(1000.0)
    assert cold.timeout_count == 0
    assert warm.total_requests == 3
    assert warm.end_to_end_ms.p50 == pytest.approx(60.0)
    assert warm.timeout_count == 1
    assert warm.timeout_rate == pytest.approx(1.0 / 3.0)
    assert warm.error_count == 1
    assert warm.ttft_ms.count == 2
    assert combined.total_requests == 5
    assert combined.cold_start_count == 2
    assert combined.warm_count == 3
    assert combined.cold_start_end_to_end_ms.p50 == pytest.approx(1000.0)
    assert combined.warm_end_to_end_ms.p50 == pytest.approx(60.0)


def test_cost_calculator_paid_local_zero_and_unknown_models() -> None:
    paid_table = {
        "paid-llm": {"input_per_1m": 2.0, "output_per_1m": 6.0},
        "paid-embed": {"embedding_per_1m": 0.1},
        "paid-rerank": {"rerank_per_1k": 1.0},
    }
    calc = CostCalculator(
        paid_table,
        embedding_model="paid-embed",
        reranker_model="paid-rerank",
    )
    breakdown = calc.estimate(
        model="paid-llm",
        input_tokens=500_000,
        output_tokens=250_000,
        embedding_tokens=100_000,
        rerank_calls=2,
    )
    assert breakdown.pricing_configured is True
    assert breakdown.is_local_compute_only is False
    assert breakdown.llm_input_cost_usd == pytest.approx(1.0)
    assert breakdown.llm_output_cost_usd == pytest.approx(1.5)
    assert breakdown.embedding_cost_usd == pytest.approx(0.01)
    assert breakdown.rerank_cost_usd == pytest.approx(0.002)
    assert breakdown.total_cost_usd == pytest.approx(2.512)
    assert breakdown.estimated_cost_per_1k_queries_usd == pytest.approx(2512.0)

    settings = Settings(_env_file=None)
    local_calc = CostCalculator.from_settings(settings)
    local_cost = local_calc.estimate(
        model="Qwen/Qwen2.5-7B-Instruct",
        input_tokens=1000,
        output_tokens=500,
        embedding_tokens=100,
        rerank_calls=1,
    )
    assert local_cost.pricing_configured is True
    assert local_cost.is_local_compute_only is True
    assert local_cost.total_cost_usd == 0.0
    assert local_cost.estimated_cost_per_1k_queries_usd == 0.0

    unknown = local_calc.estimate(
        model="unknown/proprietary-model",
        input_tokens=1000,
        output_tokens=500,
        embedding_tokens=100,
        rerank_calls=0,
    )
    assert unknown.pricing_configured is False
    assert unknown.llm_input_cost_usd is None
    assert unknown.llm_output_cost_usd is None
    assert unknown.total_cost_usd is None
    assert unknown.estimated_cost_per_1k_queries_usd is None

    assert load_pricing_table(settings.pricing_json)
    missing_rerank = CostCalculator(
        {"Qwen/Qwen2.5-7B-Instruct": {"input_per_1m": 0.0, "output_per_1m": 0.0}},
        reranker_model="unconfigured-reranker",
    ).estimate("Qwen/Qwen2.5-7B-Instruct", 10, 10, 0, 1)
    assert missing_rerank.rerank_cost_usd is None
    assert missing_rerank.total_cost_usd is None
    assert missing_rerank.estimated_cost_per_1k_queries_usd is None
    assert missing_rerank.pricing_configured is False


async def test_health_and_ready_endpoints_root_and_v1() -> None:
    from app.main import create_app

    healthy_app = create_app(
        Settings(_env_file=None),
        db_manager=_FakeDatabaseManager(healthy=True),
    )
    unhealthy_app = create_app(
        Settings(_env_file=None),
        db_manager=_FakeDatabaseManager(healthy=False),
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=healthy_app), base_url="http://test"
    ) as client:
        for path in ("/health", "/api/v1/health", "/ready", "/api/v1/ready"):
            response = await client.get(path)
            assert response.status_code == 200, path

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=unhealthy_app), base_url="http://test"
    ) as client:
        for path in ("/health", "/api/v1/health"):
            response = await client.get(path)
            assert response.status_code == 200, path
        for path in ("/ready", "/api/v1/ready"):
            response = await client.get(path)
            assert response.status_code == 503, path

    unhealthy_app.dependency_overrides[get_database_manager] = lambda: _FakeDatabaseManager(True)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=unhealthy_app), base_url="http://test"
    ) as client:
        assert (await client.get("/api/v1/ready")).status_code == 200


async def test_metrics_low_cardinality_no_query_leakage_and_isolated_registries() -> None:
    from app.main import create_app

    secret_query = "super_secret_query_token_xyz_123"
    app_one = create_app(
        Settings(_env_file=None),
        db_manager=_FakeDatabaseManager(healthy=True),
    )
    app_two = create_app(
        Settings(_env_file=None),
        db_manager=_FakeDatabaseManager(healthy=True),
    )
    assert app_one.state.metrics is not app_two.state.metrics

    app_one.dependency_overrides[get_retrieval_orchestrator] = lambda: _FakeRetriever(
        [_sample_chunk()]
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_one), base_url="http://test"
    ) as client:
        r_retrieve = await client.post(
            "/api/v1/retrieve/",
            json={"query": secret_query, "mode": "hybrid_rerank", "top_k": 5},
        )
        assert r_retrieve.status_code == 200
        assert "x-request-id" in r_retrieve.headers

        r_metrics = await client.get("/metrics")
        assert r_metrics.status_code == 200
        assert "text/plain" in r_metrics.headers["content-type"]

    body = r_metrics.text
    assert secret_query not in body
    assert "1706.03762" not in body
    assert r_retrieve.headers["x-request-id"] not in body

    families = {family.name: family for family in text_string_to_metric_families(body)}
    expected_metrics = {
        "solomon_requests",
        "solomon_request_duration_ms",
        "solomon_active_requests",
        "solomon_errors",
        "solomon_timeouts",
        "solomon_pipeline_requests",
        "solomon_stage_latency_ms",
        "solomon_ttft_ms",
        "solomon_end_to_end_latency_ms",
        "solomon_cache_requests",
        "solomon_db_query_duration_ms",
        "solomon_tokens",
        "solomon_estimated_cost_usd",
        "solomon_process_cpu_percent",
        "solomon_process_memory_rss_bytes",
        "solomon_system_memory_percent",
    }
    assert expected_metrics.issubset(set(families.keys()))
    for family in families.values():
        if not family.name.startswith("solomon_"):
            continue
        for sample in family.samples:
            assert set(sample.labels.keys()).issubset(ALLOWED_LABEL_KEYS)


async def test_rate_limiter_returns_429_and_exempts_probes() -> None:
    from app.main import create_app

    clock = _FakeClock()
    app = create_app(
        Settings(_env_file=None, rate_limit_rpm=2),
        db_manager=_FakeDatabaseManager(healthy=True),
        rate_limit_clock=clock,
    )
    app.dependency_overrides[get_retrieval_orchestrator] = lambda: _FakeRetriever(
        [_sample_chunk()]
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        assert (
            await client.post("/api/v1/retrieve/", json={"query": "first query", "mode": "bm25"})
        ).status_code == 200
        assert (
            await client.post("/api/v1/retrieve/", json={"query": "second query", "mode": "bm25"})
        ).status_code == 200
        limited = await client.post(
            "/api/v1/retrieve/", json={"query": "third query", "mode": "bm25"}
        )
        assert limited.status_code == 429
        assert int(limited.headers["retry-after"]) >= 1

        for exempt_path in ("/health", "/ready", "/api/v1/health", "/api/v1/ready", "/metrics"):
            assert (await client.get(exempt_path)).status_code == 200, exempt_path

        clock.advance(61.0)
        recovered = await client.post(
            "/api/v1/retrieve/", json={"query": "after window", "mode": "bm25"}
        )
        assert recovered.status_code == 200


async def test_request_timeout_middleware_returns_504() -> None:
    from app.main import create_app

    app = create_app(
        Settings(_env_file=None, request_timeout_s=0.05),
        db_manager=_FakeDatabaseManager(healthy=True),
    )

    @app.get("/api/v1/slow-probe")
    async def slow_probe() -> dict[str, str]:
        await asyncio.sleep(0.5)
        return {"status": "too_late"}

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/api/v1/slow-probe")
        assert response.status_code == 504
        metrics_text = (await client.get("/metrics")).text
    assert "solomon_timeouts_total" in metrics_text


async def test_app_wiring_persistence_otel_spans_and_json_logging(db_session) -> None:
    import app.main as main_module
    from app.main import create_app

    assert main_module.app is not None
    span_exporter = InMemorySpanExporter()
    app = create_app(
        Settings(_env_file=None),
        db_manager=_FakeDatabaseManager(healthy=True),
        span_exporter=span_exporter,
    )

    @asynccontextmanager
    async def _test_session_ctx():
        yield db_session

    app.state.telemetry_context.session_factory = _test_session_ctx
    app.dependency_overrides[get_db_session] = lambda: db_session

    retriever = _FakeRetriever([_sample_chunk()])
    app.dependency_overrides[get_retrieval_orchestrator] = lambda: retriever

    captured_service: dict[str, RAGGenerationService] = {}

    def _service_override() -> RAGGenerationService:
        service = app.state.build_generation_service(retriever)
        captured_service["service"] = service
        return service

    app.dependency_overrides[get_rag_generation_service] = _service_override
    app.state.reranker = _FakeReranker()
    app.state.llm_client = _FakeLLMClient()

    secret_query = "private_user_query_never_logged_987"
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        r1 = await client.post(
            "/api/v1/retrieve/",
            json={"query": secret_query, "mode": "hybrid_rerank", "top_k": 5},
        )
        assert r1.status_code == 200
        assert r1.json()["cache_hit"] is False

        r2 = await client.post(
            "/api/v1/retrieve/",
            json={"query": secret_query, "mode": "hybrid_rerank", "top_k": 5},
        )
        assert r2.status_code == 200
        assert r2.json()["cache_hit"] is True

        r_query = await client.post(
            "/api/v1/query/",
            json={"query": secret_query, "mode": "hybrid_rerank", "top_k": 5},
        )
        assert r_query.status_code == 200
        assert captured_service["service"]._claim_verifier._reranker is app.state.reranker

        r_stream = await client.post(
            "/api/v1/query/stream",
            json={"query": secret_query, "mode": "hybrid_rerank", "top_k": 5},
        )
        assert r_stream.status_code == 200
        assert "event: done" in r_stream.text

        r_summary = await client.get("/api/v1/telemetry/summary?window_hours=24")
        assert r_summary.status_code == 200
        summary_data = r_summary.json()

    rows = (
        await db_session.execute(select(QueryTelemetry).order_by(QueryTelemetry.created_at.asc()))
    ).scalars().all()
    assert len(rows) == 4
    retrieve_rows = [row for row in rows if row.ttft_ms is None and row.llm_model is None]
    assert len(retrieve_rows) == 2
    assert retrieve_rows[0].cold_start is True
    assert retrieve_rows[1].cold_start is False
    assert retrieve_rows[1].cache_hit is True
    stream_rows = [row for row in rows if row.ttft_ms is not None]
    assert len(stream_rows) == 1
    assert stream_rows[0].ttft_ms == pytest.approx(18.5)
    assert summary_data["total_requests"] == 4
    assert summary_data["tokens"]["input_tokens"] == 220
    assert summary_data["tokens"]["output_tokens"] == 50

    spans = span_exporter.get_finished_spans()
    span_names = {span.name for span in spans}
    assert {
        "query_embedding",
        "bm25_retrieval",
        "vector_retrieval",
        "hybrid_fusion",
        "cross_encoder_rerank",
        "context_construction",
        "llm_generation",
    }.issubset(span_names)
    for span in spans:
        for attr_val in (span.attributes or {}).values():
            assert secret_query not in str(attr_val)

    stream = io.StringIO()
    solomon_logger = logging.getLogger("solomon")
    previous_handlers = list(solomon_logger.handlers)
    previous_level = solomon_logger.level
    try:
        logger = configure_json_logging(level="INFO", stream=stream)
        set_request_id("req-log-test")
        logger.info("test_event", extra={"endpoint": "/api/v1/retrieve", "status_code": 200})
        parsed = json.loads(stream.getvalue().strip().splitlines()[-1])
        assert parsed["level"] == "INFO"
        assert parsed["message"] == "test_event"
        assert parsed["request_id"] == "req-log-test"
        assert parsed["endpoint"] == "/api/v1/retrieve"
        assert parsed["status_code"] == 200
        assert logger.level == logging.INFO
    finally:
        for handler in list(solomon_logger.handlers):
            solomon_logger.removeHandler(handler)
        for handler in previous_handlers:
            solomon_logger.addHandler(handler)
        solomon_logger.setLevel(previous_level)
        set_request_id(None)


async def test_failed_and_incomplete_llm_persist_null_tokens_cost_and_preserve_cold_start(
    db_session,
) -> None:
    from app.main import create_app

    class _FailingLLMClient:
        async def complete(
            self,
            messages: Any,
            max_tokens: int = 1024,
            temperature: float = 0.0,
            timeout_s: float | None = None,
        ) -> LLMResponse:
            _ = (messages, max_tokens, temperature, timeout_s)
            raise LLMProviderError("upstream error", status_code=502, provider="huggingface")

        async def stream(
            self,
            messages: Any,
            max_tokens: int = 1024,
            temperature: float = 0.0,
            timeout_s: float | None = None,
        ) -> Any:
            _ = (messages, max_tokens, temperature, timeout_s)
            yield StreamEvent(event_type="token", delta="partial")
            raise LLMTimeoutError("stream timed out")

    app = create_app(
        Settings(_env_file=None),
        db_manager=_FakeDatabaseManager(healthy=True),
    )

    @asynccontextmanager
    async def _test_session_ctx():
        yield db_session

    app.state.telemetry_context.session_factory = _test_session_ctx
    app.dependency_overrides[get_db_session] = lambda: db_session
    retriever = _FakeRetriever([_sample_chunk()])
    app.dependency_overrides[get_retrieval_orchestrator] = lambda: retriever
    app.state.reranker = _FakeReranker()
    app.state.llm_client = _FailingLLMClient()

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        r_fail = await client.post(
            "/api/v1/query/",
            json={"query": "failing query", "mode": "hybrid_rerank", "top_k": 5},
        )
        assert r_fail.status_code == 502

        r_stream_fail = await client.post(
            "/api/v1/query/stream",
            json={"query": "streaming timeout", "mode": "hybrid_rerank", "top_k": 5},
        )
        assert r_stream_fail.status_code == 200
        assert "event: error" in r_stream_fail.text

        app.state.llm_client = _FakeLLMClient()
        r_first_ok = await client.post(
            "/api/v1/query/",
            json={"query": "first success", "mode": "hybrid_rerank", "top_k": 5},
        )
        assert r_first_ok.status_code == 200

        r_second_ok = await client.post(
            "/api/v1/query/",
            json={"query": "second success", "mode": "hybrid_rerank", "top_k": 5},
        )
        assert r_second_ok.status_code == 200

        r_summary = await client.get("/api/v1/telemetry/summary?window_hours=24")
        assert r_summary.status_code == 200
        summary = r_summary.json()

    rows = (
        await db_session.execute(select(QueryTelemetry).order_by(QueryTelemetry.created_at.asc()))
    ).scalars().all()
    assert len(rows) == 4
    for failed_row in rows[:2]:
        assert failed_row.input_tokens is None
        assert failed_row.output_tokens is None
        assert failed_row.estimated_cost_usd is None
        assert failed_row.cold_start is True

    assert rows[2].cold_start is True
    assert rows[2].input_tokens == 120
    assert rows[2].output_tokens == 30
    assert rows[2].estimated_cost_usd == 0.0
    assert rows[3].cold_start is False
    assert summary["cost"]["priced_request_count"] == 2
    assert summary["cost"]["unpriced_request_count"] == 2

    unknown_tokens = CostCalculator(
        {"paid-llm": {"input_per_1m": 2.0, "output_per_1m": 6.0}}
    ).estimate(model="paid-llm", input_tokens=None, output_tokens=None)
    assert unknown_tokens.pricing_configured is False
    assert unknown_tokens.total_cost_usd is None


async def test_retrieval_cache_hit_with_first_llm_call_records_cold_start() -> None:
    tracker = ColdStartTracker()
    assert tracker.claim("hybrid_rerank", includes_llm=False, cache_hit=False, succeeded=True)
    assert not tracker.claim("hybrid_rerank", includes_llm=False, cache_hit=True, succeeded=True)
    assert tracker.claim("hybrid_rerank", includes_llm=True, cache_hit=True, succeeded=False)
    assert tracker.claim("hybrid_rerank", includes_llm=True, cache_hit=True, succeeded=True)
    assert not tracker.claim("hybrid_rerank", includes_llm=True, cache_hit=True, succeeded=True)


def test_filter_executed_stage_latencies_omits_zero_stages_on_miss() -> None:
    filtered = filter_executed_stage_latencies(
        "hybrid_rerank",
        {
            "query_embedding": 5.0,
            "bm25": 4.0,
            "vector": 6.0,
            "fusion": 1.0,
            "rerank": 0.0,
            "context_construction": 0.0,
            "llm_generation": 0.0,
            "llm_ttft": None,
        },
        cache_hit=False,
    )
    assert filtered == {
        "query_embedding": 5.0,
        "bm25": 4.0,
        "vector": 6.0,
        "fusion": 1.0,
    }


async def test_uninitialized_db_manager_raises_runtime_error() -> None:
    from app.main import create_app

    app = create_app(Settings(_env_file=None))
    with pytest.raises(RuntimeError, match="Database manager is not configured"):
        app.dependency_overrides[get_database_manager]()


def test_infra_provisioning_files_match_metrics_registry() -> None:
    prom_cfg = yaml.safe_load((REPO_ROOT / "infra/prometheus/prometheus.yml").read_text("utf-8"))
    scrape_configs = prom_cfg["scrape_configs"]
    assert scrape_configs[0]["metrics_path"] == "/metrics"
    assert "api:8000" in scrape_configs[0]["static_configs"][0]["targets"]

    ds_cfg = yaml.safe_load(
        (REPO_ROOT / "infra/grafana/provisioning/datasources/prometheus.yml").read_text("utf-8")
    )
    assert ds_cfg["datasources"][0]["url"] == "http://prometheus:9090"

    provider_cfg = yaml.safe_load(
        (REPO_ROOT / "infra/grafana/provisioning/dashboards/provider.yml").read_text("utf-8")
    )
    assert (
        provider_cfg["providers"][0]["options"]["path"]
        == "/etc/grafana/provisioning/dashboards"
    )

    dashboard = json.loads(
        (REPO_ROOT / "infra/grafana/provisioning/dashboards/solomon.json").read_text("utf-8")
    )
    assert dashboard["panels"]
    registry = MetricsRegistry()
    payload, _ = registry.render_prometheus()
    exported_names: set[str] = set()
    for family in text_string_to_metric_families(payload.decode("utf-8")):
        exported_names.add(family.name)
        if family.type == "counter":
            exported_names.add(f"{family.name}_total")
        elif family.type == "histogram":
            exported_names.add(f"{family.name}_bucket")
            exported_names.add(f"{family.name}_sum")
            exported_names.add(f"{family.name}_count")
        for sample in family.samples:
            exported_names.add(sample.name)

    import re

    referenced: set[str] = set()
    for panel in dashboard["panels"]:
        for target in panel.get("targets", []):
            expr = target.get("expr", "")
            referenced.update(re.findall(r"solomon_[a-z0-9_]+", expr))
    assert referenced
    assert referenced.issubset(exported_names)
