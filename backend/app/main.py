import asyncio
import contextlib
import logging
import math
import re
import threading
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, Request, Response
from fastapi.exception_handlers import http_exception_handler
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from opentelemetry.sdk.trace.export import SpanExporter
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.api.v1.experiments import get_experiment_runner
from app.api.v1.health import get_database_manager
from app.api.v1.health import root_router as health_root_router
from app.api.v1.papers import SessionDep, get_db_session, get_ingestion_pipeline
from app.api.v1.query import get_rag_generation_service
from app.api.v1.retrieve import OrchestratorDep, get_retrieval_orchestrator
from app.api.v1.router import v1_router
from app.config import Settings, get_settings
from app.db.session import DatabaseManager
from app.evaluation.dataset import EvalDatasetLoader
from app.evaluation.experiment_runner import ExperimentRunner
from app.evaluation.ragas_eval import RagasEvaluator
from app.generation.citation_verifier import ClaimVerifier
from app.generation.llm_client import OpenAICompatLLMClient
from app.generation.service import RAGGenerationService
from app.ingestion.arxiv_client import ArxivClient
from app.ingestion.chunker import SectionAwareChunker
from app.ingestion.pdf_parser import PDFParser
from app.ingestion.pipeline import IngestionPipeline
from app.observability.cost import CostCalculator
from app.observability.logging import configure_json_logging, request_id_var
from app.observability.metrics import ColdStartTracker, MetricsRegistry, normalize_endpoint
from app.observability.telemetry import TelemetryContext, configure_tracing
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.cache import TTLLRUCache
from app.retrieval.embedder import SentenceTransformerEmbedder
from app.retrieval.orchestrator import RetrievalOrchestrator
from app.retrieval.reranker import CrossEncoderReranker

_SAFE_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_RATE_LIMIT_EXEMPT_PATHS: frozenset[str] = frozenset(
    {"/health", "/ready", "/metrics", "/api/v1/health", "/api/v1/ready"}
)
_TIMEOUT_EXEMPT_PATHS: frozenset[str] = frozenset({"/api/v1/experiments/run"})
_RESERVED_SPA_PREFIXES: tuple[str, ...] = (
    "/api",
    "/assets",
    "/metrics",
    "/health",
    "/ready",
    "/docs",
    "/redoc",
    "/openapi.json",
)
_DEFAULT_FRONTEND_DIST_DIR = Path(__file__).resolve().parents[2] / "frontend" / "dist"
_MAX_TRACKED_CLIENTS = 10_000


def _is_reserved_spa_path(path: str) -> bool:
    normalized = "/" + path.lstrip("/")
    return any(
        normalized == prefix or normalized.startswith(f"{prefix}/")
        for prefix in _RESERVED_SPA_PREFIXES
    )


class SlidingWindowRateLimiter:
    def __init__(
        self,
        max_requests: int,
        window_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_requests < 1:
            raise ValueError("max_requests must be >= 1")
        if window_seconds <= 0.0:
            raise ValueError("window_seconds must be > 0.0")
        self._max_requests = max_requests
        self._window_seconds = window_seconds
        self._clock = clock
        self._buckets: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> tuple[bool, int]:
        now = self._clock()
        cutoff = now - self._window_seconds
        with self._lock:
            if len(self._buckets) > _MAX_TRACKED_CLIENTS:
                stale_keys = [
                    client_key
                    for client_key, timestamps in self._buckets.items()
                    if not timestamps or timestamps[-1] <= cutoff
                ]
                for stale_key in stale_keys:
                    del self._buckets[stale_key]

            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = deque()
                self._buckets[key] = bucket

            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self._max_requests:
                retry_after = max(1, math.ceil((bucket[0] + self._window_seconds) - now))
                return False, retry_after

            bucket.append(now)
            return True, 0


class ObservabilityMiddleware:
    def __init__(
        self,
        app: ASGIApp,
        metrics: MetricsRegistry,
        logger: logging.Logger,
    ) -> None:
        self.app = app
        self._metrics = metrics
        self._logger = logger

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        inbound_id = ""
        for header_name, header_value in scope.get("headers", ()):
            if header_name.lower() == b"x-request-id":
                inbound_id = header_value.decode("latin-1").strip()
                break
        request_id = (
            inbound_id if _SAFE_REQUEST_ID_RE.match(inbound_id) else uuid.uuid4().hex
        )
        state = scope.setdefault("state", {})
        state["request_id"] = request_id
        token = request_id_var.set(request_id)

        start = time.perf_counter()
        status_code = 500
        error_type: str | None = None
        response_started = False
        self._metrics.active_requests.inc()

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code, response_started
            if message["type"] == "http.response.start":
                response_started = True
                status_code = int(message["status"])
                raw_headers = list(message.get("headers", ()))
                filtered = [
                    pair for pair in raw_headers if pair[0].lower() != b"x-request-id"
                ]
                filtered.append((b"x-request-id", request_id.encode("latin-1")))
                message = {**message, "headers": filtered}
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception as exc:
            status_code = 500
            error_type = type(exc).__name__
            if not response_started:
                response = JSONResponse(
                    status_code=500,
                    content={"detail": "Internal server error", "request_id": request_id},
                )
                await response(scope, receive, send_wrapper)
            else:
                raise
        finally:
            duration_ms = (time.perf_counter() - start) * 1000.0
            self._metrics.active_requests.dec()
            route = scope.get("route")
            raw_endpoint = getattr(route, "path", None) or scope.get("path")
            safe_endpoint = normalize_endpoint(raw_endpoint)
            cold_start = bool(state.get("cold_start", False))
            self._metrics.observe_http_request(
                endpoint=safe_endpoint,
                method=scope.get("method", "GET"),
                status_code=status_code,
                duration_ms=duration_ms,
                cold_start=cold_start,
                error_type=error_type,
            )
            self._logger.info(
                "http_request",
                extra={
                    "event": "http_request",
                    "endpoint": safe_endpoint,
                    "method": scope.get("method", "GET"),
                    "status_code": status_code,
                    "duration_ms": round(duration_ms, 3),
                    "cold_start": cold_start,
                    "error_type": error_type,
                },
            )
            request_id_var.reset(token)


class RateLimitMiddleware:
    def __init__(self, app: ASGIApp, limiter: SlidingWindowRateLimiter) -> None:
        self.app = app
        self._limiter = limiter

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        if path in _RATE_LIMIT_EXEMPT_PATHS:
            await self.app(scope, receive, send)
            return

        client = scope.get("client")
        client_key = str(client[0]) if client and client[0] else "unknown"
        allowed, retry_after = self._limiter.allow(client_key)
        if not allowed:
            response = JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded"},
                headers={"Retry-After": str(retry_after)},
            )
            await response(scope, receive, send)
            return

        await self.app(scope, receive, send)


class RequestTimeoutMiddleware:
    def __init__(self, app: ASGIApp, timeout_s: float) -> None:
        self.app = app
        self._timeout_s = timeout_s

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "").rstrip("/")
        if path in _TIMEOUT_EXEMPT_PATHS:
            await self.app(scope, receive, send)
            return

        response_started = asyncio.Event()
        send_lock = asyncio.Lock()
        timed_out = False

        async def guarded_send(message: Message) -> None:
            async with send_lock:
                if timed_out:
                    return
                if message["type"] == "http.response.start":
                    response_started.set()
                await send(message)

        app_task = asyncio.create_task(self.app(scope, receive, guarded_send))
        started_task = asyncio.create_task(response_started.wait())
        done, _ = await asyncio.wait(
            {app_task, started_task},
            timeout=self._timeout_s,
            return_when=asyncio.FIRST_COMPLETED,
        )
        if not done:
            async with send_lock:
                if not response_started.is_set():
                    timed_out = True
            if timed_out:
                started_task.cancel()
                app_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await started_task
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await app_task
                response = JSONResponse(
                    status_code=504,
                    content={"detail": "Request timed out"},
                )
                await response(scope, receive, send)
                return

        if not started_task.done():
            started_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await started_task
        await app_task


def create_app(
    settings: Settings | None = None,
    *,
    db_manager: Any | None = None,
    otel_exporter: Literal["none", "console"] | None = None,
    span_exporter: SpanExporter | None = None,
    rate_limit_clock: Callable[[], float] | None = None,
    frontend_dist_dir: Path | None = None,
) -> FastAPI:
    resolved_settings = settings if settings is not None else get_settings()
    logger = configure_json_logging(level="INFO")
    metrics = MetricsRegistry()
    cost_calculator = CostCalculator.from_settings(resolved_settings)
    cold_start_tracker = ColdStartTracker()
    owns_db_manager = db_manager is None

    shared_embedder = SentenceTransformerEmbedder(model_name=resolved_settings.embedding_model)
    shared_reranker = CrossEncoderReranker(model_name=resolved_settings.reranker_model)
    shared_bm25 = BM25Retriever()
    shared_embedding_cache: TTLLRUCache[tuple[str, str], list[float]] = TTLLRUCache(
        max_size=1024,
        ttl_seconds=600.0,
    )
    shared_retrieval_cache: TTLLRUCache[tuple[int, str, str], Any] = TTLLRUCache(
        max_size=512,
        ttl_seconds=300.0,
    )
    shared_chunker = SectionAwareChunker(
        chunk_size=resolved_settings.chunk_size,
        chunk_overlap=resolved_settings.chunk_overlap,
    )
    shared_pdf_parser = PDFParser()
    shared_arxiv_client = ArxivClient()
    shared_llm_client = OpenAICompatLLMClient.from_settings(resolved_settings)

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        if fastapi_app.state.db_manager is None:
            fastapi_app.state.db_manager = DatabaseManager(resolved_settings.database_url)
            fastapi_app.state.telemetry_context.session_factory = (
                fastapi_app.state.db_manager.async_session
            )
        try:
            yield
        finally:
            await shared_llm_client.aclose()
            await shared_arxiv_client.aclose()
            if owns_db_manager and fastapi_app.state.db_manager is not None:
                await fastapi_app.state.db_manager.close()
                fastapi_app.state.db_manager = None

    fastapi_app = FastAPI(
        title="Solomon",
        version="0.1.0",
        lifespan=lifespan,
    )

    resolved_exporter = (
        otel_exporter if otel_exporter is not None else resolved_settings.otel_exporter
    )
    tracer_provider = configure_tracing(
        service_name=resolved_settings.otel_service_name,
        exporter=resolved_exporter,
        span_exporter=span_exporter,
        instrument_app=fastapi_app,
    )
    tracer = tracer_provider.get_tracer("solomon")

    session_factory = (
        db_manager.async_session
        if db_manager is not None and hasattr(db_manager, "async_session")
        else None
    )
    telemetry_context = TelemetryContext(
        metrics=metrics,
        cost_calculator=cost_calculator,
        tracer=tracer,
        cold_start_tracker=cold_start_tracker,
        session_factory=session_factory,
    )

    def build_generation_service(orchestrator: Any) -> RAGGenerationService:
        verifier = ClaimVerifier(reranker=fastapi_app.state.reranker)
        return RAGGenerationService(
            retriever=orchestrator,
            llm_client=fastapi_app.state.llm_client,
            claim_verifier=verifier,
        )

    fastapi_app.state.settings = resolved_settings
    fastapi_app.state.db_manager = db_manager
    fastapi_app.state.metrics = metrics
    fastapi_app.state.cost_calculator = cost_calculator
    fastapi_app.state.cold_start_tracker = cold_start_tracker
    fastapi_app.state.tracer = tracer
    fastapi_app.state.tracer_provider = tracer_provider
    fastapi_app.state.telemetry_context = telemetry_context
    fastapi_app.state.embedder = shared_embedder
    fastapi_app.state.reranker = shared_reranker
    fastapi_app.state.bm25 = shared_bm25
    fastapi_app.state.embedding_cache = shared_embedding_cache
    fastapi_app.state.retrieval_cache = shared_retrieval_cache
    fastapi_app.state.llm_client = shared_llm_client
    fastapi_app.state.build_generation_service = build_generation_service

    async def _session_dep() -> AsyncIterator[AsyncSession]:
        manager = fastapi_app.state.db_manager
        if manager is None:
            manager = DatabaseManager(resolved_settings.database_url)
            fastapi_app.state.db_manager = manager
            fastapi_app.state.telemetry_context.session_factory = manager.async_session
        async with manager.async_session() as session:
            yield session

    def _pipeline_dep(session: SessionDep) -> IngestionPipeline:
        return IngestionPipeline(
            session=session,
            embedder=fastapi_app.state.embedder,
            pdf_parser=shared_pdf_parser,
            chunker=shared_chunker,
            arxiv_client=shared_arxiv_client,
            embedding_dim=resolved_settings.embedding_dim,
        )

    def _orchestrator_dep(session: SessionDep) -> RetrievalOrchestrator:
        return RetrievalOrchestrator(
            session=session,
            embedder=fastapi_app.state.embedder,
            reranker=fastapi_app.state.reranker,
            bm25_retriever=fastapi_app.state.bm25,
            embedding_cache=fastapi_app.state.embedding_cache,
            retrieval_cache=fastapi_app.state.retrieval_cache,
        )

    def _generation_dep(orchestrator: OrchestratorDep) -> RAGGenerationService:
        return build_generation_service(orchestrator)

    def _experiment_runner_dep(
        session: SessionDep,
        orchestrator: OrchestratorDep,
    ) -> ExperimentRunner:
        default_ragas = RagasEvaluator.from_settings(
            resolved_settings,
            embedder=fastapi_app.state.embedder,
        )

        @asynccontextmanager
        async def _runtime_factory(
            llm_model: str | None,
            timeout_s: float | None,
        ) -> AsyncIterator[tuple[OpenAICompatLLMClient, RagasEvaluator]]:
            effective_model = llm_model or resolved_settings.llm_model
            if effective_model == resolved_settings.llm_model and timeout_s is None:
                yield (fastapi_app.state.llm_client, default_ragas)
                return
            effective_settings = resolved_settings.model_copy(
                update={"llm_model": effective_model}
            )
            scoped_client = OpenAICompatLLMClient.from_settings(
                effective_settings,
                timeout_s=30.0 if timeout_s is None else timeout_s,
            )
            scoped_ragas = RagasEvaluator.from_settings(
                effective_settings,
                embedder=fastapi_app.state.embedder,
                timeout_s=timeout_s,
            )
            try:
                yield (scoped_client, scoped_ragas)
            finally:
                await scoped_client.aclose()

        return ExperimentRunner(
            session=session,
            retriever=orchestrator,
            llm_client=fastapi_app.state.llm_client,
            claim_verifier=ClaimVerifier(reranker=fastapi_app.state.reranker),
            ragas_evaluator=default_ragas,
            cost_calculator=fastapi_app.state.cost_calculator,
            dataset_loader=EvalDatasetLoader(),
            runtime_factory=_runtime_factory,
            secret_to_redact=resolved_settings.hf_token,
        )

    def _db_manager_dep() -> DatabaseManager:
        manager = fastapi_app.state.db_manager
        if manager is None:
            raise RuntimeError("Database manager is not configured")
        return manager

    fastapi_app.dependency_overrides[get_database_manager] = _db_manager_dep
    fastapi_app.dependency_overrides[get_db_session] = _session_dep
    fastapi_app.dependency_overrides[get_ingestion_pipeline] = _pipeline_dep
    fastapi_app.dependency_overrides[get_retrieval_orchestrator] = _orchestrator_dep
    fastapi_app.dependency_overrides[get_rag_generation_service] = _generation_dep
    fastapi_app.dependency_overrides[get_experiment_runner] = _experiment_runner_dep

    fastapi_app.include_router(health_root_router)
    fastapi_app.include_router(v1_router)

    @fastapi_app.get("/metrics", include_in_schema=False)
    async def prometheus_metrics() -> Response:
        payload, content_type = metrics.render_prometheus()
        return Response(content=payload, media_type=content_type)

    resolved_dist = (
        frontend_dist_dir if frontend_dist_dir is not None else _DEFAULT_FRONTEND_DIST_DIR
    ).resolve()
    index_file = resolved_dist / "index.html"
    if index_file.is_file():
        assets_dir = resolved_dist / "assets"
        if assets_dir.is_dir():
            fastapi_app.mount(
                "/assets",
                StaticFiles(directory=str(assets_dir)),
                name="frontend-assets",
            )

        @fastapi_app.exception_handler(StarletteHTTPException)
        async def spa_http_exception_handler(
            request: Request,
            exc: StarletteHTTPException,
        ) -> Response:
            if (
                exc.status_code == 404
                and request.method in ("GET", "HEAD")
                and not _is_reserved_spa_path(request.url.path)
            ):
                relative_path = request.url.path.lstrip("/")
                if relative_path:
                    candidate = (resolved_dist / relative_path).resolve()
                    if candidate.is_relative_to(resolved_dist) and candidate.is_file():
                        return FileResponse(candidate)
                return FileResponse(index_file)
            return await http_exception_handler(request, exc)

    limiter = SlidingWindowRateLimiter(
        max_requests=resolved_settings.rate_limit_rpm,
        window_seconds=60.0,
        clock=rate_limit_clock if rate_limit_clock is not None else time.monotonic,
    )
    fastapi_app.add_middleware(
        RequestTimeoutMiddleware,
        timeout_s=resolved_settings.request_timeout_s,
    )
    fastapi_app.add_middleware(RateLimitMiddleware, limiter=limiter)
    fastapi_app.add_middleware(ObservabilityMiddleware, metrics=metrics, logger=logger)

    return fastapi_app


app = create_app()
