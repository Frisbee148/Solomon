# Change Memory Log

Git-backed chronological record of architectural milestones, changes, rationale, and verification outcomes.

## `273120b` — Initial Repository Setup
- **What:** Initial commit establishing the Solomon repository and base `README.md` specification.
- **Why:** Baseline project tracking on `origin main`.

## `8d6f63b` — Architecture Design Specification
- **What:** Added `docs/superpowers/specs/2026-12-28-solomon-rag-platform-design.md` documenting Phase 1 audit (workspace, `arXivRAG-main.zip`, CPU/RAM/Docker port constraints) and Phase 2 architecture decision (unified async FastAPI + PostgreSQL 16/`pgvector` + React/Vite SPA).
- **Why:** Collapse the reference 5-service Milvus/MongoDB/MinIO footprint into a CPU-friendly, production-grade architecture fitting available hardware headroom while meeting every evaluation and observability requirement.

## `4a92cfc` — 12-Task Implementation Plan
- **What:** Added `docs/superpowers/plans/2026-12-28-solomon-rag-platform.md` breaking delivery into 12 incremental, TDD-driven tasks with Janitor gates after Tasks 3, 6, 9, and 12.
- **Why:** Enforce non-overlapping module boundaries, explicit interface contracts, and strict zero-comment and no-fabricated-metrics governance.

## `d6690ce` — Task 1: Scaffold, Governance Docs, Config, Docker Compose & PostgreSQL/`pgvector` Schema
- **What:**
  - Created `.gitignore` (excluding `.superpowers/`, `.env`, `arXivRAG-main.zip`, `data/papers/`, `.venv/`, frontend artifacts, caches, bytecode), `.env.example`, `pyproject.toml` (Python 3.12 with CPU-only PyTorch wheel source via `[tool.uv.sources]`), `uv.lock`, `Dockerfile`, and `docker-compose.yml` (`postgres` bound to host port `5434` with healthcheck, `prometheus`, `grafana`, `api`).
  - Added comment-free backend core: `backend/app/config.py` (`Settings`, `get_settings`), `backend/app/db/session.py` (`DatabaseManager`), `backend/app/db/models.py` (`Base`, `SystemState`, `Paper`, `Chunk`, `IngestionJob`, `Experiment`, `ExperimentSample`, `QueryTelemetry`), and `backend/app/db/repositories.py` (`CorpusStateRepository`).
  - Added Alembic setup (`backend/alembic.ini`, `backend/alembic/env.py`, `backend/alembic/versions/0001_initial_schema.py`) enabling `pgvector`, HNSW cosine index (`m=16, ef_construction=64`), immutable generated `tsvector` column with GIN index, FK cascades, unique/check constraints, and initial `corpus_version = 0`.
  - Added TDD test suite (`backend/tests/conftest.py`, `backend/tests/test_config_and_db.py`) verifying case-insensitive `hf_token`/`HF_TOKEN`, validation, migration indexes, generated `tsv` matching, cascade deletes, uniqueness constraints, nullable metric preservation, atomic `corpus_version` increments, and DB connectivity probe.
  - Created `FILE_ROLES.md`, `docs/ROADMAP.md`, `docs/CHANGE_MEMORY.md`, and initial `docs/PROJECT_DEEP_DIVE.md`.
- **Why:** Establish a reproducible, comment-free, schema-enforced foundation on isolated port `5434` without pulling multi-GB CUDA wheels on a CPU-only machine and without committing secrets or the 67 MB reference archive.
- **Verification:** Verified `docker compose config -q`, `alembic upgrade head`, TDD RED (`ModuleNotFoundError`) -> GREEN (`pytest`), Ruff check, and zero-comment token scan.

## Task 1 Fix Round 1 — `uv` Image Pin, Runtime Venv Invocation & `updated_at` Refresh
- **What:**
  - Pinned `Dockerfile` builder image from `ghcr.io/astral-sh/uv:0.5.14` to `ghcr.io/astral-sh/uv:0.12.3` to match `uv.lock` (`version = 1`, `revision = 3`) and switched runtime `CMD` and `docker-compose.yml` healthcheck from `uv run --no-dev` to `/app/.venv/bin/uvicorn` and `/app/.venv/bin/python`.
  - Updated `CorpusStateRepository.bump_corpus_version()` in `backend/app/db/repositories.py` to set `"updated_at": func.now()` on conflict update.
  - Added `test_bump_corpus_version_advances_updated_at` (TDD RED -> GREEN) and wrapped `get_settings.cache_clear()` in `try/finally` inside `backend/tests/test_config_and_db.py`.
  - Updated `FILE_ROLES.md` description for `backend/app/db/session.py` (`rollback-safe async sessions`) and added commit SHA `d6690ce` to Task 1 entry above.
- **Why:** Prevent container build failures on `uv.lock` revision 3, avoid runtime `uv` startup overhead/side effects, ensure cache-invalidation timestamps stay accurate on concurrent version bumps, and keep test cache isolation deterministic.
- **Verification:** Re-ran `uv run pytest backend/tests/test_config_and_db.py -v`, `uv run ruff check backend/`, `docker compose config -q`, and zero-comment scan.

## `ac5d15f` — Task 2: Page/Section-Aware PyMuPDF Parser, Chunker & Idempotent Async arXiv Ingestion
- **What:**
  - Added comment-free ingestion modules under `backend/app/ingestion/`: `pdf_parser.py` (`PDFParser`, `ParsedPage`, `ParsedSection`, `InvalidPDFError`, `PDFTooLargeError`, `%PDF-` magic-header validation, 50 MB cap), `chunker.py` (`SectionAwareChunker`, `ChunkDraft`, deterministic `{arxiv_id}:p{page_number}:c{chunk_index}` IDs), `arxiv_client.py` (`ArxivClient`, `ArxivPaperMeta`, `normalize_arxiv_id`, Atom XML parsing, courtesy delay, exponential backoff retries), and `pipeline.py` (`EmbedderProtocol`, `IngestionPipeline` with SHA-256/arXiv-ID deduplication, single-transaction-per-paper rollback, `retry_count` failure tracking, `IngestionJob` orchestration, and `corpus_version` bumping).
  - Added Pydantic v2 schemas (`backend/app/schemas/papers.py`) and FastAPI `/api/v1/papers` router (`backend/app/api/v1/papers.py`) exposing paginated listing, paper detail with chunks, batch arXiv ingestion, job lookup, and streaming-bounded 50 MB PDF upload with overridable `get_db_session` and `get_ingestion_pipeline` dependencies.
  - Added TDD suite `backend/tests/test_ingestion.py` (10 tests) covering multi-page section extraction, corrupt PDF rejection, deterministic chunking, ID normalization, retry/backoff, idempotency, rollback + retry recovery, partial batch failures, and `/api/v1/papers` HTTP 200/404/413/422 contracts.
  - Fixed two test-discovered defects: replaced `async with session.begin_nested()` (which conflicted with `conftest.py`'s `after_transaction_end` `restart_savepoint` listener) with explicit single-transaction `commit()`/`rollback()` + `refresh(paper)` to prevent `MissingGreenlet` on server-side `updated_at`, and updated Starlette status constants to `HTTP_422_UNPROCESSABLE_CONTENT` / `HTTP_413_CONTENT_TOO_LARGE` for zero warnings.
- **Why:** Provide a deterministic, CPU-only, injection-safe, idempotent ingestion backbone decoupled from Task 3's concrete embedder via `EmbedderProtocol`.
- **Verification:** TDD RED (`ModuleNotFoundError: No module named 'app.api'`) -> GREEN (`uv run pytest backend/tests -v`: 18 passed, zero warnings), `uv run ruff check backend/` (`All checks passed!`), and AST/tokenize zero-comment scan (`ZERO_COMMENT_SCAN_OK (21 files)`).

## `8848159` — Task 2 Fix Round 1 — Whitespace Spans, Encrypted PDFs, Heading Tightening, Pre-TX Embedding & Retry Verification
- **What:**
  - `backend/app/ingestion/pdf_parser.py`: preserved whitespace-only span text before skipping font-size/bold stats; rejected encrypted PDFs (`document.needs_pass`) with `InvalidPDFError`; tightened `NUMBERED_SECTION_PATTERN` to require an uppercase leading character (`[A-Z]`) so lowercase numbered body lines stay body text.
  - `backend/app/ingestion/pipeline.py`: moved `embed_texts` and `_validate_embeddings` before `_prepare_paper_row` / `delete(Chunk)` so CPU-bound embedding never holds a DB write transaction or chunk-delete lock; moved `await self._session.refresh(paper)` outside the failure-recording `try/except`; checked `self._arxiv_client is None` before creating/committing `IngestionJob`.
  - `backend/app/api/v1/papers.py`: replaced remaining `status.HTTP_422_UNPROCESSABLE_ENTITY` with `status.HTTP_422_UNPROCESSABLE_CONTENT`.
  - `backend/tests/test_ingestion.py`: added tests for whitespace-span preservation, encrypted PDF rejection, lowercase numbered body lines, invalid `arxiv_id` upload (HTTP 422), per-path retry counting asserting `attempts["/pdf/1706.03762.pdf"] == 2`, `embed_texts`-before-`_prepare_paper_row` call ordering, and missing `ArxivClient` guard; stamped `ac5d15f` on the Task 2 entry above.
- **Why:** Fix word-concatenation bug on whitespace spans, eliminate DB lock contention during CPU embedding, reject encrypted PDFs cleanly, make numbered-heading detection accurate, eliminate dead test retry branch, and ensure zero Starlette deprecation warnings.
- **Verification:** Re-ran `uv run pytest backend/tests -v` (20 passed, 0 warnings), `uv run ruff check backend/`, and zero-comment scan.

## `48e0a74` — Task 3 — Local Embedder/Reranker, Bounded Cache & 6-Mode Hybrid Retrieval Engine
- **What:**
  - Added comment-free retrieval package under `backend/app/retrieval/`: `config.py` (`RetrievalMode`, `RetrievalConfig`, `RetrievedChunk`, `RetrievalResult`, canonical config keys, filter normalization, cloning), `embedder.py` (`QueryEmbedderProtocol`, lazy thread-safe singleton `SentenceTransformerEmbedder` for `BAAI/bge-small-en-v1.5` satisfying `EmbedderProtocol`), `reranker.py` (`RerankerProtocol`, `apply_rerank_scores`, lazy thread-safe singleton `CrossEncoderReranker` for `cross-encoder/ms-marco-MiniLM-L-6-v2`), `bm25.py` (`BM25Retriever` with `corpus_version`-keyed `rank-bm25` snapshot, single-pass tokenization, and tiny-corpus IDF floor clamping), `dense.py` (`DenseRetriever` using parameterized PostgreSQL `pgvector` cosine distance), `fusion.py` (`min_max_normalize`, `linear_fusion`, `rrf_fusion` with duplicate `passage_id` merging), `query_optimizer.py` (deterministic regex extraction of arXiv ID/`year_from`/category filters and 12-acronym expansion), `cache.py` (bounded thread-safe `TTLLRUCache[K, V]` using Python 3.12 generic syntax), and `orchestrator.py` (`RetrievalOrchestrator` supporting all 6 modes with `asyncio.to_thread` offloading, exact `stage_latencies_ms`, mutation-safe caches keyed by `corpus_version`, and optional `llm_rewriter` hook).
  - Added Pydantic v2 retrieval schemas (`backend/app/schemas/retrieval.py`), FastAPI `/api/v1/retrieve` router (`backend/app/api/v1/retrieve.py`), and updated `backend/app/schemas/__init__.py` and `backend/app/api/v1/__init__.py`.
  - Added TDD suite `backend/tests/test_retrieval.py` (14 tests) using real PostgreSQL + `pgvector` (`db_session`) with fast deterministic fake embedder/reranker implementations and `sys.modules` stubs for lazy model loading tests.
  - Stamped `8848159` on the Task 2 Fix Round 1 entry above and updated `FILE_ROLES.md` and `docs/ROADMAP.md`.
- **Why:** Provide a local, zero-cost, configurable 6-mode retrieval backbone decoupled from external LLM availability, with consistent metadata filtering across BM25 and dense search, instant corpus-version cache invalidation, and reusable cross-encoder pair scoring for Task 5 claim verification.
- **Verification:** TDD RED (`ModuleNotFoundError: No module named 'app.api.v1.retrieve'`) -> GREEN (`uv run pytest backend/tests -v`: 34 passed in 3.15s, 0 warnings), `uv run ruff check backend/` (`All checks passed!`), and AST/tokenize zero-comment scan (`ZERO_COMMENT_SCAN_OK (34 files)`).

## `defbed6` — Task 3 Fix Round 1 — BM25 Offload & Monotonic Version Guard, Dense NaN Guard & Roadmap Accuracy
- **What:**
  - `backend/app/retrieval/bm25.py`: extracted plain immutable `_RawChunkRow` records from ORM rows on the event loop and moved both `tokenize_text` and `BM25Okapi` construction inside `asyncio.to_thread(_build_snapshot_from_rows, ...)`; changed `ensure_synced` version checks (outside and inside `_sync_lock`) from `==` to `>=` so stale version requests never downgrade an already-synced snapshot or re-query PostgreSQL.
  - `backend/app/retrieval/dense.py`: added `math.isfinite(distance_val)` guard so zero-magnitude embeddings returning `NaN`/`Inf` cosine distances are skipped rather than emitting JSON-breaking scores.
  - `backend/tests/test_retrieval.py`: added `test_bm25_ensure_synced_no_downgrade_and_offloads_tokenization` and `test_dense_retriever_skips_nan_cosine_distance_for_zero_vector` plus `assert len(dense_res.chunks) == 2` in `test_metadata_filters_consistent_across_bm25_and_dense`.
  - `docs/ROADMAP.md`: updated M3 `bm25` description to accurately reflect `Okapi BM25 via rank-bm25 with corpus-version sync and metadata filtering` (without overstating `tsvector` usage).
  - Stamped `48e0a74` on the Task 3 entry above.
- **Why:** Keep FastAPI's event loop non-blocking during full-corpus BM25 rebuilds, prevent snapshot downgrade/thrashing under concurrent version bumps, prevent `NaN` cosine distances from breaking JSON responses, and keep roadmap claims strictly accurate.
- **Verification:** TDD RED (2 new tests failed: tokenization on main thread, `score=nan` returned) -> GREEN (`uv run pytest backend/tests -v`: 36 passed, 0 warnings), `uv run ruff check backend/`, and zero-comment scan.

## `de78d7e` — Janitor Gate #1 — Cleanup Across Ingestion and Retrieval
- **What:**
  - `backend/app/ingestion/__init__.py`: reordered `__all__` exports consistently.
  - `backend/app/retrieval/orchestrator.py`: simplified `reranker` toggle check to eliminate redundant `rerank_enabled` boolean and `self._reranker is None` guard.
  - `backend/app/retrieval/query_optimizer.py`: returned sorted normalized arXiv IDs directly without unnecessary intermediate variable.
  - `backend/tests/test_retrieval.py`: removed unused `get_db_session` import and dependency override in `test_retrieve_api_endpoint_and_validation`.
  - `docs/CHANGE_MEMORY.md`: stamped `defbed6` on the Task 3 Fix Round 1 heading.
- **Why:** Keep Tasks 1–3 free of redundant logic, unused test overrides, and export ordering drift before starting Task 4.

## `d6f3ed0` — Task 4 — OpenAI-Compatible Async LLM Client, Circuit Breaker, Streaming TTFT & RAG Query API
- **What:**
  - Added comment-free generation package under `backend/app/generation/`: `circuit_breaker.py` (`CircuitState`, `CircuitBreakerOpenError`, thread-safe `CircuitBreaker` with single in-flight `HALF_OPEN` probe and `release_probe()`), `llm_client.py` (`LLMClientProtocol`, `LLMResponse`, `StreamEvent`, typed `LLMConfigurationError`/`LLMTimeoutError`/`LLMProviderError`, async `httpx` `OpenAICompatLLMClient` with Hugging Face Router primary, explicit optional Ollama fallback, lazy `hf_token` validation, exponential backoff retries on `429`/`5xx`/transport errors, and SSE streaming with exact `ttft_ms` vs `generation_ms`), `prompts.py` (`ABSTENTION_PHRASE`, `SYSTEM_PROMPT`, `CitationRecord`, `[C1]`/`[C2]` context rendering, abstention detection, and bracketed marker parsing ignoring out-of-range markers), and `service.py` (`RAGGenerationService`, `RAGAnswer`, `RAGStreamEvent`, `GENERATION_STAGE_LATENCY_KEYS`, immediate zero-LLM abstention on empty retrieval, and Task 5 `verification` hook slot).
  - Added Pydantic v2 schemas (`backend/app/schemas/query.py`: `QueryRequest`, `CitationSchema`, `QueryResponse`) and FastAPI `/api/v1/query` router (`backend/app/api/v1/query.py`: `POST /` JSON + `POST /stream` SSE with pre-stream HTTP 502/503/504 + `Retry-After` mapping and mid-stream SSE `error` event handling); exported `query_router` and query schemas in package `__init__.py` files.
  - Added TDD suite `backend/tests/test_generation.py` (9 tests) covering SSE `ttft_ms < generation_ms`, `429`/`503` backoff retries and non-retryable `400`, circuit breaker open/half-open/close/probe-guard recovery, timeout HTTP 504 and provider HTTP 502 mappings, empty-retrieval abstention without LLM calls, lazy `hf_token` HTTP 503 without startup crash, explicit-only Ollama fallback, grounded citation filtering and abstention detection, and mid-stream SSE error events.
  - Updated `FILE_ROLES.md`, `docs/ROADMAP.md` (M4 checked off), and documented Janitor Gate #1 (`de78d7e`) above.
- **Why:** Provide a resilient, non-blocking, provider-agnostic generation layer decoupled from `RetrievalOrchestrator` and ready for Task 5's `ClaimVerifier` and Task 6's observability/cost tracking.
- **Verification:** TDD RED (`ModuleNotFoundError: No module named 'app.api.v1.query'`) -> GREEN (`uv run pytest backend/tests -v`: 45 passed, 0 warnings), `uv run ruff check backend/`, and AST/tokenize zero-comment scan.

## `d7f471c` — Task 4 Fix Round 1 — Half-Open Probe Release on 4xx, Deterministic Stream Closing & Error Secret Redaction
- **What:**
  - `backend/app/generation/llm_client.py`: removed `settled = True` on non-retryable `4xx` branches in both `_complete_endpoint` and `_stream_endpoint` so `finally:` calls `endpoint.breaker.release_probe()` without counting client errors as upstream outages (fixing permanent `HALF_OPEN` deadlock); updated `_truncate_error_body` to redact `endpoint.api_key.strip()` as `[REDACTED]` before compacting/truncating across all 4 error-body call sites.
  - `backend/app/generation/service.py`: wrapped `self._llm_client.stream(...)` in `async with contextlib.aclosing(...) as llm_stream:` in both `answer(..., stream=True)` and `stream_answer()` for deterministic inner generator cleanup.
  - `backend/app/api/v1/query.py`: added `except BaseException:` on pre-stream `anext(stream_iter, None)` in `stream_query_papers` to close `stream_iter` on any unexpected pre-stream error or cancellation.
  - `backend/tests/test_generation.py`: added 3 regression tests (`test_half_open_probe_non_retryable_4xx_releases_probe_and_recovers`, `test_service_stream_answer_closes_inner_stream_on_early_aclose`, `test_error_body_redacts_api_key_in_complete_and_stream`).
  - Stamped `d6f3ed0` on the Task 4 heading above.
- **Why:** Eliminate permanent `HALF_OPEN` breaker deadlock on 4xx probes, prevent leaked async LLM streams on disconnect or pre-stream exceptions, and prevent bearer-token leakage in upstream HTTP/SSE error messages.
- **Verification:** TDD RED (3 new tests failed: `CircuitBreakerOpenError`, `closed` remained `False`, raw token leaked) -> GREEN (`uv run pytest backend/tests -v`: 48 passed in 3.67s, 0 warnings), `uv run ruff check backend/` (`All checks passed!`), and zero-comment scan (`ZERO_COMMENT_SCAN_OK (42 files)`).

## `7ded488` — Task 5 — Claim-Level Citation Verifier & Research-Specific Generation Metrics
- **What:**
  - Added comment-free `backend/app/generation/citation_verifier.py` reusing `CitationRecord`, `build_citations_from_answer`, `extract_cited_markers`, and `is_abstention_text` from `app.generation.prompts` (plus new shared `strip_citation_markers` helper in `prompts.py` to avoid duplicating marker regexes).
  - Implemented `split_into_claims` (preserving `et al.`, `e.g.`, `i.e.`, `Fig.`, `Sec.`, decimals, trailing markers after punctuation, and stripping markdown headers/horizontal rules/list prefixes), `ClaimVerification`, `CitationVerificationReport`, `ClaimVerifier` (`verify` + event-loop-safe `verify_async` via `asyncio.to_thread` when a `RerankerProtocol` is provided), `score_abstention_accuracy`, and `score_multi_hop_accuracy`.
  - Separated valid markers (`1 <= idx <= len(chunks)`) from out-of-range fabricated `invalid_markers` (e.g. `[C99]`), returning `None` for zero-denominator or missing-ground-truth metrics (never fake `0.0`), guarding against non-finite reranker logits, matching `expected_paper_ids` against both `paper_id` and `arxiv_id` strictly over supporting pairs, and detecting explicit/natural abstentions without false positives on cited nuanced answers.
  - Added `ClaimVerificationSchema` and `CitationVerificationReportSchema` to `backend/app/schemas/query.py` (`QueryResponse.verification`), wired optional `claim_verifier: ClaimVerifier | None = None` (defaulting to lightweight `ClaimVerifier()`) into `RAGGenerationService` for both empty-retrieval and LLM responses, added shared `_serialize_citation`/`_serialize_verification` helpers in `backend/app/api/v1/query.py`, and re-exported public symbols from `app.generation` and `app.schemas`.
  - Added TDD suite `backend/tests/test_citations.py` (8 tests) and updated line 675 of `backend/tests/test_generation.py` to assert the populated `CitationVerificationReport` instead of `None`.
  - Stamped `d7f471c` on Task 4 Fix Round 1 above and updated `FILE_ROLES.md` and `docs/ROADMAP.md` (M5 checked off).
- **Why:** Provide deterministic, event-loop-safe, zero-fabricated-metric claim-level citation verification for both live `/api/v1/query` responses (JSON and SSE) and Task 8 experiment evaluation aggregation.
- **Verification:** TDD RED (`ModuleNotFoundError: No module named 'app.generation.citation_verifier'`) -> GREEN (`uv run pytest backend/tests -v`: 56 passed in 3.89s, 0 warnings), `uv run ruff check backend/` (`All checks passed!`), and zero-comment/docstring scan (`ZERO_COMMENT_SCAN_OK (44 files)`).

## `730cfa1` — Task 5 Fix Round 1 — All-Caps Claims, Author Initials & Indeterminate Multi-Hop Guard
- **What:**
  - `backend/app/generation/citation_verifier.py`: lowercased cleaned claim text before `_CONTENT_TOKEN_PATTERN.search(...)` in `split_into_claims` so all-caps claims (e.g. `"BERT OUTPERFORMS RNN [C1]."`) are preserved; tightened `_is_sentence_boundary` so single-letter capitalized author initials (`"A. Vaswani..."`, `"Ashish A. Vaswani..."`) are not treated as sentence breaks; updated `score_multi_hop_accuracy` to return `None` when `report.citation_recall is None` and any expected paper is only covered via a multi-marker supported claim (`len(claim.cited_markers) > 1`), while still returning `1.0` for single-marker supported claims or evaluated `citation_recall == 1.0`.
  - `backend/tests/test_citations.py`: added assertions covering all-caps claims, author initials (`"A. Vaswani..."`, `"Ashish A. Vaswani..."`), unevaluated multi-marker partial entailment returning `None`, and unevaluated single-marker claims returning `1.0`.
  - Stamped `7ded488` on the Task 5 entry above.
- **Why:** Fix dropped uppercase-only claims, avoid splitting author names on single-letter initials, and prevent fabricating `1.0` multi-hop accuracy when pair-level support cannot be confirmed without `citation_recall`.
- **Verification:** TDD RED (2 test failures: split/dropped `"A."`, returned `1.0` instead of `None`) -> GREEN (`uv run pytest backend/tests -v`: 56 passed in 3.65s, 0 warnings), `uv run ruff check backend/` (`All checks passed!`), and zero-comment/docstring scan (`ZERO_COMMENT_SCAN_OK (44 files)`).

## Task 6 — Observability Stack, Independent Latency Percentiles, Cost Tracking, Hardening & App Wiring
- **What:**
  - Added comment-free `backend/app/observability/` package: `cost.py` (`CostCalculator`, `CostBreakdown`, `load_pricing_table`, `estimate_token_count` explicitly returning `0.0` for local CPU models and `None` for unconfigured model/rate entries), `logging.py` (`JSONLogFormatter`, `configure_json_logging`, `request_id_var` enriched with active OpenTelemetry `trace_id`/`span_id`), `metrics.py` (`MetricsRegistry` with isolated `CollectorRegistry`, `ColdStartTracker`, strict low-cardinality allowlists, millisecond histogram buckets, `psutil` CPU/memory sampling, and Prometheus exposition), and `telemetry.py` (`configure_tracing`, `start_stage_span`, `record_stage_spans`, `filter_executed_stage_latencies`, `TelemetryRecorder` computing exact independent P50/P95/P99 via `numpy.percentile`, and optional `TelemetryContext` dependency helper).
  - Added `backend/app/schemas/telemetry.py`, `backend/app/api/v1/health.py` (root + `/api/v1` `/health` and DB-checked `/ready` returning 200/503), `backend/app/api/v1/telemetry.py` (`GET /api/v1/telemetry/summary`), `backend/app/api/v1/router.py`, and `backend/app/main.py` (`create_app()` + lazy module-level `app`, DI lifespan wiring `ClaimVerifier(reranker=shared_reranker)`, `/metrics`, pure-ASGI `ObservabilityMiddleware`, `SlidingWindowRateLimiter` returning `429` + `Retry-After` while exempting probes/metrics, and pre-header `RequestTimeoutMiddleware` returning `504` without interrupting active SSE streams).
  - Extended `backend/app/config.py` with `request_timeout_s`, `otel_exporter`, and `otel_service_name`, and wired optional `TelemetryContext` recording into `backend/app/api/v1/retrieve.py` and `backend/app/api/v1/query.py` (JSON + SSE pre-stream/mid-stream/completion) preserving standalone Task 2–5 router tests untouched.
  - Provisioned comment-free `infra/prometheus/prometheus.yml`, `infra/grafana/provisioning/datasources/prometheus.yml`, `infra/grafana/provisioning/dashboards/provider.yml`, and `infra/grafana/provisioning/dashboards/solomon.json` matching `docker-compose.yml` mounts and exported `solomon_*` metric names.
  - Added TDD suite `backend/tests/test_observability.py` (9 tests), expanded `docs/PROJECT_DEEP_DIVE.md` (ingestion, 6-mode retrieval, grounded generation/citations, observability, and unified failure modes), checked off M6 in `docs/ROADMAP.md`, updated `FILE_ROLES.md`, and stamped `730cfa1` on Task 5 Fix Round 1 above.
- **Why:** Complete production-grade telemetry, independent latency percentile accuracy, transparent cost accounting, API resilience/hardening, and single-entrypoint FastAPI DI wiring (`uvicorn app.main:app`) before building the evaluation framework.
- **Verification:** TDD RED (`ModuleNotFoundError: No module named 'app.api.v1.health'`) -> GREEN (`uv run pytest backend/tests -v`: 65 passed in 5.03s, 0 warnings), `uv run ruff check backend/` (`All checks passed!`), `docker compose config -q` (exit 0), and AST/tokenize/YAML/JSON zero-comment scan (`ZERO_COMMENT_SCAN_OK (py=55, yaml=4, json=1)`).
