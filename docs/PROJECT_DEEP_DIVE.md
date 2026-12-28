# Solomon Project Deep Dive

Living conceptual guide covering Solomon's architecture, data model, indexing decisions, algorithms, trade-offs, and failure modes. Updated as each major subsystem lands.

## 1. Architecture Overview

Solomon replaces the reference 2024 `arXivRAG-main.zip` prototype (5 Python microservices + Milvus + etcd + MinIO + MongoDB + Airflow + Chainlit, ~5–7 GB RAM idle) with a single modular async FastAPI application backed by PostgreSQL 16 with `pgvector` and a static-buildable React/Vite TypeScript SPA.

### Why a Unified Modular Backend + PostgreSQL/`pgvector`?
- **Hardware fit:** Runs comfortably on CPU-only hardware (18 cores, 15 GiB RAM total / ~6 GiB available) with PyTorch CPU wheels and compact in-process models (`BAAI/bge-small-en-v1.5`, 384-dim; `cross-encoder/ms-marco-MiniLM-L-6-v2`).
- **Operational simplicity:** One ACID relational + vector database handles paper metadata, dense embeddings (HNSW), lexical full-text search (`tsvector` + GIN), ingestion jobs, evaluation experiments, and query telemetry—eliminating cross-store inconsistency and distributed failure modes.
- **Clean extraction seams:** Domain modules (`ingestion`, `retrieval`, `generation`, `evaluation`, `observability`, `api`) communicate through typed interfaces rather than hidden global state.

### Port Isolation & Local Infrastructure (`docker-compose.yml`)
Host port `5432` is already occupied by an unrelated container on this machine, so Solomon PostgreSQL binds `5434:5432`. Alongside `postgres`, Compose defines `prometheus` (`9090`), `grafana` (`3000`), and `api` (`8000`) with healthchecks and persistent named volumes.

## 2. Configuration & Secret Hygiene (`backend/app/config.py`)

`Settings` uses Pydantic v2 `BaseSettings` with `case_sensitive=False` so both uppercase `HF_TOKEN` and lowercase `hf_token` (used in the local `.env`) load identically. Blank/whitespace-only token values normalize to `None` so non-LLM endpoints (health, papers, retrieval, telemetry, dashboards) start cleanly even without an LLM API key.

Validators enforce two invariants at startup:
1. `chunk_overlap < chunk_size` (prevents infinite sliding windows during chunking).
2. `pricing_json` parses into a JSON object (prevents silent runtime errors in cost calculation).

Additional runtime knobs control request hardening and tracing: `rate_limit_rpm` (default `60`), `request_timeout_s` (default `60.0`), `otel_exporter` (`"none"` or `"console"`), and `otel_service_name` (default `"solomon-api"`). `get_settings()` caches a single validated `Settings` instance via `lru_cache(maxsize=1)`.

## 3. PostgreSQL + `pgvector` Schema (`backend/app/db/models.py`, `0001_initial_schema.py`)

All schema changes are managed with async Alembic migrations using `postgresql+psycopg://` (`psycopg` v3 async pool).

### Tables & Relationships
| Table | Purpose | Key Constraints & Indexes |
| --- | --- | --- |
| `system_state` | Durable key-value runtime state (`corpus_version`) | PK `key`; atomic `INSERT ... ON CONFLICT DO UPDATE` bump prevents lost updates across concurrent ingestions. |
| `papers` | arXiv paper metadata, deduplication hash, ingestion lifecycle | Unique indexed `arxiv_id`; nullable unique `content_hash` (SHA-256); status check (`pending`, `processing`, `indexed`, `failed`). |
| `chunks` | Page/section-aware passages with 384-dim vectors and FTS column | FK `paper_id -> papers.id ON DELETE CASCADE`; unique `passage_id` (`{arxiv_id}:p{page}:c{idx}`); unique `(paper_id, chunk_index)`; `char_end >= char_start`; `page_number >= 1`; HNSW cosine index on `embedding`; GIN index on generated `tsv`. |
| `ingestion_jobs` | Async batch ingestion progress and error log | Status check (`pending`, `processing`, `completed`, `partial_failure`, `failed`). |
| `experiments` | Experiment config snapshots and aggregate metric bundles | Split check (`dev`, `test`); status check (`pending`, `running`, `completed`, `partial`, `failed`); nullable JSONB metric blobs distinguish unmeasured (`NULL`) from `0`. |
| `experiment_samples` | Per-sample outputs, citations, latency, token/cost records | FK `experiment_id -> experiments.id ON DELETE CASCADE`; unique `(experiment_id, sample_id)`; nullable generation/metric/cost fields preserve `NULL` on partial failures. |
| `query_telemetry` | Privacy-safe per-request latency, cache, cold-start, and token/cost observations | Indexed `request_id`, `retrieval_mode`, `created_at`; intentionally omits raw user query text and payloads. |

### Key Database Design Choices
- **Nullable `content_hash` with `UNIQUE`:** In PostgreSQL, standard `UNIQUE` allows multiple `NULL` values while enforcing uniqueness for every non-null SHA-256 hash. This lets failed download records exist before PDF bytes are retrieved while guaranteeing zero duplicate indexed PDFs.
- **Immutable 2-arg `to_tsvector('english', ...)` generated column:** PostgreSQL requires expressions in `GENERATED ALWAYS AS (...) STORED` columns to be `IMMUTABLE`. The 1-argument `to_tsvector(text)` is only `STABLE` (it depends on session `default_text_search_config`); passing `'english'` explicitly makes it `IMMUTABLE` so the stored `tsv` column and GIN index stay automatically synchronized with zero trigger boilerplate.
- **HNSW cosine index (`m=16, ef_construction=64`, `vector_cosine_ops`):** Chosen over IVFFlat because HNSW requires no separate training step, maintains high recall on incremental insertions, and works effectively even on small starter corpora (25–30 papers).
- **ORM `chunk_metadata` mapped to DB column `metadata`:** SQLAlchemy reserves `Base.metadata` for schema metadata, so mapping `mapped_column("metadata", JSONB)` preserves the exact SQL column name without colliding with SQLAlchemy internals.
- **Atomic `corpus_version` counter:** `CorpusStateRepository.bump_corpus_version()` executes a single PostgreSQL upsert (`INSERT ... ON CONFLICT (key) DO UPDATE SET int_value = system_state.int_value + 1 RETURNING int_value`) so concurrent ingestion tasks never lose an invalidation increment. Subsequent retrieval caching keys off this version.
- **`DatabaseManager` lifecycle:** Encapsulates the async engine (`pool_size=10`, `max_overflow=20`, `pool_pre_ping=True`), rolls back failed sessions automatically, exposes `check_connection()` for `/api/v1/ready` probes (returning `False` on `SQLAlchemyError` or `OSError` rather than crashing), and disposes pooled connections cleanly on shutdown.

## 4. Ingestion & Page/Section-Aware PDF Parsing (`backend/app/ingestion/`)

- **PDF Parsing (`pdf_parser.py`):** Uses PyMuPDF (`pymupdf`) page-by-page block extraction with strict `%PDF-` magic-header validation, encrypted-PDF rejection (`document.needs_pass`), and a 50 MB upload cap (`MAX_PDF_BYTES`). Whitespace-only spans are preserved before skipping font-size/bold statistics so words never concatenate across span boundaries. Headings are detected via font-size/bold heuristics and uppercase-leading numbered-section regexes (`1 Introduction`, `2.1 Architecture`), recording `page_number`, `section_title`, and page-relative `char_start`/`char_end` offsets. Known limits (multi-column math equations, complex tables) are intentionally documented rather than hidden behind heavy GPU layout models.
- **Deterministic Section-Aware Chunking (`chunker.py`):** Splits text recursively within page and section boundaries according to `chunk_size` and `chunk_overlap`, assigning deterministic `passage_id`s (`{arxiv_id}:p{page_number}:c{chunk_index}`) so evaluation ground truth remains stable across re-runs.
- **arXiv Client (`arxiv_client.py`):** Async `httpx` client querying the official `export.arxiv.org/api/query` Atom feed and `arxiv.org/pdf/{arxiv_id}.pdf` with `normalize_arxiv_id` path-traversal rejection, courtesy delay, exponential backoff retries, and PDF header/size validation.
- **Idempotent Atomic Pipeline (`pipeline.py`):** Deduplicates via SHA-256 `content_hash` and `arxiv_id`, checks `ArxivClient` availability before creating `IngestionJob` rows, executes CPU-bound `embed_texts` and dimension validation **before** opening the DB write transaction or deleting old chunks (preventing lock contention), commits paper + chunks + `corpus_version` bump atomically, and tracks partial batch failures with `retry_count` recovery.
- **HTTP Layer (`backend/app/api/v1/papers.py`):** Exposes paginated listing, paper detail with chunks, batch arXiv ingestion, job lookup, and streaming-bounded 50 MB PDF upload returning Starlette `HTTP_413_CONTENT_TOO_LARGE` / `HTTP_422_UNPROCESSABLE_CONTENT`.

## 5. 6-Mode Hybrid Retrieval Engine & Caching (`backend/app/retrieval/`)

All retrieval modes share a single `RetrievalConfig` dataclass (`config.py`) so ablations require zero code changes:

| Mode | Pipeline |
| --- | --- |
| `bm25` | Okapi BM25 (`rank-bm25`) over a `corpus_version`-synced immutable snapshot with single-pass tokenization, tiny-corpus IDF floor clamping, and metadata filtering. |
| `dense` | Local normalized 384-dim `BAAI/bge-small-en-v1.5` query embedding (with BGE query instruction) against PostgreSQL `pgvector` HNSW cosine search (`1.0 - distance`), skipping non-finite distances from zero-magnitude vectors. |
| `hybrid` | Min-max normalized linear combination (`alpha * dense_norm + (1 - alpha) * bm25_norm`) with duplicate `passage_id` merging. |
| `hybrid_rrf` | Reciprocal Rank Fusion ($\sum_i \frac{1}{k + \text{rank}_i}$, default $k=60$) over BM25 and dense ranked lists with deterministic tie-breaking. |
| `hybrid_rerank` | `hybrid_rrf` candidates rescored by in-process `cross-encoder/ms-marco-MiniLM-L-6-v2` (`RerankerProtocol`). |
| `optimized` | Deterministic `QueryOptimizer` extracting arXiv ID, `year_from`, and category filters plus expanding 12 academic acronyms (`RAG`, `LoRA`, `RRF`, `LLM`, `NLP`, `RLHF`, `DPO`, `MoE`, `ViT`, `PEFT`, `KV`, `CoT`) followed by `hybrid_rrf` + cross-encoder reranking (optional `use_llm_rewrite` hook remains off by default). |

### Concurrency, Offloading & Cache Safety
- **Non-blocking CPU execution:** Embedding, cross-encoder scoring, BM25 search, and full BM25 snapshot construction (tokenization + `BM25Okapi` build from immutable `_RawChunkRow` tuples) execute inside `asyncio.to_thread`.
- **Monotonic snapshot guard:** `BM25Retriever.ensure_synced` checks `>=` (never `==`) inside and outside its lock so stale version requests never downgrade or thrash an already-synced snapshot.
- **Bounded TTL/LRU caches (`cache.py`):** Thread-safe `TTLLRUCache[K, V]` caches query embeddings (keyed by model + normalized query) and retrieval results (keyed by `corpus_version` + normalized query + canonical config JSON). `clone_retrieval_result` isolates callers from mutating cached entries, and any ingestion bumping `system_state.corpus_version` invalidates stale retrieval results automatically.
- **Lazy singletons (`embedder.py`, `reranker.py`):** Neither Hugging Face model downloads weights during import or app construction; loading happens lazily on first inference behind thread locks.

## 6. Grounded Generation, Resilience & Claim-Level Citation Verification (`backend/app/generation/`)

- **Async OpenAI-Compatible Client (`llm_client.py`):** Speaks `/v1/chat/completions` over `httpx` (non-streaming and SSE streaming). Primary endpoint is Hugging Face Inference Router (`HF_TOKEN`/`hf_token`, validated lazily per request so non-LLM routes work without a key); optional local Ollama fallback activates only when explicitly configured. Retries transient `429`/`5xx`/transport failures with exponential backoff, distinguishes `ttft_ms` (first non-empty delta token) from total `generation_ms`, and redacts `api_key` values as `[REDACTED]` in truncated upstream error bodies.
- **Circuit Breaker (`circuit_breaker.py`):** Thread-safe `CLOSED` / `OPEN` / `HALF_OPEN` state machine with an injectable clock and single in-flight half-open probe guard. Non-retryable `4xx` responses release the probe in `finally:` without incrementing failure counts, preventing permanent `HALF_OPEN` deadlocks.
- **Service & Streaming Hygiene (`service.py`, `api/v1/query.py`):** `RAGGenerationService` short-circuits empty retrieval to `ABSTENTION_PHRASE` with zero LLM calls, wraps inner LLM streams in `contextlib.aclosing(...)`, records 9 pipeline latency stages, maps typed errors to HTTP `502` / `503` (with `Retry-After`) / `504`, closes pre-stream iterators on `BaseException`, and emits mid-stream SSE `error` events.
- **Citation Protocol & Claim Verifier (`prompts.py`, `citation_verifier.py`):** Context chunks are numbered `[C1]`, `[C2]`, ... with paper/arXiv ID, title, page, section, passage ID, and excerpt. `split_into_claims` handles scientific abbreviations (`et al.`, `e.g.`, `i.e.`, `Fig.`, `Sec.`), decimals, single-letter capitalized author initials, trailing markers, and all-caps claims while skipping markdown headers/horizontal rules. `ClaimVerifier` (wired in `create_app()` with the shared `CrossEncoderReranker` via `verify_async` / `asyncio.to_thread`, with lexical fallback when constructed standalone) separates valid markers from fabricated out-of-range markers (`[C99]`), guards non-finite logits, detects explicit and natural refusals, and computes nullable metrics (`citation_precision`, `citation_coverage`, `citation_recall`, `unsupported_claim_rate`, `abstention_accuracy`, `multi_hop_accuracy`). When `citation_recall` is unevaluated (`None`), `score_multi_hop_accuracy` returns `None` if coverage relies on multi-marker claims rather than fabricating `1.0`.

## 7. Observability, Independent Latency Percentiles, Cost Tracking & API Hardening (`backend/app/observability/`, `backend/app/main.py`)

- **OpenTelemetry Tracing (`telemetry.py`):** `configure_tracing` attaches an explicit `TracerProvider` and instruments FastAPI while excluding health/readiness/metrics probes. `record_stage_spans` and `start_stage_span` emit child spans (`query_embedding`, `bm25_retrieval`, `vector_retrieval`, `hybrid_fusion`, `cross_encoder_rerank`, `context_construction`, `llm_ttft`, `llm_generation`) carrying durations and mode/cache/cold-start metadata with zero query-text attributes. Default exporter is `"none"` so tests remain quiet; `"console"` enables stdout export.
- **Prometheus Metrics (`metrics.py`):** Each `MetricsRegistry` owns an isolated `CollectorRegistry` so multiple `create_app()` instances never collide on duplicate timeseries. Every label passes strict allowlists (`endpoint` normalized from route template, `method`, `status_class`, `retrieval_mode`, `cache_hit`, `cold_start`, `stage`, `operation`, `error_type`, `token_type`, `cost_type`) — never raw query text, paper IDs, or request IDs. `ColdStartTracker` tracks first-use warmup independently per component (`bm25`, `embedder`, `reranker`, `llm`), and `refresh_system_metrics()` samples `psutil` CPU percent, RSS memory, and host memory percent on scrape.
- **Independent Latency Percentiles (`TelemetryRecorder.summarize`):** Fetches raw `query_telemetry` rows within `window_hours` (optionally filtered by `cold_start`) and computes P50/P95/P99 independently via `numpy.percentile(..., method="linear")` (mathematically matching PostgreSQL `percentile_cont`) across `end_to_end_ms`, `ttft_ms`, `cold_start` vs `warm` subsets, and each observed stage key — never summing component percentiles. Missing metrics return `None` (`count=0`). `filter_executed_stage_latencies` prevents skipped stages (e.g. `rerank` on `bm25` or cache hits) from polluting histograms with synthetic `0.0`s.
- **Provider-Configured Cost Tracking (`cost.py`):** `CostCalculator` parses `Settings.pricing_json` validating finite non-negative rates. Default local CPU models (`Qwen/Qwen2.5-7B-Instruct`, `BAAI/bge-small-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L-6-v2`) are explicitly priced at `0.0` (`is_local_compute_only=True`). Unconfigured models or missing rates for non-zero usage return `None` across affected fields and totals (`pricing_configured=False`) rather than inventing prices.
- **Structured JSON Logging (`logging.py`):** `JSONLogFormatter` emits single-line JSON enriched with `request_id` (`request_id_var`) and active OpenTelemetry `trace_id`/`span_id`, excluding raw queries and request bodies.
- **Pure-ASGI Middleware & Health (`main.py`, `api/v1/health.py`, `api/v1/telemetry.py`):** Middleware wraps outermost-to-innermost as `ObservabilityMiddleware` (validated `X-Request-ID`, active requests, latency/error/timeout metrics, JSON access logs) -> `RateLimitMiddleware` (thread-safe sliding window respecting `rate_limit_rpm`, HTTP `429` + `Retry-After`, bounded client map, exempting `/health`, `/ready`, `/metrics`, `/api/v1/health`, `/api/v1/ready`) -> `RequestTimeoutMiddleware` (cancels slow handlers returning HTTP `504` only **before** `http.response.start`, preventing interruption of already-streaming SSE responses). `app = create_app()` initializes lazily with zero startup DB/model calls.
- **Prometheus & Grafana Provisioning (`infra/`):** `prometheus.yml` scrapes `api:8000/metrics` every `15s`; Grafana provisions `uid: prometheus` (`http://prometheus:9090`) and `solomon.json` querying the exact `solomon_*` series exported by `MetricsRegistry`.

## 8. Failure Modes & Mitigations
- **Database unavailable at startup or readiness check:** `check_connection()` catches driver and socket errors and reports `False`, allowing `/ready` and `/api/v1/ready` to return HTTP `503` while `/health` and `/api/v1/health` remain `200`.
- **Duplicate/concurrent ingestion:** `UNIQUE(arxiv_id)`, `UNIQUE(content_hash)`, `UNIQUE(passage_id)`, and `UNIQUE(paper_id, chunk_index)` enforce idempotency at the database layer; pre-transaction embedding avoids holding write locks during CPU inference.
- **Partial paper deletion:** `ON DELETE CASCADE` on `chunks.paper_id` and `experiment_samples.experiment_id` prevents orphaned passages or sample rows.
- **Corrupt, encrypted, or oversized PDFs:** Magic-header `%PDF-`, `needs_pass`, and streaming 50 MB caps reject invalid uploads with HTTP `413`/`422` before any DB write.
- **Event-loop blocking or snapshot downgrade:** CPU-bound embedding, reranking, BM25 tokenization/index builds, and cross-encoder claim verification run via `asyncio.to_thread`; monotonic `>=` version checks stop stale requests from rolling back BM25 snapshots.
- **Non-finite scores:** `DenseRetriever` skips `NaN`/`Inf` cosine distances and `ClaimVerifier` maps non-finite logits to `(None, False)`.
- **Upstream LLM outage, 4xx probe deadlock, or secret leakage:** Exponential backoff retries transient failures, `CircuitBreaker` isolates outages and releases `HALF_OPEN` probes on `4xx`, `aclosing` prevents leaked SSE streams, and `_truncate_error_body` redacts bearer tokens.
- **Cardinality explosion or query-text leakage:** `QueryTelemetry` omits raw queries, OpenTelemetry spans exclude query strings, logs omit bodies/query parameters, and Prometheus labels pass strict allowlists.
- **Telemetry DB outage:** `TelemetryContext.record_event` logs `telemetry_write_failed` without breaking user retrieval/query responses.
- **Conflating missing data with zero:** Optional metric, token, latency (`ttft_ms`), percentile, rate, and cost fields stay nullable (`None` / SQL `NULL` / `N/A`), never `0.0`.
- **Summed component percentiles distortion:** `TelemetryRecorder.summarize()` computes P50/P95/P99 independently on raw end-to-end and stage samples so negatively correlated stages never inflate reported tail latency.
- **Lost cache invalidations:** Atomic upsert on `system_state.corpus_version` eliminates read-modify-write races.
