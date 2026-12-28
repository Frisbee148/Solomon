# Solomon Production RAG Platform Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build Solomon, a production-grade, measurable, evaluation-driven arXiv Research Intelligence Platform with 6-mode hybrid retrieval, claim-level citation verification, RAGAS evaluation, OpenTelemetry/Prometheus observability, Locust load testing, and a live React/Vite evaluation dashboard.

**Architecture:** Single modular async FastAPI backend backed by PostgreSQL 16 + `pgvector` (Docker port `5434`), local CPU `BAAI/bge-small-en-v1.5` embeddings and `cross-encoder/ms-marco-MiniLM-L-6-v2` reranker, OpenAI-compatible async LLM client (Hugging Face Router via `hf_token` with optional local Ollama fallback), and a React/Vite/Recharts SPA served by FastAPI.

**Tech Stack:** Python 3.12 (`uv`), FastAPI, SQLAlchemy 2 (async `psycopg`), Alembic, PostgreSQL 16 + `pgvector`, PyMuPDF (`fitz`), `sentence-transformers`, `rank-bm25`, `httpx`, `ragas`, OpenTelemetry, `prometheus-client`, `psutil`, Locust, React 19 + TypeScript + Vite + Tailwind CSS + Recharts, pytest, Vitest, Docker Compose.

**Spec:** [docs/superpowers/specs/2026-12-28-solomon-rag-platform-design.md](file:///home/casp1an/Code/Solomon/docs/superpowers/specs/2026-12-28-solomon-rag-platform-design.md)

## Global Constraints

- **Zero comments in authored source code:** No inline comments, block comments, or comment headers in any `.py`, `.ts`, `.tsx`, `.js`, `.css`, `.yml`, `.yaml`, `.sql`, or `Dockerfile` authored for Solomon.
- **Root-cause fixes only:** Never apply band-aid patches or hardcoded fallbacks; fix underlying causes cleanly.
- **No fabricated metrics:** Every reported metric and dashboard chart comes from real persisted runs; unmeasured/failed metrics stay `null` (`N/A`), never `0`.
- **Secret and artifact hygiene:** `.env`, `arXivRAG-main.zip`, and `data/papers/` must remain gitignored and untracked; `Settings` accepts both `HF_TOKEN` and `hf_token` case-insensitively.
- **Continuous governance & git tracking:** After every task, commit a small cohesive change, update `FILE_ROLES.md` and `docs/CHANGE_MEMORY.md`, update `docs/ROADMAP.md` progress, and push to `origin main`.
- **Janitor Subagent Gate:** Dispatch a dedicated Janitor subagent after Tasks 3, 6, 9, and 12 to strip dead code/unused imports/stray comments, verify `FILE_ROLES.md` matches `git ls-files`, and fix any hygiene issues at root cause.
- **Port isolation:** Solomon PostgreSQL binds to host port `5434` (avoiding host port `5432`).

## Review Focus

1. **Case-insensitive `hf_token` loading & missing-key startup:** Local `.env` defines lowercase `hf_token=`; `Settings` must load it cleanly without crashing non-LLM endpoints when empty (pinned in Tasks 1 & 4).
2. **Corrupt PDF bytes & duplicate re-ingestion rollback:** Invalid file bytes must reject with HTTP 422 before DB writes, and re-ingesting an existing `arxiv_id` or identical SHA-256 must be idempotent with zero duplicate chunks (pinned in Task 2).
3. **Out-of-range citation markers & unsupported claims:** If the LLM emits `[C99]` or cites a passage unrelated to the claim, `ClaimVerifier` must flag it as unsupported rather than crashing or inflating precision (pinned in Task 5).
4. **Independent percentile accuracy & `null` vs `0` fidelity under RAGAS failure:** End-to-end P50/P95/P99 must be computed from raw end-to-end observations (never summed from stage percentiles), and upstream RAGAS failure must persist `null` rendered as `N/A` in the dashboard (pinned in Tasks 6, 8 & 9).
5. **Corpus-version cache invalidation & DB-down readiness:** Ingesting a new paper must bump `corpus_version` so cached retrieval results invalidate immediately, and an unreachable DB must cause `/ready` to return HTTP 503 while `/health` remains 200 (pinned in Tasks 3 & 6).

---

## File Structure Map

- **Governance & Docs:** `.gitignore`, `FILE_ROLES.md`, `docs/ROADMAP.md`, `docs/CHANGE_MEMORY.md`, `docs/PROJECT_DEEP_DIVE.md`, `docs/BENCHMARKS.md`, `docs/RESUME_AND_INTERVIEW.md`.
- **Config & Infra:** `pyproject.toml`, `.env.example`, `Dockerfile`, `docker-compose.yml`, `infra/prometheus/prometheus.yml`, `infra/grafana/provisioning/datasources/prometheus.yml`, `infra/grafana/provisioning/dashboards/solomon.json`.
- **Backend Core (`backend/app/`):** `config.py`, `main.py`, `db/{session,models,repositories}.py`, `schemas/{papers,retrieval,query,evaluation,telemetry}.py`, `ingestion/{pdf_parser,chunker,arxiv_client,pipeline}.py`, `retrieval/{config,embedder,bm25,dense,fusion,reranker,query_optimizer,cache,orchestrator}.py`, `generation/{circuit_breaker,llm_client,prompts,citation_verifier,service}.py`, `evaluation/{retrieval_metrics,dataset,ragas_eval,experiment_runner}.py`, `observability/{logging,telemetry,metrics,cost}.py`, `api/v1/{router,papers,retrieve,query,experiments,dashboard,telemetry,health}.py`.
- **Migrations & Scripts:** `backend/alembic/env.py`, `backend/alembic/versions/0001_initial_schema.py`, `backend/scripts/{ingest_corpus,build_eval_dataset,run_experiments}.py`.
- **Frontend (`frontend/`):** `package.json`, `vite.config.ts`, `tsconfig.json`, `index.html`, `src/{main.tsx,App.tsx,api/client.ts,types/api.ts}`, `src/components/{MetricValue,ResearchChat,OverviewSection,RetrievalSection,GenerationSection,SystemSection,CostSection,ComparisonSection}.tsx`, `src/__tests__/{MetricValue.test.tsx,Dashboard.test.tsx}`.
- **Load Tests & Data:** `loadtests/{locustfile.py,run_loadtest.py}`, `data/eval/v1/{manifest.json,dev.jsonl,test.jsonl}`.

---

### Task 1: Project Scaffold, Governance Docs, Config, Docker Compose & PostgreSQL/pgvector Schema

**Files:**
- Create: `.gitignore`, `.env.example`, `pyproject.toml`, `Dockerfile`, `docker-compose.yml`
- Create: `FILE_ROLES.md`, `docs/ROADMAP.md`, `docs/CHANGE_MEMORY.md`, `docs/PROJECT_DEEP_DIVE.md`
- Create: `backend/app/__init__.py`, `backend/app/config.py`, `backend/app/db/__init__.py`, `backend/app/db/session.py`, `backend/app/db/models.py`, `backend/app/db/repositories.py`
- Create: `backend/alembic.ini`, `backend/alembic/env.py`, `backend/alembic/versions/0001_initial_schema.py`
- Test: `backend/tests/conftest.py`, `backend/tests/test_config_and_db.py`

**Interfaces:**
- Produces:
  - `Settings(BaseSettings)` in `backend/app/config.py` (`database_url`, `hf_token`, `llm_base_url`, `llm_model`, `ollama_base_url`, `embedding_model`, `embedding_dim=384`, `reranker_model`, `chunk_size=512`, `chunk_overlap=64`, `rate_limit_rpm`, `pricing_json`)
  - `get_settings() -> Settings`
  - `DatabaseManager(database_url: str)` (`async_session() -> AsyncIterator[AsyncSession]`, `check_connection() -> bool`, `close() -> None`)
  - ORM models: `Base`, `SystemState`, `Paper`, `Chunk`, `IngestionJob`, `Experiment`, `ExperimentSample`, `QueryTelemetry`
  - `CorpusStateRepository(session)` (`get_corpus_version() -> int`, `bump_corpus_version() -> int`)

- [ ] **Step 1: Create `.gitignore`, `pyproject.toml`, `.env.example`, `docker-compose.yml`, `Dockerfile`, and governance docs**
  Ensure `.gitignore` excludes `.env`, `arXivRAG-main.zip`, `data/papers/`, `.venv/`, `frontend/node_modules/`, `frontend/dist/`, `__pycache__/`, `.pytest_cache/`. Provision Python 3.12 virtualenv via `uv venv --python 3.12 && uv sync`. Start PostgreSQL `pgvector/pgvector:pg16` via `docker compose up -d postgres` on host port `5434`.

- [ ] **Step 2: Write the failing tests in `backend/tests/test_config_and_db.py`**
  ```python
  def test_settings_loads_lowercase_hf_token(tmp_path):
      env_file = tmp_path / ".env"
      env_file.write_text("hf_token=hf_test_secret_123\n")
      settings = Settings(_env_file=env_file)
      assert settings.hf_token == "hf_test_secret_123"
      assert settings.embedding_dim == 384

  async def test_db_migration_and_cascade_and_corpus_version(db_session):
      repo = CorpusStateRepository(db_session)
      v0 = await repo.get_corpus_version()
      v1 = await repo.bump_corpus_version()
      assert v1 == v0 + 1
  ```

- [ ] **Step 3: Run tests to verify failure**
  Run: `uv run pytest backend/tests/test_config_and_db.py -v`
  Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 4: Implement `config.py`, `db/session.py`, `db/models.py`, `db/repositories.py`, and Alembic `0001_initial_schema.py`**
  Include `pgvector` extension creation, HNSW cosine index on `chunks.embedding`, GIN index on generated `tsvector` column `chunks.tsv`, and unique constraints on `papers.arxiv_id` and `chunks.passage_id`. Run `alembic upgrade head` against Docker PostgreSQL (`5434`).

- [ ] **Step 5: Run tests to verify pass**
  Run: `uv run pytest backend/tests/test_config_and_db.py -v`
  Expected: PASS.

- [ ] **Step 6: Update `FILE_ROLES.md`, `docs/CHANGE_MEMORY.md`, `docs/ROADMAP.md`, commit, and push**
  ```bash
  git add .gitignore .env.example pyproject.toml Dockerfile docker-compose.yml FILE_ROLES.md docs/ backend/
  git commit -m "feat: scaffold config, docker postgres pgvector schema, and governance docs"
  git push origin main
  ```

---

### Task 2: Page/Section-Aware PyMuPDF Parser, Chunker & Idempotent Async arXiv Ingestion

**Files:**
- Create: `backend/app/ingestion/__init__.py`, `backend/app/ingestion/pdf_parser.py`, `backend/app/ingestion/chunker.py`, `backend/app/ingestion/arxiv_client.py`, `backend/app/ingestion/pipeline.py`
- Create: `backend/app/schemas/__init__.py`, `backend/app/schemas/papers.py`, `backend/app/api/__init__.py`, `backend/app/api/v1/__init__.py`, `backend/app/api/v1/papers.py`
- Test: `backend/tests/test_ingestion.py`

**Interfaces:**
- Consumes: `Paper`, `Chunk`, `IngestionJob`, `CorpusStateRepository` (Task 1); `Embedder` protocol (`embed_texts(texts: list[str]) -> list[list[float]]`)
- Produces:
  - `ParsedPage(page_number: int, sections: list[ParsedSection])` and `ParsedSection(title: str, text: str, char_start: int, char_end: int)`
  - `PDFParser.parse_bytes(pdf_bytes: bytes) -> list[ParsedPage]` (raises `InvalidPDFError` if magic bytes != `%PDF-` or PyMuPDF cannot open)
  - `SectionAwareChunker(chunk_size: int = 512, chunk_overlap: int = 64).chunk_pages(arxiv_id: str, pages: list[ParsedPage]) -> list[ChunkDraft]` (deterministic `passage_id = f"{arxiv_id}:p{page_number}:c{chunk_index}"`)
  - `ArxivClient.fetch_metadata(arxiv_ids: list[str]) -> list[ArxivPaperMeta]` and `download_pdf(arxiv_id: str) -> bytes` using `https://export.arxiv.org/api/query` with exponential backoff
  - `IngestionPipeline.ingest_pdf_bytes(...) -> Paper` and `ingest_arxiv_ids(arxiv_ids: list[str]) -> IngestionJob`
  - FastAPI router `/api/v1/papers` (`GET /`, `GET /{arxiv_id}`, `POST /ingest/arxiv`, `POST /ingest/upload`, `GET /jobs/{job_id}`) with pagination and strict upload validation

- [ ] **Step 1: Write failing tests in `backend/tests/test_ingestion.py`**
  Pin: valid generated multi-page PyMuPDF document extracts exact `page_number`, detected section titles (`Abstract`, `1 Introduction`, `2 Method`), and deterministic `passage_id`; corrupt non-PDF bytes raise `InvalidPDFError` and HTTP 422; re-ingesting identical `arxiv_id` or content hash returns existing paper without duplicating chunks; failed ingestion increments `retry_count` and recovers on retry; corpus version bumps on successful index.

- [ ] **Step 2: Run test to verify failure**
  Run: `uv run pytest backend/tests/test_ingestion.py -v`
  Expected: FAIL.

- [ ] **Step 3: Implement parser, chunker, arXiv client, async pipeline, and `/api/v1/papers` router**
  Keep zero source comments; enforce `%PDF-` magic header and 50 MB upload cap; use single DB transaction per paper so partial chunk writes never occur on failure.

- [ ] **Step 4: Run tests to verify pass**
  Run: `uv run pytest backend/tests/test_ingestion.py -v`
  Expected: PASS.

- [ ] **Step 5: Update governance docs, commit, and push**
  ```bash
  git add backend/ FILE_ROLES.md docs/CHANGE_MEMORY.md docs/ROADMAP.md
  git commit -m "feat: add page-section PyMuPDF parser, chunker, and idempotent arXiv ingestion"
  git push origin main
  ```

---

### Task 3: Local Embedder/Reranker, Bounded Cache & 6-Mode Hybrid Retrieval Engine

**Files:**
- Create: `backend/app/retrieval/__init__.py`, `backend/app/retrieval/config.py`, `backend/app/retrieval/embedder.py`, `backend/app/retrieval/bm25.py`, `backend/app/retrieval/dense.py`, `backend/app/retrieval/fusion.py`, `backend/app/retrieval/reranker.py`, `backend/app/retrieval/query_optimizer.py`, `backend/app/retrieval/cache.py`, `backend/app/retrieval/orchestrator.py`
- Create: `backend/app/schemas/retrieval.py`, `backend/app/api/v1/retrieve.py`
- Test: `backend/tests/test_retrieval.py`

**Interfaces:**
- Consumes: `Chunk`, `Paper`, `CorpusStateRepository` (Task 1)
- Produces:
  - `RetrievalMode(str, Enum)`: `BM25`, `DENSE`, `HYBRID`, `HYBRID_RRF`, `HYBRID_RERANK`, `OPTIMIZED`
  - `RetrievalConfig(mode: RetrievalMode, top_k: int = 10, candidate_k: int = 50, rrf_k: int = 60, alpha: float = 0.5, use_reranker: bool = True, use_metadata_filter: bool = False, use_query_expansion: bool = False, use_llm_rewrite: bool = False, category_filter: list[str] | None = None, year_from: int | None = None, arxiv_id_filter: list[str] | None = None)`
  - `RetrievedChunk(passage_id, paper_id, arxiv_id, title, page_number, section_title, text, score, rank, metadata)`
  - `RetrievalResult(chunks: list[RetrievedChunk], stage_latencies_ms: dict[str, float], cache_hit: bool, applied_filters: dict, rewritten_query: str)`
  - `RetrievalOrchestrator.retrieve(query: str, config: RetrievalConfig) -> RetrievalResult`
  - FastAPI router `/api/v1/retrieve` (`POST /`)

- [ ] **Step 1: Write failing tests in `backend/tests/test_retrieval.py`**
  Pin: all 6 `RetrievalMode` values return ranked `RetrievedChunk`s without code changes; `hybrid_rrf` exact RRF formula `1/(60+rank)` matches hand calculation; empty corpus and non-matching filters return `[]` without error; duplicate passage IDs across dense+BM25 are merged without duplication; missing paper metadata degrades safely; query embedding & retrieval caches hit on repeat query and immediately miss after `bump_corpus_version()`; deterministic `QueryOptimizer` extracts `arxiv_id`/`year` filters and expands domain acronyms (`RAG`, `LoRA`, `RRF`).

- [ ] **Step 2: Run test to verify failure**
  Run: `uv run pytest backend/tests/test_retrieval.py -v`
  Expected: FAIL.

- [ ] **Step 3: Implement embedder, BM25, pgvector dense retriever, linear & RRF fusion, cross-encoder reranker, deterministic query optimizer, version-keyed TTL/LRU cache, orchestrator, and `/api/v1/retrieve`**
  Run CPU model inference inside `asyncio.to_thread` so FastAPI's event loop stays non-blocking under concurrent load.

- [ ] **Step 4: Run tests to verify pass**
  Run: `uv run pytest backend/tests/test_retrieval.py -v`
  Expected: PASS.

- [ ] **Step 5: Update governance docs, commit, and push**
  ```bash
  git add backend/ FILE_ROLES.md docs/CHANGE_MEMORY.md docs/ROADMAP.md
  git commit -m "feat: add 6-mode hybrid retrieval engine with RRF, cross-encoder, and versioned cache"
  git push origin main
  ```

- [ ] **Step 6: [Janitor Subagent Gate #1]**
  Dispatch Janitor subagent to audit Tasks 1–3: check for dead code, unused imports, stray comments across all tracked files, `.env`/zip hygiene, and `FILE_ROLES.md` accuracy. Fix any findings, re-run `uv run pytest`, commit, and push.

---

### Task 4: OpenAI-Compatible Async LLM Client (HF Router + Ollama), Streaming TTFT, Retry & Circuit Breaker

**Files:**
- Create: `backend/app/generation/__init__.py`, `backend/app/generation/circuit_breaker.py`, `backend/app/generation/llm_client.py`, `backend/app/generation/prompts.py`, `backend/app/generation/service.py`
- Create: `backend/app/schemas/query.py`, `backend/app/api/v1/query.py`
- Test: `backend/tests/test_generation.py`

**Interfaces:**
- Consumes: `Settings` (Task 1), `RetrievalOrchestrator`, `RetrievalConfig`, `RetrievalResult` (Task 3)
- Produces:
  - `CircuitBreaker(failure_threshold: int = 5, recovery_timeout_s: float = 30.0)`
  - `LLMResponse(text: str, input_tokens: int, output_tokens: int, ttft_ms: float | None, generation_ms: float, model: str, provider: str)`
  - `OpenAICompatLLMClient.complete(messages, max_tokens, temperature, timeout_s) -> LLMResponse` and `stream(messages, ...) -> AsyncIterator[StreamEvent]`
  - `RAGGenerationService.answer(query: str, config: RetrievalConfig, stream: bool = False)` (returns grounded answer, structured citations, abstention flag, stage latencies, token counts)
  - FastAPI router `/api/v1/query` (`POST /` JSON + `POST /stream` SSE)

- [ ] **Step 1: Write failing tests in `backend/tests/test_generation.py`**
  Pin: SSE streaming records distinct `ttft_ms < generation_ms`; `429`/`503` retries with exponential backoff; exceeding `failure_threshold` opens `CircuitBreaker` and returns clean degraded error without hanging; timeout raises typed `LLMTimeoutError` mapped to HTTP 504; empty retrieval chunks trigger immediate abstention (`abstained=True`, zero fabricated citations, zero unnecessary LLM call); missing `hf_token` returns clear configuration error instead of crashing app startup.

- [ ] **Step 2: Run test to verify failure**
  Run: `uv run pytest backend/tests/test_generation.py -v`
  Expected: FAIL.

- [ ] **Step 3: Implement circuit breaker, async `httpx` OpenAI-compatible client (with optional Ollama fallback), grounded citation prompt with abstention instructions, RAG service, and `/api/v1/query` router**

- [ ] **Step 4: Run tests to verify pass**
  Run: `uv run pytest backend/tests/test_generation.py -v`
  Expected: PASS.

- [ ] **Step 5: Update governance docs, commit, and push**
  ```bash
  git add backend/ FILE_ROLES.md docs/CHANGE_MEMORY.md docs/ROADMAP.md
  git commit -m "feat: add async OpenAI-compatible LLM client, circuit breaker, streaming TTFT, and RAG query API"
  git push origin main
  ```

---

### Task 5: Claim-Level Citation Verifier & Research-Specific Generation Metrics

**Files:**
- Create: `backend/app/generation/citation_verifier.py`
- Modify: `backend/app/generation/service.py`, `backend/app/schemas/query.py`
- Test: `backend/tests/test_citations.py`

**Interfaces:**
- Consumes: `RetrievedChunk` (Task 3), `CrossEncoderReranker` (Task 3)
- Produces:
  - `CitationRecord(marker: str, paper_id: str, arxiv_id: str, title: str, page_number: int, section_title: str, passage_id: str, excerpt: str)`
  - `ClaimVerification(claim_text: str, cited_markers: list[str], supported: bool, entailment_score: float | None, invalid_markers: list[str])`
  - `CitationVerificationReport(claims: list[ClaimVerification], citations: list[CitationRecord], citation_precision: float | None, citation_coverage: float | None, citation_recall: float | None, unsupported_claim_rate: float | None, abstained: bool)`
  - `ClaimVerifier.verify(answer_text: str, chunks: list[RetrievedChunk], expected_paper_ids: list[str] | None = None, is_unanswerable: bool = False) -> CitationVerificationReport`

- [ ] **Step 1: Write failing tests in `backend/tests/test_citations.py`**
  Pin: supported cited claim yields `citation_precision == 1.0`, `citation_coverage == 1.0`, `unsupported_claim_rate == 0.0`; uncited factual claim drops `citation_coverage` and raises `unsupported_claim_rate`; out-of-range marker `[C99]` is recorded in `invalid_markers` and marked unsupported without throwing; citing an unrelated passage fails entailment check; explicit abstention sets `abstained=True` and scores `abstention_accuracy` properly on answerable vs unanswerable queries; multi-hop verification checks whether citations span all required papers.

- [ ] **Step 2: Run test to verify failure**
  Run: `uv run pytest backend/tests/test_citations.py -v`
  Expected: FAIL.

- [ ] **Step 3: Implement `ClaimVerifier` and wire structured citations + claim verification report into `RAGGenerationService` and `/api/v1/query` response**

- [ ] **Step 4: Run tests to verify pass**
  Run: `uv run pytest backend/tests/test_citations.py -v`
  Expected: PASS.

- [ ] **Step 5: Update governance docs, commit, and push**
  ```bash
  git add backend/ FILE_ROLES.md docs/CHANGE_MEMORY.md docs/ROADMAP.md
  git commit -m "feat: add claim-level citation verifier and research grounding metrics"
  git push origin main
  ```

---

### Task 6: Observability Stack — OpenTelemetry, Prometheus, Independent Latency Percentiles, Cost Tracking & App Wiring

**Files:**
- Create: `backend/app/observability/__init__.py`, `backend/app/observability/logging.py`, `backend/app/observability/telemetry.py`, `backend/app/observability/metrics.py`, `backend/app/observability/cost.py`
- Create: `backend/app/schemas/telemetry.py`, `backend/app/api/v1/router.py`, `backend/app/api/v1/telemetry.py`, `backend/app/api/v1/health.py`, `backend/app/main.py`
- Create: `infra/prometheus/prometheus.yml`, `infra/grafana/provisioning/datasources/prometheus.yml`, `infra/grafana/provisioning/dashboards/provider.yml`, `infra/grafana/provisioning/dashboards/solomon.json`
- Test: `backend/tests/test_observability.py`

**Interfaces:**
- Consumes: `Settings`, `QueryTelemetry`, `DatabaseManager` (Task 1); v1 routers (Tasks 2–5)
- Produces:
  - `CostCalculator(pricing_table: dict).estimate(model, input_tokens, output_tokens, embedding_tokens, rerank_calls) -> CostBreakdown`
  - `TelemetryRecorder.record_query(...) -> QueryTelemetry` and `summarize(window_hours: int, cold_start: bool | None) -> TelemetrySummary` (computes true P50/P95/P99 independently on end-to-end and each pipeline stage using `numpy.percentile` / Postgres `percentile_cont`, never summing stage percentiles)
  - `create_app(settings: Settings | None = None) -> FastAPI` with structured JSON logs, OpenTelemetry tracer, sliding-window rate limiter, request timeout middleware, `/metrics`, `/health`, `/ready`, and `/api/v1/telemetry/summary`

- [ ] **Step 1: Write failing tests in `backend/tests/test_observability.py`**
  Pin: synthetic telemetry observations where `P95(stage_a) + P95(stage_b) != P95(end_to_end)` verify `summarize()` reports exact independent end-to-end P50/P95/P99; cold-start and warm requests are segmented cleanly; `/metrics` exports valid Prometheus text with strictly low-cardinality labels and zero query-string leakage; `CostCalculator` computes exact cost per query and cost per 1,000 queries from pricing table (and `0.0` explicitly for local models); `/ready` returns 200 when DB is reachable and 503 when DB check fails while `/health` returns 200; rate limiter returns 429 when burst exceeded.

- [ ] **Step 2: Run test to verify failure**
  Run: `uv run pytest backend/tests/test_observability.py -v`
  Expected: FAIL.

- [ ] **Step 3: Implement observability modules, cost calculator, FastAPI app factory `main.py`, health/telemetry routers, and Prometheus/Grafana provisioning**

- [ ] **Step 4: Run tests to verify pass**
  Run: `uv run pytest backend/tests/test_observability.py -v`
  Expected: PASS.

- [ ] **Step 5: Update governance docs & `docs/PROJECT_DEEP_DIVE.md`, commit, and push**
  ```bash
  git add backend/ infra/ FILE_ROLES.md docs/CHANGE_MEMORY.md docs/ROADMAP.md docs/PROJECT_DEEP_DIVE.md
  git commit -m "feat: add OpenTelemetry, Prometheus metrics, independent latency percentiles, cost tracking, and FastAPI app wiring"
  git push origin main
  ```

- [ ] **Step 6: [Janitor Subagent Gate #2]**
  Dispatch Janitor subagent to audit Tasks 1–6: verify zero comments, remove dead code/unused imports, check `FILE_ROLES.md` sync, verify full pytest suite passes, commit and push.

---

### Task 7: Retrieval Evaluation Metrics & Versioned 240-Question Dataset Tooling

**Files:**
- Create: `backend/app/evaluation/__init__.py`, `backend/app/evaluation/retrieval_metrics.py`, `backend/app/evaluation/dataset.py`
- Create: `backend/scripts/__init__.py`, `backend/scripts/ingest_corpus.py`, `backend/scripts/build_eval_dataset.py`
- Test: `backend/tests/test_retrieval_metrics.py`

**Interfaces:**
- Consumes: `Paper`, `Chunk` (Task 1), `IngestionPipeline` (Task 2)
- Produces:
  - `RetrievalMetricSuite.evaluate_query(retrieved_ids: list[str], relevant_ids: set[str], ks: tuple[int, ...] = (5, 10, 20, 50)) -> dict[str, float]`
  - `RetrievalMetricSuite.aggregate(per_query: list[dict[str, float]]) -> dict[str, float]` (`precision@k`, `recall@k`, `hit_rate@k`, `mrr@k`, `ndcg@k`, `map@k`)
  - `EvalCategory(str, Enum)` (all 11 required categories)
  - `LabelStatus(str, Enum)` (`CURATED_VERIFIED`, `UNVERIFIED_GENERATED`, `HUMAN_VERIFIED`)
  - `EvalSample(sample_id, question, expected_answer, relevant_paper_ids, relevant_passage_ids, relevant_pages, category, split, label_status, dataset_version)`
  - `EvalDatasetLoader.load(version: str, split: str) -> list[EvalSample]` (strictly validates JSONL and raises `MalformedEvalSampleError` on invalid schema/missing fields)

- [ ] **Step 1: Write failing tests in `backend/tests/test_retrieval_metrics.py`**
  Pin: hand-verified reference ranking `[d1, d2, d3, d4, d5]` with `relevant = {d2, d5}` produces exact `Precision@5 == 0.4`, `Recall@5 == 1.0`, `HitRate@5 == 1.0`, `MRR@5 == 0.5`, `MAP@5 == (0.5 + 0.4) / 2 == 0.45`, and exact `nDCG@5`; empty retrieved list returns `0.0` for all metrics; empty relevant set is excluded from recall/MRR/MAP/nDCG denominators cleanly (not NaN/ZeroDivisionError); duplicate passage IDs in retrieved list are deduplicated preserving first rank; malformed JSONL sample raises `MalformedEvalSampleError`; `dev` and `test` splits have zero overlapping `sample_id`s or questions.

- [ ] **Step 2: Run test to verify failure**
  Run: `uv run pytest backend/tests/test_retrieval_metrics.py -v`
  Expected: FAIL.

- [ ] **Step 3: Implement `retrieval_metrics.py`, `dataset.py`, and corpus/dataset CLI scripts (`ingest_corpus.py`, `build_eval_dataset.py`)**

- [ ] **Step 4: Run tests to verify pass**
  Run: `uv run pytest backend/tests/test_retrieval_metrics.py -v`
  Expected: PASS.

- [ ] **Step 5: Update governance docs, commit, and push**
  ```bash
  git add backend/ FILE_ROLES.md docs/CHANGE_MEMORY.md docs/ROADMAP.md
  git commit -m "feat: add IR evaluation metrics suite and versioned dataset tooling"
  git push origin main
  ```

---

### Task 8: RAGAS Integration, Decoupled Checkpointed Experiment Runner & Dashboard Aggregation API

**Files:**
- Create: `backend/app/evaluation/ragas_eval.py`, `backend/app/evaluation/experiment_runner.py`
- Create: `backend/app/schemas/evaluation.py`, `backend/app/api/v1/experiments.py`, `backend/app/api/v1/dashboard.py`
- Create: `backend/scripts/run_experiments.py`
- Modify: `backend/app/api/v1/router.py`
- Test: `backend/tests/test_experiments_and_dashboard.py`

**Interfaces:**
- Consumes: `Experiment`, `ExperimentSample`, `QueryTelemetry` (Task 1), `RetrievalOrchestrator` (Task 3), `RAGGenerationService` (Task 4), `ClaimVerifier` (Task 5), `TelemetryRecorder`, `CostCalculator` (Task 6), `RetrievalMetricSuite`, `EvalDatasetLoader` (Task 7)
- Produces:
  - `RagasEvaluator.evaluate_samples(samples) -> RagasResult` (`faithfulness`, `answer_relevancy`, `answer_correctness`, `context_precision`, `context_recall` — all `float | None`, strictly `None` on upstream failure)
  - `ExperimentRunner.run(spec: ExperimentSpec) -> Experiment` (4 checkpointed stages persisted per sample in PostgreSQL; resumes cleanly if interrupted)
  - `compare_experiments(exp_a: Experiment, exp_b: Experiment) -> ExperimentComparison` (absolute & relative deltas per metric; preserves `None` when either side is unmeasured)
  - FastAPI routers `/api/v1/experiments` (`GET /`, `GET /{id}`, `POST /run`, `GET /compare?a=&b=`) and `/api/v1/dashboard/summary` (real aggregated Overview, Retrieval, Generation, System, Cost, and Experiment list with explicit `null` for missing measurements)

- [ ] **Step 1: Write failing tests in `backend/tests/test_experiments_and_dashboard.py`**
  Pin: running an experiment persists `Experiment` + `ExperimentSample` rows with full `config_json` metadata; resuming an interrupted experiment skips already-completed samples without duplicating rows; when RAGAS throws an upstream quota error, RAGAS fields store `None` (never `0.0`) while deterministic citation metrics remain populated; `GET /api/v1/experiments/compare` computes exact absolute and relative improvements and returns `None` delta for unmeasured fields; `GET /api/v1/dashboard/summary` returns real DB counts and distinguishes `None` from `0.0`; concurrent `asyncio.gather` API requests succeed cleanly.

- [ ] **Step 2: Run test to verify failure**
  Run: `uv run pytest backend/tests/test_experiments_and_dashboard.py -v`
  Expected: FAIL.

- [ ] **Step 3: Implement `ragas_eval.py`, `experiment_runner.py`, schemas, `/api/v1/experiments`, `/api/v1/dashboard`, and `run_experiments.py`**

- [ ] **Step 4: Run tests to verify pass**
  Run: `uv run pytest backend/tests/test_experiments_and_dashboard.py -v`
  Expected: PASS.

- [ ] **Step 5: Update governance docs, commit, and push**
  ```bash
  git add backend/ FILE_ROLES.md docs/CHANGE_MEMORY.md docs/ROADMAP.md
  git commit -m "feat: add RAGAS evaluator, checkpointed experiment runner, and dashboard aggregation APIs"
  git push origin main
  ```

---

### Task 9: React/Vite Research Q&A & 6-Section Evaluation Dashboard (`frontend/`)

**Files:**
- Create: `frontend/package.json`, `frontend/vite.config.ts`, `frontend/tsconfig.json`, `frontend/index.html`, `frontend/postcss.config.js`, `frontend/tailwind.config.js`
- Create: `frontend/src/main.tsx`, `frontend/src/index.css`, `frontend/src/types/api.ts`, `frontend/src/api/client.ts`, `frontend/src/App.tsx`
- Create: `frontend/src/components/MetricValue.tsx`, `frontend/src/components/ResearchChat.tsx`, `frontend/src/components/OverviewSection.tsx`, `frontend/src/components/RetrievalSection.tsx`, `frontend/src/components/GenerationSection.tsx`, `frontend/src/components/SystemSection.tsx`, `frontend/src/components/CostSection.tsx`, `frontend/src/components/ComparisonSection.tsx`
- Modify: `backend/app/main.py` (serve built `frontend/dist` SPA when present without colliding with `/api` or `/metrics`)
- Test: `frontend/src/__tests__/MetricValue.test.tsx`, `frontend/src/__tests__/Dashboard.test.tsx`

**Interfaces:**
- Consumes: `/api/v1/query`, `/api/v1/query/stream`, `/api/v1/papers`, `/api/v1/experiments`, `/api/v1/experiments/compare`, `/api/v1/dashboard/summary`, `/api/v1/telemetry/summary`
- Produces: Static production bundle at `frontend/dist/` served at `/` by FastAPI.

- [ ] **Step 1: Scaffold Vite + React + TypeScript + Tailwind + Recharts + Vitest in `frontend/`**
  Keep zero source comments in all `.ts`, `.tsx`, `.css`, `.js` files.

- [ ] **Step 2: Write failing frontend tests in `frontend/src/__tests__/`**
  Pin: `MetricValue` renders `N/A` badge when `value === null` or `undefined`, and renders formatted `0.0%` / `0.00` when `value === 0`; `ComparisonSection` renders side-by-side metrics and delta badges from mocked `/api/v1/experiments/compare` data without hardcoding values; `ResearchChat` opens citation detail drawer showing paper title, arXiv ID, page, section, and passage excerpt on clicking `[C1]`.

- [ ] **Step 3: Run frontend tests to verify failure**
  Run: `cd frontend && npm test -- --run`
  Expected: FAIL.

- [ ] **Step 4: Implement API client, types, `MetricValue`, `ResearchChat`, all 6 Dashboard sections, `App.tsx`, and FastAPI static mount**

- [ ] **Step 5: Run frontend tests and production build**
  Run: `cd frontend && npm test -- --run && npm run build`
  Expected: All Vitest specs PASS and `frontend/dist/index.html` builds cleanly.

- [ ] **Step 6: Update governance docs & `docs/PROJECT_DEEP_DIVE.md`, commit, and push**
  ```bash
  git add frontend/ backend/app/main.py FILE_ROLES.md docs/CHANGE_MEMORY.md docs/ROADMAP.md docs/PROJECT_DEEP_DIVE.md
  git commit -m "feat: add React/Vite research Q&A UI and 6-section evaluation dashboard"
  git push origin main
  ```

- [ ] **Step 7: [Janitor Subagent Gate #3]**
  Dispatch Janitor subagent to audit full backend + frontend: strip unused imports/files, verify zero comments in `.py`, `.ts`, `.tsx`, `.css`, `.yml`, verify `FILE_ROLES.md` matches `git ls-files`, run `pytest` and `npm test`, commit and push.

---

### Task 10: Locust Load-Testing Suite, Live Corpus Ingestion, Evaluation Dataset & Real Phase 4 Benchmarks

**Files:**
- Create: `loadtests/locustfile.py`, `loadtests/run_loadtest.py`, `backend/tests/test_loadtest_harness.py`
- Create: `data/eval/v1/manifest.json`, `data/eval/v1/dev.jsonl`, `data/eval/v1/test.jsonl`
- Create: `docs/BENCHMARKS.md`

**Interfaces:**
- Consumes: Running FastAPI + Docker PostgreSQL (`5434`), `ingest_corpus.py`, `build_eval_dataset.py`, `run_experiments.py`
- Produces: Real populated PostgreSQL corpus (25–30 real arXiv papers), real versioned 240-question dataset (`80 dev`, `160 test` across all 11 categories with curated-verified core + explicitly flagged generated samples), real persisted experiments across all 6 retrieval modes + generation/citation/RAGAS runs, real Locust load test reports (`1`, `10`, `25`, `50` users), and `docs/BENCHMARKS.md`.

- [ ] **Step 1: Write failing test for Locust report/metadata collector (`backend/tests/test_loadtest_harness.py`)**
  Pin: environment metadata capture includes CPU cores, RAM, OS, database config, model name, concurrency, cache state, and test duration; report serializer computes exact P50/P95/P99, RPS, error rate, and timeout rate from raw stats.

- [ ] **Step 2: Implement `loadtests/locustfile.py` and `loadtests/run_loadtest.py` and verify unit test passes**
  Run: `uv run pytest backend/tests/test_loadtest_harness.py -v`
  Expected: PASS.

- [ ] **Step 3: Ingest real curated 25–30 arXiv CS/ML papers into Docker PostgreSQL and build versioned `data/eval/v1/` (240 questions: 80 `dev`, 160 `test`)**
  Verify live `hf_token` connectivity against Hugging Face Router; ingest real PDFs via `export.arxiv.org` with PyMuPDF page/section parsing; verify zero duplicate chunks and valid passage IDs across all 240 eval samples.

- [ ] **Step 4: Execute Phase 4 Benchmarks & Load Tests and record real measurements in PostgreSQL + `docs/BENCHMARKS.md`**
  - Run all 6 retrieval configurations (`bm25`, `dense`, `hybrid`, `hybrid_rrf`, `hybrid_rerank`, `optimized`) on full 160-question `test` split.
  - Run generation + claim-level citation verification + RAGAS evaluation on stratified `test` subset across key configurations (reporting any quota/rate-limit `null`s honestly).
  - Run Locust at `1`, `10`, `25`, `50` concurrent users on `/api/v1/retrieve` and realistic concurrency sweep on `/api/v1/query`, recording warm vs cold performance and full hardware/config provenance in `docs/BENCHMARKS.md`.

- [ ] **Step 5: Update governance docs, commit, and push**
  ```bash
  git add loadtests/ data/eval/v1/ docs/BENCHMARKS.md backend/tests/test_loadtest_harness.py FILE_ROLES.md docs/CHANGE_MEMORY.md docs/ROADMAP.md
  git commit -m "feat: add Locust load tests, versioned v1 eval dataset, and Phase 4 benchmark results"
  git push origin main
  ```

---

### Task 11: Independent QA & Security Reviewer Audit + Post-Build Conceptual Audit (Phase 5)

**Files:**
- Modify: Any files flagged by QA/Security Reviewer or Conceptual Audit (root-cause fixes only)
- Test: Add regression tests for every issue discovered

- [ ] **Step 1: Dispatch Independent QA & Security Reviewer subagent**
  Audit: SQL injection safety, secure file upload handling, secret hygiene (`.env`, git history, telemetry logs), edge cases (empty retrieval, no relevant docs, duplicate passages, missing metadata, LLM timeout, DB unavailable, malformed eval samples, concurrent requests), metric math correctness, and Docker Compose health checks.

- [ ] **Step 2: Run Post-Build Conceptual Audit**
  Verify conceptual integrity across ingestion chunk boundaries, BM25 vs dense score normalization, RRF math, cross-encoder scoring, citation entailment thresholds, RAGAS vs deterministic metrics separation, independent end-to-end latency percentiles, and missing-vs-zero dashboard semantics.

- [ ] **Step 3: Fix all critical/high findings at root cause with regression tests**
  Run full test suites:
  `uv run pytest backend/tests -v`
  `cd frontend && npm test -- --run && npm run build`
  Expected: 100% PASS, zero skipped/xfailed regressions.

- [ ] **Step 4: Update governance docs, commit fixes cleanly, and push**
  ```bash
  git add backend/ frontend/ FILE_ROLES.md docs/CHANGE_MEMORY.md docs/ROADMAP.md
  git commit -m "fix: resolve QA security and conceptual audit findings"
  git push origin main
  ```

---

### Task 12: Final Janitor Gate, Deep-Dive Guide, ATS Resume Output & Phase 6 Final Report

**Files:**
- Finalize: `docs/PROJECT_DEEP_DIVE.md`, `docs/RESUME_AND_INTERVIEW.md`, `docs/ROADMAP.md`, `docs/CHANGE_MEMORY.md`, `FILE_ROLES.md`

- [ ] **Step 1: [Janitor Subagent Gate #4 — Final Sweep]**
  Dispatch Janitor subagent to verify:
  - Zero comments in every authored `.py`, `.ts`, `.tsx`, `.js`, `.css`, `.yml`, `.yaml`, `.sql`, `Dockerfile` (verified by automated AST/regex scan).
  - Zero dead code, unused imports, orphan scripts, or leftover scratch artifacts.
  - `.env`, `arXivRAG-main.zip`, and `data/papers/` are strictly untracked (`git status` clean).
  - Every single tracked file in `git ls-files` is accurately documented in `FILE_ROLES.md`.

- [ ] **Step 2: Complete `docs/PROJECT_DEEP_DIVE.md` and `docs/RESUME_AND_INTERVIEW.md`**
  - `docs/PROJECT_DEEP_DIVE.md`: Full conceptual & architectural walkthrough of every module, database table, retrieval algorithm, citation verifier, RAGAS evaluation, observability pipeline, failure modes, and trade-offs so the user understands the complete system deeply.
  - `docs/RESUME_AND_INTERVIEW.md`: Strictly truthful 3-bullet resume version, 4–5-bullet resume version, GitHub technical summary, interview talking points, and actual measured achievements (citing only real benchmark results from `docs/BENCHMARKS.md`).

- [ ] **Step 3: Run final end-to-end verification (superpowers:verification-before-completion)**
  Run `uv run pytest backend/tests -v`, `cd frontend && npm test -- --run && npm run build`, and `docker compose config -q`. Confirm live API + dashboard smoke check.

- [ ] **Step 4: Final commit and push to `origin main`**
  ```bash
  git add docs/ FILE_ROLES.md
  git commit -m "docs: finalize deep-dive guide, ATS resume output, roadmap, and change log"
  git push origin main
  ```
