# Solomon — Production Research Intelligence Platform Design

Date: 2026-12-28
Status: Ready for User Approval (Builder Check Completed)

## 1. Intent and Why

Solomon upgrades the arXiv RAG concept into a production-quality, measurable, evaluation-driven Research Intelligence Platform over arXiv papers. The platform must withstand technical scrutiny in senior ML, GenAI, and backend engineering interviews: every architectural decision is justified, every retrieval and generation metric is measured from real executions (never fabricated or hardcoded), and every answer is grounded in verifiable paper, page, section, and passage citations.

In addition to the working system, the project must leave behind clear operational and learning artifacts: a unified feature roadmap, a file-role registry, a git-backed change memory log, an in-depth conceptual explanation guide, and a post-build conceptual audit.

## 2. Phase 1 Repository & Environment Audit

### 2.1 Existing Workspace State
- [README.md](file:///home/casp1an/Code/Solomon/README.md): Detailed engineering specification covering multi-agent development, 6-configuration retrieval evaluation, RAGAS + research citation evaluation, latency/cost observability, Locust/k6 load testing, 200–300 question versioned dataset, experiment comparison, production backend/DB/ingestion/security, integrated evaluation dashboard, automated tests, and ATS resume generation.
- [arXivRAG-main.zip](file:///home/casp1an/Code/Solomon/arXivRAG-main.zip): Reference 2024 arXiv RAG prototype (67 MB archive containing ~60 MB of sample PDFs/outputs).
- `.env`: Present locally (contains `hf_token=`). Must never be committed to git.

### 2.2 Audit of Reference `arXivRAG-main.zip`
- **Architecture:** 5 separate Python FastAPI/Gunicorn services (`embedder`, `reranker`, `generator`, `retriever`, `rag`) plus Chainlit UI, Airflow ETL, Milvus, MongoDB, and MinIO.
- **What is useful as reference:**
  - arXiv Atom XML query + PDF download workflow (`services/etl/data_fetching.py`).
  - PyMuPDF (`fitz`) text/block extraction (`services/etl/pdf_parsing/libs/pymupdf4llm.py`).
  - Hybrid dense + BM25 + cross-encoder reranking intent (`services/core/retriever/app.py`).
- **Critical weaknesses & technical debt:**
  - Hardcoded private LAN IPs (`172.16.87.76`) across configs and Python classes.
  - Broken/commented-out BM25 retriever (`CustomBM25Retriever` downloads/deletes `.models` on every request).
  - Dead/unreliable scraping source (`dailyarxiv.com/query.php`) instead of the official `export.arxiv.org/api/query`.
  - Blocking `requests.post` calls inside async FastAPI/Chainlit endpoints; no timeouts, circuit breakers, or retries with backoff.
  - Global mutable `Settings` state in LlamaIndex; heavy LlamaIndex 0.10 lock-in.
  - GPU-dependent LayoutLMv3 + YOLO formula detection parser that is infeasible on CPU-only hardware.
  - No page/section tracking on chunks, no citation verification, no evaluation framework, no observability, no tests, no migrations, and no evaluation dashboard.
  - `Loader` methods reference undefined global `minio_client` instead of `self.minio_client`.
  - Heavy infrastructure footprint (Milvus + etcd + MinIO + MongoDB + Airflow + 5 Python servers) exceeding 5–7 GB RAM idle.

### 2.3 Local Runtime & Hardware Constraints
- CPU: 18 cores, **no NVIDIA GPU**.
- Memory: 15 GiB total (~6 GiB available).
- Docker: Engine 29.6.2 running. Host port `5432` is already occupied by an unrelated container (`synclave-postgres-1`); Solomon PostgreSQL must bind to host port `5434`.
- Python: `uv` installed with Python 3.13/3.14; `uv` will provision a clean Python 3.12 virtualenv for full ML wheel compatibility (`torch` CPU, `sentence-transformers`, `ragas`, `psycopg`).
- Node/npm: Installed for building the React/Vite dashboard.
- LLM access: `hf_token` configured in `.env` (supports Hugging Face Inference Router `https://router.huggingface.co/v1`); Ollama is also installed locally as an optional zero-quota fallback (`http://localhost:11434/v1`).

## 3. Goals, Non-Goals, and Anti-Goals

### Goals
- Reproducible 6-configuration retrieval evaluation (`bm25`, `dense`, `hybrid`, `hybrid_rrf`, `hybrid_rerank`, `optimized`) measuring Precision, Recall, Hit Rate, MRR, nDCG, and MAP at K = 5, 10, 20, 50.
- Grounded RAG generation with inline passage citations preserving paper ID, title, page number, section, and passage span, evaluated with RAGAS (faithfulness, answer relevancy, answer correctness, context precision, context recall) and research-specific metrics (citation precision, citation coverage, citation recall, unsupported claim rate, abstention accuracy, multi-hop accuracy).
- Independent end-to-end and pipeline-stage latency observability (P50/P95/P99, TTFT vs full generation, cold vs warm), OpenTelemetry tracing, Prometheus `/metrics`, and real provider-configured token/cost tracking.
- Versioned 200–300 question evaluation dataset split cleanly into `dev` and `test` across all 11 required categories, with unverified generated labels explicitly flagged until human-reviewed.
- Repeatable experiment runner and ablation comparison stored in PostgreSQL without changing application code between configurations.
- Reproducible Locust load tests (1, 10, 25, 50 concurrent users + stress profile) with full environment/hardware/cache metadata recording.
- Clean React/Vite dashboard integrated with the FastAPI backend: interactive Q&A with clickable citation inspection plus all 6 evaluation views (Overview, Retrieval, Generation, System, Cost, Side-by-Side Experiment Comparison) backed exclusively by real stored metrics and clearly distinguishing `null`/missing from `0`.
- Production backend hardening: async FastAPI, versioned `/api/v1` routes, Pydantic v2 validation, rate limiting, timeouts, pagination, structured JSON logging, Alembic migrations, idempotent async ingestion with deduplication and retry/recovery, health/readiness probes, and Docker Compose deployment.
- Comprehensive automated test suite covering unit, integration, API, metrics, eval pipeline, citation verification, observability, concurrency, and failure edge cases.

### Non-Goals
- Multi-tenant authentication/RBAC SaaS infrastructure (single-workspace deployment; clean request validation and data boundaries without unnecessary auth bloat).
- Kubernetes, Helm, Kafka, Airflow, Milvus, MongoDB, or MinIO.
- GPU-only PDF layout models (LayoutLMv3 / YOLO).
- Re-implementing LLM serving infrastructure.

### Anti-Goals
- Hardcoded, mocked, or fabricated benchmark numbers anywhere in reports, APIs, or the dashboard.
- Quick patches or workarounds that mask root causes.
- Adding comments in source code (explicit user constraint).
- Committing secrets (`.env`) or the 67 MB `arXivRAG-main.zip` archive.
- Leaving dead code, unused imports, or orphaned files after integrations.

## 4. Constraints and Engineering Governance

1. **Zero Comments in Source Code:** All authored application, test, frontend, and script source files must contain zero inline comments, block comments, or comment headers (meaningful identifiers, strong type hints, and clean modular structure replace comments; configuration/YAML/Docker/SQL files also stay comment-free).
2. **Git-Backed Change Memory Log:** Maintain `docs/CHANGE_MEMORY.md` updated alongside commits to record what changed, why, and the commit/stage context.
3. **File Role Registry:** Maintain `FILE_ROLES.md` at repository root documenting every tracked file in the repository and its exact responsibility.
4. **Feature Roadmap:** Maintain `docs/ROADMAP.md` consolidating all features from `README.md` into a single tracked milestone roadmap with status markers.
5. **In-Depth Conceptual Guide:** Maintain `docs/PROJECT_DEEP_DIVE.md` explaining architecture, algorithms, schemas, metrics, trade-offs, and failure modes so the user can thoroughly understand the system upon completion, followed by a post-build conceptual audit pass.
6. **Multi-Agent Workflow + Dedicated Janitor Subagent:**
   - Coordinate specialist subagents (Architecture Auditor, Retrieval & Eval Engineer, Observability & Performance Engineer, RAG Quality & Citation Engineer, Independent QA & Security Reviewer) under the main integration owner.
   - Define and invoke a dedicated **Janitor** subagent after every major integration milestone to audit the repository for dead code, unused imports/dependencies, leftover artifacts, stray comments, and stale entries in `FILE_ROLES.md`, fixing root causes cleanly.
7. **Small, Frequent Commits Pushed to GitHub:** Commit small, cohesive units of work with clear commit messages and push regularly to `origin main`.
8. **Root-Cause Fixes Only:** When a test, build, or runtime behavior fails, diagnose and fix the underlying architectural or algorithmic cause; never apply band-aid patches.

## 5. Phase 2 Architecture Decision & Approaches

### Approaches Evaluated
- **Approach A (Selected): Unified Modular FastAPI + PostgreSQL (`pgvector`) + React/Vite Dashboard**
  - Single async FastAPI service with cleanly isolated domain modules (`ingestion`, `retrieval`, `generation`, `evaluation`, `observability`, `api`), PostgreSQL 16 + `pgvector` (Docker port `5434`), in-process CPU `sentence-transformers` embedder (`BAAI/bge-small-en-v1.5`, 384-dim) and cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`), OpenAI-compatible async LLM client (Hugging Face Router primary + Ollama optional fallback), OpenTelemetry + Prometheus + optional Grafana, Locust, and React/Vite TypeScript SPA.
  - Trade-offs: Fits within ~2–2.5 GB RAM on CPU-only hardware, satisfies every technology requirement (`PostgreSQL`, `pgvector`, `FastAPI`, `Sentence Transformers`, `Cross-Encoder`, `RRF`, `BM25`, `RAGAS`, `OpenTelemetry`, `Prometheus`, `Docker`), eliminates cross-service serialization overhead, and stays simple to test and operate. Embedder/reranker scale with the API process rather than separately—acceptable for single-node deployment and cleanly abstracted behind interfaces for future extraction.
- **Approach B (Rejected): In-Place Upgrade of `arXivRAG-main.zip` (Milvus + MongoDB + MinIO + 5 Services + Chainlit)**
  - Rejected because idle RAM (~5–7 GB) exceeds safe headroom on a 6 GB-available machine, misses PostgreSQL/`pgvector`, keeps outdated LlamaIndex 0.10 coupling, and makes Chainlit poorly suited for a multi-section evaluation dashboard.
- **Approach C (Rejected): Single-Process FastAPI + SQLite/Embedded Qdrant + Streamlit**
  - Rejected because it lacks PostgreSQL/`pgvector`, Alembic migrations, and connection pooling, suffers write-lock contention under 25–50 concurrent Locust users, and yields a less production-ready frontend.

### Simplicity Check
> *"Is there a simpler or better way to achieve these requirements without introducing unnecessary complexity?"*

Yes—Approach A *is* that simpler path: collapsing 5 microservices + 3 databases (Milvus, MongoDB, MinIO) into one modular FastAPI backend + one PostgreSQL/`pgvector` database with in-process CPU models and a static-buildable React SPA eliminates distributed-systems failure modes while delivering every required production, retrieval, evaluation, observability, and dashboard capability.

### Retained vs. Replaced from `arXivRAG-main.zip`
- **Retained conceptually & improved:** arXiv paper harvesting, PyMuPDF PDF parsing, hybrid sparse+dense+rerank retrieval pattern, streaming response generation.
- **Removed/Replaced:** Milvus, MongoDB, MinIO, Airflow, Chainlit, LlamaIndex, LayoutLMv3/YOLO PDF models, `dailyarxiv.com` endpoint, hardcoded LAN IPs, 5-service Gunicorn split, 60 MB committed binary PDFs.

## 6. System Architecture

### 6.1 Repository Layout
```text
Solomon/
├── backend/
│   ├── alembic/                 (database migrations)
│   ├── app/
│   │   ├── main.py              (FastAPI app factory, lifespan, middleware, static SPA mount)
│   │   ├── config.py            (Pydantic v2 settings; case-insensitive HF_TOKEN/hf_token)
│   │   ├── db/                  (async SQLAlchemy engine/pool, ORM models, repositories)
│   │   ├── schemas/             (versioned API request/response Pydantic schemas)
│   │   ├── ingestion/           (arXiv API client, PyMuPDF page/section parser, chunker, async pipeline)
│   │   ├── retrieval/           (embedder, BM25, pgvector dense, RRF, cross-encoder, metadata filter, query rewriter, cache, orchestrator)
│   │   ├── generation/          (OpenAI-compat async LLM client with retry/circuit-breaker, citation prompt, claim-level verifier, abstention)
│   │   ├── evaluation/          (IR metrics, RAGAS + research citation metrics, dataset loader/generator, experiment runner)
│   │   ├── observability/       (OpenTelemetry setup, Prometheus metrics, latency percentile tracker, cost calculator, structured logging)
│   │   └── api/v1/              (papers, query, evaluation, experiments, dashboard, telemetry, health routers)
│   └── tests/                   (unit, integration, api, retrieval_metrics, evaluation, citations, observability, failure_handling)
├── frontend/                    (React + TypeScript + Vite + Recharts + Tailwind dashboard & research chat UI)
├── data/
│   ├── eval/                    (versioned dev.jsonl & test.jsonl evaluation datasets + schema + manifest)
│   └── papers/                  (local cache of downloaded arXiv PDFs, gitignored)
├── loadtests/                   (Locustfile + runner script + reproducible report generator)
├── infra/
│   ├── prometheus/              (prometheus.yml)
│   └── grafana/                 (provisioned datasource & Solomon dashboard JSON)
├── docs/
│   ├── superpowers/specs/       (approved design doc)
│   ├── superpowers/plans/       (implementation plan)
│   ├── ROADMAP.md               (unified feature roadmap)
│   ├── CHANGE_MEMORY.md         (git-backed change log)
│   ├── PROJECT_DEEP_DIVE.md     (in-depth conceptual guide)
│   ├── BENCHMARKS.md            (hardware/config-documented benchmark & load test results)
│   └── RESUME_AND_INTERVIEW.md  (ATS-friendly resume bullets, GitHub summary, interview talking points)
├── FILE_ROLES.md
├── docker-compose.yml
├── Dockerfile
├── pyproject.toml
└── .env.example
```

### 6.2 PostgreSQL + `pgvector` Data Model
Managed with Alembic migrations and async SQLAlchemy (`psycopg` v3 async pool):
- `papers`: `id` (UUID), `arxiv_id` (unique, indexed), `title`, `abstract`, `authors` (JSONB), `categories` (TEXT[]), `published_at`, `pdf_url`, `content_hash` (SHA-256 for deduplication), `page_count`, `ingestion_status` (`pending|processing|indexed|failed`), `error_message`, `retry_count`, `created_at`, `updated_at`.
- `chunks`: `id` (UUID), `paper_id` (FK `papers.id` ON DELETE CASCADE), `passage_id` (stable unique ID e.g. `{arxiv_id}:p{page}:c{idx}`), `chunk_index`, `page_number`, `section_title`, `char_start`, `char_end`, `text`, `token_count`, `embedding` (`VECTOR(384)` with HNSW cosine index), `tsv` (`TSVECTOR` generated column with GIN index), `metadata` (JSONB).
- `ingestion_jobs`: `id`, `status`, `requested_arxiv_ids` (JSONB), `total_count`, `processed_count`, `failed_count`, `error_log` (JSONB), `started_at`, `finished_at`.
- `experiments`: `id`, `name`, `config_id`, `dataset_version`, `dataset_split` (`dev|test`), `config_json` (JSONB: embedding model, chunking strategy/size/overlap, retrieval mode, top-k, reranker model, fusion strategy, llm model), `retrieval_metrics` (JSONB), `generation_metrics` (JSONB), `latency_metrics` (JSONB), `cost_metrics` (JSONB), `status`, `created_at`, `completed_at`.
- `experiment_samples`: `id`, `experiment_id` (FK), `sample_id`, `category`, `question`, `retrieved_passage_ids` (JSONB), `generated_answer`, `citations` (JSONB), `abstained` (bool), `metrics_json` (JSONB), `stage_latencies_ms` (JSONB), `input_tokens`, `output_tokens`, `estimated_cost_usd`.
- `query_telemetry`: `id`, `request_id`, `retrieval_mode`, `cache_hit` (bool), `cold_start` (bool), `status_code`, `error_type`, `ttft_ms`, `end_to_end_ms`, `stage_latencies_ms` (JSONB: query_embedding, bm25, vector, fusion, rerank, context, llm_generation), `input_tokens`, `output_tokens`, `embedding_tokens`, `estimated_cost_usd`, `llm_model`, `created_at`. (Never stores raw user query text or sensitive payloads.)

### 6.3 Ingestion & Page/Section-Aware PDF Parsing
- **Source:** Official arXiv Atom API (`https://export.arxiv.org/api/query`) + direct PDF download (`https://arxiv.org/pdf/{arxiv_id}.pdf`) with rate-limit courtesy delay, exponential backoff retries, and PDF magic-byte (`%PDF-`) validation. Also supports local PDF upload with strict MIME/magic-byte and size checks.
- **Parser:** PyMuPDF (`fitz`) page-by-page block extraction that detects section headings via font-size/bold heuristics and numbered-section regexes (`1 Introduction`, `2.1 Architecture`, `Abstract`, `References`), preserving exact `page_number`, `section_title`, and character offsets (`char_start`, `char_end`) per chunk. Known parsing limitations (multi-column math equations, complex tables) are documented transparently rather than masked.
- **Chunking:** Section-aware recursive sentence chunker configurable via `chunk_size` and `chunk_overlap`, producing deterministic `passage_id`s so evaluation ground truth remains stable across re-runs.
- **Idempotency & Recovery:** SHA-256 content hash + unique `arxiv_id` prevent duplicate indexing; failed papers record `error_message` and `retry_count` and can be safely re-queued without duplicating chunks.

### 6.4 Retrieval Engine (6 Configurable Modes Without Code Changes)
All modes share a single `RetrievalConfig` dataclass passed per request or experiment:
1. `bm25`: True Okapi BM25 ranking over indexed chunks (using `rank-bm25` synchronized with PostgreSQL chunks + PostgreSQL `tsvector` fallback for filtered pre-selection).
2. `dense`: `BAAI/bge-small-en-v1.5` (384-dim) normalized query embedding against PostgreSQL `pgvector` HNSW cosine index.
3. `hybrid`: Min-max normalized linear combination (`alpha * dense_norm + (1 - alpha) * bm25_norm`).
4. `hybrid_rrf`: Reciprocal Rank Fusion (`sum(1 / (k + rank_i))`, default `k=60`) over BM25 and dense ranked lists.
5. `hybrid_rerank`: `hybrid_rrf` top-N candidates rescored by local cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`.
6. `optimized`: Metadata filtering (deterministic arXiv ID / year / category extraction) + deterministic academic acronym/synonym query expansion + `hybrid_rrf` + cross-encoder reranking (evaluated honestly against `hybrid_rerank` so we verify whether rewriting helps or hurts). *(Builder call: deterministic by default so `retrieval/` stays 100% local, fast, zero-cost, and decoupled from LLM availability; an optional `use_llm_rewrite: bool = False` flag in `RetrievalConfig` allows toggling LLM rewriting without code changes.)*

*(Builder call — Query-Time vs. Index-Time Ablations: v1 supports zero-code-change ablations across all query-time parameters — retrieval mode, `top_k`, RRF `k`, `alpha`, reranker toggle, metadata filtering, query expansion, and LLM model — over a single deterministic chunking profile (`chunk_size=512`, `chunk_overlap=64`) and `BAAI/bge-small-en-v1.5` (384-dim) index. Active index parameters are recorded in every `experiments.config_json` record; multi-dimension / multi-index re-indexing is out of scope for v1 to keep exact `passage_id` ground truth and PostgreSQL HNSW schema clean.)*

Bounded TTL/LRU caches for query embeddings, paper metadata, and deterministic retrieval results, automatically invalidated on corpus ingestion version bump (`corpus_version` counter in PostgreSQL).

### 6.5 Grounded Generation, Citations, and Abstention
- **LLM Client:** Async `httpx` client speaking OpenAI `/v1/chat/completions` (both non-streaming and SSE streaming for exact TTFT measurement), configured via `.env`:
  - Primary: Hugging Face Inference Router (`https://router.huggingface.co/v1`) authenticated with `HF_TOKEN` / `hf_token` (e.g. `Qwen/Qwen2.5-7B-Instruct` or configurable `LLM_MODEL`).
  - Optional fallback: Local Ollama (`http://localhost:11434/v1`) when configured or when running unlimited high-concurrency load tests.
  - Resilience: Configurable per-request timeout, exponential backoff retry on transient `429`/`5xx`, and a clean sliding-window circuit breaker returning graceful degraded responses when upstream LLM is unavailable.
- **Citation Protocol:** Every context chunk is presented with an explicit citation ID `[C1]`, `[C2]`, ... mapped to `{paper_id, arxiv_id, title, page_number, section_title, passage_id, excerpt}`. The prompt instructs the LLM to cite claims inline (`[C1]`) and to **explicitly abstain** when retrieved evidence is insufficient.
- **Claim-Level Citation Verifier:**
  - Splits generated answers into atomic factual claims (sentence/clause decomposition).
  - Extracts inline citation markers per claim and maps them to retrieved passages.
  - Scores each `(claim, cited_passage)` pair using the cross-encoder / lexical-semantic entailment threshold to classify supported vs unsupported claims.
  - Detects abstention responses cleanly via structured abstention flag + phrase detection.
  - Computes: `citation_precision`, `citation_coverage`, `citation_recall`, `unsupported_claim_rate`, `abstention_accuracy`, and `multi_hop_accuracy`.

### 6.6 Evaluation Framework & Dataset
- **Decoupled, Checkpointed Experiment Runner:** *(Builder call)* Runs in four independently resumable stages persisted per-sample in PostgreSQL (`retrieval` -> `generation` -> `citation_eval` -> `ragas_eval`).
  - **Retrieval stage** always runs across all 6 configurations × full 160-question `test` split (100% local CPU, fast, zero external quota).
  - **Generation, Citation, and RAGAS stages** run by default on a stratified `test` subset (e.g., 33–55 questions spanning all 11 categories) across key configurations (`bm25`, `hybrid_rrf`, `hybrid_rerank`, `optimized`) to stay well within free `hf_token` quota, while allowing full-split execution via a single CLI/API parameter (`sample_limit=None`).
- **Retrieval Metrics** (exact mathematical implementations with unit tests against hand-computed reference vectors): `Precision@K`, `Recall@K`, `HitRate@K`, `MRR@K`, `nDCG@K`, `MAP@K` for `K in [5, 10, 20, 50]`.
- **Generation Metrics:**
  - RAGAS metrics (`faithfulness`, `answer_relevancy`, `answer_correctness`, `context_precision`, `context_recall`) using the configured LLM + local `bge-small-en-v1.5` embeddings. *(Builder call: if quota/upstream errors interrupt RAGAS judging, affected RAGAS fields are stored strictly as `null` (`N/A` in the dashboard) and never substituted with heuristic scores; deterministic citation/entailment metrics always live in their own separate columns.)*
  - Research-specific citation/abstention/multi-hop metrics from the Claim-Level Citation Verifier.
- **Versioned Dataset (`data/eval/v1/`):**
  - 240 total questions (160 `test`, 80 `dev`) across a real ingested corpus of curated arXiv CS/ML papers (25–30 landmark & recent arXiv papers covering transformers, RAG, retrieval, LLMs, diffusion, alignment, optimization, systems) spanning all 11 required categories: single-paper factual, methodology extraction, architecture comparisons, dataset comparisons, result comparisons, multi-paper reasoning, multi-hop questions, table/equation questions, research limitations, unanswerable questions, and ambiguous queries.
  - Schema per sample: `sample_id`, `question`, `expected_answer`, `relevant_paper_ids`, `relevant_passage_ids`, `relevant_pages`, `category`, `split`, `label_status` (`human_verified` | `unverified_generated`), `dataset_version`.
  - *(Builder call — Provenance & Autonomous Execution)* Build executes end-to-end without pausing for manual annotation: a curated core subset (~44–55 samples across all 11 categories) is directly authored and verified against actual ingested passage IDs (`curated_verified`), while the remaining generated samples are explicitly labeled `unverified_generated` until user review. Every report, dashboard card, `docs/BENCHMARKS.md`, and `docs/RESUME_AND_INTERVIEW.md` transparently separates and badges label provenance.

### 6.7 Observability, Cost Tracking & Load Testing
- **OpenTelemetry:** FastAPI instrumentation + manual spans per pipeline stage (`query_embedding`, `bm25_retrieval`, `vector_retrieval`, `hybrid_fusion`, `cross_encoder_rerank`, `context_construction`, `llm_ttft`, `llm_generation`), console/OTLP exporter configurable.
- **Prometheus (`/metrics`):** Low-cardinality labels only (`endpoint`, `retrieval_mode`, `status_class`, `cache_hit`, `cold_start` — never query text, paper ID, or user ID). Histograms with tuned millisecond buckets for each pipeline stage and independent end-to-end latency, plus gauges/counters for active requests, RPS, errors, timeouts, cache hits, CPU/memory (`psutil`), DB query duration, and token/cost totals.
- **Percentiles:** True P50/P95/P99 computed independently from raw observations stored in `query_telemetry` (never summing component percentiles), distinguishing `cold_start` vs `warm` and `ttft_ms` vs `end_to_end_ms`.
- **Cost Tracking:** Configurable JSON/env pricing table per model (`input_per_1m`, `output_per_1m`, `embedding_per_1m`, `rerank_per_1k`); defaults to actual provider rates (or `0.0` explicitly labeled for local CPU models / free-tier local compute; never invented numbers). Exposes cost per query and cost per 1,000 queries.
- **Grafana:** Provisioned optional service in `docker-compose.yml` scraping Prometheus with a pre-built Solomon performance dashboard.
- **Load Testing (`loadtests/`):** *(Builder call)* Locust suite supporting `1`, `10`, `25`, `50` concurrent users + configurable stress profile. Full `1/10/25/50` concurrency sweeps target `/api/v1/retrieve` (100% local CPU + PostgreSQL/`pgvector` concurrency with zero external quota burn), while `/api/v1/query` runs realistic end-to-end concurrency profiles against the active LLM backend (HF Router or local Ollama) with honest recording of `429`/timeout rates and circuit-breaker behavior. Every run outputs structured JSON + Markdown reports stamped with CPU/RAM/OS/DB/model/corpus-size/cache-state/duration metadata.

### 6.8 Frontend & Evaluation Dashboard (`frontend/`)
Built with React 19 + TypeScript + Vite + Tailwind CSS + Recharts, built to static assets served directly by FastAPI (and runnable with `npm run dev` during development):
- **Research Q&A Workspace:** Streaming answer view, retrieval mode selector (`bm25` through `optimized`), top-K controls, inline clickable citations `[C1]` opening an evidence drawer (paper title, arXiv ID, page, section, highlighted passage, claim-verification badge), abstention banner, and per-query stage latency breakdown.
- **Evaluation Dashboard (6 Required Sections, 100% Real Stored Data):**
  1. **Overview:** Total indexed papers, processed chunks, evaluation queries, latest experiment summary, overall retrieval & answer quality cards.
  2. **Retrieval Performance:** Interactive charts & tables for Precision/Recall/HitRate/MRR/nDCG/MAP at K = 5, 10, 20, 50 across retrieval modes.
  3. **Generation Quality:** Faithfulness, Answer Correctness, Answer Relevancy, Citation Precision, Citation Coverage, Citation Recall, Unsupported Claim Rate, Abstention Accuracy, Multi-hop Accuracy.
  4. **System Performance:** Independent P50/P95/P99 latency breakdown (stage latencies + TTFT + end-to-end, cold vs warm toggle), throughput, cache hit rate, error & timeout rates.
  5. **Cost Analysis:** Cost per query, cost per 1,000 queries, input/output token consumption, breakdown by model and configuration.
  6. **Experiment Comparison:** Side-by-side comparison selector for any two stored experiments showing absolute and relative deltas across retrieval, generation, latency, and cost.
- **Missing vs Zero Rule:** Any metric with `null`/unmeasured value displays an explicit `N/A (not measured)` badge and is omitted from bar heights—never rendered as `0.0`.

## 7. Multi-Agent Execution Plan

Work is coordinated across clearly separated roles with non-overlapping file ownership:
1. **Integration Owner (Primary Agent):** Architecture, shared schemas/DB models, integration, git commits & pushes, `docs/ROADMAP.md`, `docs/CHANGE_MEMORY.md`, `FILE_ROLES.md`, `docs/PROJECT_DEEP_DIVE.md`, final conceptual audit, and ATS resume output.
2. **Retrieval & Evaluation Engineer Subagent:** Hybrid retrieval engine (all 6 modes), IR metrics, versioned evaluation dataset tooling, experiment runner.
3. **RAG Quality & Citation Engineer Subagent:** Citation-grounded generator, claim-level citation verifier, abstention & multi-hop evaluation, RAGAS integration.
4. **Observability & Performance Engineer Subagent:** OpenTelemetry, Prometheus, independent latency/cost telemetry, Grafana provisioning, Locust load-testing suite.
5. **Frontend Dashboard Engineer Subagent:** React/Vite Q&A workspace + 6-section Evaluation Dashboard consuming real `/api/v1` APIs.
6. **Janitor Subagent (Runs After Every Major Integration):** Audits repository cleanliness, removes unused code/imports/files, verifies zero source-code comments across all authored files, confirms `.env` and binary blobs are untracked, and ensures `FILE_ROLES.md` matches the exact tracked file tree.
7. **Independent QA & Security Reviewer Subagent (Phase 5):** Reviews edge cases, SQL injection / file upload security, secret hygiene, concurrency, failure handling, metric math correctness, and verifies all tests pass cleanly.

## 8. Decisions Left to the Builder

- Exact arXiv paper IDs selected for the 25–30 paper starter corpus (must be real, publicly accessible arXiv CS/ML papers spanning diverse topics so multi-paper and architecture/dataset comparisons are meaningful).
- Exact Tailwind color tokens, typography, and chart layout polish inside the React dashboard.
- Exact SQLAlchemy index tuning parameters (`m`, `ef_construction` for HNSW) and Prometheus histogram bucket boundaries (tuned to real observed latencies).
- Exact model identifier on Hugging Face Router (verified live against the user's `hf_token` before running generation benchmarks).
