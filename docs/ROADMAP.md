# Solomon Feature Roadmap

Consolidated from [README.md](file:///home/casp1an/Code/Solomon/README.md) and the approved [design specification](file:///home/casp1an/Code/Solomon/docs/superpowers/specs/2026-12-28-solomon-rag-platform-design.md).

## Phase 1 & 2 — Audit & Architecture Decision
- [x] Inspect repository, `README.md`, reference `arXivRAG-main.zip`, and local CPU/RAM/Docker environment
- [x] Compare alternative architectures and select modular async FastAPI + PostgreSQL/`pgvector` + React/Vite SPA
- [x] Document design specification (`docs/superpowers/specs/2026-12-28-solomon-rag-platform-design.md`)
- [x] Document 12-task implementation plan (`docs/superpowers/plans/2026-12-28-solomon-rag-platform.md`)

## M1 — Foundation, Config, Governance & PostgreSQL/`pgvector` Schema (Task 1)
- [x] `.gitignore` excluding secrets, `arXivRAG-main.zip`, PDFs, virtualenvs, caches, and `.superpowers/`
- [x] Python 3.12 virtualenv via `uv` with CPU-only PyTorch wheel source
- [x] `Dockerfile`, `.env.example`, and `docker-compose.yml` (`postgres` on `5434`, `prometheus`, `grafana`, `api`)
- [x] `Settings` (`HF_TOKEN`/`hf_token` case-insensitive, validated chunking & pricing JSON)
- [x] Async SQLAlchemy `DatabaseManager`, ORM models (`SystemState`, `Paper`, `Chunk`, `IngestionJob`, `Experiment`, `ExperimentSample`, `QueryTelemetry`), and atomic `CorpusStateRepository`
- [x] Alembic `0001_initial_schema` with `pgvector`, HNSW cosine index, generated `tsvector` + GIN index, cascade deletes, and unique constraints
- [x] Governance docs (`FILE_ROLES.md`, `docs/ROADMAP.md`, `docs/CHANGE_MEMORY.md`, initial `docs/PROJECT_DEEP_DIVE.md`)

## M2 — Ingestion & Page/Section-Aware PDF Parsing (Task 2)
- [x] PyMuPDF block extraction preserving `page_number`, detected `section_title`, and character offsets
- [x] Configurable section-aware recursive chunker producing deterministic `passage_id`s
- [x] Official `export.arxiv.org/api/query` client with courtesy rate limiting, backoff retries, and `%PDF-` magic-byte checks
- [x] Idempotent async ingestion pipeline with SHA-256 deduplication, retry recovery, and corpus version bump
- [x] `/api/v1/papers` endpoints with pagination and validated PDF upload (50 MB cap)

## M3 — Hybrid Retrieval Engine (Task 3)
- [x] In-process CPU `BAAI/bge-small-en-v1.5` (384-dim) embedder and `cross-encoder/ms-marco-MiniLM-L-6-v2` reranker
- [x] `bm25` (Okapi BM25 via `rank-bm25` with corpus-version sync and metadata filtering)
- [x] `dense` (`pgvector` HNSW cosine search)
- [x] `hybrid` (min-max normalized linear combination)
- [x] `hybrid_rrf` (Reciprocal Rank Fusion, `k=60`)
- [x] `hybrid_rerank` (`hybrid_rrf` + cross-encoder rescoring)
- [x] `optimized` (deterministic metadata filtering + academic acronym expansion + RRF + rerank; optional LLM rewrite flag)
- [x] Bounded TTL/LRU caches invalidated automatically on `corpus_version` bump
- [x] `/api/v1/retrieve` endpoint

## M4 — Grounded Generation & Resilience (Task 4)
- [x] Async OpenAI-compatible LLM client (Hugging Face Router primary + local Ollama optional fallback)
- [x] Streaming SSE generation for exact TTFT measurement
- [x] Per-request timeouts, exponential backoff retries on transient `429`/`5xx`, and threshold-based circuit breaker (`failure_threshold`, `recovery_timeout_s`)
- [x] Citation-grounded prompting (`[C1]`, `[C2]`, ...) with explicit abstention guidance
- [x] `/api/v1/query` endpoint

## M5 — Claim-Level Citation Verification & Research Quality Metrics (Task 5)
- [x] Atomic factual claim decomposition and inline citation extraction
- [x] Entailment scoring classifying supported vs unsupported claims (handling out-of-range markers like `[C99]`)
- [x] Preserved citation metadata: paper ID, title, page number, section, and passage span
- [x] Metrics: `citation_precision`, `citation_coverage`, `citation_recall`, `unsupported_claim_rate`, `abstention_accuracy`, `multi_hop_accuracy`

## M6 — Observability, Latency Percentiles, Cost Tracking & API Hardening (Task 6)
- [x] OpenTelemetry FastAPI instrumentation and manual per-stage spans
- [x] Prometheus `/metrics` with strictly low-cardinality labels (no query text/user/paper IDs)
- [x] Independent P50/P95/P99 latency calculations (never summed from component percentiles), cold vs warm, TTFT vs end-to-end
- [x] System metrics: RPS, concurrency, errors, timeouts, cache hit rate, CPU/memory (`psutil`), DB query latency
- [x] Provider-configured cost tracking (cost/query, cost/1k queries, input/output/embedding tokens)
- [x] Structured JSON logging, rate limiting, `/api/v1/health`, and DB-checked `/api/v1/ready`
- [x] Provisioned Prometheus config and Grafana dashboard JSON

## M7 — Evaluation Framework & Versioned Dataset (Task 7)
- [x] Mathematically verified `Precision@K`, `Recall@K`, `HitRate@K`, `MRR@K`, `nDCG@K`, `MAP@K` for `K in [5, 10, 20, 50]`
- [x] Versioned 200–300 question dataset tooling (`dev` and `test` splits across all 11 required categories; `data/eval/v1/` built in M10)
- [x] Explicit provenance markers (`curated_verified` / `human_verified` vs `unverified_generated`)

## M8 — RAGAS Integration, Checkpointed Experiment Runner & Comparison APIs (Task 8)
- [ ] RAGAS integration (`faithfulness`, `answer_relevancy`, `answer_correctness`, `context_precision`, `context_recall`) preserving `null` on upstream quota/API failures
- [ ] Checkpointed 4-stage experiment runner (`retrieval` -> `generation` -> `citation_eval` -> `ragas_eval`) stored in PostgreSQL
- [ ] Zero-code-change comparison across all 6 retrieval configurations with absolute & relative deltas
- [ ] `/api/v1/experiments` and `/api/v1/dashboard` APIs distinguishing `null` from `0`

## M9 — React/Vite Research Q&A & Evaluation Dashboard (Task 9)
- [ ] Interactive Research Q&A UI with streaming responses, mode selector, abstention banner, stage latencies, and clickable `[C1]` citation drawer
- [ ] Evaluation Dashboard with all 6 sections backed exclusively by stored data: Overview, Retrieval Performance, Generation Quality, System Performance, Cost Analysis, Side-by-Side Experiment Comparison
- [ ] Explicit `N/A (not measured)` rendering distinguishing missing values from `0.0`
- [ ] Automated Vitest UI tests

## M10 — Load Testing & Corpus Benchmarking (Tasks 10 & 11)
- [ ] Locust suite for `1`, `10`, `25`, `50` concurrent users + stress profile
- [ ] Full hardware/OS/model/DB/corpus/cache-state/duration metadata stamping in JSON + Markdown reports
- [ ] Real arXiv CS/ML corpus ingestion (25–30 papers) and versioned evaluation dataset build
- [ ] Real retrieval benchmarks (all 6 modes), generation/citation/RAGAS evaluations, latency benchmarks, and load test runs documented in `docs/BENCHMARKS.md`

## M11 — Independent QA/Security Review, Janitor Audits & Final Deliverables (Task 12)
- [ ] Dedicated Janitor audits after Tasks 3, 6, 9, and 12 (zero comments, no dead code, clean `FILE_ROLES.md`, secret/artifact hygiene)
- [ ] Full automated test suite verification (unit, integration, API, metrics, eval pipeline, citation verification, observability, failure handling, concurrency)
- [ ] Independent QA & security review (SQL injection, upload validation, secret hygiene, edge cases, metric correctness)
- [ ] Final `docs/PROJECT_DEEP_DIVE.md` + post-build conceptual audit
- [ ] `docs/RESUME_AND_INTERVIEW.md` (3-bullet and 4–5-bullet ATS resume versions, GitHub summary, interview talking points, strictly measured achievements)
- [ ] Reproducible setup and deployment verification
