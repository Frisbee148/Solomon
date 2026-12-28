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

## Task 2 — Page/Section-Aware PyMuPDF Parser, Chunker & Idempotent Async arXiv Ingestion
- **What:**
  - Added comment-free ingestion modules under `backend/app/ingestion/`: `pdf_parser.py` (`PDFParser`, `ParsedPage`, `ParsedSection`, `InvalidPDFError`, `PDFTooLargeError`, `%PDF-` magic-header validation, 50 MB cap), `chunker.py` (`SectionAwareChunker`, `ChunkDraft`, deterministic `{arxiv_id}:p{page_number}:c{chunk_index}` IDs), `arxiv_client.py` (`ArxivClient`, `ArxivPaperMeta`, `normalize_arxiv_id`, Atom XML parsing, courtesy delay, exponential backoff retries), and `pipeline.py` (`EmbedderProtocol`, `IngestionPipeline` with SHA-256/arXiv-ID deduplication, single-transaction-per-paper rollback, `retry_count` failure tracking, `IngestionJob` orchestration, and `corpus_version` bumping).
  - Added Pydantic v2 schemas (`backend/app/schemas/papers.py`) and FastAPI `/api/v1/papers` router (`backend/app/api/v1/papers.py`) exposing paginated listing, paper detail with chunks, batch arXiv ingestion, job lookup, and streaming-bounded 50 MB PDF upload with overridable `get_db_session` and `get_ingestion_pipeline` dependencies.
  - Added TDD suite `backend/tests/test_ingestion.py` (10 tests) covering multi-page section extraction, corrupt PDF rejection, deterministic chunking, ID normalization, retry/backoff, idempotency, rollback + retry recovery, partial batch failures, and `/api/v1/papers` HTTP 200/404/413/422 contracts.
  - Fixed two test-discovered defects: replaced `async with session.begin_nested()` (which conflicted with `conftest.py`'s `after_transaction_end` `restart_savepoint` listener) with explicit single-transaction `commit()`/`rollback()` + `refresh(paper)` to prevent `MissingGreenlet` on server-side `updated_at`, and updated Starlette status constants to `HTTP_422_UNPROCESSABLE_CONTENT` / `HTTP_413_CONTENT_TOO_LARGE` for zero warnings.
- **Why:** Provide a deterministic, CPU-only, injection-safe, idempotent ingestion backbone decoupled from Task 3's concrete embedder via `EmbedderProtocol`.
- **Verification:** TDD RED (`ModuleNotFoundError: No module named 'app.api'`) -> GREEN (`uv run pytest backend/tests -v`: 18 passed, zero warnings), `uv run ruff check backend/` (`All checks passed!`), and AST/tokenize zero-comment scan (`ZERO_COMMENT_SCAN_OK (21 files)`).
