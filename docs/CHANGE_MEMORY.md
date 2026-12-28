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

## Task 1 — Scaffold, Governance Docs, Config, Docker Compose & PostgreSQL/`pgvector` Schema
- **What:**
  - Created `.gitignore` (excluding `.superpowers/`, `.env`, `arXivRAG-main.zip`, `data/papers/`, `.venv/`, frontend artifacts, caches, bytecode), `.env.example`, `pyproject.toml` (Python 3.12 with CPU-only PyTorch wheel source via `[tool.uv.sources]`), `uv.lock`, `Dockerfile`, and `docker-compose.yml` (`postgres` bound to host port `5434` with healthcheck, `prometheus`, `grafana`, `api`).
  - Added comment-free backend core: `backend/app/config.py` (`Settings`, `get_settings`), `backend/app/db/session.py` (`DatabaseManager`), `backend/app/db/models.py` (`Base`, `SystemState`, `Paper`, `Chunk`, `IngestionJob`, `Experiment`, `ExperimentSample`, `QueryTelemetry`), and `backend/app/db/repositories.py` (`CorpusStateRepository`).
  - Added Alembic setup (`backend/alembic.ini`, `backend/alembic/env.py`, `backend/alembic/versions/0001_initial_schema.py`) enabling `pgvector`, HNSW cosine index (`m=16, ef_construction=64`), immutable generated `tsvector` column with GIN index, FK cascades, unique/check constraints, and initial `corpus_version = 0`.
  - Added TDD test suite (`backend/tests/conftest.py`, `backend/tests/test_config_and_db.py`) verifying case-insensitive `hf_token`/`HF_TOKEN`, validation, migration indexes, generated `tsv` matching, cascade deletes, uniqueness constraints, nullable metric preservation, atomic `corpus_version` increments, and DB connectivity probe.
  - Created `FILE_ROLES.md`, `docs/ROADMAP.md`, `docs/CHANGE_MEMORY.md`, and initial `docs/PROJECT_DEEP_DIVE.md`.
- **Why:** Establish a reproducible, comment-free, schema-enforced foundation on isolated port `5434` without pulling multi-GB CUDA wheels on a CPU-only machine and without committing secrets or the 67 MB reference archive.
- **Verification:** Verified `docker compose config -q`, `alembic upgrade head`, TDD RED (`ModuleNotFoundError`) -> GREEN (`pytest`), Ruff check, and zero-comment token scan.
