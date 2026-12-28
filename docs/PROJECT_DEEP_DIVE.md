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

`Settings` uses Pydantic v2 `BaseSettings` with `case_sensitive=False` so both uppercase `HF_TOKEN` and lowercase `hf_token` (used in the local `.env`) load identically. Blank/whitespace-only token values normalize to `None` so non-LLM endpoints (health, papers, retrieval, dashboards) start cleanly even without an LLM API key.

Validators enforce two invariants at startup:
1. `chunk_overlap < chunk_size` (prevents infinite sliding windows during chunking).
2. `pricing_json` parses into a JSON object (prevents silent runtime errors in cost calculation).

`get_settings()` caches a single validated `Settings` instance via `lru_cache(maxsize=1)`.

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

## 4. Failure Modes & Mitigations (Foundation Layer)
- **Database unavailable at startup or readiness check:** `check_connection()` catches driver and socket errors and reports `False`, allowing `/api/v1/ready` to return HTTP `503` while `/api/v1/health` remains `200`.
- **Duplicate/concurrent ingestion:** `UNIQUE(arxiv_id)`, `UNIQUE(content_hash)`, `UNIQUE(passage_id)`, and `UNIQUE(paper_id, chunk_index)` enforce idempotency at the database layer rather than relying solely on application checks.
- **Partial paper deletion:** `ON DELETE CASCADE` on `chunks.paper_id` and `experiment_samples.experiment_id` prevents orphaned passages or sample rows.
- **Conflating missing data with zero:** All optional metric, token, latency (`ttft_ms`), and cost columns are nullable so upstream quota/API failures store SQL `NULL` (rendered as `N/A`), never `0.0`.
- **Lost cache invalidations:** Atomic upsert on `system_state.corpus_version` eliminates read-modify-write races.
