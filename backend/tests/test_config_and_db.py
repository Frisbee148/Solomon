from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError
from sqlalchemy import select, text, update
from sqlalchemy.exc import IntegrityError

from app.config import Settings, get_settings
from app.db.models import (
    Chunk,
    Experiment,
    ExperimentSample,
    IngestionJob,
    Paper,
    QueryTelemetry,
    SystemState,
)
from app.db.repositories import CORPUS_VERSION_KEY, CorpusStateRepository
from app.db.session import DatabaseManager
from tests.conftest import TEST_DATABASE_URL


def test_settings_loads_lowercase_hf_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("hf_token", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("hf_token=hf_test_secret_123\n", encoding="utf-8")
    settings = Settings(_env_file=env_file)
    assert settings.hf_token == "hf_test_secret_123"
    assert settings.embedding_dim == 384
    assert settings.chunk_size == 512
    assert settings.chunk_overlap == 64


def test_settings_loads_uppercase_hf_token_and_blank_as_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("hf_token", raising=False)
    upper_env = tmp_path / "upper.env"
    upper_env.write_text("HF_TOKEN=hf_upper_456\n", encoding="utf-8")
    assert Settings(_env_file=upper_env).hf_token == "hf_upper_456"

    blank_env = tmp_path / "blank.env"
    blank_env.write_text("hf_token=   \n", encoding="utf-8")
    assert Settings(_env_file=blank_env).hf_token is None


def test_settings_rejects_invalid_chunk_overlap_and_pricing_json() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, chunk_size=128, chunk_overlap=128)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, pricing_json="[1, 2, 3]")


def test_get_settings_returns_cached_instance() -> None:
    get_settings.cache_clear()
    try:
        first = get_settings()
        second = get_settings()
        assert first is second
    finally:
        get_settings.cache_clear()


async def test_bump_corpus_version_advances_updated_at(db_session) -> None:
    stale_timestamp = datetime(2020, 1, 1, tzinfo=UTC)
    await db_session.execute(
        update(SystemState)
        .where(SystemState.key == CORPUS_VERSION_KEY)
        .values(updated_at=stale_timestamp)
    )
    await db_session.flush()

    repo = CorpusStateRepository(db_session)
    v0 = await repo.get_corpus_version()
    v1 = await repo.bump_corpus_version()
    assert v1 == v0 + 1

    refreshed_at = (
        await db_session.execute(
            select(SystemState.updated_at).where(SystemState.key == CORPUS_VERSION_KEY)
        )
    ).scalar_one()
    assert refreshed_at > stale_timestamp


async def test_db_migration_and_cascade_and_corpus_version(db_session) -> None:
    repo = CorpusStateRepository(db_session)
    v0 = await repo.get_corpus_version()
    v1 = await repo.bump_corpus_version()
    assert v1 == v0 + 1
    assert await repo.get_corpus_version() == v1

    ext_result = await db_session.execute(
        text("SELECT extname FROM pg_extension WHERE extname = 'vector'")
    )
    assert ext_result.scalar_one_or_none() == "vector"

    idx_result = await db_session.execute(
        text(
            "SELECT indexname, indexdef FROM pg_indexes "
            "WHERE tablename = 'chunks' "
            "AND indexname IN ('ix_chunks_embedding_hnsw', 'ix_chunks_tsv_gin')"
        )
    )
    indexes = {row[0]: row[1] for row in idx_result.all()}
    assert "USING hnsw" in indexes["ix_chunks_embedding_hnsw"]
    assert "vector_cosine_ops" in indexes["ix_chunks_embedding_hnsw"]
    assert "USING gin" in indexes["ix_chunks_tsv_gin"]

    paper = Paper(
        arxiv_id="1706.03762",
        title="Attention Is All You Need",
        abstract="Transformer architecture based on attention mechanisms.",
        authors=["Ashish Vaswani"],
        categories=["cs.CL", "cs.LG"],
        published_at=datetime(2017, 6, 12, tzinfo=UTC),
        pdf_url="https://arxiv.org/pdf/1706.03762.pdf",
        content_hash="a" * 64,
        page_count=15,
        ingestion_status="indexed",
    )
    db_session.add(paper)
    await db_session.flush()

    embedding = [0.0] * 384
    embedding[0] = 1.0
    chunk = Chunk(
        paper_id=paper.id,
        passage_id="1706.03762:p1:c0",
        chunk_index=0,
        page_number=1,
        section_title="1 Introduction",
        char_start=0,
        char_end=64,
        text="Recurrent models factor computation along symbol positions.",
        token_count=9,
        embedding=embedding,
        chunk_metadata={"source": "test"},
    )
    db_session.add(chunk)
    await db_session.flush()

    tsv_match = await db_session.execute(
        text(
            "SELECT passage_id FROM chunks "
            "WHERE tsv @@ plainto_tsquery('english', 'recurrent symbol')"
        )
    )
    assert tsv_match.scalar_one() == "1706.03762:p1:c0"

    await db_session.delete(paper)
    await db_session.flush()
    remaining_chunk = await db_session.execute(
        select(Chunk).where(Chunk.passage_id == "1706.03762:p1:c0")
    )
    assert remaining_chunk.scalar_one_or_none() is None


async def test_unique_constraints_and_nullable_metrics(db_session) -> None:
    p1 = Paper(arxiv_id="2005.11401", title="RAG", content_hash="b" * 64)
    p2 = Paper(arxiv_id="2005.11401", title="RAG Duplicate", content_hash="c" * 64)
    db_session.add(p1)
    await db_session.flush()
    db_session.add(p2)
    with pytest.raises(IntegrityError):
        await db_session.flush()
    await db_session.rollback()

    p3 = Paper(arxiv_id="2005.11402", title="Passage Test", content_hash="d" * 64)
    db_session.add(p3)
    await db_session.flush()
    vec = [0.0] * 384
    vec[1] = 1.0
    db_session.add(
        Chunk(
            paper_id=p3.id,
            passage_id="2005.11402:p1:c0",
            chunk_index=0,
            page_number=1,
            char_start=0,
            char_end=10,
            text="First passage text.",
            embedding=vec,
        )
    )
    await db_session.flush()
    db_session.add(
        Chunk(
            paper_id=p3.id,
            passage_id="2005.11402:p1:c0",
            chunk_index=1,
            page_number=1,
            char_start=10,
            char_end=20,
            text="Duplicate passage id.",
            embedding=vec,
        )
    )
    with pytest.raises(IntegrityError):
        await db_session.flush()
    await db_session.rollback()

    job = IngestionJob(
        status="pending",
        requested_arxiv_ids=["2005.11401"],
        total_count=1,
    )
    experiment = Experiment(
        name="baseline-bm25",
        config_id="bm25",
        dataset_version="v1",
        dataset_split="dev",
        config_json={"mode": "bm25", "top_k": 10},
        retrieval_metrics=None,
        generation_metrics=None,
        status="pending",
    )
    db_session.add_all([job, experiment])
    await db_session.flush()

    sample = ExperimentSample(
        experiment_id=experiment.id,
        sample_id="s-001",
        category="single_paper_factual",
        question="What does RAG combine?",
        retrieved_passage_ids=["2005.11401:p1:c0"],
        generated_answer=None,
        metrics_json=None,
        estimated_cost_usd=None,
    )
    telemetry = QueryTelemetry(
        request_id="req-1",
        retrieval_mode="bm25",
        cache_hit=False,
        cold_start=True,
        status_code=200,
        end_to_end_ms=42.5,
        stage_latencies_ms={"bm25": 40.0},
        ttft_ms=None,
        estimated_cost_usd=None,
    )
    db_session.add_all([sample, telemetry])
    await db_session.flush()

    stored_exp = (
        await db_session.execute(select(Experiment).where(Experiment.id == experiment.id))
    ).scalar_one()
    stored_tel = (
        await db_session.execute(select(QueryTelemetry).where(QueryTelemetry.id == telemetry.id))
    ).scalar_one()
    assert stored_exp.generation_metrics is None
    assert stored_tel.ttft_ms is None
    assert stored_tel.estimated_cost_usd is None
    assert not hasattr(QueryTelemetry, "query")
    assert not hasattr(QueryTelemetry, "question")

    await db_session.delete(experiment)
    await db_session.flush()
    remaining_sample = await db_session.execute(
        select(ExperimentSample).where(ExperimentSample.experiment_id == experiment.id)
    )
    assert remaining_sample.scalar_one_or_none() is None


async def test_database_manager_check_connection() -> None:
    live_manager = DatabaseManager(TEST_DATABASE_URL)
    try:
        assert await live_manager.check_connection() is True
    finally:
        await live_manager.close()

    dead_manager = DatabaseManager("postgresql+psycopg://solomon:solomon@127.0.0.1:5999/solomon")
    try:
        assert await dead_manager.check_connection() is False
    finally:
        await dead_manager.close()
