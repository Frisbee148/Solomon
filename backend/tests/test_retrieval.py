import hashlib
import math
import sys
import threading
import uuid
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.v1.papers import get_db_session
from app.api.v1.retrieve import get_retrieval_orchestrator
from app.api.v1.retrieve import router as retrieve_router
from app.db.models import Chunk, Paper
from app.db.repositories import CorpusStateRepository
from app.ingestion.pipeline import EmbedderProtocol
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.cache import TTLLRUCache
from app.retrieval.config import RetrievalConfig, RetrievalMode, RetrievedChunk
from app.retrieval.dense import DenseRetriever
from app.retrieval.embedder import SentenceTransformerEmbedder
from app.retrieval.fusion import linear_fusion, rrf_fusion
from app.retrieval.orchestrator import RetrievalOrchestrator
from app.retrieval.query_optimizer import QueryOptimizer
from app.retrieval.reranker import CrossEncoderReranker, RerankerProtocol

EXPECTED_STAGE_KEYS = {"query_embedding", "bm25", "vector", "fusion", "rerank"}


def make_topic_vector(text: str, dim: int = 384) -> list[float]:
    lowered = text.lower()
    vec = [0.0] * dim
    keywords = [
        "attention",
        "transformer",
        "rag",
        "retrieval",
        "lora",
        "adapter",
        "rrf",
        "fusion",
        "bm25",
        "sparse",
        "diffusion",
        "vision",
        "vit",
        "rlhf",
        "dpo",
        "moe",
        "peft",
        "cot",
        "kv",
        "llm",
        "nlp",
    ]
    matched = False
    for idx, word in enumerate(keywords):
        if word in lowered:
            vec[idx] = 1.0
            matched = True
    if not matched:
        digest = hashlib.sha256(lowered.encode("utf-8")).digest()
        for idx in range(32, 64):
            vec[idx] = (digest[idx % len(digest)] / 255.0) + 0.01
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class FakeEmbedder:
    def __init__(self, dim: int = 384, model_name: str = "fake-bge-small") -> None:
        self._dim = dim
        self.model_name = model_name
        self.query_calls: list[str] = []
        self.batch_calls: list[list[str]] = []
        self._lock = threading.Lock()

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        with self._lock:
            self.batch_calls.append(list(texts))
        return [make_topic_vector(text, self._dim) for text in texts]

    def embed_query(self, query: str) -> list[float]:
        with self._lock:
            self.query_calls.append(query)
        return make_topic_vector(query, self._dim)


class FakeReranker:
    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str]]] = []
        self._lock = threading.Lock()

    def score_pairs(self, query: str, passages: list[str]) -> list[float]:
        with self._lock:
            self.calls.append((query, list(passages)))
        q_tokens = set(query.lower().split())
        scores: list[float] = []
        for passage in passages:
            p_tokens = set(passage.lower().split())
            overlap = len(q_tokens & p_tokens)
            boost = 5.0 if "exact target" in passage.lower() else 0.0
            scores.append(float(overlap) + boost)
        return scores


def make_chunk(
    passage_id: str,
    score: float,
    rank: int,
    text: str = "sample text",
    arxiv_id: str = "2301.00001",
    title: str = "Sample Paper",
    page_number: int = 1,
    section_title: str = "Introduction",
) -> RetrievedChunk:
    return RetrievedChunk(
        passage_id=passage_id,
        paper_id=str(uuid.uuid4()),
        arxiv_id=arxiv_id,
        title=title,
        page_number=page_number,
        section_title=section_title,
        text=text,
        score=score,
        rank=rank,
        metadata={"source": "test"},
    )


async def seed_corpus(session: AsyncSession) -> dict[str, str]:
    papers_data = [
        {
            "arxiv_id": "1706.03762",
            "title": "Attention Is All You Need",
            "categories": ["cs.CL", "cs.LG"],
            "published_at": datetime(2017, 6, 12, tzinfo=UTC),
            "chunks": [
                (
                    "1706.03762:p1:c0",
                    1,
                    "Abstract",
                    "Transformer attention replaces recurrence with self attention layers.",
                ),
                (
                    "1706.03762:p2:c1",
                    2,
                    "Method",
                    "Scaled dot product attention computes token weights using keys and queries.",
                ),
            ],
        },
        {
            "arxiv_id": "2005.11401",
            "title": "Retrieval Augmented Generation for Knowledge Tasks",
            "categories": ["cs.CL"],
            "published_at": datetime(2020, 5, 22, tzinfo=UTC),
            "chunks": [
                (
                    "2005.11401:p1:c0",
                    1,
                    "Introduction",
                    "RAG retrieval augmented generation pairs dense retrieval with a generator.",
                ),
                (
                    "2005.11401:p3:c1",
                    3,
                    "Fusion",
                    "RRF reciprocal rank fusion merges sparse BM25 and dense retrieval ranks.",
                ),
            ],
        },
        {
            "arxiv_id": "2106.09685",
            "title": "LoRA Low Rank Adaptation of Large Language Models",
            "categories": ["cs.LG", "stat.ML"],
            "published_at": datetime(2021, 6, 17, tzinfo=UTC),
            "chunks": [
                (
                    "2106.09685:p1:c0",
                    1,
                    "Method",
                    "LoRA low rank adaptation injects trainable matrices into transformer LLM.",
                ),
                (
                    "2106.09685:p4:c1",
                    4,
                    "Results",
                    "Exact target LoRA PEFT matches full fine tuning with fewer parameters.",
                ),
            ],
        },
        {
            "arxiv_id": "2310.06825",
            "title": "",
            "categories": [],
            "published_at": None,
            "chunks": [
                (
                    "2310.06825:p1:c0",
                    1,
                    "",
                    "Mixture of experts MoE routing improves RAG retrieval efficiency.",
                ),
            ],
        },
    ]

    passage_map: dict[str, str] = {}
    for item in papers_data:
        paper = Paper(
            arxiv_id=item["arxiv_id"],
            title=item["title"],
            abstract="",
            authors=[],
            categories=item["categories"],
            published_at=item["published_at"],
            ingestion_status="indexed",
        )
        session.add(paper)
        await session.flush()
        for idx, (pid, page_no, section, text) in enumerate(item["chunks"]):
            chunk = Chunk(
                paper_id=paper.id,
                passage_id=pid,
                chunk_index=idx,
                page_number=page_no,
                section_title=section,
                char_start=0,
                char_end=len(text),
                text=text,
                token_count=len(text.split()),
                embedding=make_topic_vector(text),
                chunk_metadata={},
            )
            session.add(chunk)
            passage_map[pid] = text

    await CorpusStateRepository(session).bump_corpus_version()
    await session.flush()
    return passage_map


def test_rrf_fusion_exact_formula_and_deduplication() -> None:
    dense_list = [
        make_chunk("p1", 0.9, 1),
        make_chunk("p2", 0.8, 2),
        make_chunk("p1", 0.7, 3),
        make_chunk("p3", 0.6, 4),
    ]
    bm25_list = [
        make_chunk("p2", 4.5, 1),
        make_chunk("p4", 3.0, 2),
        make_chunk("p1", 2.0, 3),
        make_chunk("p2", 1.0, 4),
    ]

    fused = rrf_fusion([dense_list, bm25_list], rrf_k=60, top_k=10)
    by_id = {chunk.passage_id: chunk for chunk in fused}

    assert [chunk.passage_id for chunk in fused] == ["p2", "p1", "p4", "p3"]
    assert [chunk.rank for chunk in fused] == [1, 2, 3, 4]
    assert by_id["p2"].score == pytest.approx(1.0 / 62 + 1.0 / 61, abs=1e-12)
    assert by_id["p1"].score == pytest.approx(1.0 / 61 + 1.0 / 63, abs=1e-12)
    assert by_id["p4"].score == pytest.approx(1.0 / 62, abs=1e-12)
    assert by_id["p3"].score == pytest.approx(1.0 / 63, abs=1e-12)


def test_linear_fusion_minmax_alpha_and_deduplication() -> None:
    dense_list = [
        make_chunk("a", 0.8, 1),
        make_chunk("b", 0.4, 2),
        make_chunk("a", 0.1, 3),
    ]
    bm25_list = [
        make_chunk("b", 10.0, 1),
        make_chunk("c", 2.0, 2),
    ]

    fused = linear_fusion(dense_list, bm25_list, alpha=0.6, top_k=10)
    scores = {chunk.passage_id: chunk.score for chunk in fused}

    assert len(fused) == 3
    assert scores["a"] == pytest.approx(0.6 * 1.0 + 0.4 * 0.0, abs=1e-12)
    assert scores["b"] == pytest.approx(0.6 * 0.0 + 0.4 * 1.0, abs=1e-12)
    assert scores["c"] == pytest.approx(0.0, abs=1e-12)
    assert [chunk.passage_id for chunk in fused] == ["a", "b", "c"]

    single = linear_fusion([make_chunk("solo", 0.42, 1)], [], alpha=0.5, top_k=5)
    assert len(single) == 1
    assert single[0].score == pytest.approx(0.5, abs=1e-12)


def test_ttl_lru_cache_eviction_and_expiration() -> None:
    now = [100.0]
    cache: TTLLRUCache[str, int] = TTLLRUCache(max_size=2, ttl_seconds=10.0, clock=lambda: now[0])

    cache.set("a", 1)
    cache.set("b", 2)
    assert cache.get("a") == 1
    cache.set("c", 3)

    assert cache.get("b") is None
    assert cache.get("a") == 1
    assert cache.get("c") == 3

    now[0] = 110.0
    assert cache.get("a") is None
    assert cache.get("c") is None
    stats = cache.stats()
    assert stats["hits"] == 3
    assert stats["misses"] == 3
    assert stats["evictions"] == 1


def test_query_optimizer_extracts_filters_and_expands_acronyms() -> None:
    optimizer = QueryOptimizer()
    optimized = optimizer.optimize(
        "Compare RAG LoRA RRF LLM NLP RLHF DPO MoE ViT PEFT KV CoT "
        "in cs.CL stat.ML papers since 2022 referencing 2301.12345v2"
    )

    assert optimized.category_filter == ["cs.CL", "stat.ML"]
    assert optimized.year_from == 2022
    assert optimized.arxiv_id_filter == ["2301.12345"]
    lowered = optimized.rewritten_query.lower()
    expected_expansions = [
        "retrieval augmented generation",
        "low rank adaptation",
        "reciprocal rank fusion",
        "large language model",
        "natural language processing",
        "reinforcement learning from human feedback",
        "direct preference optimization",
        "mixture of experts",
        "vision transformer",
        "parameter efficient fine tuning",
        "key value",
        "chain of thought",
    ]
    for phrase in expected_expansions:
        assert phrase in lowered

    no_false_year = optimizer.optimize("Summarize 1706.03762 before 2020")
    assert no_false_year.arxiv_id_filter == ["1706.03762"]
    assert no_false_year.year_from is None

    no_duplicate = optimizer.optimize("Explain RAG retrieval augmented generation")
    assert no_duplicate.rewritten_query.lower().count("retrieval augmented generation") == 1

    plus_year = optimizer.optimize("2023+ cs.cl papers on CoT")
    assert plus_year.year_from == 2023
    assert plus_year.category_filter == ["cs.CL"]


def test_embedder_lazy_singleton_and_protocol(monkeypatch: pytest.MonkeyPatch) -> None:
    init_calls: list[tuple[str, str]] = []
    encode_calls: list[tuple[list[str], bool]] = []

    class DummyModel:
        def __init__(self, model_name: str, device: str = "cpu") -> None:
            init_calls.append((model_name, device))

        def encode(
            self,
            texts: list[str],
            *,
            batch_size: int = 32,
            normalize_embeddings: bool = True,
            show_progress_bar: bool = False,
        ) -> list[list[float]]:
            encode_calls.append((list(texts), normalize_embeddings))
            return [[1.0, 0.0, 0.0] for _ in texts]

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=DummyModel),
    )
    import app.retrieval.embedder as embedder_mod

    monkeypatch.setattr(embedder_mod, "_MODEL_CACHE", {})

    def accept_embedder(embedder: EmbedderProtocol) -> list[list[float]]:
        return embedder.embed_texts(["passage text"])

    embedder_a = SentenceTransformerEmbedder(model_name="BAAI/bge-small-en-v1.5")
    embedder_b = SentenceTransformerEmbedder(model_name="BAAI/bge-small-en-v1.5")
    assert init_calls == []

    doc_vecs = accept_embedder(embedder_a)
    query_vec = embedder_b.embed_query("search query")

    assert len(init_calls) == 1
    assert doc_vecs == [[1.0, 0.0, 0.0]]
    assert query_vec == [1.0, 0.0, 0.0]
    assert encode_calls[0][0] == ["passage text"]
    assert encode_calls[0][1] is True
    assert encode_calls[1][0][0].startswith("Represent this sentence")
    assert encode_calls[1][0][0].endswith("search query")
    assert embedder_a.embed_texts([]) == []


def test_reranker_lazy_singleton_and_protocol(monkeypatch: pytest.MonkeyPatch) -> None:
    init_calls: list[tuple[str, str]] = []

    class DummyCrossEncoder:
        def __init__(self, model_name: str, device: str = "cpu") -> None:
            init_calls.append((model_name, device))

        def predict(
            self,
            pairs: list[tuple[str, str]],
            *,
            batch_size: int = 32,
            show_progress_bar: bool = False,
        ) -> list[float]:
            return [float(len(passage)) for _, passage in pairs]

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(CrossEncoder=DummyCrossEncoder),
    )
    import app.retrieval.reranker as reranker_mod

    monkeypatch.setattr(reranker_mod, "_RERANKER_CACHE", {})

    reranker_a = CrossEncoderReranker(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
    reranker_b = CrossEncoderReranker(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
    assert isinstance(reranker_a, RerankerProtocol)
    assert init_calls == []

    chunks = [
        make_chunk("short", 0.9, 1, text="tiny"),
        make_chunk("long", 0.1, 2, text="a much longer passage with details"),
    ]
    reranked = reranker_b.rerank("query", chunks, top_k=1)

    assert len(init_calls) == 1
    assert len(reranked) == 1
    assert reranked[0].passage_id == "long"
    assert reranked[0].rank == 1
    assert reranked[0].score == pytest.approx(float(len("a much longer passage with details")))
    assert reranker_a.score_pairs("q", []) == []


async def test_all_six_modes_return_ranked_chunks_and_stage_keys(
    db_session: AsyncSession,
) -> None:
    await seed_corpus(db_session)
    embedder = FakeEmbedder()
    reranker = FakeReranker()
    orchestrator = RetrievalOrchestrator(
        session=db_session,
        embedder=embedder,
        reranker=reranker,
        bm25_retriever=BM25Retriever(),
    )

    for mode in RetrievalMode:
        config = RetrievalConfig(mode=mode, top_k=5, candidate_k=20, rrf_k=60, alpha=0.5)
        result = await orchestrator.retrieve("RAG LoRA attention", config)

        assert set(result.stage_latencies_ms.keys()) == EXPECTED_STAGE_KEYS
        assert all(value >= 0.0 for value in result.stage_latencies_ms.values())
        assert result.cache_hit is False
        assert len(result.chunks) >= 1
        assert [c.rank for c in result.chunks] == list(range(1, len(result.chunks) + 1))
        passage_ids = [c.passage_id for c in result.chunks]
        assert len(passage_ids) == len(set(passage_ids))

        if mode == RetrievalMode.OPTIMIZED:
            assert "retrieval augmented generation" in result.rewritten_query.lower()
            assert "low rank adaptation" in result.rewritten_query.lower()


async def test_orchestrator_hybrid_rrf_matches_exact_hand_calculation(
    db_session: AsyncSession,
) -> None:
    await seed_corpus(db_session)
    embedder = FakeEmbedder()
    bm25 = BM25Retriever()
    corpus_version = await CorpusStateRepository(db_session).get_corpus_version()
    await bm25.ensure_synced(db_session, corpus_version)

    query = "RAG retrieval BM25 attention"
    bm25_list = bm25.search(query, top_k=20)
    dense_list = await DenseRetriever(db_session).search(embedder.embed_query(query), top_k=20)

    expected: dict[str, float] = {}
    for ranked in (dense_list, bm25_list):
        for pos, chunk in enumerate(ranked, start=1):
            expected[chunk.passage_id] = expected.get(chunk.passage_id, 0.0) + 1.0 / (60 + pos)

    orchestrator = RetrievalOrchestrator(
        session=db_session,
        embedder=embedder,
        reranker=None,
        bm25_retriever=bm25,
    )
    result = await orchestrator.retrieve(
        query,
        RetrievalConfig(mode=RetrievalMode.HYBRID_RRF, top_k=5, candidate_k=20, rrf_k=60),
    )

    assert len(result.chunks) > 0
    for chunk in result.chunks:
        assert chunk.score == pytest.approx(expected[chunk.passage_id], abs=1e-12)


async def test_empty_corpus_and_non_matching_filters_return_empty(
    db_session: AsyncSession,
) -> None:
    orchestrator = RetrievalOrchestrator(
        session=db_session,
        embedder=FakeEmbedder(),
        reranker=FakeReranker(),
        bm25_retriever=BM25Retriever(),
    )
    for mode in RetrievalMode:
        result = await orchestrator.retrieve("attention transformer", RetrievalConfig(mode=mode))
        assert result.chunks == []
        assert set(result.stage_latencies_ms.keys()) == EXPECTED_STAGE_KEYS

    blank = await orchestrator.retrieve("   ", RetrievalConfig(mode=RetrievalMode.DENSE))
    assert blank.chunks == []
    assert set(blank.stage_latencies_ms.keys()) == EXPECTED_STAGE_KEYS

    await seed_corpus(db_session)
    for mode in RetrievalMode:
        no_match = await orchestrator.retrieve(
            "RAG LoRA",
            RetrievalConfig(mode=mode, category_filter=["astro-ph.CO"]),
        )
        assert no_match.chunks == []
        assert no_match.applied_filters["category_filter"] == ["astro-ph.CO"]

        future_year = await orchestrator.retrieve(
            "RAG LoRA",
            RetrievalConfig(mode=mode, year_from=2099),
        )
        assert future_year.chunks == []
        assert future_year.applied_filters["year_from"] == 2099


async def test_metadata_filters_consistent_across_bm25_and_dense(
    db_session: AsyncSession,
) -> None:
    await seed_corpus(db_session)
    embedder = FakeEmbedder()
    bm25 = BM25Retriever()
    orchestrator = RetrievalOrchestrator(
        session=db_session,
        embedder=embedder,
        reranker=FakeReranker(),
        bm25_retriever=bm25,
    )

    bm25_res = await orchestrator.retrieve(
        "LoRA transformer",
        RetrievalConfig(
            mode=RetrievalMode.BM25,
            category_filter=["stat.ML"],
            year_from=2021,
            arxiv_id_filter=["2106.09685v1"],
        ),
    )
    dense_res = await orchestrator.retrieve(
        "LoRA transformer",
        RetrievalConfig(
            mode=RetrievalMode.DENSE,
            category_filter=["stat.ML"],
            year_from=2021,
            arxiv_id_filter=["2106.09685v1"],
        ),
    )

    assert len(bm25_res.chunks) == 2
    assert len(dense_res.chunks) == 2
    assert {c.arxiv_id for c in bm25_res.chunks} == {"2106.09685"}
    assert {c.arxiv_id for c in dense_res.chunks} == {"2106.09685"}


async def test_bm25_ensure_synced_no_downgrade_and_offloads_tokenization(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.retrieval.bm25 as bm25_mod

    await seed_corpus(db_session)
    main_thread_id = threading.get_ident()
    tokenize_threads: list[int] = []
    real_tokenize = bm25_mod.tokenize_text

    def spy_tokenize(text: str) -> list[str]:
        tokenize_threads.append(threading.get_ident())
        return real_tokenize(text)

    monkeypatch.setattr(bm25_mod, "tokenize_text", spy_tokenize)

    bm25 = BM25Retriever()
    await bm25.ensure_synced(db_session, corpus_version=5)
    assert tokenize_threads
    assert all(thread_id != main_thread_id for thread_id in tokenize_threads)
    assert bm25._snapshot is not None
    assert bm25._snapshot.corpus_version == 5
    original_snapshot = bm25._snapshot

    class FailingSession:
        async def execute(self, *_args, **_kwargs):
            raise AssertionError("stale corpus_version must not re-query DB")

    await bm25.ensure_synced(FailingSession(), corpus_version=4)
    assert bm25._snapshot is original_snapshot
    assert bm25._snapshot.corpus_version == 5


async def test_dense_retriever_skips_nan_cosine_distance_for_zero_vector(
    db_session: AsyncSession,
) -> None:
    paper = Paper(
        arxiv_id="2402.00001",
        title="Zero Vector Paper",
        abstract="",
        authors=[],
        categories=["cs.LG"],
        published_at=datetime(2024, 2, 1, tzinfo=UTC),
        ingestion_status="indexed",
    )
    db_session.add(paper)
    await db_session.flush()
    text = "Zero magnitude embedding edge case."
    db_session.add(
        Chunk(
            paper_id=paper.id,
            passage_id="2402.00001:p1:c0",
            chunk_index=0,
            page_number=1,
            section_title="Abstract",
            char_start=0,
            char_end=len(text),
            text=text,
            token_count=5,
            embedding=[0.0] * 384,
            chunk_metadata={},
        )
    )
    await db_session.flush()

    results = await DenseRetriever(db_session).search(make_topic_vector("attention"), top_k=5)
    assert results == []


async def test_missing_paper_metadata_and_small_corpus_bm25(db_session: AsyncSession) -> None:
    paper = Paper(
        arxiv_id="2401.99999",
        title="",
        abstract="",
        authors=[],
        categories=[],
        published_at=None,
        ingestion_status="indexed",
    )
    db_session.add(paper)
    await db_session.flush()
    text = "LoRA adapter improves attention efficiency."
    db_session.add(
        Chunk(
            paper_id=paper.id,
            passage_id="2401.99999:p1:c0",
            chunk_index=0,
            page_number=1,
            section_title="",
            char_start=0,
            char_end=len(text),
            text=text,
            token_count=5,
            embedding=make_topic_vector(text),
            chunk_metadata={},
        )
    )
    await CorpusStateRepository(db_session).bump_corpus_version()
    await db_session.flush()

    orchestrator = RetrievalOrchestrator(
        session=db_session,
        embedder=FakeEmbedder(),
        reranker=FakeReranker(),
        bm25_retriever=BM25Retriever(),
    )

    bm25_hit = await orchestrator.retrieve("LoRA", RetrievalConfig(mode=RetrievalMode.BM25))
    assert len(bm25_hit.chunks) == 1
    assert bm25_hit.chunks[0].title == ""
    assert bm25_hit.chunks[0].section_title == ""
    assert bm25_hit.chunks[0].score > 0.0

    bm25_miss = await orchestrator.retrieve(
        "quantumchromodynamics",
        RetrievalConfig(mode=RetrievalMode.BM25),
    )
    assert bm25_miss.chunks == []


async def test_caches_hit_isolate_mutations_and_invalidate_on_corpus_bump(
    db_session: AsyncSession,
) -> None:
    await seed_corpus(db_session)
    embedder = FakeEmbedder()
    reranker = FakeReranker()
    bm25 = BM25Retriever()
    embedding_cache: TTLLRUCache[tuple[str, str], list[float]] = TTLLRUCache(
        max_size=64, ttl_seconds=60.0
    )
    retrieval_cache: TTLLRUCache = TTLLRUCache(max_size=64, ttl_seconds=60.0)

    orchestrator = RetrievalOrchestrator(
        session=db_session,
        embedder=embedder,
        reranker=reranker,
        bm25_retriever=bm25,
        embedding_cache=embedding_cache,
        retrieval_cache=retrieval_cache,
    )

    config = RetrievalConfig(mode=RetrievalMode.HYBRID_RERANK, top_k=5)
    first = await orchestrator.retrieve("LoRA transformer", config)
    assert first.cache_hit is False
    assert len(embedder.query_calls) == 1
    assert len(reranker.calls) == 1

    original_score = first.chunks[0].score
    first.chunks[0].score = -999.0
    first.chunks.clear()

    second = await orchestrator.retrieve("  lora   transformer ", config)
    assert second.cache_hit is True
    assert len(embedder.query_calls) == 1
    assert len(reranker.calls) == 1
    assert len(second.chunks) >= 1
    assert second.chunks[0].score == pytest.approx(original_score)
    assert all(value == 0.0 for value in second.stage_latencies_ms.values())

    different_mode = await orchestrator.retrieve(
        "LoRA transformer",
        RetrievalConfig(mode=RetrievalMode.DENSE, top_k=5),
    )
    assert different_mode.cache_hit is False
    assert len(embedder.query_calls) == 1

    new_paper = Paper(
        arxiv_id="2412.11111",
        title="Fresh LoRA Paper",
        abstract="",
        authors=[],
        categories=["cs.LG"],
        published_at=datetime(2024, 12, 1, tzinfo=UTC),
        ingestion_status="indexed",
    )
    db_session.add(new_paper)
    await db_session.flush()
    fresh_text = "Exact target fresh LoRA transformer breakthrough."
    db_session.add(
        Chunk(
            paper_id=new_paper.id,
            passage_id="2412.11111:p1:c0",
            chunk_index=0,
            page_number=1,
            section_title="Abstract",
            char_start=0,
            char_end=len(fresh_text),
            text=fresh_text,
            token_count=6,
            embedding=make_topic_vector(fresh_text),
            chunk_metadata={},
        )
    )
    await CorpusStateRepository(db_session).bump_corpus_version()
    await db_session.flush()

    after_bump = await orchestrator.retrieve("LoRA transformer", config)
    assert after_bump.cache_hit is False
    assert len(reranker.calls) == 2
    assert any(c.passage_id == "2412.11111:p1:c0" for c in after_bump.chunks)


async def test_orchestrator_optional_llm_rewrite_hook(db_session: AsyncSession) -> None:
    await seed_corpus(db_session)
    seen_queries: list[str] = []

    async def fake_rewrite(raw_query: str) -> str:
        seen_queries.append(raw_query)
        return "LoRA adapter PEFT"

    orchestrator = RetrievalOrchestrator(
        session=db_session,
        embedder=FakeEmbedder(),
        reranker=FakeReranker(),
        bm25_retriever=BM25Retriever(),
        llm_rewriter=fake_rewrite,
    )

    result = await orchestrator.retrieve(
        "adapter tuning",
        RetrievalConfig(mode=RetrievalMode.OPTIMIZED, use_llm_rewrite=True, top_k=3),
    )
    assert len(seen_queries) == 1
    assert result.rewritten_query == "LoRA adapter PEFT"
    assert any(c.arxiv_id == "2106.09685" for c in result.chunks)


async def test_retrieve_api_endpoint_and_validation(db_session: AsyncSession) -> None:
    await seed_corpus(db_session)
    embedder = FakeEmbedder()
    reranker = FakeReranker()
    bm25 = BM25Retriever()
    embedding_cache: TTLLRUCache[tuple[str, str], list[float]] = TTLLRUCache(
        max_size=64, ttl_seconds=60.0
    )
    retrieval_cache: TTLLRUCache = TTLLRUCache(max_size=64, ttl_seconds=60.0)

    app = FastAPI()
    app.include_router(retrieve_router)

    async def override_db():
        yield db_session

    def override_orchestrator() -> RetrievalOrchestrator:
        return RetrievalOrchestrator(
            session=db_session,
            embedder=embedder,
            reranker=reranker,
            bm25_retriever=bm25,
            embedding_cache=embedding_cache,
            retrieval_cache=retrieval_cache,
        )

    app.dependency_overrides[get_db_session] = override_db
    app.dependency_overrides[get_retrieval_orchestrator] = override_orchestrator

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/retrieve/",
            json={"query": "RAG LoRA", "mode": "hybrid_rerank", "top_k": 3},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["mode"] == "hybrid_rerank"
        assert data["cache_hit"] is False
        assert set(data["stage_latencies_ms"].keys()) == EXPECTED_STAGE_KEYS
        assert len(data["chunks"]) == 3

        repeat = await client.post(
            "/api/v1/retrieve/",
            json={"query": "rag lora", "mode": "hybrid_rerank", "top_k": 3},
        )
        assert repeat.status_code == 200
        assert repeat.json()["cache_hit"] is True

        bad_query = await client.post(
            "/api/v1/retrieve/",
            json={"query": "   ", "mode": "bm25"},
        )
        assert bad_query.status_code == 422

        bad_alpha = await client.post(
            "/api/v1/retrieve/",
            json={"query": "RAG", "mode": "hybrid", "alpha": 1.5},
        )
        assert bad_alpha.status_code == 422

        bad_mode = await client.post(
            "/api/v1/retrieve/",
            json={"query": "RAG", "mode": "invalid_mode"},
        )
        assert bad_mode.status_code == 422
