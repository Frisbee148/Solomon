import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.db.repositories import CorpusStateRepository
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.cache import (
    TTLLRUCache,
    make_embedding_cache_key,
    make_retrieval_cache_key,
)
from app.retrieval.config import (
    RetrievalConfig,
    RetrievalMode,
    RetrievalResult,
    RetrievedChunk,
    build_applied_filters_dict,
    clone_retrieval_result,
    normalize_filter_values,
    zero_stage_latencies,
)
from app.retrieval.dense import DenseRetriever
from app.retrieval.embedder import DEFAULT_EMBEDDING_MODEL, QueryEmbedderProtocol
from app.retrieval.fusion import linear_fusion, rrf_fusion
from app.retrieval.query_optimizer import QueryOptimizer
from app.retrieval.reranker import RerankerProtocol, apply_rerank_scores

LLMRewriterFn = Callable[[str], Awaitable[str]]


def _elapsed_ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


class RetrievalOrchestrator:
    def __init__(
        self,
        session: AsyncSession,
        embedder: QueryEmbedderProtocol,
        reranker: RerankerProtocol | None = None,
        *,
        bm25_retriever: BM25Retriever | None = None,
        query_optimizer: QueryOptimizer | None = None,
        embedding_cache: TTLLRUCache[tuple[str, str], list[float]] | None = None,
        retrieval_cache: TTLLRUCache[tuple[int, str, str], RetrievalResult] | None = None,
        llm_rewriter: LLMRewriterFn | None = None,
    ) -> None:
        self._session = session
        self._embedder = embedder
        self._reranker = reranker
        self._bm25 = bm25_retriever or BM25Retriever()
        self._optimizer = query_optimizer or QueryOptimizer()
        self._embedding_cache = (
            embedding_cache
            if embedding_cache is not None
            else TTLLRUCache(max_size=1024, ttl_seconds=600.0)
        )
        self._retrieval_cache = (
            retrieval_cache
            if retrieval_cache is not None
            else TTLLRUCache(max_size=512, ttl_seconds=300.0)
        )
        self._llm_rewriter = llm_rewriter
        self._corpus_state = CorpusStateRepository(session)

    async def retrieve(self, query: str, config: RetrievalConfig) -> RetrievalResult:
        latencies = zero_stage_latencies()
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            return RetrievalResult(
                chunks=[],
                stage_latencies_ms=latencies,
                cache_hit=False,
                applied_filters={},
                rewritten_query="",
            )

        corpus_version = await self._corpus_state.get_corpus_version()
        cache_key = make_retrieval_cache_key(
            corpus_version,
            cleaned_query,
            config.canonical_key(),
        )
        cached = self._retrieval_cache.get(cache_key)
        if cached is not None:
            return clone_retrieval_result(cached, cache_hit=True, zero_latencies=True)

        effective_query, categories, year_from, arxiv_ids = await self._prepare_query_and_filters(
            cleaned_query,
            config,
        )
        applied_filters: dict[str, Any] = build_applied_filters_dict(
            categories,
            year_from,
            arxiv_ids,
        )

        needs_bm25 = config.mode != RetrievalMode.DENSE
        needs_dense = config.mode != RetrievalMode.BM25
        fetch_k = (
            config.top_k
            if config.mode in (RetrievalMode.BM25, RetrievalMode.DENSE)
            else max(config.candidate_k, config.top_k)
        )

        bm25_chunks: list[RetrievedChunk] = []
        if needs_bm25:
            stage_start = time.perf_counter()
            await self._bm25.ensure_synced(self._session, corpus_version)
            bm25_chunks = await asyncio.to_thread(
                self._bm25.search,
                effective_query,
                fetch_k,
                category_filter=categories,
                year_from=year_from,
                arxiv_id_filter=arxiv_ids,
            )
            latencies["bm25"] = _elapsed_ms(stage_start)

        dense_chunks: list[RetrievedChunk] = []
        if needs_dense:
            embed_start = time.perf_counter()
            query_vector = await self._embed_query_cached(effective_query)
            latencies["query_embedding"] = _elapsed_ms(embed_start)

            vector_start = time.perf_counter()
            dense_chunks = await DenseRetriever(self._session).search(
                query_vector,
                fetch_k,
                category_filter=categories,
                year_from=year_from,
                arxiv_id_filter=arxiv_ids,
            )
            latencies["vector"] = _elapsed_ms(vector_start)

        final_chunks = await self._combine_and_rerank(
            effective_query=effective_query,
            bm25_chunks=bm25_chunks,
            dense_chunks=dense_chunks,
            config=config,
            latencies=latencies,
        )

        result = RetrievalResult(
            chunks=final_chunks,
            stage_latencies_ms=latencies,
            cache_hit=False,
            applied_filters=applied_filters,
            rewritten_query=effective_query,
        )
        self._retrieval_cache.set(cache_key, clone_retrieval_result(result, cache_hit=False))
        return result

    async def _prepare_query_and_filters(
        self,
        query: str,
        config: RetrievalConfig,
    ) -> tuple[str, list[str] | None, int | None, list[str] | None]:
        effective_query = query
        categories, year_from, arxiv_ids = normalize_filter_values(
            config.category_filter,
            config.year_from,
            config.arxiv_id_filter,
        )
        is_optimized = config.mode == RetrievalMode.OPTIMIZED
        should_extract_filters = is_optimized or config.use_metadata_filter
        should_expand = is_optimized or config.use_query_expansion

        if should_extract_filters or should_expand:
            optimized = self._optimizer.optimize(query)
            if should_expand:
                effective_query = optimized.rewritten_query
            if should_extract_filters:
                if categories is None:
                    categories = optimized.category_filter
                if year_from is None:
                    year_from = optimized.year_from
                if arxiv_ids is None:
                    arxiv_ids = optimized.arxiv_id_filter

        if config.use_llm_rewrite and self._llm_rewriter is not None:
            rewritten = (await self._llm_rewriter(effective_query)).strip()
            if rewritten:
                effective_query = rewritten

        categories, year_from, arxiv_ids = normalize_filter_values(
            categories,
            year_from,
            arxiv_ids,
        )
        return effective_query, categories, year_from, arxiv_ids

    async def _embed_query_cached(self, query: str) -> list[float]:
        model_name = getattr(self._embedder, "model_name", DEFAULT_EMBEDDING_MODEL)
        embed_key = make_embedding_cache_key(model_name, query)
        cached_vec = self._embedding_cache.get(embed_key)
        if cached_vec is not None:
            return list(cached_vec)
        vector = await asyncio.to_thread(self._embedder.embed_query, query)
        vec_list = [float(value) for value in vector]
        self._embedding_cache.set(embed_key, vec_list)
        return list(vec_list)

    async def _combine_and_rerank(
        self,
        *,
        effective_query: str,
        bm25_chunks: list[RetrievedChunk],
        dense_chunks: list[RetrievedChunk],
        config: RetrievalConfig,
        latencies: dict[str, float],
    ) -> list[RetrievedChunk]:
        if config.mode == RetrievalMode.BM25:
            return bm25_chunks[: config.top_k]
        if config.mode == RetrievalMode.DENSE:
            return dense_chunks[: config.top_k]
        if config.mode == RetrievalMode.HYBRID:
            fusion_start = time.perf_counter()
            fused = linear_fusion(
                dense_chunks,
                bm25_chunks,
                alpha=config.alpha,
                top_k=config.top_k,
            )
            latencies["fusion"] = _elapsed_ms(fusion_start)
            return fused
        if config.mode == RetrievalMode.HYBRID_RRF:
            fusion_start = time.perf_counter()
            fused = rrf_fusion(
                [dense_chunks, bm25_chunks],
                rrf_k=config.rrf_k,
                top_k=config.top_k,
            )
            latencies["fusion"] = _elapsed_ms(fusion_start)
            return fused

        rerank_enabled = config.use_reranker and self._reranker is not None
        fusion_limit = max(config.candidate_k, config.top_k) if rerank_enabled else config.top_k
        fusion_start = time.perf_counter()
        candidates = rrf_fusion(
            [dense_chunks, bm25_chunks],
            rrf_k=config.rrf_k,
            top_k=fusion_limit,
        )
        latencies["fusion"] = _elapsed_ms(fusion_start)

        if not rerank_enabled or not candidates or self._reranker is None:
            return candidates[: config.top_k]

        rerank_start = time.perf_counter()
        passages = [chunk.text for chunk in candidates]
        scores = await asyncio.to_thread(self._reranker.score_pairs, effective_query, passages)
        reranked = apply_rerank_scores(candidates, scores, config.top_k)
        latencies["rerank"] = _elapsed_ms(rerank_start)
        return reranked
