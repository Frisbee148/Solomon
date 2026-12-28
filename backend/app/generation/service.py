import contextlib
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from app.generation.citation_verifier import CitationVerificationReport, ClaimVerifier
from app.generation.llm_client import LLMClientProtocol, LLMResponse
from app.generation.prompts import (
    ABSTENTION_PHRASE,
    CitationRecord,
    build_rag_messages,
)
from app.retrieval.config import (
    STAGE_LATENCY_KEYS,
    RetrievalConfig,
    RetrievalMode,
    RetrievalResult,
    RetrievedChunk,
)

GENERATION_STAGE_LATENCY_KEYS: tuple[str, ...] = (
    "query_embedding",
    "bm25",
    "vector",
    "fusion",
    "rerank",
    "context_construction",
    "llm_ttft",
    "llm_generation",
    "end_to_end",
)


class RetrieverProtocol(Protocol):
    async def retrieve(self, query: str, config: RetrievalConfig) -> RetrievalResult: ...


@dataclass
class RAGAnswer:
    query: str
    mode: RetrievalMode
    answer: str
    citations: list[CitationRecord]
    abstained: bool
    stage_latencies_ms: dict[str, float | None]
    input_tokens: int
    output_tokens: int
    model: str | None
    provider: str | None
    cache_hit: bool
    applied_filters: dict[str, Any]
    rewritten_query: str
    retrieved_chunks: list[RetrievedChunk]
    verification: CitationVerificationReport | None = None


@dataclass(frozen=True)
class RAGStreamEvent:
    event_type: Literal["token", "done"]
    delta: str = ""
    answer: RAGAnswer | None = None


def _elapsed_ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


def _base_latencies(retrieval_latencies: dict[str, float]) -> dict[str, float | None]:
    latencies: dict[str, float | None] = {key: 0.0 for key in GENERATION_STAGE_LATENCY_KEYS}
    for key in STAGE_LATENCY_KEYS:
        latencies[key] = float(retrieval_latencies.get(key, 0.0))
    latencies["llm_ttft"] = None
    return latencies


class RAGGenerationService:
    def __init__(
        self,
        retriever: RetrieverProtocol,
        llm_client: LLMClientProtocol,
        claim_verifier: ClaimVerifier | None = None,
    ) -> None:
        self._retriever = retriever
        self._llm_client = llm_client
        self._claim_verifier = claim_verifier if claim_verifier is not None else ClaimVerifier()

    async def answer(
        self,
        query: str,
        config: RetrievalConfig,
        stream: bool = False,
        *,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        timeout_s: float | None = None,
    ) -> RAGAnswer:
        request_start = time.perf_counter()
        retrieval_result = await self._retriever.retrieve(query, config)
        latencies = _base_latencies(retrieval_result.stage_latencies_ms)

        if not retrieval_result.chunks:
            return self._build_empty_abstention(
                query=query,
                config=config,
                retrieval_result=retrieval_result,
                latencies=latencies,
                request_start=request_start,
            )

        context_start = time.perf_counter()
        messages = build_rag_messages(query, retrieval_result.chunks)
        latencies["context_construction"] = _elapsed_ms(context_start)

        if stream:
            llm_response: LLMResponse | None = None
            async with contextlib.aclosing(
                self._llm_client.stream(
                    messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    timeout_s=timeout_s,
                )
            ) as llm_stream:
                async for event in llm_stream:
                    if event.event_type == "done":
                        llm_response = event.response
            if llm_response is None:
                raise RuntimeError("LLM stream finished without a completion event")
        else:
            llm_response = await self._llm_client.complete(
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                timeout_s=timeout_s,
            )

        return await self._finalize_answer(
            query=query,
            config=config,
            retrieval_result=retrieval_result,
            llm_response=llm_response,
            latencies=latencies,
            request_start=request_start,
        )

    async def stream_answer(
        self,
        query: str,
        config: RetrievalConfig,
        *,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        timeout_s: float | None = None,
    ) -> AsyncIterator[RAGStreamEvent]:
        request_start = time.perf_counter()
        retrieval_result = await self._retriever.retrieve(query, config)
        latencies = _base_latencies(retrieval_result.stage_latencies_ms)

        if not retrieval_result.chunks:
            empty_answer = self._build_empty_abstention(
                query=query,
                config=config,
                retrieval_result=retrieval_result,
                latencies=latencies,
                request_start=request_start,
            )
            yield RAGStreamEvent(event_type="done", answer=empty_answer)
            return

        context_start = time.perf_counter()
        messages = build_rag_messages(query, retrieval_result.chunks)
        latencies["context_construction"] = _elapsed_ms(context_start)

        llm_response: LLMResponse | None = None
        async with contextlib.aclosing(
            self._llm_client.stream(
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                timeout_s=timeout_s,
            )
        ) as llm_stream:
            async for event in llm_stream:
                if event.event_type == "token":
                    yield RAGStreamEvent(event_type="token", delta=event.delta)
                elif event.event_type == "done":
                    llm_response = event.response

        if llm_response is None:
            raise RuntimeError("LLM stream finished without a completion event")

        final_answer = await self._finalize_answer(
            query=query,
            config=config,
            retrieval_result=retrieval_result,
            llm_response=llm_response,
            latencies=latencies,
            request_start=request_start,
        )
        yield RAGStreamEvent(event_type="done", answer=final_answer)

    def _build_empty_abstention(
        self,
        *,
        query: str,
        config: RetrievalConfig,
        retrieval_result: RetrievalResult,
        latencies: dict[str, float | None],
        request_start: float,
    ) -> RAGAnswer:
        verification = CitationVerificationReport(
            claims=[],
            citations=[],
            citation_precision=None,
            citation_coverage=None,
            citation_recall=None,
            unsupported_claim_rate=None,
            abstained=True,
        )
        latencies["context_construction"] = 0.0
        latencies["llm_ttft"] = None
        latencies["llm_generation"] = 0.0
        latencies["end_to_end"] = _elapsed_ms(request_start)
        return RAGAnswer(
            query=query,
            mode=config.mode,
            answer=ABSTENTION_PHRASE,
            citations=[],
            abstained=True,
            stage_latencies_ms=latencies,
            input_tokens=0,
            output_tokens=0,
            model=None,
            provider=None,
            cache_hit=retrieval_result.cache_hit,
            applied_filters=dict(retrieval_result.applied_filters),
            rewritten_query=retrieval_result.rewritten_query,
            retrieved_chunks=[],
            verification=verification,
        )

    async def _finalize_answer(
        self,
        *,
        query: str,
        config: RetrievalConfig,
        retrieval_result: RetrievalResult,
        llm_response: LLMResponse,
        latencies: dict[str, float | None],
        request_start: float,
    ) -> RAGAnswer:
        verification = await self._claim_verifier.verify_async(
            llm_response.text,
            retrieval_result.chunks,
        )
        abstained = verification.abstained
        citations = [] if abstained else list(verification.citations)
        latencies["llm_ttft"] = llm_response.ttft_ms
        latencies["llm_generation"] = llm_response.generation_ms
        latencies["end_to_end"] = _elapsed_ms(request_start)
        return RAGAnswer(
            query=query,
            mode=config.mode,
            answer=llm_response.text,
            citations=citations,
            abstained=abstained,
            stage_latencies_ms=latencies,
            input_tokens=llm_response.input_tokens,
            output_tokens=llm_response.output_tokens,
            model=llm_response.model,
            provider=llm_response.provider,
            cache_hit=retrieval_result.cache_hit,
            applied_filters=dict(retrieval_result.applied_filters),
            rewritten_query=retrieval_result.rewritten_query,
            retrieved_chunks=list(retrieval_result.chunks),
            verification=verification,
        )
