import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.api.v1.query import get_rag_generation_service
from app.api.v1.query import router as query_router
from app.config import Settings
from app.generation.circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerOpenError,
    CircuitState,
)
from app.generation.llm_client import (
    LLMConfigurationError,
    LLMProviderError,
    LLMResponse,
    LLMTimeoutError,
    OpenAICompatLLMClient,
    StreamEvent,
)
from app.generation.prompts import (
    ABSTENTION_PHRASE,
    build_rag_messages,
    extract_cited_markers,
)
from app.generation.service import GENERATION_STAGE_LATENCY_KEYS, RAGGenerationService
from app.retrieval.config import (
    RetrievalConfig,
    RetrievalMode,
    RetrievalResult,
    RetrievedChunk,
)

EXPECTED_STAGE_KEYS = {
    "query_embedding",
    "bm25",
    "vector",
    "fusion",
    "rerank",
    "context_construction",
    "llm_ttft",
    "llm_generation",
    "end_to_end",
}


def make_chunk(
    passage_id: str,
    *,
    arxiv_id: str = "1706.03762",
    title: str = "Attention Is All You Need",
    page_number: int = 3,
    section_title: str = "3.2 Attention",
    text: str = "Scaled dot-product attention divides queries and keys by sqrt(d_k).",
    rank: int = 1,
    score: float = 0.95,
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
        metadata={"categories": ["cs.CL"]},
    )


def make_retrieval_result(
    chunks: list[RetrievedChunk],
    *,
    cache_hit: bool = False,
    rewritten_query: str = "how does attention work?",
) -> RetrievalResult:
    return RetrievalResult(
        chunks=chunks,
        stage_latencies_ms={
            "query_embedding": 4.2,
            "bm25": 1.5,
            "vector": 3.1,
            "fusion": 0.4,
            "rerank": 6.8,
        },
        cache_hit=cache_hit,
        applied_filters={},
        rewritten_query=rewritten_query,
    )


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class DelayedSSEStream(httpx.AsyncByteStream):
    def __init__(
        self,
        events: list[tuple[float, str]],
        fail_after: Exception | None = None,
    ) -> None:
        self._events = events
        self._fail_after = fail_after

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for delay_s, line in self._events:
            if delay_s > 0:
                await asyncio.sleep(delay_s)
            yield f"{line}\n\n".encode()
        if self._fail_after is not None:
            raise self._fail_after


class FakeRetriever:
    def __init__(self, result: RetrievalResult) -> None:
        self._result = result
        self.calls: list[tuple[str, RetrievalConfig]] = []

    async def retrieve(self, query: str, config: RetrievalConfig) -> RetrievalResult:
        self.calls.append((query, config))
        return self._result


class FakeLLMClient:
    def __init__(
        self,
        response: LLMResponse | None = None,
        stream_deltas: list[tuple[float, str]] | None = None,
        error: Exception | None = None,
    ) -> None:
        self._response = response or LLMResponse(
            text="Scaled dot-product attention uses sqrt(d_k) scaling [C1].",
            input_tokens=42,
            output_tokens=14,
            ttft_ms=None,
            generation_ms=18.5,
            model="Qwen/Qwen2.5-7B-Instruct",
            provider="huggingface",
        )
        self._stream_deltas = stream_deltas or [
            (0.015, "Scaled "),
            (0.02, "attention [C1]."),
        ]
        self._error = error
        self.complete_calls: list[list[dict[str, str]]] = []
        self.stream_calls: list[list[dict[str, str]]] = []

    async def complete(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 1024,
        temperature: float = 0.0,
        timeout_s: float | None = None,
    ) -> LLMResponse:
        self.complete_calls.append(messages)
        if self._error is not None:
            raise self._error
        return self._response

    async def stream(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 1024,
        temperature: float = 0.0,
        timeout_s: float | None = None,
    ) -> AsyncIterator[StreamEvent]:
        self.stream_calls.append(messages)
        if self._error is not None:
            raise self._error
        parts: list[str] = []
        ttft_ms: float | None = None
        elapsed_ms = 0.0
        for delay_s, delta in self._stream_deltas:
            await asyncio.sleep(delay_s)
            elapsed_ms += delay_s * 1000.0
            if ttft_ms is None:
                ttft_ms = elapsed_ms
            parts.append(delta)
            yield StreamEvent(event_type="token", delta=delta)
        yield StreamEvent(
            event_type="done",
            response=LLMResponse(
                text="".join(parts),
                input_tokens=self._response.input_tokens,
                output_tokens=self._response.output_tokens,
                ttft_ms=ttft_ms,
                generation_ms=elapsed_ms + 5.0,
                model=self._response.model,
                provider=self._response.provider,
            ),
        )


def make_test_app(service: RAGGenerationService) -> FastAPI:
    app = FastAPI()
    app.include_router(query_router)
    app.dependency_overrides[get_rag_generation_service] = lambda: service
    return app


def parse_sse_events(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data_text = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_text = line[5:].strip()
        if event_name and data_text:
            events.append((event_name, json.loads(data_text)))
    return events


async def test_sse_streaming_records_distinct_ttft_and_generation_ms() -> None:
    sse_events = [
        (0.01, f"data: {json.dumps({'choices': [{'delta': {'role': 'assistant'}}]})}"),
        (
            0.025,
            f"data: {json.dumps({'choices': [{'delta': {'content': 'Hello '}}]})}",
        ),
        (
            0.035,
            f"data: {json.dumps({'choices': [{'delta': {'content': 'world [C1].'}}]})}",
        ),
        (
            0.01,
            "data: "
            + json.dumps(
                {"choices": [], "usage": {"prompt_tokens": 30, "completion_tokens": 8}}
            ),
        ),
        (0.0, "data: [DONE]"),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer test-hf-token"
        body = json.loads(request.content.decode("utf-8"))
        assert body["stream"] is True
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=DelayedSSEStream(sse_events),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = OpenAICompatLLMClient(
            base_url="https://router.huggingface.co/v1",
            model="Qwen/Qwen2.5-7B-Instruct",
            api_key="test-hf-token",
            http_client=http_client,
        )
        tokens: list[str] = []
        final: LLMResponse | None = None
        async for event in client.stream([{"role": "user", "content": "hi"}]):
            if event.event_type == "token":
                tokens.append(event.delta)
            elif event.event_type == "done":
                final = event.response

    assert tokens == ["Hello ", "world [C1]."]
    assert final is not None
    assert final.text == "Hello world [C1]."
    assert final.input_tokens == 30
    assert final.output_tokens == 8
    assert final.ttft_ms is not None
    assert 0.0 < final.ttft_ms < final.generation_ms
    assert final.model == "Qwen/Qwen2.5-7B-Instruct"
    assert final.provider == "huggingface"

    chunk = make_chunk("1706.03762:p3:c0")
    retriever = FakeRetriever(make_retrieval_result([chunk]))
    llm_client = FakeLLMClient(
        stream_deltas=[(0.015, "Scaled "), (0.03, "dot-product [C1].")],
    )
    service = RAGGenerationService(retriever=retriever, llm_client=llm_client)
    app = make_test_app(service)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as api:
        resp = await api.post(
            "/api/v1/query/stream",
            json={"query": "How does attention work?", "mode": "hybrid_rerank"},
        )

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    parsed = parse_sse_events(resp.text)
    token_events = [payload["delta"] for name, payload in parsed if name == "token"]
    done_events = [payload for name, payload in parsed if name == "done"]
    assert token_events == ["Scaled ", "dot-product [C1]."]
    assert len(done_events) == 1
    done = done_events[0]
    assert done["abstained"] is False
    assert done["stage_latencies_ms"]["llm_ttft"] is not None
    assert done["stage_latencies_ms"]["llm_ttft"] < done["stage_latencies_ms"]["llm_generation"]
    assert len(done["citations"]) == 1
    assert done["citations"][0]["marker"] == "[C1]"


async def test_complete_retries_429_and_503_with_exponential_backoff() -> None:
    attempts = 0
    sleep_calls: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleep_calls.append(seconds)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, json={"error": "rate limit"})
        if attempts == 2:
            return httpx.Response(503, json={"error": "service unavailable"})
        return httpx.Response(
            200,
            json={
                "model": "Qwen/Qwen2.5-7B-Instruct",
                "choices": [{"message": {"content": "Recovered [C1]."}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 5},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = OpenAICompatLLMClient(
            base_url="https://router.huggingface.co/v1",
            model="Qwen/Qwen2.5-7B-Instruct",
            api_key="test-token",
            max_retries=2,
            backoff_base_s=0.5,
            http_client=http_client,
            sleep_fn=fake_sleep,
        )
        result = await client.complete([{"role": "user", "content": "q"}])

    assert attempts == 3
    assert sleep_calls == [0.5, 1.0]
    assert result.text == "Recovered [C1]."
    assert result.ttft_ms is None
    assert result.input_tokens == 12
    assert result.output_tokens == 5

    bad_req_attempts = 0

    def bad_request_handler(request: httpx.Request) -> httpx.Response:
        nonlocal bad_req_attempts
        bad_req_attempts += 1
        return httpx.Response(400, json={"error": "bad prompt"})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(bad_request_handler)
    ) as http_client:
        client = OpenAICompatLLMClient(
            base_url="https://router.huggingface.co/v1",
            model="Qwen/Qwen2.5-7B-Instruct",
            api_key="test-token",
            max_retries=3,
            http_client=http_client,
            sleep_fn=fake_sleep,
        )
        with pytest.raises(LLMProviderError) as exc_info:
            await client.complete([{"role": "user", "content": "q"}])

    assert bad_req_attempts == 1
    assert exc_info.value.status_code == 400


async def test_circuit_breaker_opens_after_failure_threshold_and_recovers() -> None:
    clock = FakeClock()
    breaker = CircuitBreaker(failure_threshold=3, recovery_timeout_s=30.0, clock=clock)
    http_calls = 0
    return_status = 503

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        if return_status != 200:
            return httpx.Response(return_status, json={"error": "down"})
        return httpx.Response(
            200,
            json={
                "model": "Qwen/Qwen2.5-7B-Instruct",
                "choices": [{"message": {"content": "Back online."}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = OpenAICompatLLMClient(
            base_url="https://router.huggingface.co/v1",
            model="Qwen/Qwen2.5-7B-Instruct",
            api_key="test-token",
            max_retries=0,
            circuit_breaker=breaker,
            http_client=http_client,
        )
        for _ in range(3):
            with pytest.raises(LLMProviderError):
                await client.complete([{"role": "user", "content": "q"}])

        assert breaker.state == CircuitState.OPEN
        assert http_calls == 3

        with pytest.raises(CircuitBreakerOpenError) as open_exc:
            await client.complete([{"role": "user", "content": "q"}])
        assert http_calls == 3
        assert open_exc.value.retry_after_s == pytest.approx(30.0)

        retriever = FakeRetriever(make_retrieval_result([make_chunk("1706.03762:p3:c0")]))
        service = RAGGenerationService(retriever=retriever, llm_client=client)
        app = make_test_app(service)
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as api:
            resp = await api.post("/api/v1/query/", json={"query": "attention"})
        assert resp.status_code == 503
        assert "retry-after" in resp.headers
        assert http_calls == 3

        clock.advance(31.0)
        breaker.before_call()
        assert breaker.state == CircuitState.HALF_OPEN
        with pytest.raises(CircuitBreakerOpenError):
            breaker.before_call()
        breaker.release_probe()

        breaker.before_call()
        breaker.record_failure()
        assert breaker.state == CircuitState.OPEN

        clock.advance(31.0)
        return_status = 200
        recovered = await client.complete([{"role": "user", "content": "q"}])
        assert recovered.text == "Back online."
        assert breaker.state == CircuitState.CLOSED
        assert breaker.failure_count == 0


async def test_timeout_raises_llm_timeout_error_and_maps_to_http_504() -> None:
    breaker = CircuitBreaker(failure_threshold=5, recovery_timeout_s=30.0)

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("upstream timed out", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(timeout_handler)) as http_client:
        client = OpenAICompatLLMClient(
            base_url="https://router.huggingface.co/v1",
            model="Qwen/Qwen2.5-7B-Instruct",
            api_key="test-token",
            timeout_s=1.0,
            max_retries=0,
            circuit_breaker=breaker,
            http_client=http_client,
        )
        with pytest.raises(LLMTimeoutError):
            await client.complete([{"role": "user", "content": "q"}])
        assert breaker.failure_count == 1

        retriever = FakeRetriever(make_retrieval_result([make_chunk("1706.03762:p3:c0")]))
        service = RAGGenerationService(retriever=retriever, llm_client=client)
        app = make_test_app(service)
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as api:
            resp = await api.post("/api/v1/query/", json={"query": "attention"})
        assert resp.status_code == 504

    provider_err_service = RAGGenerationService(
        retriever=FakeRetriever(make_retrieval_result([make_chunk("1706.03762:p3:c0")])),
        llm_client=FakeLLMClient(error=LLMProviderError("bad gateway", status_code=502)),
    )
    app = make_test_app(provider_err_service)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as api:
        resp = await api.post("/api/v1/query/", json={"query": "attention"})
    assert resp.status_code == 502


async def test_empty_retrieval_abstains_without_calling_llm() -> None:
    retriever = FakeRetriever(make_retrieval_result([]))
    llm_client = FakeLLMClient()
    service = RAGGenerationService(retriever=retriever, llm_client=llm_client)

    answer = await service.answer("What is dark matter?", RetrievalConfig(mode=RetrievalMode.BM25))
    assert answer.abstained is True
    assert answer.answer == ABSTENTION_PHRASE
    assert answer.citations == []
    assert answer.input_tokens == 0
    assert answer.output_tokens == 0
    assert answer.model is None
    assert answer.provider is None
    assert set(answer.stage_latencies_ms.keys()) == EXPECTED_STAGE_KEYS
    assert answer.stage_latencies_ms["llm_ttft"] is None
    assert answer.stage_latencies_ms["llm_generation"] == 0.0
    assert answer.stage_latencies_ms["end_to_end"] is not None
    assert answer.stage_latencies_ms["end_to_end"] >= 0.0
    assert llm_client.complete_calls == []
    assert llm_client.stream_calls == []

    app = make_test_app(service)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as api:
        json_resp = await api.post("/api/v1/query/", json={"query": "What is dark matter?"})
        stream_resp = await api.post("/api/v1/query/stream", json={"query": "What is dark matter?"})

    assert json_resp.status_code == 200
    body = json_resp.json()
    assert body["abstained"] is True
    assert body["citations"] == []
    assert body["input_tokens"] == 0
    assert body["output_tokens"] == 0

    assert stream_resp.status_code == 200
    events = parse_sse_events(stream_resp.text)
    assert [name for name, _ in events] == ["done"]
    assert events[0][1]["abstained"] is True
    assert events[0][1]["citations"] == []
    assert llm_client.complete_calls == []
    assert llm_client.stream_calls == []


async def test_missing_hf_token_does_not_crash_startup_and_returns_503() -> None:
    settings = Settings(
        _env_file=None,
        hf_token=None,
        llm_base_url="https://router.huggingface.co/v1",
        llm_model="Qwen/Qwen2.5-7B-Instruct",
    )
    client = OpenAICompatLLMClient.from_settings(settings)
    retriever = FakeRetriever(make_retrieval_result([make_chunk("1706.03762:p3:c0")]))
    service = RAGGenerationService(retriever=retriever, llm_client=client)
    app = make_test_app(service)

    with pytest.raises(LLMConfigurationError) as exc_info:
        await client.complete([{"role": "user", "content": "hi"}])
    assert "hf_token" in str(exc_info.value).lower()

    with pytest.raises(LLMConfigurationError):
        async for _ in client.stream([{"role": "user", "content": "hi"}]):
            pass

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as api:
        json_resp = await api.post("/api/v1/query/", json={"query": "attention"})
        stream_resp = await api.post("/api/v1/query/stream", json={"query": "attention"})

    assert json_resp.status_code == 503
    assert "hf_token" in json_resp.json()["detail"].lower()
    assert stream_resp.status_code == 503
    assert "hf_token" in stream_resp.json()["detail"].lower()


async def test_ollama_fallback_only_when_explicitly_configured() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if "router.huggingface.co" in str(request.url):
            return httpx.Response(503, json={"error": "hf overloaded"})
        return httpx.Response(
            200,
            json={
                "model": "qwen2.5:7b",
                "choices": [{"message": {"content": "Answered via Ollama [C1]."}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 7},
            },
        )

    settings = Settings(
        _env_file=None,
        hf_token="hf-secret",
        llm_base_url="https://router.huggingface.co/v1",
        llm_model="Qwen/Qwen2.5-7B-Instruct",
        ollama_base_url="http://localhost:11434/v1",
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        no_fallback = OpenAICompatLLMClient.from_settings(
            settings,
            enable_ollama_fallback=False,
            max_retries=0,
            http_client=http_client,
        )
        with pytest.raises(LLMProviderError):
            await no_fallback.complete([{"role": "user", "content": "q"}])
        assert calls == ["https://router.huggingface.co/v1/chat/completions"]

        calls.clear()
        primary_breaker = CircuitBreaker(failure_threshold=5, recovery_timeout_s=30.0)
        with_fallback = OpenAICompatLLMClient.from_settings(
            settings,
            enable_ollama_fallback=True,
            fallback_model="qwen2.5:7b",
            max_retries=0,
            circuit_breaker=primary_breaker,
            http_client=http_client,
        )
        result = await with_fallback.complete([{"role": "user", "content": "q"}])

    assert calls == [
        "https://router.huggingface.co/v1/chat/completions",
        "http://localhost:11434/v1/chat/completions",
    ]
    assert result.provider == "ollama"
    assert result.model == "qwen2.5:7b"
    assert result.text == "Answered via Ollama [C1]."
    assert primary_breaker.failure_count == 1


async def test_prompts_and_service_grounding_citations_and_stage_latencies() -> None:
    chunk_a = make_chunk("1706.03762:p3:c0", arxiv_id="1706.03762", page_number=3)
    chunk_b = make_chunk(
        "2005.11401:p2:c1",
        arxiv_id="2005.11401",
        title="Retrieval-Augmented Generation",
        page_number=2,
        section_title="2 Methods",
        text="RAG combines parametric and non-parametric memory.",
        rank=2,
        score=0.88,
    )
    messages = build_rag_messages("Compare attention and RAG", [chunk_a, chunk_b])
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert ABSTENTION_PHRASE in messages[0]["content"]
    user_text = messages[1]["content"]
    assert "[C1]" in user_text
    assert "1706.03762" in user_text
    assert "Attention Is All You Need" in user_text
    assert "3.2 Attention" in user_text
    assert "[C2]" in user_text
    assert "2005.11401" in user_text
    assert "2 Methods" in user_text
    assert "RAG combines parametric and non-parametric memory." in user_text

    assert extract_cited_markers("Claim [C1, C2] and [C99] and [Figure C3] and [C1].") == [
        "[C1]",
        "[C2]",
        "[C99]",
    ]

    retriever = FakeRetriever(make_retrieval_result([chunk_a, chunk_b]))
    llm_client = FakeLLMClient(
        response=LLMResponse(
            text="Attention scales dot products [C1] and RAG adds memory [C2][C99].",
            input_tokens=80,
            output_tokens=20,
            ttft_ms=None,
            generation_ms=45.0,
            model="Qwen/Qwen2.5-7B-Instruct",
            provider="huggingface",
        )
    )
    service = RAGGenerationService(retriever=retriever, llm_client=llm_client)
    answer = await service.answer(
        "Compare attention and RAG",
        RetrievalConfig(mode=RetrievalMode.HYBRID_RERANK),
        stream=False,
    )
    assert answer.abstained is False
    assert [c.marker for c in answer.citations] == ["[C1]", "[C2]"]
    assert answer.citations[0].arxiv_id == "1706.03762"
    assert answer.citations[1].passage_id == "2005.11401:p2:c1"
    assert answer.verification is not None
    assert answer.verification.abstained is False
    assert answer.verification.claims[0].invalid_markers == ["[C99]"]
    assert [c.marker for c in answer.verification.citations] == ["[C1]", "[C2]"]
    assert tuple(answer.stage_latencies_ms.keys()) == GENERATION_STAGE_LATENCY_KEYS
    assert answer.stage_latencies_ms["llm_ttft"] is None
    assert answer.stage_latencies_ms["llm_generation"] == 45.0

    abstain_service = RAGGenerationService(
        retriever=retriever,
        llm_client=FakeLLMClient(
            response=LLMResponse(
                text=ABSTENTION_PHRASE,
                input_tokens=50,
                output_tokens=11,
                ttft_ms=None,
                generation_ms=12.0,
                model="Qwen/Qwen2.5-7B-Instruct",
                provider="huggingface",
            )
        ),
    )
    abstained = await abstain_service.answer(
        "What is the authors' favorite color?",
        RetrievalConfig(mode=RetrievalMode.HYBRID_RERANK),
    )
    assert abstained.abstained is True
    assert abstained.citations == []

    streamed = await service.answer(
        "Compare attention and RAG",
        RetrievalConfig(mode=RetrievalMode.HYBRID_RERANK),
        stream=True,
    )
    assert streamed.stage_latencies_ms["llm_ttft"] is not None
    assert streamed.stage_latencies_ms["llm_generation"] is not None
    assert streamed.stage_latencies_ms["llm_ttft"] < streamed.stage_latencies_ms["llm_generation"]


async def test_stream_midstream_error_emits_sse_error_event() -> None:
    sse_events = [
        (0.01, f"data: {json.dumps({'choices': [{'delta': {'content': 'Partial '}}]})}"),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=DelayedSSEStream(sse_events, fail_after=httpx.ReadTimeout("dropped")),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = OpenAICompatLLMClient(
            base_url="https://router.huggingface.co/v1",
            model="Qwen/Qwen2.5-7B-Instruct",
            api_key="test-token",
            max_retries=2,
            http_client=http_client,
        )
        retriever = FakeRetriever(make_retrieval_result([make_chunk("1706.03762:p3:c0")]))
        service = RAGGenerationService(retriever=retriever, llm_client=client)
        app = make_test_app(service)

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as api:
            resp = await api.post("/api/v1/query/stream", json={"query": "attention"})

    assert resp.status_code == 200
    events = parse_sse_events(resp.text)
    assert events[0] == ("token", {"delta": "Partial "})
    assert events[1][0] == "error"
    assert events[1][1]["status_code"] == 504
    assert events[1][1]["error_type"] == "LLMTimeoutError"


async def test_half_open_probe_non_retryable_4xx_releases_probe_and_recovers() -> None:
    clock = FakeClock()
    breaker = CircuitBreaker(failure_threshold=1, recovery_timeout_s=10.0, clock=clock)
    status_sequence = [503, 400, 200]
    call_idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        status_code = status_sequence[call_idx]
        call_idx += 1
        if status_code == 200:
            return httpx.Response(
                200,
                json={
                    "model": "Qwen/Qwen2.5-7B-Instruct",
                    "choices": [{"message": {"content": "Recovered after 400."}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 4},
                },
            )
        return httpx.Response(status_code, json={"error": f"err-{status_code}"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = OpenAICompatLLMClient(
            base_url="https://router.huggingface.co/v1",
            model="Qwen/Qwen2.5-7B-Instruct",
            api_key="test-token",
            max_retries=0,
            circuit_breaker=breaker,
            http_client=http_client,
        )
        with pytest.raises(LLMProviderError) as err_503:
            await client.complete([{"role": "user", "content": "q"}])
        assert err_503.value.status_code == 503
        assert breaker.state == CircuitState.OPEN

        clock.advance(11.0)
        with pytest.raises(LLMProviderError) as err_400:
            await client.complete([{"role": "user", "content": "q"}])
        assert err_400.value.status_code == 400
        assert breaker.state == CircuitState.HALF_OPEN

        recovered = await client.complete([{"role": "user", "content": "q"}])
        assert recovered.text == "Recovered after 400."
        assert breaker.state == CircuitState.CLOSED
        assert breaker.failure_count == 0

    stream_breaker = CircuitBreaker(failure_threshold=1, recovery_timeout_s=10.0, clock=clock)
    stream_statuses = [503, 400, 200]
    stream_idx = 0

    def stream_handler(request: httpx.Request) -> httpx.Response:
        nonlocal stream_idx
        status_code = stream_statuses[stream_idx]
        stream_idx += 1
        if status_code == 200:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=DelayedSSEStream(
                    [
                        (
                            0.0,
                            f"data: {json.dumps({'choices': [{'delta': {'content': 'OK'}}]})}",
                        ),
                        (0.0, "data: [DONE]"),
                    ]
                ),
            )
        return httpx.Response(status_code, json={"error": f"stream-err-{status_code}"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(stream_handler)) as http_client:
        client = OpenAICompatLLMClient(
            base_url="https://router.huggingface.co/v1",
            model="Qwen/Qwen2.5-7B-Instruct",
            api_key="test-token",
            max_retries=0,
            circuit_breaker=stream_breaker,
            http_client=http_client,
        )
        with pytest.raises(LLMProviderError):
            async for _ in client.stream([{"role": "user", "content": "q"}]):
                pass
        assert stream_breaker.state == CircuitState.OPEN

        clock.advance(11.0)
        with pytest.raises(LLMProviderError) as stream_err_400:
            async for _ in client.stream([{"role": "user", "content": "q"}]):
                pass
        assert stream_err_400.value.status_code == 400
        assert stream_breaker.state == CircuitState.HALF_OPEN

        tokens = [
            ev.delta
            async for ev in client.stream([{"role": "user", "content": "q"}])
            if ev.event_type == "token"
        ]
        assert tokens == ["OK"]
        assert stream_breaker.state == CircuitState.CLOSED


async def test_service_stream_answer_closes_inner_stream_on_early_aclose() -> None:
    closed = False

    class TrackingStreamLLMClient:
        async def complete(
            self,
            messages: list[dict[str, str]],
            max_tokens: int = 1024,
            temperature: float = 0.0,
            timeout_s: float | None = None,
        ) -> LLMResponse:
            raise AssertionError("complete should not be called")

        async def stream(
            self,
            messages: list[dict[str, str]],
            max_tokens: int = 1024,
            temperature: float = 0.0,
            timeout_s: float | None = None,
        ) -> AsyncIterator[StreamEvent]:
            nonlocal closed
            try:
                yield StreamEvent(event_type="token", delta="first ")
                yield StreamEvent(event_type="token", delta="second")
            finally:
                closed = True

    retriever = FakeRetriever(make_retrieval_result([make_chunk("1706.03762:p3:c0")]))
    service = RAGGenerationService(retriever=retriever, llm_client=TrackingStreamLLMClient())
    stream_iter = service.stream_answer("attention", RetrievalConfig(mode=RetrievalMode.BM25))
    first = await anext(stream_iter)
    assert first.event_type == "token"
    assert first.delta == "first "
    assert closed is False

    await stream_iter.aclose()
    assert closed is True

    class FailingFirstEventService:
        async def stream_answer(
            self,
            query: str,
            config: RetrievalConfig,
            *,
            max_tokens: int = 1024,
            temperature: float = 0.0,
            timeout_s: float | None = None,
        ) -> AsyncIterator[Any]:
            nonlocal closed
            closed = False
            try:
                raise RuntimeError("unexpected pre-stream failure")
                yield
            finally:
                closed = True

    app = FastAPI()
    app.include_router(query_router)
    app.dependency_overrides[get_rag_generation_service] = lambda: FailingFirstEventService()
    with pytest.raises(RuntimeError, match="unexpected pre-stream failure"):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as api:
            await api.post("/api/v1/query/stream", json={"query": "attention"})
    assert closed is True


async def test_error_body_redacts_api_key_in_complete_and_stream() -> None:
    secret = "hf_super_secret_token_value_12345"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            text=f"Unauthorized for token {secret} in Authorization header {secret}",
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = OpenAICompatLLMClient(
            base_url="https://router.huggingface.co/v1",
            model="Qwen/Qwen2.5-7B-Instruct",
            api_key=secret,
            max_retries=0,
            http_client=http_client,
        )
        with pytest.raises(LLMProviderError) as complete_err:
            await client.complete([{"role": "user", "content": "q"}])
        assert secret not in str(complete_err.value)
        assert "[REDACTED]" in str(complete_err.value)

        with pytest.raises(LLMProviderError) as stream_err:
            async for _ in client.stream([{"role": "user", "content": "q"}]):
                pass
        assert secret not in str(stream_err.value)
        assert "[REDACTED]" in str(stream_err.value)

    def long_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text=("x" * 290) + secret + " tail")

    async with httpx.AsyncClient(transport=httpx.MockTransport(long_handler)) as http_client:
        client = OpenAICompatLLMClient(
            base_url="https://router.huggingface.co/v1",
            model="Qwen/Qwen2.5-7B-Instruct",
            api_key=secret,
            max_retries=0,
            http_client=http_client,
        )
        with pytest.raises(LLMProviderError) as boundary_err:
            await client.complete([{"role": "user", "content": "q"}])
        assert secret not in str(boundary_err.value)
        assert "hf_super_s" not in str(boundary_err.value)
        assert "[REDACTED]" in str(boundary_err.value)
