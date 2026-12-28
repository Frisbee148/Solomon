import json
import math
import time
from collections.abc import AsyncIterator
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from app.api.v1.papers import SessionDep
from app.generation.circuit_breaker import CircuitBreakerOpenError
from app.generation.citation_verifier import CitationVerificationReport
from app.generation.llm_client import (
    LLMConfigurationError,
    LLMProviderError,
    LLMTimeoutError,
)
from app.generation.prompts import CitationRecord
from app.generation.service import RAGAnswer, RAGGenerationService, RAGStreamEvent
from app.observability.telemetry import get_telemetry_context
from app.schemas.query import (
    CitationSchema,
    CitationVerificationReportSchema,
    ClaimVerificationSchema,
    QueryRequest,
    QueryResponse,
)

router = APIRouter(prefix="/api/v1/query", tags=["query"])


def get_rag_generation_service(session: SessionDep) -> RAGGenerationService:
    raise NotImplementedError("RAG generation service dependency is not configured")


GenerationServiceDep = Annotated[RAGGenerationService, Depends(get_rag_generation_service)]


def _serialize_citation(citation: CitationRecord) -> CitationSchema:
    return CitationSchema(
        marker=citation.marker,
        paper_id=citation.paper_id,
        arxiv_id=citation.arxiv_id,
        title=citation.title,
        page_number=citation.page_number,
        section_title=citation.section_title,
        passage_id=citation.passage_id,
        excerpt=citation.excerpt,
    )


def _serialize_verification(
    report: CitationVerificationReport | None,
) -> CitationVerificationReportSchema | None:
    if report is None:
        return None
    return CitationVerificationReportSchema(
        claims=[
            ClaimVerificationSchema(
                claim_text=claim.claim_text,
                cited_markers=list(claim.cited_markers),
                supported=claim.supported,
                entailment_score=claim.entailment_score,
                invalid_markers=list(claim.invalid_markers),
            )
            for claim in report.claims
        ],
        citations=[_serialize_citation(citation) for citation in report.citations],
        citation_precision=report.citation_precision,
        citation_coverage=report.citation_coverage,
        citation_recall=report.citation_recall,
        unsupported_claim_rate=report.unsupported_claim_rate,
        abstained=report.abstained,
    )


def _serialize_answer(result: RAGAnswer) -> QueryResponse:
    return QueryResponse(
        query=result.query,
        mode=result.mode,
        answer=result.answer,
        citations=[_serialize_citation(citation) for citation in result.citations],
        abstained=result.abstained,
        stage_latencies_ms=result.stage_latencies_ms,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        model=result.model,
        provider=result.provider,
        cache_hit=result.cache_hit,
        applied_filters=result.applied_filters,
        rewritten_query=result.rewritten_query,
        verification=_serialize_verification(result.verification),
    )


def _map_llm_exception(exc: Exception) -> tuple[int, dict[str, str]]:
    if isinstance(exc, LLMConfigurationError):
        return status.HTTP_503_SERVICE_UNAVAILABLE, {}
    if isinstance(exc, CircuitBreakerOpenError):
        retry_after = max(1, math.ceil(exc.retry_after_s))
        return status.HTTP_503_SERVICE_UNAVAILABLE, {"Retry-After": str(retry_after)}
    if isinstance(exc, LLMTimeoutError):
        return status.HTTP_504_GATEWAY_TIMEOUT, {}
    return status.HTTP_502_BAD_GATEWAY, {}


def _format_sse(event_name: str, payload: dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(payload)}\n\n"


def _event_to_sse(event: RAGStreamEvent) -> str:
    if event.event_type == "token":
        return _format_sse("token", {"delta": event.delta})
    if event.answer is None:
        return _format_sse(
            "error",
            {
                "error_type": "RuntimeError",
                "detail": "Stream ended without a final answer.",
                "status_code": status.HTTP_502_BAD_GATEWAY,
            },
        )
    return _format_sse("done", _serialize_answer(event.answer).model_dump(mode="json"))


@router.post("/", response_model=QueryResponse)
async def query_papers(
    request: Request,
    payload: QueryRequest,
    service: GenerationServiceDep,
) -> QueryResponse:
    config = payload.to_retrieval_config()
    telemetry = get_telemetry_context(request)
    start = time.perf_counter()
    try:
        result = await service.answer(
            payload.query,
            config,
            stream=payload.stream,
            max_tokens=payload.max_tokens,
            temperature=payload.temperature,
            timeout_s=payload.timeout_s,
        )
    except (
        LLMConfigurationError,
        CircuitBreakerOpenError,
        LLMTimeoutError,
        LLMProviderError,
    ) as exc:
        status_code, headers = _map_llm_exception(exc)
        if telemetry is not None:
            await telemetry.record_event(
                request,
                endpoint="/api/v1/query",
                retrieval_mode=config.mode.value,
                status_code=status_code,
                end_to_end_ms=(time.perf_counter() - start) * 1000.0,
                stage_latencies_ms={},
                cache_hit=False,
                includes_llm=True,
                input_tokens=None,
                output_tokens=None,
                error_type=type(exc).__name__,
            )
        raise HTTPException(status_code=status_code, detail=str(exc), headers=headers) from exc

    if telemetry is not None:
        end_to_end_ms = result.stage_latencies_ms.get("end_to_end")
        await telemetry.record_event(
            request,
            endpoint="/api/v1/query",
            retrieval_mode=config.mode.value,
            status_code=200,
            end_to_end_ms=(
                float(end_to_end_ms)
                if end_to_end_ms is not None
                else (time.perf_counter() - start) * 1000.0
            ),
            stage_latencies_ms=result.stage_latencies_ms,
            cache_hit=result.cache_hit,
            includes_llm=result.model is not None,
            rewritten_query=result.rewritten_query,
            ttft_ms=result.stage_latencies_ms.get("llm_ttft"),
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            llm_model=result.model,
        )
    return _serialize_answer(result)


@router.post("/stream")
async def stream_query_papers(
    request: Request,
    payload: QueryRequest,
    service: GenerationServiceDep,
) -> StreamingResponse:
    config = payload.to_retrieval_config()
    telemetry = get_telemetry_context(request)
    start = time.perf_counter()
    stream_iter = service.stream_answer(
        payload.query,
        config,
        max_tokens=payload.max_tokens,
        temperature=payload.temperature,
        timeout_s=payload.timeout_s,
    )
    try:
        first_event = await anext(stream_iter, None)
    except (
        LLMConfigurationError,
        CircuitBreakerOpenError,
        LLMTimeoutError,
        LLMProviderError,
    ) as exc:
        await stream_iter.aclose()
        status_code, headers = _map_llm_exception(exc)
        if telemetry is not None:
            await telemetry.record_event(
                request,
                endpoint="/api/v1/query/stream",
                retrieval_mode=config.mode.value,
                status_code=status_code,
                end_to_end_ms=(time.perf_counter() - start) * 1000.0,
                stage_latencies_ms={},
                cache_hit=False,
                includes_llm=True,
                input_tokens=None,
                output_tokens=None,
                error_type=type(exc).__name__,
            )
        raise HTTPException(status_code=status_code, detail=str(exc), headers=headers) from exc
    except BaseException:
        await stream_iter.aclose()
        raise

    async def event_generator() -> AsyncIterator[str]:
        final_answer: RAGAnswer | None = None
        stream_status_code = 200
        stream_error_type: str | None = None
        try:
            if first_event is not None:
                if first_event.event_type == "done" and first_event.answer is not None:
                    final_answer = first_event.answer
                yield _event_to_sse(first_event)
            async for event in stream_iter:
                if event.event_type == "done" and event.answer is not None:
                    final_answer = event.answer
                yield _event_to_sse(event)
        except (
            LLMConfigurationError,
            CircuitBreakerOpenError,
            LLMTimeoutError,
            LLMProviderError,
        ) as exc:
            stream_status_code, _ = _map_llm_exception(exc)
            stream_error_type = type(exc).__name__
            yield _format_sse(
                "error",
                {
                    "error_type": stream_error_type,
                    "detail": str(exc),
                    "status_code": stream_status_code,
                },
            )
        finally:
            await stream_iter.aclose()
            if telemetry is not None:
                if final_answer is not None:
                    end_to_end_ms = final_answer.stage_latencies_ms.get("end_to_end")
                    await telemetry.record_event(
                        request,
                        endpoint="/api/v1/query/stream",
                        retrieval_mode=config.mode.value,
                        status_code=stream_status_code,
                        end_to_end_ms=(
                            float(end_to_end_ms)
                            if end_to_end_ms is not None
                            else (time.perf_counter() - start) * 1000.0
                        ),
                        stage_latencies_ms=final_answer.stage_latencies_ms,
                        cache_hit=final_answer.cache_hit,
                        includes_llm=final_answer.model is not None,
                        rewritten_query=final_answer.rewritten_query,
                        error_type=stream_error_type,
                        ttft_ms=final_answer.stage_latencies_ms.get("llm_ttft"),
                        input_tokens=final_answer.input_tokens,
                        output_tokens=final_answer.output_tokens,
                        llm_model=final_answer.model,
                    )
                else:
                    await telemetry.record_event(
                        request,
                        endpoint="/api/v1/query/stream",
                        retrieval_mode=config.mode.value,
                        status_code=stream_status_code if stream_error_type else 500,
                        end_to_end_ms=(time.perf_counter() - start) * 1000.0,
                        stage_latencies_ms={},
                        cache_hit=False,
                        includes_llm=True,
                        input_tokens=None,
                        output_tokens=None,
                        error_type=stream_error_type or "StreamIncomplete",
                    )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
