import time
from typing import Annotated

from fastapi import APIRouter, Depends, Request

from app.api.v1.papers import SessionDep
from app.observability.telemetry import get_telemetry_context
from app.retrieval.orchestrator import RetrievalOrchestrator
from app.schemas.retrieval import RetrievedChunkResponse, RetrieveRequest, RetrieveResponse

router = APIRouter(prefix="/api/v1/retrieve", tags=["retrieve"])


def get_retrieval_orchestrator(session: SessionDep) -> RetrievalOrchestrator:
    raise NotImplementedError("Retrieval orchestrator dependency is not configured")


OrchestratorDep = Annotated[RetrievalOrchestrator, Depends(get_retrieval_orchestrator)]


@router.post("/", response_model=RetrieveResponse)
async def retrieve_chunks(
    request: Request,
    payload: RetrieveRequest,
    orchestrator: OrchestratorDep,
) -> RetrieveResponse:
    config = payload.to_retrieval_config()
    telemetry = get_telemetry_context(request)
    start = time.perf_counter()
    try:
        result = await orchestrator.retrieve(payload.query, config)
    except Exception as exc:
        if telemetry is not None:
            await telemetry.record_event(
                request,
                endpoint="/api/v1/retrieve",
                retrieval_mode=config.mode.value,
                status_code=500,
                end_to_end_ms=(time.perf_counter() - start) * 1000.0,
                stage_latencies_ms={},
                cache_hit=False,
                includes_llm=False,
                error_type=type(exc).__name__,
            )
        raise

    if telemetry is not None:
        await telemetry.record_event(
            request,
            endpoint="/api/v1/retrieve",
            retrieval_mode=config.mode.value,
            status_code=200,
            end_to_end_ms=(time.perf_counter() - start) * 1000.0,
            stage_latencies_ms=result.stage_latencies_ms,
            cache_hit=result.cache_hit,
            includes_llm=False,
            rewritten_query=result.rewritten_query,
        )

    return RetrieveResponse(
        query=payload.query,
        mode=config.mode,
        chunks=[
            RetrievedChunkResponse(
                passage_id=chunk.passage_id,
                paper_id=chunk.paper_id,
                arxiv_id=chunk.arxiv_id,
                title=chunk.title,
                page_number=chunk.page_number,
                section_title=chunk.section_title,
                text=chunk.text,
                score=chunk.score,
                rank=chunk.rank,
                metadata=chunk.metadata,
            )
            for chunk in result.chunks
        ],
        stage_latencies_ms=result.stage_latencies_ms,
        cache_hit=result.cache_hit,
        applied_filters=result.applied_filters,
        rewritten_query=result.rewritten_query,
    )
