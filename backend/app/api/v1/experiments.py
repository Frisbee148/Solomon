from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy import func, select

from app.api.v1.papers import SessionDep
from app.db.models import Experiment, ExperimentSample
from app.evaluation.dataset import MalformedEvalSampleError
from app.evaluation.experiment_runner import (
    ExperimentRunner,
    ExperimentSpec,
    compare_experiments,
)
from app.observability.cost import DEFAULT_EMBEDDING_MODEL, DEFAULT_RERANKER_MODEL
from app.schemas.evaluation import (
    ExperimentComparison,
    ExperimentListResponse,
    ExperimentResponse,
    ExperimentRunRequest,
    ExperimentSampleResponse,
)

router = APIRouter(prefix="/api/v1/experiments", tags=["experiments"])


def get_experiment_runner(session: SessionDep) -> ExperimentRunner:
    raise NotImplementedError("Experiment runner dependency is not configured")


ExperimentRunnerDep = Annotated[ExperimentRunner, Depends(get_experiment_runner)]


def sanitize_sample_metrics(metrics_json: dict | None) -> dict | None:
    if metrics_json is None:
        return None
    return {
        key: value
        for key, value in metrics_json.items()
        if key != "retrieved_chunks_snapshot"
    }


def serialize_experiment(
    experiment: Experiment,
    sample_count: int = 0,
    samples: list[ExperimentSample] | None = None,
) -> ExperimentResponse:
    serialized_samples: list[ExperimentSampleResponse] | None = None
    if samples is not None:
        serialized_samples = [
            ExperimentSampleResponse(
                id=sample.id,
                experiment_id=sample.experiment_id,
                sample_id=sample.sample_id,
                category=sample.category,
                question=sample.question,
                retrieved_passage_ids=list(sample.retrieved_passage_ids or []),
                generated_answer=sample.generated_answer,
                citations=sample.citations,
                abstained=sample.abstained,
                metrics_json=sanitize_sample_metrics(sample.metrics_json),
                stage_latencies_ms=sample.stage_latencies_ms,
                input_tokens=sample.input_tokens,
                output_tokens=sample.output_tokens,
                estimated_cost_usd=sample.estimated_cost_usd,
            )
            for sample in samples
        ]
    return ExperimentResponse(
        id=experiment.id,
        name=experiment.name,
        config_id=experiment.config_id,
        dataset_version=experiment.dataset_version,
        dataset_split=experiment.dataset_split,
        config_json=dict(experiment.config_json or {}),
        retrieval_metrics=experiment.retrieval_metrics,
        generation_metrics=experiment.generation_metrics,
        latency_metrics=experiment.latency_metrics,
        cost_metrics=experiment.cost_metrics,
        status=experiment.status,
        created_at=experiment.created_at,
        completed_at=experiment.completed_at,
        sample_count=sample_count,
        samples=serialized_samples,
    )


def _build_spec_from_request(request: Request, payload: ExperimentRunRequest) -> ExperimentSpec:
    settings = getattr(request.app.state, "settings", None)
    embedding_model = getattr(settings, "embedding_model", DEFAULT_EMBEDDING_MODEL)
    reranker_model = getattr(settings, "reranker_model", DEFAULT_RERANKER_MODEL)
    chunk_size = int(getattr(settings, "chunk_size", 512))
    chunk_overlap = int(getattr(settings, "chunk_overlap", 64))
    default_llm_model = getattr(settings, "llm_model", None)
    return ExperimentSpec(
        name=payload.name,
        config_id=payload.config_id,
        dataset_version=payload.dataset_version,
        dataset_split=payload.dataset_split,
        retrieval_config=payload.to_retrieval_config(),
        run_generation=payload.run_generation,
        run_citations=payload.run_citations,
        run_ragas=payload.run_ragas,
        sample_limit=payload.sample_limit,
        stratified=payload.stratified,
        resume_experiment_id=payload.resume_experiment_id,
        llm_model=payload.llm_model or default_llm_model,
        embedding_model=embedding_model,
        reranker_model=reranker_model,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        max_tokens=payload.max_tokens,
        temperature=payload.temperature,
        timeout_s=payload.timeout_s,
    )


@router.get("/", response_model=ExperimentListResponse, include_in_schema=False)
@router.get("", response_model=ExperimentListResponse)
async def list_experiments(
    session: SessionDep,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    dataset_version: str | None = Query(default=None),
    dataset_split: Literal["dev", "test"] | None = Query(default=None),
    status_filter: Literal["pending", "running", "completed", "partial", "failed"] | None = Query(
        default=None, alias="status"
    ),
) -> ExperimentListResponse:
    count_stmt = select(func.count(Experiment.id))
    items_stmt = (
        select(Experiment, func.count(ExperimentSample.id).label("sample_count"))
        .outerjoin(ExperimentSample, ExperimentSample.experiment_id == Experiment.id)
        .group_by(Experiment.id)
    )
    if dataset_version is not None:
        count_stmt = count_stmt.where(Experiment.dataset_version == dataset_version)
        items_stmt = items_stmt.where(Experiment.dataset_version == dataset_version)
    if dataset_split is not None:
        count_stmt = count_stmt.where(Experiment.dataset_split == dataset_split)
        items_stmt = items_stmt.where(Experiment.dataset_split == dataset_split)
    if status_filter is not None:
        count_stmt = count_stmt.where(Experiment.status == status_filter)
        items_stmt = items_stmt.where(Experiment.status == status_filter)

    total = int((await session.execute(count_stmt)).scalar_one())
    offset = (page - 1) * page_size
    rows = (
        await session.execute(
            items_stmt.order_by(Experiment.created_at.desc(), Experiment.id.desc())
            .offset(offset)
            .limit(page_size)
        )
    ).all()
    items = [serialize_experiment(exp, int(sample_count)) for exp, sample_count in rows]
    return ExperimentListResponse(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/compare", response_model=ExperimentComparison)
async def compare_experiments_endpoint(
    session: SessionDep,
    a: Annotated[UUID, Query()],
    b: Annotated[UUID, Query()],
) -> ExperimentComparison:
    exp_a = (
        await session.execute(select(Experiment).where(Experiment.id == a))
    ).scalar_one_or_none()
    if exp_a is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Experiment {a} not found",
        )
    exp_b = (
        await session.execute(select(Experiment).where(Experiment.id == b))
    ).scalar_one_or_none()
    if exp_b is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Experiment {b} not found",
        )
    return compare_experiments(exp_a, exp_b)


@router.post("/run", response_model=ExperimentResponse)
async def run_experiment(
    request: Request,
    payload: ExperimentRunRequest,
    session: SessionDep,
    runner: ExperimentRunnerDep,
) -> ExperimentResponse:
    spec = _build_spec_from_request(request, payload)
    try:
        experiment = await runner.run(spec)
    except (FileNotFoundError, LookupError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except (MalformedEvalSampleError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    sample_count = int(
        (
            await session.execute(
                select(func.count(ExperimentSample.id)).where(
                    ExperimentSample.experiment_id == experiment.id
                )
            )
        ).scalar_one()
    )
    return serialize_experiment(experiment, sample_count)


@router.get("/{experiment_id}", response_model=ExperimentResponse)
async def get_experiment(
    experiment_id: UUID,
    session: SessionDep,
    include_samples: bool = Query(default=False),
) -> ExperimentResponse:
    experiment = (
        await session.execute(select(Experiment).where(Experiment.id == experiment_id))
    ).scalar_one_or_none()
    if experiment is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Experiment {experiment_id} not found",
        )

    samples: list[ExperimentSample] | None = None
    if include_samples:
        samples = list(
            (
                await session.execute(
                    select(ExperimentSample)
                    .where(ExperimentSample.experiment_id == experiment.id)
                    .order_by(ExperimentSample.sample_id.asc())
                )
            )
            .scalars()
            .all()
        )
        sample_count = len(samples)
    else:
        sample_count = int(
            (
                await session.execute(
                    select(func.count(ExperimentSample.id)).where(
                        ExperimentSample.experiment_id == experiment.id
                    )
                )
            ).scalar_one()
        )
    return serialize_experiment(experiment, sample_count, samples=samples)
