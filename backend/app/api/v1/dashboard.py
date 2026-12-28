import math
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Query, Request
from sqlalchemy import func, select

from app.api.v1.experiments import serialize_experiment
from app.api.v1.papers import SessionDep
from app.db.models import Chunk, Experiment, ExperimentSample, Paper, QueryTelemetry
from app.db.repositories import CorpusStateRepository
from app.observability.telemetry import TelemetryRecorder, get_telemetry_context
from app.schemas.evaluation import (
    DashboardCostSection,
    DashboardGenerationSection,
    DashboardOverview,
    DashboardRetrievalModeMetrics,
    DashboardRetrievalSection,
    DashboardSummary,
    DashboardSystemSection,
)

router = APIRouter(prefix="/api/v1/dashboard", tags=["dashboard"])

_HEADLINE_RETRIEVAL_KEYS: tuple[str, ...] = ("recall@10", "mrr@10", "ndcg@10")
_HEADLINE_GENERATION_KEYS: tuple[str, ...] = (
    "faithfulness",
    "citation_precision",
    "abstention_accuracy",
    "multi_hop_accuracy",
)


def _float_or_none(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return number


def _int_or_none(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return int(number)


def _pick_latest_eval_experiment(experiments: list[Experiment]) -> Experiment | None:
    for exp in experiments:
        if exp.status in ("completed", "partial"):
            return exp
    return experiments[0] if experiments else None


def _build_retrieval_section(experiments: list[Experiment]) -> DashboardRetrievalSection:
    modes: list[DashboardRetrievalModeMetrics] = []
    best_recall: float | None = None
    best_ndcg: float | None = None
    best_mrr: float | None = None
    best_config_id: str | None = None

    for exp in experiments:
        if not isinstance(exp.retrieval_metrics, dict):
            continue
        cleaned_metrics = {
            str(key): _float_or_none(val) for key, val in exp.retrieval_metrics.items()
        }
        modes.append(
            DashboardRetrievalModeMetrics(
                experiment_id=exp.id,
                name=exp.name,
                config_id=exp.config_id,
                dataset_version=exp.dataset_version,
                dataset_split=exp.dataset_split,
                status=exp.status,
                retrieval_mode=(exp.config_json or {}).get("retrieval_mode"),
                metrics=cleaned_metrics,
                created_at=exp.created_at,
            )
        )
        recall = cleaned_metrics.get("recall@10")
        ndcg = cleaned_metrics.get("ndcg@10")
        mrr = cleaned_metrics.get("mrr@10")
        if recall is not None and (best_recall is None or recall > best_recall):
            best_recall = recall
            best_config_id = exp.config_id
        if ndcg is not None and (best_ndcg is None or ndcg > best_ndcg):
            best_ndcg = ndcg
        if mrr is not None and (best_mrr is None or mrr > best_mrr):
            best_mrr = mrr

    return DashboardRetrievalSection(
        modes=modes,
        best_recall_at_10=best_recall,
        best_ndcg_at_10=best_ndcg,
        best_mrr_at_10=best_mrr,
        best_config_id=best_config_id,
    )


def _build_generation_section(
    latest_exp: Experiment | None,
    experiments: list[Experiment],
) -> DashboardGenerationSection:
    gen = (
        latest_exp.generation_metrics
        if latest_exp is not None and isinstance(latest_exp.generation_metrics, dict)
        else {}
    )
    by_experiment: list[dict[str, Any]] = []
    for exp in experiments:
        if not isinstance(exp.generation_metrics, dict):
            continue
        item_gen = exp.generation_metrics
        by_experiment.append(
            {
                "experiment_id": str(exp.id),
                "name": exp.name,
                "config_id": exp.config_id,
                "retrieval_mode": (exp.config_json or {}).get("retrieval_mode"),
                "status": exp.status,
                "faithfulness": _float_or_none(item_gen.get("faithfulness")),
                "answer_relevancy": _float_or_none(item_gen.get("answer_relevancy")),
                "answer_correctness": _float_or_none(item_gen.get("answer_correctness")),
                "context_precision": _float_or_none(item_gen.get("context_precision")),
                "context_recall": _float_or_none(item_gen.get("context_recall")),
                "citation_precision": _float_or_none(item_gen.get("citation_precision")),
                "citation_coverage": _float_or_none(item_gen.get("citation_coverage")),
                "citation_recall": _float_or_none(item_gen.get("citation_recall")),
                "unsupported_claim_rate": _float_or_none(item_gen.get("unsupported_claim_rate")),
                "abstention_accuracy": _float_or_none(item_gen.get("abstention_accuracy")),
                "multi_hop_accuracy": _float_or_none(item_gen.get("multi_hop_accuracy")),
                "ragas_error": item_gen.get("ragas_error"),
            }
        )

    provenance = gen.get("label_provenance")
    return DashboardGenerationSection(
        latest_experiment_id=latest_exp.id if latest_exp is not None else None,
        latest_config_id=latest_exp.config_id if latest_exp is not None else None,
        faithfulness=_float_or_none(gen.get("faithfulness")),
        answer_relevancy=_float_or_none(gen.get("answer_relevancy")),
        answer_correctness=_float_or_none(gen.get("answer_correctness")),
        context_precision=_float_or_none(gen.get("context_precision")),
        context_recall=_float_or_none(gen.get("context_recall")),
        citation_precision=_float_or_none(gen.get("citation_precision")),
        citation_coverage=_float_or_none(gen.get("citation_coverage")),
        citation_recall=_float_or_none(gen.get("citation_recall")),
        unsupported_claim_rate=_float_or_none(gen.get("unsupported_claim_rate")),
        abstention_accuracy=_float_or_none(gen.get("abstention_accuracy")),
        multi_hop_accuracy=_float_or_none(gen.get("multi_hop_accuracy")),
        ragas_error=gen.get("ragas_error") if isinstance(gen.get("ragas_error"), str) else None,
        label_provenance=provenance if isinstance(provenance, dict) else None,
        by_experiment=by_experiment,
    )


def _build_cost_section(
    live_cost: Any,
    live_tokens: Any,
    latest_exp: Experiment | None,
    experiments: list[Experiment],
) -> DashboardCostSection:
    latest_cost = (
        latest_exp.cost_metrics
        if latest_exp is not None and isinstance(latest_exp.cost_metrics, dict)
        else {}
    )
    by_experiment: list[dict[str, Any]] = []
    for exp in experiments:
        if not isinstance(exp.cost_metrics, dict):
            continue
        item_cost = exp.cost_metrics
        by_experiment.append(
            {
                "experiment_id": str(exp.id),
                "name": exp.name,
                "config_id": exp.config_id,
                "retrieval_mode": (exp.config_json or {}).get("retrieval_mode"),
                "total_cost_usd": _float_or_none(item_cost.get("total_cost_usd")),
                "avg_cost_per_query_usd": _float_or_none(item_cost.get("avg_cost_per_query_usd")),
                "estimated_cost_per_1k_queries_usd": _float_or_none(
                    item_cost.get("estimated_cost_per_1k_queries_usd")
                ),
                "total_input_tokens": _int_or_none(item_cost.get("total_input_tokens")),
                "total_output_tokens": _int_or_none(item_cost.get("total_output_tokens")),
            }
        )
    return DashboardCostSection(
        live_cost=live_cost,
        live_tokens=live_tokens,
        experiment_total_cost_usd=_float_or_none(latest_cost.get("total_cost_usd")),
        experiment_avg_cost_per_query_usd=_float_or_none(
            latest_cost.get("avg_cost_per_query_usd")
        ),
        experiment_estimated_cost_per_1k_queries_usd=_float_or_none(
            latest_cost.get("estimated_cost_per_1k_queries_usd")
        ),
        experiment_total_input_tokens=_int_or_none(latest_cost.get("total_input_tokens")),
        experiment_total_output_tokens=_int_or_none(latest_cost.get("total_output_tokens")),
        by_experiment=by_experiment,
    )


@router.get("/summary", response_model=DashboardSummary)
async def get_dashboard_summary(
    request: Request,
    session: SessionDep,
    window_hours: int = Query(default=24, ge=1, le=720),
) -> DashboardSummary:
    paper_status_rows = (
        await session.execute(
            select(Paper.ingestion_status, func.count(Paper.id)).group_by(Paper.ingestion_status)
        )
    ).all()
    paper_counts = {str(st): int(cnt) for st, cnt in paper_status_rows}
    total_papers = sum(paper_counts.values())
    indexed_papers = paper_counts.get("indexed", 0)
    failed_papers = paper_counts.get("failed", 0)

    total_chunks = int((await session.execute(select(func.count(Chunk.id)))).scalar_one())
    corpus_version = await CorpusStateRepository(session).get_corpus_version()
    total_queries_logged = int(
        (await session.execute(select(func.count(QueryTelemetry.id)))).scalar_one()
    )

    exp_rows = (
        await session.execute(
            select(Experiment, func.count(ExperimentSample.id).label("sample_count"))
            .outerjoin(ExperimentSample, ExperimentSample.experiment_id == Experiment.id)
            .group_by(Experiment.id)
            .order_by(Experiment.created_at.desc(), Experiment.id.desc())
        )
    ).all()
    experiments = [exp for exp, _ in exp_rows]
    serialized_experiments = [
        serialize_experiment(exp, int(sample_count)) for exp, sample_count in exp_rows
    ]
    latest_exp = _pick_latest_eval_experiment(experiments)

    headline_metrics: dict[str, float | None] = {}
    ret_map = (
        latest_exp.retrieval_metrics
        if latest_exp is not None and isinstance(latest_exp.retrieval_metrics, dict)
        else {}
    )
    gen_map = (
        latest_exp.generation_metrics
        if latest_exp is not None and isinstance(latest_exp.generation_metrics, dict)
        else {}
    )
    for key in _HEADLINE_RETRIEVAL_KEYS:
        headline_metrics[key] = _float_or_none(ret_map.get(key))
    for key in _HEADLINE_GENERATION_KEYS:
        headline_metrics[key] = _float_or_none(gen_map.get(key))

    raw_label_counts = (
        (latest_exp.config_json or {}).get("label_status_counts")
        if latest_exp is not None
        else None
    )
    label_status_counts = (
        {str(k): int(v) for k, v in raw_label_counts.items()}
        if isinstance(raw_label_counts, dict)
        else None
    )

    ctx = get_telemetry_context(request)
    recorder = TelemetryRecorder(
        session,
        cost_calculator=ctx.cost_calculator if ctx is not None else None,
        metrics=ctx.metrics if ctx is not None else None,
    )
    telemetry_summary = await recorder.summarize(window_hours=window_hours)

    overview = DashboardOverview(
        total_papers=total_papers,
        indexed_papers=indexed_papers,
        failed_papers=failed_papers,
        total_chunks=total_chunks,
        corpus_version=corpus_version,
        total_experiments=len(experiments),
        completed_experiments=sum(1 for exp in experiments if exp.status == "completed"),
        partial_experiments=sum(1 for exp in experiments if exp.status == "partial"),
        total_queries_logged=total_queries_logged,
        latest_experiment_id=latest_exp.id if latest_exp is not None else None,
        latest_experiment_name=latest_exp.name if latest_exp is not None else None,
        latest_experiment_config_id=latest_exp.config_id if latest_exp is not None else None,
        latest_experiment_status=latest_exp.status if latest_exp is not None else None,
        latest_dataset_version=latest_exp.dataset_version if latest_exp is not None else None,
        headline_metrics=headline_metrics,
        label_status_counts=label_status_counts,
    )
    retrieval_section = _build_retrieval_section(experiments)
    generation_section = _build_generation_section(latest_exp, experiments)
    system_section = DashboardSystemSection(
        telemetry=telemetry_summary,
        latest_experiment_latency=(
            latest_exp.latency_metrics if latest_exp is not None else None
        ),
    )
    cost_section = _build_cost_section(
        telemetry_summary.cost,
        telemetry_summary.tokens,
        latest_exp,
        experiments,
    )

    return DashboardSummary(
        overview=overview,
        retrieval=retrieval_section,
        generation=generation_section,
        system=system_section,
        cost=cost_section,
        experiments=serialized_experiments,
        generated_at=datetime.now(UTC),
    )
