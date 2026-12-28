import asyncio
import contextlib
import math
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import UUID

import numpy as np
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Chunk, Experiment, ExperimentSample, Paper
from app.evaluation.dataset import EvalCategory, EvalDatasetLoader, EvalSample, LabelStatus
from app.evaluation.ragas_eval import (
    RAGAS_METRIC_NAMES,
    RagasEvaluator,
    RagasSampleInput,
    format_redacted_error,
)
from app.evaluation.retrieval_metrics import DEFAULT_KS, RetrievalMetricSuite
from app.generation.citation_verifier import (
    ClaimVerifier,
    score_abstention_accuracy,
    score_multi_hop_accuracy,
)
from app.generation.llm_client import LLMClientProtocol
from app.generation.prompts import ABSTENTION_PHRASE, build_rag_messages, is_abstention_text
from app.generation.service import RetrieverProtocol
from app.observability.cost import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_RERANKER_MODEL,
    CostCalculator,
    estimate_token_count,
)
from app.retrieval.config import RetrievalConfig, RetrievalMode, RetrievedChunk
from app.schemas.evaluation import (
    ExperimentComparison,
    ExperimentComparisonSummary,
    MetricDelta,
)

CITATION_METRIC_NAMES: tuple[str, ...] = (
    "citation_precision",
    "citation_coverage",
    "citation_recall",
    "unsupported_claim_rate",
    "abstention_accuracy",
    "multi_hop_accuracy",
)
GENERATION_METRIC_NAMES: tuple[str, ...] = RAGAS_METRIC_NAMES + CITATION_METRIC_NAMES
COST_DELTA_KEYS: tuple[str, ...] = (
    "total_input_tokens",
    "total_output_tokens",
    "total_tokens",
    "total_cost_usd",
    "avg_cost_per_query_usd",
    "estimated_cost_per_1k_queries_usd",
)
STAGE_KEYS_ORDER: tuple[str, ...] = (
    "query_embedding",
    "bm25",
    "vector",
    "fusion",
    "rerank",
    "context_construction",
    "llm_ttft",
    "llm_generation",
)


@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    config_id: str
    dataset_version: str
    dataset_split: Literal["dev", "test"]
    retrieval_config: RetrievalConfig
    run_generation: bool = True
    run_citations: bool = True
    run_ragas: bool = True
    sample_limit: int | None = None
    stratified: bool = True
    resume_experiment_id: UUID | None = None
    llm_model: str | None = None
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    reranker_model: str = DEFAULT_RERANKER_MODEL
    chunking_strategy: str = "section_aware"
    chunk_size: int = 512
    chunk_overlap: int = 64
    ks: tuple[int, ...] = DEFAULT_KS
    max_tokens: int = 1024
    temperature: float = 0.0
    timeout_s: float | None = None


def _finite_float_or_none(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return number


def _compute_percentiles(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {"p50": None, "p95": None, "p99": None, "count": 0}
    p50, p95, p99 = np.percentile(np.asarray(values, dtype=np.float64), [50, 95, 99])
    return {
        "p50": float(p50),
        "p95": float(p95),
        "p99": float(p99),
        "count": len(values),
    }


def _mean_or_none(values: Sequence[Any]) -> float | None:
    finite = [num for raw in values if (num := _finite_float_or_none(raw)) is not None]
    if not finite:
        return None
    return sum(finite) / len(finite)


def _derive_fusion_strategy(mode: RetrievalMode) -> str:
    if mode == RetrievalMode.HYBRID:
        return "linear"
    if mode in (RetrievalMode.HYBRID_RRF, RetrievalMode.HYBRID_RERANK, RetrievalMode.OPTIMIZED):
        return "rrf"
    return "none"


def _select_samples(
    samples: list[EvalSample],
    sample_limit: int | None,
    stratified: bool,
) -> list[EvalSample]:
    if sample_limit is None:
        return list(samples)
    if sample_limit <= 0:
        raise ValueError("sample_limit must be a positive integer")
    if sample_limit >= len(samples):
        return list(samples)
    if not stratified:
        return list(samples[:sample_limit])

    groups: dict[str, list[EvalSample]] = defaultdict(list)
    for sample in samples:
        groups[sample.category.value].append(sample)
    ordered_keys = sorted(groups.keys())
    selected: list[EvalSample] = []
    depth = 0
    while len(selected) < sample_limit:
        added_any = False
        for key in ordered_keys:
            bucket = groups[key]
            if depth < len(bucket):
                selected.append(bucket[depth])
                added_any = True
                if len(selected) >= sample_limit:
                    break
        if not added_any:
            break
        depth += 1
    return selected


def _count_label_statuses(samples: Sequence[EvalSample]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for status in LabelStatus:
        count = sum(1 for sample in samples if sample.label_status == status)
        if count > 0:
            counts[status.value] = count
    return counts


def _build_config_json(spec: ExperimentSpec, samples: Sequence[EvalSample]) -> dict[str, Any]:
    cfg = spec.retrieval_config
    return {
        "config_id": spec.config_id,
        "embedding_model": spec.embedding_model,
        "chunking_strategy": spec.chunking_strategy,
        "chunk_size": spec.chunk_size,
        "chunk_overlap": spec.chunk_overlap,
        "retrieval_mode": cfg.mode.value,
        "top_k": cfg.top_k,
        "candidate_k": cfg.candidate_k,
        "rrf_k": cfg.rrf_k,
        "alpha": cfg.alpha,
        "use_reranker": cfg.use_reranker,
        "reranker_model": spec.reranker_model if cfg.use_reranker else None,
        "fusion_strategy": _derive_fusion_strategy(cfg.mode),
        "use_metadata_filter": cfg.use_metadata_filter,
        "use_query_expansion": cfg.use_query_expansion,
        "use_llm_rewrite": cfg.use_llm_rewrite,
        "llm_model": spec.llm_model,
        "dataset_version": spec.dataset_version,
        "dataset_split": spec.dataset_split,
        "label_status_counts": _count_label_statuses(samples),
        "run_generation": spec.run_generation,
        "run_citations": spec.run_citations,
        "run_ragas": spec.run_ragas,
        "sample_limit": spec.sample_limit,
        "stratified": spec.stratified,
        "total_samples": len(samples),
    }


def _serialize_chunks(chunks: Sequence[RetrievedChunk]) -> list[dict[str, Any]]:
    return [
        {
            "passage_id": chunk.passage_id,
            "paper_id": chunk.paper_id,
            "arxiv_id": chunk.arxiv_id,
            "title": chunk.title,
            "page_number": chunk.page_number,
            "section_title": chunk.section_title,
            "text": chunk.text,
            "score": float(chunk.score),
            "rank": int(chunk.rank),
            "metadata": dict(chunk.metadata),
        }
        for chunk in chunks
    ]


def _deserialize_chunks(raw_chunks: Any) -> list[RetrievedChunk]:
    if not isinstance(raw_chunks, list):
        return []
    restored: list[RetrievedChunk] = []
    for item in raw_chunks:
        if not isinstance(item, Mapping):
            continue
        restored.append(
            RetrievedChunk(
                passage_id=str(item["passage_id"]),
                paper_id=str(item["paper_id"]),
                arxiv_id=str(item["arxiv_id"]),
                title=str(item["title"]),
                page_number=int(item["page_number"]),
                section_title=str(item.get("section_title", "")),
                text=str(item["text"]),
                score=float(item.get("score", 0.0)),
                rank=int(item.get("rank", len(restored) + 1)),
                metadata=dict(item.get("metadata") or {}),
            )
        )
    return restored


def _copy_metrics(row: ExperimentSample) -> dict[str, Any]:
    existing = dict(row.metrics_json or {})
    stages = dict(existing.get("stages_completed") or {})
    existing["stages_completed"] = {
        "retrieval": bool(stages.get("retrieval", False)),
        "generation": bool(stages.get("generation", False)),
        "citation_eval": bool(stages.get("citation_eval", False)),
        "ragas_eval": bool(stages.get("ragas_eval", False)),
    }
    return existing


def _build_delta(val_a: Any, val_b: Any) -> MetricDelta:
    num_a = _finite_float_or_none(val_a)
    num_b = _finite_float_or_none(val_b)
    if num_a is None or num_b is None:
        return MetricDelta(
            value_a=num_a,
            value_b=num_b,
            absolute_delta=None,
            relative_delta=None,
        )
    abs_delta = num_b - num_a
    rel_delta = (num_b - num_a) / num_a if num_a != 0.0 else None
    return MetricDelta(
        value_a=num_a,
        value_b=num_b,
        absolute_delta=abs_delta,
        relative_delta=rel_delta,
    )


def _flatten_latency_metrics(latency_metrics: Mapping[str, Any] | None) -> dict[str, float | None]:
    if not isinstance(latency_metrics, Mapping):
        return {}
    flattened: dict[str, float | None] = {}
    for top_key in ("end_to_end_ms", "ttft_ms"):
        bucket = latency_metrics.get(top_key)
        if isinstance(bucket, Mapping):
            for stat in ("p50", "p95", "p99"):
                flattened[f"{top_key}.{stat}"] = _finite_float_or_none(bucket.get(stat))
    stages = latency_metrics.get("stages_ms")
    if isinstance(stages, Mapping):
        for stage_name, bucket in sorted(stages.items()):
            if isinstance(bucket, Mapping):
                for stat in ("p50", "p95", "p99"):
                    flattened[f"stages_ms.{stage_name}.{stat}"] = _finite_float_or_none(
                        bucket.get(stat)
                    )
    return flattened


def _compare_dict_sections(
    dict_a: Mapping[str, Any] | None,
    dict_b: Mapping[str, Any] | None,
    fixed_keys: Sequence[str] | None = None,
) -> dict[str, MetricDelta]:
    map_a = dict_a if isinstance(dict_a, Mapping) else {}
    map_b = dict_b if isinstance(dict_b, Mapping) else {}
    keys: list[str] = []
    seen: set[str] = set()
    if fixed_keys is not None:
        for key in fixed_keys:
            if key not in seen:
                seen.add(key)
                keys.append(key)
    else:
        for source in (map_a, map_b):
            for key in source:
                if key not in seen:
                    seen.add(key)
                    keys.append(str(key))
    return {key: _build_delta(map_a.get(key), map_b.get(key)) for key in keys}


def compare_experiments(exp_a: Experiment, exp_b: Experiment) -> ExperimentComparison:
    retrieval_deltas = _compare_dict_sections(exp_a.retrieval_metrics, exp_b.retrieval_metrics)
    gen_a = exp_a.generation_metrics if isinstance(exp_a.generation_metrics, Mapping) else {}
    gen_b = exp_b.generation_metrics if isinstance(exp_b.generation_metrics, Mapping) else {}
    gen_keys: list[str] = list(GENERATION_METRIC_NAMES)
    for source in (gen_a, gen_b):
        for key, value in source.items():
            if key in gen_keys or key in ("ragas_error", "label_provenance"):
                continue
            if isinstance(value, (int, float)) or value is None:
                gen_keys.append(str(key))
    generation_deltas = _compare_dict_sections(gen_a, gen_b, fixed_keys=gen_keys)
    lat_a = _flatten_latency_metrics(exp_a.latency_metrics)
    lat_b = _flatten_latency_metrics(exp_b.latency_metrics)
    latency_deltas = _compare_dict_sections(lat_a, lat_b)
    cost_deltas = _compare_dict_sections(
        exp_a.cost_metrics,
        exp_b.cost_metrics,
        fixed_keys=COST_DELTA_KEYS,
    )
    return ExperimentComparison(
        experiment_a=ExperimentComparisonSummary.model_validate(exp_a),
        experiment_b=ExperimentComparisonSummary.model_validate(exp_b),
        retrieval=retrieval_deltas,
        generation=generation_deltas,
        latency=latency_deltas,
        cost=cost_deltas,
    )


def _aggregate_generation_metrics(
    rows: Sequence[ExperimentSample],
    *,
    ragas_error: str | None = None,
) -> dict[str, Any]:
    aggregated: dict[str, Any] = {}
    sample_ragas_errors: list[str] = []
    if ragas_error:
        sample_ragas_errors.append(ragas_error)

    for metric_name in RAGAS_METRIC_NAMES:
        values: list[Any] = []
        for row in rows:
            ragas_block = (row.metrics_json or {}).get("ragas")
            if isinstance(ragas_block, Mapping):
                values.append(ragas_block.get(metric_name))
        aggregated[metric_name] = _mean_or_none(values)

    for row in rows:
        ragas_block = (row.metrics_json or {}).get("ragas")
        if isinstance(ragas_block, Mapping):
            err = ragas_block.get("ragas_error")
            if isinstance(err, str) and err and err not in sample_ragas_errors:
                sample_ragas_errors.append(err)

    for metric_name in CITATION_METRIC_NAMES:
        values = []
        for row in rows:
            citation_block = (row.metrics_json or {}).get("citation")
            if isinstance(citation_block, Mapping):
                values.append(citation_block.get(metric_name))
        aggregated[metric_name] = _mean_or_none(values)

    aggregated["ragas_error"] = (
        "; ".join(sample_ragas_errors[:5]) if sample_ragas_errors else None
    )
    return aggregated


def _build_label_provenance(rows: Sequence[ExperimentSample]) -> dict[str, Any]:
    grouped: dict[str, list[ExperimentSample]] = defaultdict(list)
    for row in rows:
        status = str((row.metrics_json or {}).get("label_status") or "unknown")
        grouped[status].append(row)
    provenance: dict[str, Any] = {}
    for status, subset in sorted(grouped.items()):
        ir_rows = [
            row.metrics_json["retrieval"]
            for row in subset
            if isinstance((row.metrics_json or {}).get("retrieval"), Mapping)
        ]
        gen_summary = _aggregate_generation_metrics(subset)
        provenance[status] = {
            "count": len(subset),
            "retrieval_metrics": RetrievalMetricSuite.aggregate(ir_rows) if ir_rows else {},
            "generation_metrics": {
                key: gen_summary[key] for key in GENERATION_METRIC_NAMES
            },
        }
    return provenance


def _aggregate_latency_metrics(rows: Sequence[ExperimentSample]) -> dict[str, Any]:
    e2e_values: list[float] = []
    ttft_values: list[float] = []
    stage_buckets: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        latencies = row.stage_latencies_ms if isinstance(row.stage_latencies_ms, Mapping) else {}
        e2e = _finite_float_or_none(latencies.get("end_to_end"))
        if e2e is not None and e2e >= 0.0:
            e2e_values.append(e2e)
        ttft = _finite_float_or_none(latencies.get("llm_ttft"))
        if ttft is not None and ttft >= 0.0:
            ttft_values.append(ttft)
        for stage_key in STAGE_KEYS_ORDER:
            val = _finite_float_or_none(latencies.get(stage_key))
            if val is not None and val > 0.0:
                stage_buckets[stage_key].append(val)
    return {
        "end_to_end_ms": _compute_percentiles(e2e_values),
        "ttft_ms": _compute_percentiles(ttft_values),
        "stages_ms": {
            stage_key: _compute_percentiles(stage_buckets[stage_key])
            for stage_key in STAGE_KEYS_ORDER
            if stage_buckets.get(stage_key)
        },
    }


def _aggregate_cost_metrics(rows: Sequence[ExperimentSample]) -> dict[str, Any]:
    input_vals = [int(row.input_tokens) for row in rows if row.input_tokens is not None]
    output_vals = [int(row.output_tokens) for row in rows if row.output_tokens is not None]
    total_input = sum(input_vals) if input_vals else None
    total_output = sum(output_vals) if output_vals else None
    total_tokens = (
        (total_input or 0) + (total_output or 0)
        if total_input is not None or total_output is not None
        else None
    )
    priced = [
        val
        for row in rows
        if (val := _finite_float_or_none(row.estimated_cost_usd)) is not None
    ]
    total_cost = sum(priced) if priced else None
    avg_cost = total_cost / len(priced) if total_cost is not None and priced else None
    per_1k = avg_cost * 1000.0 if avg_cost is not None else None
    return {
        "total_input_tokens": total_input,
        "total_output_tokens": total_output,
        "total_tokens": total_tokens,
        "total_cost_usd": total_cost,
        "avg_cost_per_query_usd": avg_cost,
        "estimated_cost_per_1k_queries_usd": per_1k,
        "priced_sample_count": len(priced),
        "unpriced_sample_count": len(rows) - len(priced),
        "sample_count": len(rows),
    }


RuntimeFactory = Callable[
    [str | None, float | None],
    AbstractAsyncContextManager[tuple[LLMClientProtocol, RagasEvaluator]],
]


def _validate_resume_compatibility(experiment: Experiment, spec: ExperimentSpec) -> None:
    mismatches: list[str] = []
    if experiment.dataset_version != spec.dataset_version:
        mismatches.append(
            f"dataset_version ({experiment.dataset_version!r} != {spec.dataset_version!r})"
        )
    if experiment.dataset_split != spec.dataset_split:
        mismatches.append(f"dataset_split ({experiment.dataset_split!r} != {spec.dataset_split!r})")

    existing_cfg = experiment.config_json if isinstance(experiment.config_json, Mapping) else {}
    existing_config_id = existing_cfg.get("config_id", experiment.config_id)
    if experiment.config_id != spec.config_id or existing_config_id != spec.config_id:
        mismatches.append(f"config_id ({experiment.config_id!r} != {spec.config_id!r})")

    checks: tuple[tuple[str, Any], ...] = (
        ("retrieval_mode", spec.retrieval_config.mode.value),
        ("top_k", spec.retrieval_config.top_k),
        ("candidate_k", spec.retrieval_config.candidate_k),
        ("use_reranker", spec.retrieval_config.use_reranker),
    )
    for key, expected in checks:
        if key in existing_cfg and existing_cfg[key] != expected:
            mismatches.append(f"{key} ({existing_cfg[key]!r} != {expected!r})")

    if spec.run_generation and "llm_model" in existing_cfg:
        if existing_cfg["llm_model"] != spec.llm_model:
            mismatches.append(f"llm_model ({existing_cfg['llm_model']!r} != {spec.llm_model!r})")

    if mismatches:
        raise ValueError("Resume experiment config mismatch: " + ", ".join(mismatches))


class ExperimentRunner:
    def __init__(
        self,
        session: AsyncSession,
        retriever: RetrieverProtocol,
        *,
        llm_client: LLMClientProtocol | None = None,
        claim_verifier: ClaimVerifier | None = None,
        ragas_evaluator: RagasEvaluator | None = None,
        cost_calculator: CostCalculator | None = None,
        dataset_loader: EvalDatasetLoader | None = None,
        runtime_factory: RuntimeFactory | None = None,
        secret_to_redact: str | None = None,
    ) -> None:
        self._session = session
        self._retriever = retriever
        self._llm_client = llm_client
        self._claim_verifier = claim_verifier if claim_verifier is not None else ClaimVerifier()
        self._ragas_evaluator = ragas_evaluator if ragas_evaluator is not None else RagasEvaluator()
        self._cost_calculator = cost_calculator
        self._dataset_loader = (
            dataset_loader if dataset_loader is not None else EvalDatasetLoader()
        )
        self._runtime_factory = runtime_factory
        self._secret_to_redact = secret_to_redact

    async def _load_or_create_experiment(
        self,
        spec: ExperimentSpec,
        selected_samples: Sequence[EvalSample],
    ) -> tuple[Experiment, dict[str, ExperimentSample]]:
        if spec.resume_experiment_id is not None:
            experiment = (
                await self._session.execute(
                    select(Experiment).where(Experiment.id == spec.resume_experiment_id)
                )
            ).scalar_one_or_none()
            if experiment is None:
                raise LookupError(f"Experiment {spec.resume_experiment_id} not found")
            _validate_resume_compatibility(experiment, spec)
            experiment.status = "running"
            await self._session.commit()
            await self._session.refresh(experiment)
            existing_rows = (
                await self._session.execute(
                    select(ExperimentSample).where(
                        ExperimentSample.experiment_id == experiment.id
                    )
                )
            ).scalars().all()
            return experiment, {row.sample_id: row for row in existing_rows}

        experiment = Experiment(
            name=spec.name,
            config_id=spec.config_id,
            dataset_version=spec.dataset_version,
            dataset_split=spec.dataset_split,
            config_json=_build_config_json(spec, selected_samples),
            status="running",
        )
        self._session.add(experiment)
        await self._session.commit()
        await self._session.refresh(experiment)
        return experiment, {}

    async def _resolve_chunks_for_row(self, row: ExperimentSample) -> list[RetrievedChunk]:
        snapshot = (row.metrics_json or {}).get("retrieved_chunks_snapshot")
        if isinstance(snapshot, list):
            return _deserialize_chunks(snapshot)
        if not row.retrieved_passage_ids:
            return []
        stmt = (
            select(Chunk, Paper)
            .join(Paper, Chunk.paper_id == Paper.id)
            .where(Chunk.passage_id.in_(row.retrieved_passage_ids))
        )
        db_rows = (await self._session.execute(stmt)).all()
        by_pid = {chunk.passage_id: (chunk, paper) for chunk, paper in db_rows}
        chunks: list[RetrievedChunk] = []
        for rank, passage_id in enumerate(row.retrieved_passage_ids, start=1):
            pair = by_pid.get(passage_id)
            if pair is None:
                continue
            chunk, paper = pair
            chunks.append(
                RetrievedChunk(
                    passage_id=chunk.passage_id,
                    paper_id=str(paper.id),
                    arxiv_id=paper.arxiv_id,
                    title=paper.title,
                    page_number=chunk.page_number,
                    section_title=chunk.section_title,
                    text=chunk.text,
                    score=0.0,
                    rank=rank,
                    metadata=dict(chunk.chunk_metadata or {}),
                )
            )
        return chunks

    def _estimate_local_cost(
        self,
        spec: ExperimentSpec,
        rewritten_query: str,
        *,
        cache_hit: bool,
        model: str | None = None,
        input_tokens: int | None = 0,
        output_tokens: int | None = 0,
    ) -> float | None:
        if self._cost_calculator is None:
            return None
        embedding_tokens = (
            estimate_token_count(rewritten_query)
            if not cache_hit and spec.retrieval_config.mode != RetrievalMode.BM25
            else 0
        )
        rerank_calls = (
            1
            if not cache_hit
            and spec.retrieval_config.use_reranker
            and spec.retrieval_config.mode
            in (RetrievalMode.HYBRID_RERANK, RetrievalMode.OPTIMIZED)
            else 0
        )
        breakdown = self._cost_calculator.estimate(
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            embedding_tokens=embedding_tokens,
            rerank_calls=rerank_calls,
            embedding_model=spec.embedding_model,
            reranker_model=spec.reranker_model,
        )
        return breakdown.total_cost_usd

    async def _run_retrieval_stage(
        self,
        experiment: Experiment,
        samples: Sequence[EvalSample],
        existing_by_id: dict[str, ExperimentSample],
        spec: ExperimentSpec,
    ) -> None:
        for sample in samples:
            row = existing_by_id.get(sample.sample_id)
            if row is not None and (row.metrics_json or {}).get("stages_completed", {}).get(
                "retrieval"
            ):
                continue

            start = time.perf_counter()
            result = await self._retriever.retrieve(sample.question, spec.retrieval_config)
            retrieval_wall_ms = (time.perf_counter() - start) * 1000.0
            retrieved_ids = [chunk.passage_id for chunk in result.chunks]
            ir_metrics = RetrievalMetricSuite.evaluate_query(
                retrieved_ids,
                set(sample.relevant_passage_ids),
                ks=spec.ks,
            )
            stage_latencies: dict[str, float | None] = {
                key: float(value) for key, value in result.stage_latencies_ms.items()
            }
            stage_latencies["end_to_end"] = retrieval_wall_ms
            estimated_cost = (
                None
                if spec.run_generation
                else self._estimate_local_cost(
                    spec,
                    result.rewritten_query,
                    cache_hit=result.cache_hit,
                )
            )
            metrics_payload = _copy_metrics(row) if row is not None else {
                "stages_completed": {
                    "retrieval": False,
                    "generation": False,
                    "citation_eval": False,
                    "ragas_eval": False,
                }
            }
            metrics_payload["label_status"] = sample.label_status.value
            metrics_payload["retrieval"] = ir_metrics
            metrics_payload["retrieved_chunks_snapshot"] = _serialize_chunks(result.chunks)
            metrics_payload["retrieval_meta"] = {
                "cache_hit": result.cache_hit,
                "rewritten_query": result.rewritten_query,
                "applied_filters": dict(result.applied_filters),
                "retrieval_wall_ms": retrieval_wall_ms,
            }
            metrics_payload["stages_completed"]["retrieval"] = True

            if row is None:
                row = ExperimentSample(
                    experiment_id=experiment.id,
                    sample_id=sample.sample_id,
                    category=sample.category.value,
                    question=sample.question,
                    retrieved_passage_ids=retrieved_ids,
                    metrics_json=metrics_payload,
                    stage_latencies_ms=stage_latencies,
                    estimated_cost_usd=estimated_cost,
                )
                self._session.add(row)
            else:
                row.category = sample.category.value
                row.question = sample.question
                row.retrieved_passage_ids = retrieved_ids
                row.metrics_json = metrics_payload
                row.stage_latencies_ms = stage_latencies
                row.estimated_cost_usd = estimated_cost

            await self._session.commit()
            await self._session.refresh(row)
            existing_by_id[sample.sample_id] = row

    async def _run_generation_stage(
        self,
        samples: Sequence[EvalSample],
        existing_by_id: dict[str, ExperimentSample],
        spec: ExperimentSpec,
        llm_client: LLMClientProtocol,
    ) -> bool:
        had_failure = False
        for sample in samples:
            row = existing_by_id.get(sample.sample_id)
            if row is None:
                had_failure = True
                continue
            metrics_payload = _copy_metrics(row)
            if metrics_payload["stages_completed"].get("generation"):
                continue

            chunks = await self._resolve_chunks_for_row(row)
            retrieval_meta = metrics_payload.get("retrieval_meta") or {}
            retrieval_wall_ms = float(retrieval_meta.get("retrieval_wall_ms") or 0.0)
            cache_hit = bool(retrieval_meta.get("cache_hit", False))
            rewritten_query = str(retrieval_meta.get("rewritten_query") or sample.question)
            latencies = dict(row.stage_latencies_ms or {})

            if not chunks:
                row.generated_answer = ABSTENTION_PHRASE
                row.abstained = True
                row.citations = []
                row.input_tokens = 0
                row.output_tokens = 0
                row.estimated_cost_usd = self._estimate_local_cost(
                    spec,
                    rewritten_query,
                    cache_hit=cache_hit,
                    model=None,
                    input_tokens=0,
                    output_tokens=0,
                )
                latencies["context_construction"] = 0.0
                latencies["llm_ttft"] = None
                latencies["llm_generation"] = 0.0
                latencies["end_to_end"] = retrieval_wall_ms
                row.stage_latencies_ms = latencies
                metrics_payload["generation"] = {
                    "model": None,
                    "provider": None,
                    "empty_retrieval_abstention": True,
                    "error": None,
                }
                metrics_payload["stages_completed"]["generation"] = True
                row.metrics_json = metrics_payload
                await self._session.commit()
                continue

            ctx_start = time.perf_counter()
            messages = build_rag_messages(sample.question, chunks)
            context_ms = (time.perf_counter() - ctx_start) * 1000.0
            gen_start = time.perf_counter()
            try:
                llm_response = await llm_client.complete(
                    messages,
                    max_tokens=spec.max_tokens,
                    temperature=spec.temperature,
                    timeout_s=spec.timeout_s,
                )
            except Exception as exc:
                had_failure = True
                row.generated_answer = None
                row.abstained = None
                row.citations = None
                row.input_tokens = None
                row.output_tokens = None
                row.estimated_cost_usd = None
                latencies["context_construction"] = context_ms
                latencies["llm_ttft"] = None
                latencies["llm_generation"] = None
                latencies["end_to_end"] = None
                row.stage_latencies_ms = latencies
                metrics_payload["generation"] = {
                    "model": spec.llm_model,
                    "provider": None,
                    "empty_retrieval_abstention": False,
                    "error": format_redacted_error(exc, secret=self._secret_to_redact),
                }
                row.metrics_json = metrics_payload
                await self._session.commit()
                continue

            gen_wall_ms = (time.perf_counter() - gen_start) * 1000.0
            resolved_model = llm_response.model or spec.llm_model
            row.generated_answer = llm_response.text
            row.abstained = is_abstention_text(llm_response.text)
            row.input_tokens = llm_response.input_tokens
            row.output_tokens = llm_response.output_tokens
            row.estimated_cost_usd = self._estimate_local_cost(
                spec,
                rewritten_query,
                cache_hit=cache_hit,
                model=resolved_model,
                input_tokens=llm_response.input_tokens,
                output_tokens=llm_response.output_tokens,
            )
            latencies["context_construction"] = context_ms
            latencies["llm_ttft"] = llm_response.ttft_ms
            latencies["llm_generation"] = llm_response.generation_ms
            latencies["end_to_end"] = retrieval_wall_ms + context_ms + gen_wall_ms
            row.stage_latencies_ms = latencies
            metrics_payload["generation"] = {
                "model": resolved_model,
                "provider": llm_response.provider,
                "empty_retrieval_abstention": False,
                "error": None,
            }
            metrics_payload["stages_completed"]["generation"] = True
            row.metrics_json = metrics_payload
            await self._session.commit()
        return had_failure

    async def _run_citation_stage(
        self,
        samples: Sequence[EvalSample],
        existing_by_id: dict[str, ExperimentSample],
    ) -> None:
        for sample in samples:
            row = existing_by_id.get(sample.sample_id)
            if row is None:
                continue
            metrics_payload = _copy_metrics(row)
            if metrics_payload["stages_completed"].get("citation_eval"):
                continue
            if not metrics_payload["stages_completed"].get("generation"):
                continue
            if row.generated_answer is None:
                continue

            chunks = await self._resolve_chunks_for_row(row)
            is_unanswerable = sample.category == EvalCategory.UNANSWERABLE
            empty_abstention = bool(
                (metrics_payload.get("generation") or {}).get("empty_retrieval_abstention")
            )
            report = await self._claim_verifier.verify_async(
                row.generated_answer,
                chunks,
                expected_paper_ids=sample.relevant_paper_ids,
                is_unanswerable=is_unanswerable,
                explicit_abstained=empty_abstention,
            )
            abstention_acc = score_abstention_accuracy(report.abstained, is_unanswerable)
            multi_hop_acc = score_multi_hop_accuracy(report, sample.relevant_paper_ids)
            row.abstained = report.abstained
            row.citations = [] if report.abstained else [asdict(c) for c in report.citations]
            metrics_payload["citation"] = {
                "citation_precision": report.citation_precision,
                "citation_coverage": report.citation_coverage,
                "citation_recall": report.citation_recall,
                "unsupported_claim_rate": report.unsupported_claim_rate,
                "abstention_accuracy": abstention_acc,
                "multi_hop_accuracy": multi_hop_acc,
            }
            metrics_payload["stages_completed"]["citation_eval"] = True
            row.metrics_json = metrics_payload
            await self._session.commit()

    async def _run_ragas_stage(
        self,
        samples: Sequence[EvalSample],
        existing_by_id: dict[str, ExperimentSample],
        ragas_evaluator: RagasEvaluator,
    ) -> tuple[bool, str | None]:
        eligible_inputs: list[RagasSampleInput] = []
        eligible_rows: dict[str, ExperimentSample] = {}
        for sample in samples:
            row = existing_by_id.get(sample.sample_id)
            if row is None:
                continue
            metrics_payload = _copy_metrics(row)
            if metrics_payload["stages_completed"].get("ragas_eval"):
                continue
            if not metrics_payload["stages_completed"].get("generation"):
                continue
            if (
                row.generated_answer is None
                or not row.generated_answer.strip()
                or bool(row.abstained)
            ):
                metrics_payload["ragas"] = {
                    **dict.fromkeys(RAGAS_METRIC_NAMES, None),
                    "ragas_error": None,
                }
                metrics_payload["stages_completed"]["ragas_eval"] = True
                row.metrics_json = metrics_payload
                await self._session.commit()
                continue
            chunks = await self._resolve_chunks_for_row(row)
            eligible_inputs.append(
                RagasSampleInput(
                    sample_id=sample.sample_id,
                    question=sample.question,
                    answer=row.generated_answer,
                    contexts=[chunk.text for chunk in chunks],
                    reference_answer=sample.expected_answer,
                )
            )
            eligible_rows[sample.sample_id] = row

        if not eligible_inputs:
            return False, None

        ragas_result = await ragas_evaluator.evaluate_samples(eligible_inputs)
        had_failure = False
        for item in eligible_inputs:
            row = eligible_rows[item.sample_id]
            metrics_payload = _copy_metrics(row)
            scores = ragas_result.per_sample.get(
                item.sample_id,
                dict.fromkeys(RAGAS_METRIC_NAMES, None),
            )
            sample_error = ragas_result.per_sample_errors.get(item.sample_id)
            has_any_score = any(val is not None for val in scores.values())
            metrics_payload["ragas"] = {
                **{name: scores.get(name) for name in RAGAS_METRIC_NAMES},
                "ragas_error": sample_error,
            }
            if has_any_score:
                metrics_payload["stages_completed"]["ragas_eval"] = True
            else:
                had_failure = True
            row.metrics_json = metrics_payload
            await self._session.commit()

        if ragas_result.ragas_error:
            had_failure = True
        return had_failure, ragas_result.ragas_error

    async def _mark_experiment_failed(self, experiment_id: UUID) -> None:
        await self._session.rollback()
        failed_exp = (
            await self._session.execute(select(Experiment).where(Experiment.id == experiment_id))
        ).scalar_one_or_none()
        if failed_exp is not None:
            failed_exp.status = "failed"
            await self._session.commit()

    async def _finalize_failed(self, experiment_id: UUID) -> None:
        mark_task = asyncio.create_task(self._mark_experiment_failed(experiment_id))
        while not mark_task.done():
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.shield(mark_task)

    async def run(self, spec: ExperimentSpec) -> Experiment:
        if spec.run_generation and self._llm_client is None and self._runtime_factory is None:
            raise ValueError("llm_client is required when run_generation=True")
        all_samples = self._dataset_loader.load(spec.dataset_version, spec.dataset_split)
        selected_samples = _select_samples(all_samples, spec.sample_limit, spec.stratified)
        experiment, existing_by_id = await self._load_or_create_experiment(spec, selected_samples)
        experiment_id = experiment.id

        try:
            await self._run_retrieval_stage(experiment, selected_samples, existing_by_id, spec)
            gen_partial = False
            ragas_partial = False
            ragas_error: str | None = None
            if spec.run_generation:
                use_factory = self._runtime_factory is not None and (
                    spec.llm_model is not None or spec.timeout_s is not None
                )
                if use_factory and self._runtime_factory is not None:
                    async with self._runtime_factory(spec.llm_model, spec.timeout_s) as (
                        active_llm,
                        active_ragas,
                    ):
                        gen_partial = await self._run_generation_stage(
                            selected_samples,
                            existing_by_id,
                            spec,
                            active_llm,
                        )
                        if spec.run_citations:
                            await self._run_citation_stage(selected_samples, existing_by_id)
                        if spec.run_ragas:
                            ragas_partial, ragas_error = await self._run_ragas_stage(
                                selected_samples,
                                existing_by_id,
                                active_ragas,
                            )
                else:
                    if self._llm_client is None:
                        raise ValueError("llm_client is required when run_generation=True")
                    gen_partial = await self._run_generation_stage(
                        selected_samples,
                        existing_by_id,
                        spec,
                        self._llm_client,
                    )
                    if spec.run_citations:
                        await self._run_citation_stage(selected_samples, existing_by_id)
                    if spec.run_ragas:
                        ragas_partial, ragas_error = await self._run_ragas_stage(
                            selected_samples,
                            existing_by_id,
                            self._ragas_evaluator,
                        )

            final_rows = list(
                (
                    await self._session.execute(
                        select(ExperimentSample).where(
                            ExperimentSample.experiment_id == experiment_id
                        )
                    )
                )
                .scalars()
                .all()
            )
            ir_rows = [
                row.metrics_json["retrieval"]
                for row in final_rows
                if isinstance((row.metrics_json or {}).get("retrieval"), Mapping)
            ]
            retrieval_metrics = RetrievalMetricSuite.aggregate(ir_rows) if ir_rows else {}
            generation_metrics = _aggregate_generation_metrics(
                final_rows,
                ragas_error=ragas_error,
            )
            generation_metrics["label_provenance"] = _build_label_provenance(final_rows)
            latency_metrics = _aggregate_latency_metrics(final_rows)
            cost_metrics = _aggregate_cost_metrics(final_rows)

            experiment.retrieval_metrics = retrieval_metrics
            experiment.generation_metrics = generation_metrics
            experiment.latency_metrics = latency_metrics
            experiment.cost_metrics = cost_metrics
            experiment.status = "partial" if (gen_partial or ragas_partial) else "completed"
            experiment.completed_at = datetime.now(UTC)
            await self._session.commit()
            await self._session.refresh(experiment)
            return experiment
        except (Exception, asyncio.CancelledError):
            await self._finalize_failed(experiment_id)
            raise
