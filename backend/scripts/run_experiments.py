import argparse
import asyncio
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from uuid import UUID

from sqlalchemy import select

from app.config import get_settings
from app.db.models import Experiment
from app.db.session import DatabaseManager
from app.evaluation.dataset import EvalDatasetLoader
from app.evaluation.experiment_runner import (
    ExperimentRunner,
    ExperimentSpec,
    compare_experiments,
)
from app.evaluation.ragas_eval import RagasEvaluator
from app.generation.citation_verifier import ClaimVerifier
from app.generation.llm_client import OpenAICompatLLMClient
from app.observability.cost import CostCalculator
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.config import RetrievalConfig, RetrievalMode
from app.retrieval.embedder import SentenceTransformerEmbedder
from app.retrieval.orchestrator import RetrievalOrchestrator
from app.retrieval.reranker import CrossEncoderReranker


def parse_modes(raw_modes: Sequence[str] | None) -> list[RetrievalMode]:
    if not raw_modes:
        return list(RetrievalMode)
    tokens: list[str] = []
    for raw in raw_modes:
        for item in raw.split(","):
            cleaned = item.strip().lower()
            if cleaned:
                tokens.append(cleaned)
    if not tokens or "all" in tokens:
        return list(RetrievalMode)
    return list(dict.fromkeys(RetrievalMode(token) for token in tokens))


def _fmt_metric(value: Any, digits: int = 4) -> str:
    if value is None or isinstance(value, bool):
        return "N/A"
    if not isinstance(value, (int, float)):
        return "N/A"
    return f"{float(value):.{digits}f}"


def _fmt_latency(bucket: Any, stat: str) -> str:
    if not isinstance(bucket, dict):
        return "N/A"
    return _fmt_metric(bucket.get(stat), digits=1)


def format_summary_table(experiments: Sequence[Experiment]) -> str:
    headers = (
        "config_id",
        "mode",
        "status",
        "recall@10",
        "mrr@10",
        "ndcg@10",
        "faith",
        "cit_prec",
        "p50_ms",
        "p95_ms",
        "$/1k",
    )
    rows: list[tuple[str, ...]] = []
    for exp in experiments:
        ret = exp.retrieval_metrics or {}
        gen = exp.generation_metrics or {}
        lat = exp.latency_metrics or {}
        cost = exp.cost_metrics or {}
        mode = str((exp.config_json or {}).get("retrieval_mode") or "N/A")
        rows.append(
            (
                exp.config_id,
                mode,
                exp.status,
                _fmt_metric(ret.get("recall@10")),
                _fmt_metric(ret.get("mrr@10")),
                _fmt_metric(ret.get("ndcg@10")),
                _fmt_metric(gen.get("faithfulness")),
                _fmt_metric(gen.get("citation_precision")),
                _fmt_latency(lat.get("end_to_end_ms"), "p50"),
                _fmt_latency(lat.get("end_to_end_ms"), "p95"),
                _fmt_metric(cost.get("estimated_cost_per_1k_queries_usd")),
            )
        )
    widths = [
        max(len(headers[idx]), *(len(row[idx]) for row in rows)) if rows else len(headers[idx])
        for idx in range(len(headers))
    ]
    header_line = " | ".join(headers[idx].ljust(widths[idx]) for idx in range(len(headers)))
    sep_line = "-+-".join("-" * width for width in widths)
    body_lines = [
        " | ".join(row[idx].ljust(widths[idx]) for idx in range(len(headers))) for row in rows
    ]
    return "\n".join([header_line, sep_line, *body_lines])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Solomon RAG evaluation experiments")
    parser.add_argument(
        "--mode",
        nargs="+",
        default=["all"],
        help="Retrieval modes to run ('all' or mode names)",
    )
    parser.add_argument("--dataset-version", default="v1")
    parser.add_argument("--dataset-dir", default="data/eval")
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--no-ragas", action="store_true")
    parser.add_argument("--sample-limit", type=int, default=None)
    parser.add_argument("--no-stratify", action="store_true")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--candidate-k", type=int, default=50)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--resume", type=UUID, default=None)
    parser.add_argument("--compare", nargs=2, type=UUID, default=None)
    parser.add_argument("--llm-model", default=None)
    return parser


async def _main_async(args: argparse.Namespace) -> None:
    settings = get_settings()
    override_model = args.llm_model.strip() if isinstance(args.llm_model, str) else None
    resolved_settings = (
        settings.model_copy(update={"llm_model": override_model})
        if override_model
        else settings
    )
    db_manager = DatabaseManager(resolved_settings.database_url)
    llm_client: OpenAICompatLLMClient | None = (
        OpenAICompatLLMClient.from_settings(resolved_settings)
        if args.compare is None and not args.retrieval_only
        else None
    )
    try:
        async with db_manager.async_session() as session:
            if args.compare is not None:
                id_a, id_b = args.compare
                exp_a = (
                    await session.execute(select(Experiment).where(Experiment.id == id_a))
                ).scalar_one_or_none()
                exp_b = (
                    await session.execute(select(Experiment).where(Experiment.id == id_b))
                ).scalar_one_or_none()
                if exp_a is None or exp_b is None:
                    raise SystemExit(
                        "One or both experiment IDs passed to --compare were not found"
                    )
                comparison = compare_experiments(exp_a, exp_b)
                print(json.dumps(comparison.model_dump(mode="json"), indent=2))
                return

            modes = parse_modes(args.mode)
            if args.resume is not None and len(modes) != 1:
                raise SystemExit("--resume requires a single retrieval mode")

            embedder = SentenceTransformerEmbedder(model_name=resolved_settings.embedding_model)
            reranker = CrossEncoderReranker(model_name=resolved_settings.reranker_model)
            bm25 = BM25Retriever()
            orchestrator = RetrievalOrchestrator(
                session=session,
                embedder=embedder,
                reranker=reranker,
                bm25_retriever=bm25,
            )
            runner = ExperimentRunner(
                session=session,
                retriever=orchestrator,
                llm_client=llm_client,
                claim_verifier=ClaimVerifier(reranker=reranker),
                ragas_evaluator=RagasEvaluator.from_settings(
                    resolved_settings,
                    embedder=embedder,
                ),
                cost_calculator=CostCalculator.from_settings(resolved_settings),
                dataset_loader=EvalDatasetLoader(base_dir=Path(args.dataset_dir)),
                secret_to_redact=resolved_settings.hf_token,
            )

            completed_experiments: list[Experiment] = []
            for mode in modes:
                config_id = f"{mode.value}_{args.dataset_version}_{args.split}"
                spec = ExperimentSpec(
                    name=f"{mode.value} ({args.dataset_version}/{args.split})",
                    config_id=config_id,
                    dataset_version=args.dataset_version,
                    dataset_split=args.split,
                    retrieval_config=RetrievalConfig(
                        mode=mode,
                        top_k=args.top_k,
                        candidate_k=args.candidate_k,
                        rrf_k=args.rrf_k,
                        alpha=args.alpha,
                        use_reranker=mode in (RetrievalMode.HYBRID_RERANK, RetrievalMode.OPTIMIZED),
                        use_metadata_filter=mode == RetrievalMode.OPTIMIZED,
                        use_query_expansion=mode == RetrievalMode.OPTIMIZED,
                    ),
                    run_generation=not args.retrieval_only,
                    run_citations=not args.retrieval_only,
                    run_ragas=not args.retrieval_only and not args.no_ragas,
                    sample_limit=args.sample_limit,
                    stratified=not args.no_stratify,
                    resume_experiment_id=args.resume,
                    llm_model=resolved_settings.llm_model,
                    embedding_model=resolved_settings.embedding_model,
                    reranker_model=resolved_settings.reranker_model,
                    chunk_size=resolved_settings.chunk_size,
                    chunk_overlap=resolved_settings.chunk_overlap,
                )
                exp = await runner.run(spec)
                completed_experiments.append(exp)

            print(format_summary_table(completed_experiments))
    finally:
        if llm_client is not None:
            await llm_client.aclose()
        await db_manager.close()


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    asyncio.run(_main_async(args))


if __name__ == "__main__":
    main()
