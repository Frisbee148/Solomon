import asyncio
import json
import math
import sys
import types
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from scripts import run_experiments
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.v1.experiments import get_experiment_runner
from app.api.v1.papers import get_db_session
from app.config import Settings
from app.db.models import Chunk, Experiment, ExperimentSample, Paper, QueryTelemetry
from app.db.session import DatabaseManager
from app.evaluation.dataset import EvalCategory, EvalDatasetLoader, EvalSample, LabelStatus
from app.evaluation.experiment_runner import (
    ExperimentRunner,
    ExperimentSpec,
    compare_experiments,
)
from app.evaluation.ragas_eval import RAGAS_METRIC_NAMES, RagasEvaluator, RagasSampleInput
from app.generation.citation_verifier import ClaimVerifier
from app.generation.llm_client import LLMProviderError, LLMResponse, StreamEvent
from app.generation.prompts import ABSTENTION_PHRASE
from app.main import create_app
from app.observability.cost import CostCalculator
from app.retrieval.config import RetrievalConfig, RetrievalMode, RetrievalResult, RetrievedChunk
from tests.conftest import TEST_DATABASE_URL


class _RecordingRetriever:
    def __init__(
        self,
        chunks_by_question: dict[str, list[RetrievedChunk]],
        *,
        fail_after: int | None = None,
        latencies_by_question: dict[str, dict[str, float]] | None = None,
    ) -> None:
        self._chunks_by_question = chunks_by_question
        self._fail_after = fail_after
        self._latencies_by_question = latencies_by_question or {}
        self.calls: list[str] = []

    async def retrieve(self, query: str, config: RetrievalConfig) -> RetrievalResult:
        _ = config
        self.calls.append(query)
        if self._fail_after is not None and len(self.calls) > self._fail_after:
            raise RuntimeError("Simulated mid-run retrieval interruption")
        chunks = [chunk for chunk in self._chunks_by_question.get(query, [])]
        latencies = dict(
            self._latencies_by_question.get(
                query,
                {
                    "query_embedding": 10.0,
                    "bm25": 5.0,
                    "vector": 12.0,
                    "fusion": 2.0,
                    "rerank": 18.0,
                },
            )
        )
        return RetrievalResult(
            chunks=chunks,
            stage_latencies_ms=latencies,
            cache_hit=False,
            applied_filters={},
            rewritten_query=query,
        )


class _FakeLLMClient:
    def __init__(
        self,
        answers_by_substring: dict[str, str],
        *,
        fail_on_substring: str | None = None,
        input_tokens: int = 200,
        output_tokens: int = 50,
        model: str = "paid-eval-model",
    ) -> None:
        self._answers = answers_by_substring
        self._fail_on_substring = fail_on_substring
        self._input_tokens = input_tokens
        self._output_tokens = output_tokens
        self._model = model
        self.calls: list[str] = []

    async def complete(
        self,
        messages: Any,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        timeout_s: float | None = None,
    ) -> LLMResponse:
        _ = (max_tokens, temperature, timeout_s)
        user_prompt = str(messages[-1]["content"])
        self.calls.append(user_prompt)
        if self._fail_on_substring and self._fail_on_substring in user_prompt:
            raise LLMProviderError("HTTP 429 quota exceeded", status_code=429, provider="mock")
        for key, text in self._answers.items():
            if key in user_prompt:
                return LLMResponse(
                    text=text,
                    input_tokens=self._input_tokens,
                    output_tokens=self._output_tokens,
                    ttft_ms=14.0,
                    generation_ms=42.0,
                    model=self._model,
                    provider="mock",
                )
        return LLMResponse(
            text=ABSTENTION_PHRASE,
            input_tokens=self._input_tokens,
            output_tokens=15,
            ttft_ms=9.0,
            generation_ms=22.0,
            model=self._model,
            provider="mock",
        )

    async def stream(
        self,
        messages: Any,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        timeout_s: float | None = None,
    ) -> AsyncIterator[StreamEvent]:
        resp = await self.complete(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout_s=timeout_s,
        )
        yield StreamEvent(event_type="token", delta=resp.text)
        yield StreamEvent(event_type="done", response=resp)


def _make_chunk(
    passage_id: str,
    paper_id: str,
    arxiv_id: str,
    title: str,
    text: str,
    rank: int,
) -> RetrievedChunk:
    return RetrievedChunk(
        passage_id=passage_id,
        paper_id=paper_id,
        arxiv_id=arxiv_id,
        title=title,
        page_number=1,
        section_title="Methodology",
        text=text,
        score=1.0 / rank,
        rank=rank,
        metadata={},
    )


def _build_eval_dataset(base_dir: Path, version: str = "v1-test") -> tuple[Path, list[EvalSample]]:
    loader = EvalDatasetLoader(base_dir=base_dir)
    dev_samples = [
        EvalSample(
            sample_id="dev-1",
            question="Dev placeholder question about attention mechanisms?",
            expected_answer="Attention relates sequence positions.",
            relevant_paper_ids=["1706.03762"],
            relevant_passage_ids=["1706.03762:p1:c0"],
            relevant_pages=[1],
            category=EvalCategory.SINGLE_PAPER_FACTUAL,
            split="dev",
            label_status=LabelStatus.CURATED_VERIFIED,
            dataset_version=version,
        )
    ]
    test_samples = [
        EvalSample(
            sample_id="test-single",
            question="How does scaled dot-product attention normalize scores?",
            expected_answer="It divides dot products by the square root of the key dimension.",
            relevant_paper_ids=["1706.03762"],
            relevant_passage_ids=["1706.03762:p1:c0"],
            relevant_pages=[1],
            category=EvalCategory.SINGLE_PAPER_FACTUAL,
            split="test",
            label_status=LabelStatus.CURATED_VERIFIED,
            dataset_version=version,
        ),
        EvalSample(
            sample_id="test-multi",
            question="How do Transformer attention and LoRA adapters complement each other?",
            expected_answer=(
                "Transformers use scaled dot-product attention and LoRA injects low-rank matrices."
            ),
            relevant_paper_ids=["1706.03762", "2106.09685"],
            relevant_passage_ids=["1706.03762:p1:c0", "2106.09685:p1:c0"],
            relevant_pages=[1],
            category=EvalCategory.MULTI_HOP,
            split="test",
            label_status=LabelStatus.HUMAN_VERIFIED,
            dataset_version=version,
        ),
        EvalSample(
            sample_id="test-unans",
            question="What is the unpublished 2029 benchmark accuracy on Mars rover telemetry?",
            expected_answer="Insufficient evidence in the corpus to answer.",
            relevant_paper_ids=[],
            relevant_passage_ids=[],
            relevant_pages=[],
            category=EvalCategory.UNANSWERABLE,
            split="test",
            label_status=LabelStatus.UNVERIFIED_GENERATED,
            dataset_version=version,
        ),
    ]
    loader.save_dataset(version, dev_samples, test_samples)
    return base_dir, test_samples


def _make_cost_calculator() -> CostCalculator:
    return CostCalculator(
        {
            "paid-eval-model": {"input_per_1m": 1.0, "output_per_1m": 2.0},
            "BAAI/bge-small-en-v1.5": {"embedding_per_1m": 0.0},
            "cross-encoder/ms-marco-MiniLM-L-6-v2": {"rerank_per_1k": 0.0},
        }
    )


def _make_test_app(
    db_session: AsyncSession | None = None,
    runner: ExperimentRunner | None = None,
) -> Any:
    app = create_app(
        Settings(database_url=TEST_DATABASE_URL, hf_token=None),
        db_manager=object(),
        otel_exporter="none",
    )
    if db_session is not None:

        async def _override_session() -> AsyncIterator[AsyncSession]:
            yield db_session

        app.dependency_overrides[get_db_session] = _override_session
    if runner is not None:
        app.dependency_overrides[get_experiment_runner] = lambda: runner
    return app


async def test_ragas_evaluator_success_and_nan_sanitization() -> None:
    async def scorer(sample: RagasSampleInput) -> dict[str, float | None]:
        if sample.sample_id == "s1":
            return {
                "faithfulness": 0.9,
                "answer_relevancy": 0.8,
                "answer_correctness": 0.7,
                "context_precision": 0.6,
                "context_recall": 1.0,
            }
        return {
            "faithfulness": 0.7,
            "answer_relevancy": float("nan"),
            "answer_correctness": float("inf"),
            "context_precision": 0.8,
            "context_recall": None,
        }

    evaluator = RagasEvaluator(metric_scorer=scorer)
    result = await evaluator.evaluate_samples(
        [
            RagasSampleInput(
                sample_id="s1",
                question="Q1?",
                answer="A1.",
                contexts=["ctx1"],
                reference_answer="R1.",
            ),
            RagasSampleInput(
                sample_id="s2",
                question="Q2?",
                answer="A2.",
                contexts=["ctx2"],
                reference_answer=None,
            ),
        ]
    )
    assert result.ragas_error is None
    assert result.evaluated_count == 2
    assert result.faithfulness == pytest.approx(0.8)
    assert result.answer_relevancy == pytest.approx(0.8)
    assert result.answer_correctness == pytest.approx(0.7)
    assert result.context_precision == pytest.approx(0.7)
    assert result.context_recall == pytest.approx(1.0)
    assert result.per_sample["s2"]["answer_relevancy"] is None
    assert result.per_sample["s2"]["answer_correctness"] is None


async def test_ragas_evaluator_quota_error_and_missing_token_return_none() -> None:
    secret_token = "hf_super_secret_token_value"

    async def failing_scorer(sample: RagasSampleInput) -> dict[str, float | None]:
        _ = sample
        raise RuntimeError(f"429 Too Many Requests: quota exceeded for {secret_token}")

    quota_eval = RagasEvaluator(llm_api_key=secret_token, metric_scorer=failing_scorer)
    quota_result = await quota_eval.evaluate_samples(
        [
            RagasSampleInput(
                sample_id="s1",
                question="Q?",
                answer="A.",
                contexts=["ctx"],
                reference_answer="R.",
            )
        ]
    )
    for name in RAGAS_METRIC_NAMES:
        assert getattr(quota_result, name) is None
        assert quota_result.per_sample["s1"][name] is None
    assert quota_result.ragas_error is not None
    assert "429" in quota_result.ragas_error
    assert secret_token not in quota_result.ragas_error
    assert "[REDACTED]" in quota_result.ragas_error

    missing_token_eval = RagasEvaluator(
        llm_base_url="https://router.huggingface.co/v1",
        llm_api_key=None,
        llm_model="Qwen/Qwen2.5-7B-Instruct",
    )
    missing_result = await missing_token_eval.evaluate_samples(
        [
            RagasSampleInput(
                sample_id="s1",
                question="Q?",
                answer="A.",
                contexts=["ctx"],
                reference_answer="R.",
            )
        ]
    )
    for name in RAGAS_METRIC_NAMES:
        assert getattr(missing_result, name) is None
    assert missing_result.ragas_error is not None
    assert "hf_token" in missing_result.ragas_error.lower()


async def test_experiment_runner_persists_full_config_and_4_stages(
    db_session: AsyncSession,
    tmp_path: Path,
) -> None:
    base_dir, test_samples = _build_eval_dataset(tmp_path)
    c1 = _make_chunk(
        "1706.03762:p1:c0",
        str(uuid.uuid4()),
        "1706.03762",
        "Attention Is All You Need",
        "Scaled dot-product attention divides query key dot products by sqrt key dimension.",
        1,
    )
    c2 = _make_chunk(
        "2106.09685:p1:c0",
        str(uuid.uuid4()),
        "2106.09685",
        "LoRA",
        "LoRA injects trainable low-rank decomposition matrices into transformer layers.",
        2,
    )
    retriever = _RecordingRetriever(
        {
            test_samples[0].question: [c1],
            test_samples[1].question: [c1, c2],
            test_samples[2].question: [c1],
        },
        latencies_by_question={
            test_samples[0].question: {
                "query_embedding": 10.0,
                "bm25": 4.0,
                "vector": 8.0,
                "fusion": 2.0,
                "rerank": 15.0,
            },
            test_samples[1].question: {
                "query_embedding": 20.0,
                "bm25": 6.0,
                "vector": 12.0,
                "fusion": 3.0,
                "rerank": 25.0,
            },
            test_samples[2].question: {
                "query_embedding": 30.0,
                "bm25": 8.0,
                "vector": 16.0,
                "fusion": 4.0,
                "rerank": 35.0,
            },
        },
    )
    llm_client = _FakeLLMClient(
        {
            "scaled dot-product": (
                "Scaled dot-product attention divides dot products by sqrt key dimension [C1]."
            ),
            "LoRA adapters": (
                "Transformers use scaled dot-product attention [C1]. "
                "LoRA injects trainable low-rank decomposition matrices [C2]."
            ),
            "Mars rover": ABSTENTION_PHRASE,
        }
    )

    async def ragas_scorer(sample: RagasSampleInput) -> dict[str, float | None]:
        return {
            "faithfulness": 0.9 if sample.sample_id == "test-single" else 0.7,
            "answer_relevancy": 0.85,
            "answer_correctness": 0.8,
            "context_precision": 0.75,
            "context_recall": 1.0,
        }

    runner = ExperimentRunner(
        session=db_session,
        retriever=retriever,
        llm_client=llm_client,
        claim_verifier=ClaimVerifier(),
        ragas_evaluator=RagasEvaluator(metric_scorer=ragas_scorer),
        cost_calculator=_make_cost_calculator(),
        dataset_loader=EvalDatasetLoader(base_dir=base_dir),
    )
    spec = ExperimentSpec(
        name="Hybrid Rerank Test Run",
        config_id="hybrid_rerank_v1",
        dataset_version="v1-test",
        dataset_split="test",
        retrieval_config=RetrievalConfig(
            mode=RetrievalMode.HYBRID_RERANK,
            top_k=10,
            candidate_k=50,
            rrf_k=60,
            alpha=0.5,
            use_reranker=True,
            use_metadata_filter=False,
            use_query_expansion=False,
            use_llm_rewrite=False,
        ),
        run_generation=True,
        run_citations=True,
        run_ragas=True,
        llm_model="paid-eval-model",
    )

    exp = await runner.run(spec)
    assert exp.status == "completed"
    assert exp.completed_at is not None
    assert len(retriever.calls) == 3
    assert len(llm_client.calls) == 3

    expected_config_keys = {
        "config_id",
        "embedding_model",
        "chunking_strategy",
        "chunk_size",
        "chunk_overlap",
        "retrieval_mode",
        "top_k",
        "candidate_k",
        "rrf_k",
        "alpha",
        "use_reranker",
        "reranker_model",
        "fusion_strategy",
        "use_metadata_filter",
        "use_query_expansion",
        "use_llm_rewrite",
        "llm_model",
        "dataset_version",
        "dataset_split",
        "label_status_counts",
    }
    assert expected_config_keys.issubset(exp.config_json.keys())
    assert exp.config_json["fusion_strategy"] == "rrf"
    assert exp.config_json["label_status_counts"] == {
        "curated_verified": 1,
        "human_verified": 1,
        "unverified_generated": 1,
    }

    samples = list(
        (
            await db_session.execute(
                select(ExperimentSample).where(ExperimentSample.experiment_id == exp.id)
            )
        )
        .scalars()
        .all()
    )
    assert len(samples) == 3

    assert exp.retrieval_metrics is not None
    assert exp.retrieval_metrics["recall@5"] == pytest.approx(1.0)
    assert exp.retrieval_metrics["hit_rate@10"] == pytest.approx(1.0)
    assert exp.retrieval_metrics["mrr@10"] == pytest.approx(1.0)

    assert exp.generation_metrics is not None
    assert exp.generation_metrics["faithfulness"] == pytest.approx(0.8)
    assert exp.generation_metrics["citation_precision"] == pytest.approx(1.0)
    assert exp.generation_metrics["citation_coverage"] == pytest.approx(1.0)
    assert exp.generation_metrics["citation_recall"] == pytest.approx(1.0)
    assert exp.generation_metrics["unsupported_claim_rate"] == pytest.approx(0.0)
    assert exp.generation_metrics["abstention_accuracy"] == pytest.approx(1.0)
    assert exp.generation_metrics["multi_hop_accuracy"] == pytest.approx(1.0)
    assert exp.generation_metrics["ragas_error"] is None
    assert set(exp.generation_metrics["label_provenance"].keys()) == {
        "curated_verified",
        "human_verified",
        "unverified_generated",
    }

    assert exp.latency_metrics is not None
    e2e_values = [
        float(s.stage_latencies_ms["end_to_end"]) for s in samples if s.stage_latencies_ms
    ]
    expected_p50, expected_p95, expected_p99 = np.percentile(e2e_values, [50, 95, 99])
    assert exp.latency_metrics["end_to_end_ms"]["p50"] == pytest.approx(float(expected_p50))
    assert exp.latency_metrics["end_to_end_ms"]["p95"] == pytest.approx(float(expected_p95))
    assert exp.latency_metrics["end_to_end_ms"]["p99"] == pytest.approx(float(expected_p99))
    assert exp.latency_metrics["ttft_ms"]["count"] == 3
    assert exp.latency_metrics["stages_ms"]["rerank"]["p50"] == pytest.approx(25.0)

    assert exp.cost_metrics is not None
    assert exp.cost_metrics["total_input_tokens"] == 600
    assert exp.cost_metrics["total_output_tokens"] == 150
    expected_total_cost = (600 / 1_000_000.0) * 1.0 + (150 / 1_000_000.0) * 2.0
    assert exp.cost_metrics["total_cost_usd"] == pytest.approx(expected_total_cost)
    assert exp.cost_metrics["estimated_cost_per_1k_queries_usd"] == pytest.approx(
        (expected_total_cost / 3.0) * 1000.0
    )


async def test_experiment_runner_resume_skips_completed_samples_without_duplicating(
    db_session: AsyncSession,
    tmp_path: Path,
) -> None:
    base_dir, test_samples = _build_eval_dataset(tmp_path, version="v1-resume")
    c1 = _make_chunk(
        "1706.03762:p1:c0",
        str(uuid.uuid4()),
        "1706.03762",
        "Attention",
        "Scaled dot-product attention divides dot products by sqrt key dimension.",
        1,
    )
    c2 = _make_chunk(
        "2106.09685:p1:c0",
        str(uuid.uuid4()),
        "2106.09685",
        "LoRA",
        "LoRA injects trainable low-rank decomposition matrices.",
        2,
    )
    chunk_map = {
        test_samples[0].question: [c1],
        test_samples[1].question: [c1, c2],
        test_samples[2].question: [c1],
    }

    first_retriever = _RecordingRetriever(chunk_map, fail_after=1)
    first_runner = ExperimentRunner(
        session=db_session,
        retriever=first_retriever,
        llm_client=_FakeLLMClient(
            {
                "scaled dot-product": "Dot products divided by sqrt key dimension [C1].",
                "LoRA adapters": "Attention [C1]. LoRA injects low-rank matrices [C2].",
                "Mars rover": ABSTENTION_PHRASE,
            }
        ),
        claim_verifier=ClaimVerifier(),
        ragas_evaluator=RagasEvaluator(),
        cost_calculator=_make_cost_calculator(),
        dataset_loader=EvalDatasetLoader(base_dir=base_dir),
    )
    spec = ExperimentSpec(
        name="Interrupted Run",
        config_id="resume_cfg",
        dataset_version="v1-resume",
        dataset_split="test",
        retrieval_config=RetrievalConfig(mode=RetrievalMode.HYBRID_RRF),
        run_generation=True,
        run_citations=True,
        run_ragas=True,
        llm_model="paid-eval-model",
    )

    with pytest.raises(RuntimeError, match="Simulated mid-run retrieval interruption"):
        await first_runner.run(spec)

    interrupted_exp = (
        await db_session.execute(select(Experiment).where(Experiment.config_id == "resume_cfg"))
    ).scalar_one()
    assert interrupted_exp.status == "failed"
    persisted_count = int(
        (
            await db_session.execute(
                select(func.count(ExperimentSample.id)).where(
                    ExperimentSample.experiment_id == interrupted_exp.id
                )
            )
        ).scalar_one()
    )
    assert persisted_count == 1

    ragas_called_for: list[str] = []

    async def healthy_ragas(sample: RagasSampleInput) -> dict[str, float | None]:
        ragas_called_for.append(sample.sample_id)
        return {
            "faithfulness": 0.88,
            "answer_relevancy": 0.84,
            "answer_correctness": 0.79,
            "context_precision": 0.91,
            "context_recall": 0.95,
        }

    second_retriever = _RecordingRetriever(chunk_map)
    second_runner = ExperimentRunner(
        session=db_session,
        retriever=second_retriever,
        llm_client=_FakeLLMClient(
            {
                "scaled dot-product": "Dot products divided by sqrt key dimension [C1].",
                "LoRA adapters": (
                    "Transformers use scaled dot-product attention [C1]. "
                    "LoRA injects trainable low-rank matrices [C2]."
                ),
                "Mars rover": ABSTENTION_PHRASE,
            }
        ),
        claim_verifier=ClaimVerifier(),
        ragas_evaluator=RagasEvaluator(metric_scorer=healthy_ragas),
        cost_calculator=_make_cost_calculator(),
        dataset_loader=EvalDatasetLoader(base_dir=base_dir),
    )
    resume_spec = ExperimentSpec(
        name="Interrupted Run",
        config_id="resume_cfg",
        dataset_version="v1-resume",
        dataset_split="test",
        retrieval_config=RetrievalConfig(mode=RetrievalMode.HYBRID_RRF),
        run_generation=True,
        run_citations=True,
        run_ragas=True,
        resume_experiment_id=interrupted_exp.id,
        llm_model="paid-eval-model",
    )
    resumed_exp = await second_runner.run(resume_spec)
    assert resumed_exp.id == interrupted_exp.id
    assert resumed_exp.status == "completed"
    assert len(second_retriever.calls) == 2
    assert test_samples[0].question not in second_retriever.calls
    assert set(ragas_called_for) == {"test-single", "test-multi"}

    total_rows = int(
        (
            await db_session.execute(
                select(func.count(ExperimentSample.id)).where(
                    ExperimentSample.experiment_id == resumed_exp.id
                )
            )
        ).scalar_one()
    )
    assert total_rows == 3
    assert resumed_exp.generation_metrics is not None
    assert resumed_exp.generation_metrics["faithfulness"] == pytest.approx(0.88)


async def test_experiment_runner_ragas_quota_failure_preserves_citation_and_retrieval_metrics(
    db_session: AsyncSession,
    tmp_path: Path,
) -> None:
    base_dir, test_samples = _build_eval_dataset(tmp_path, version="v1-quota")
    c1 = _make_chunk(
        "1706.03762:p1:c0",
        str(uuid.uuid4()),
        "1706.03762",
        "Attention",
        "Scaled dot-product attention divides dot products by sqrt key dimension.",
        1,
    )
    retriever = _RecordingRetriever(
        {
            test_samples[0].question: [c1],
            test_samples[1].question: [c1],
            test_samples[2].question: [],
        }
    )

    async def quota_boom(sample: RagasSampleInput) -> dict[str, float | None]:
        _ = sample
        raise RuntimeError("429 quota exceeded on judge model")

    runner = ExperimentRunner(
        session=db_session,
        retriever=retriever,
        llm_client=_FakeLLMClient(
            {
                "scaled dot-product": (
                    "Scaled dot-product attention divides dot products by sqrt key dimension [C1]."
                ),
                "LoRA adapters": "Transformers use scaled dot-product attention [C1].",
            }
        ),
        claim_verifier=ClaimVerifier(),
        ragas_evaluator=RagasEvaluator(metric_scorer=quota_boom),
        cost_calculator=_make_cost_calculator(),
        dataset_loader=EvalDatasetLoader(base_dir=base_dir),
    )
    exp = await runner.run(
        ExperimentSpec(
            name="RAGAS Quota Failure Run",
            config_id="quota_cfg",
            dataset_version="v1-quota",
            dataset_split="test",
            retrieval_config=RetrievalConfig(mode=RetrievalMode.DENSE),
            llm_model="paid-eval-model",
        )
    )
    assert exp.status == "partial"
    assert exp.retrieval_metrics is not None
    assert exp.retrieval_metrics["recall@5"] == pytest.approx(0.75)
    assert exp.generation_metrics is not None
    for ragas_key in RAGAS_METRIC_NAMES:
        assert exp.generation_metrics[ragas_key] is None
    assert "429 quota exceeded" in str(exp.generation_metrics["ragas_error"])
    assert exp.generation_metrics["citation_precision"] == pytest.approx(1.0)
    assert exp.generation_metrics["abstention_accuracy"] == pytest.approx(1.0)


async def test_compare_experiments_exact_deltas_and_none_preservation(
    db_session: AsyncSession,
) -> None:
    exp_a = Experiment(
        name="Baseline BM25",
        config_id="bm25_v1",
        dataset_version="v1",
        dataset_split="test",
        config_json={"retrieval_mode": "bm25"},
        retrieval_metrics={
            "recall@10": 0.5,
            "mrr@10": 0.0,
            "ndcg@10": 0.4,
            "precision@5": None,
        },
        generation_metrics={
            "faithfulness": 0.6,
            "answer_relevancy": None,
            "citation_precision": 0.8,
            "unsupported_claim_rate": 0.2,
        },
        latency_metrics={
            "end_to_end_ms": {"p50": 100.0, "p95": 200.0, "p99": 300.0, "count": 10},
            "ttft_ms": {"p50": 20.0, "p95": None, "p99": None, "count": 5},
        },
        cost_metrics={
            "total_cost_usd": 0.01,
            "avg_cost_per_query_usd": 0.001,
            "estimated_cost_per_1k_queries_usd": 1.0,
        },
        status="completed",
        completed_at=datetime.now(UTC),
    )
    exp_b = Experiment(
        name="Hybrid Rerank",
        config_id="hybrid_rerank_v1",
        dataset_version="v1",
        dataset_split="test",
        config_json={"retrieval_mode": "hybrid_rerank"},
        retrieval_metrics={
            "recall@10": 0.75,
            "mrr@10": 0.5,
            "ndcg@10": None,
            "precision@5": 0.3,
        },
        generation_metrics={
            "faithfulness": None,
            "answer_relevancy": 0.9,
            "citation_precision": 0.9,
            "unsupported_claim_rate": 0.05,
        },
        latency_metrics={
            "end_to_end_ms": {"p50": 150.0, "p95": 250.0, "p99": 350.0, "count": 10},
            "ttft_ms": {"p50": 25.0, "p95": 50.0, "p99": 80.0, "count": 10},
        },
        cost_metrics={
            "total_cost_usd": 0.02,
            "avg_cost_per_query_usd": 0.002,
            "estimated_cost_per_1k_queries_usd": 2.0,
        },
        status="partial",
        completed_at=datetime.now(UTC),
    )
    db_session.add_all([exp_a, exp_b])
    await db_session.commit()
    await db_session.refresh(exp_a)
    await db_session.refresh(exp_b)

    direct = compare_experiments(exp_a, exp_b)
    assert direct.retrieval["recall@10"].absolute_delta == pytest.approx(0.25)
    assert direct.retrieval["recall@10"].relative_delta == pytest.approx(0.5)
    assert direct.retrieval["mrr@10"].absolute_delta == pytest.approx(0.5)
    assert direct.retrieval["mrr@10"].relative_delta is None
    assert direct.retrieval["ndcg@10"].absolute_delta is None
    assert direct.retrieval["ndcg@10"].relative_delta is None
    assert direct.retrieval["precision@5"].absolute_delta is None
    assert direct.generation["faithfulness"].absolute_delta is None
    assert direct.generation["citation_precision"].absolute_delta == pytest.approx(0.1)
    assert direct.cost["estimated_cost_per_1k_queries_usd"].relative_delta == pytest.approx(1.0)

    app = _make_test_app(db_session=db_session)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(
            "/api/v1/experiments/compare",
            params={"a": str(exp_a.id), "b": str(exp_b.id)},
        )
        missing_resp = await client.get(
            "/api/v1/experiments/compare",
            params={"a": str(exp_a.id), "b": str(uuid.uuid4())},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["retrieval"]["recall@10"]["absolute_delta"] == pytest.approx(0.25)
    assert body["retrieval"]["recall@10"]["relative_delta"] == pytest.approx(0.5)
    assert body["retrieval"]["mrr@10"]["relative_delta"] is None
    assert body["retrieval"]["ndcg@10"]["absolute_delta"] is None
    assert body["latency"]["end_to_end_ms.p50"]["absolute_delta"] == pytest.approx(50.0)
    assert missing_resp.status_code == 404


async def test_experiments_api_list_detail_and_run(
    db_session: AsyncSession,
    tmp_path: Path,
) -> None:
    base_dir, test_samples = _build_eval_dataset(tmp_path, version="v1-api")
    c1 = _make_chunk(
        "1706.03762:p1:c0",
        str(uuid.uuid4()),
        "1706.03762",
        "Attention",
        "Scaled dot-product attention divides dot products by sqrt key dimension.",
        1,
    )
    runner = ExperimentRunner(
        session=db_session,
        retriever=_RecordingRetriever({s.question: [c1] for s in test_samples}),
        llm_client=_FakeLLMClient({}),
        claim_verifier=ClaimVerifier(),
        ragas_evaluator=RagasEvaluator(),
        cost_calculator=_make_cost_calculator(),
        dataset_loader=EvalDatasetLoader(base_dir=base_dir),
    )
    app = _make_test_app(db_session=db_session, runner=runner)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        run_resp = await client.post(
            "/api/v1/experiments/run",
            json={
                "name": "API Retrieval Only",
                "config_id": "api_bm25",
                "dataset_version": "v1-api",
                "dataset_split": "test",
                "retrieval_mode": "bm25",
                "run_generation": False,
                "run_citations": False,
                "run_ragas": False,
            },
        )
        assert run_resp.status_code == 200
        created = run_resp.json()
        exp_id = created["id"]
        assert created["sample_count"] == 3
        assert created["generation_metrics"]["faithfulness"] is None

        list_resp = await client.get("/api/v1/experiments", params={"page": 1, "page_size": 10})
        assert list_resp.status_code == 200
        assert list_resp.json()["total"] >= 1
        assert any(item["id"] == exp_id for item in list_resp.json()["items"])

        detail_resp = await client.get(
            f"/api/v1/experiments/{exp_id}",
            params={"include_samples": "true"},
        )
        assert detail_resp.status_code == 200
        detail = detail_resp.json()
        assert len(detail["samples"]) == 3
        for sample in detail["samples"]:
            assert "retrieved_chunks_snapshot" not in (sample["metrics_json"] or {})

        not_found = await client.get(f"/api/v1/experiments/{uuid.uuid4()}")
        assert not_found.status_code == 404

        missing_ds = await client.post(
            "/api/v1/experiments/run",
            json={
                "name": "Missing Dataset",
                "config_id": "missing",
                "dataset_version": "no-such-version",
                "dataset_split": "test",
                "retrieval_mode": "bm25",
                "run_generation": False,
            },
        )
        assert missing_ds.status_code == 404


async def test_dashboard_summary_real_db_counts_and_null_vs_zero(
    db_session: AsyncSession,
) -> None:
    app = _make_test_app(db_session=db_session)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        empty_resp = await client.get("/api/v1/dashboard/summary")
    assert empty_resp.status_code == 200
    empty_data = empty_resp.json()
    assert set(empty_data.keys()) >= {
        "overview",
        "retrieval",
        "generation",
        "system",
        "cost",
        "experiments",
    }
    base_papers = empty_data["overview"]["total_papers"]
    base_chunks = empty_data["overview"]["total_chunks"]

    paper_ok = Paper(
        arxiv_id=f"9901.{uuid.uuid4().hex[:5]}",
        title="Indexed Paper",
        abstract="Abstract",
        authors=["Author A"],
        categories=["cs.CL"],
        ingestion_status="indexed",
    )
    paper_fail = Paper(
        arxiv_id=f"9902.{uuid.uuid4().hex[:5]}",
        title="Failed Paper",
        abstract="",
        authors=[],
        categories=["cs.LG"],
        ingestion_status="failed",
    )
    db_session.add_all([paper_ok, paper_fail])
    await db_session.flush()
    chunk = Chunk(
        paper_id=paper_ok.id,
        passage_id=f"{paper_ok.arxiv_id}:p1:c0",
        chunk_index=0,
        page_number=1,
        section_title="Intro",
        char_start=0,
        char_end=20,
        text="Attention mechanisms",
        token_count=2,
        embedding=[0.1] * 384,
    )
    exp = Experiment(
        name="Dashboard Eval",
        config_id="dash_hybrid_rerank",
        dataset_version="v1",
        dataset_split="test",
        config_json={
            "retrieval_mode": "hybrid_rerank",
            "label_status_counts": {"curated_verified": 1, "unverified_generated": 1},
        },
        retrieval_metrics={"recall@10": 0.0, "ndcg@10": 0.65, "mrr@10": None},
        generation_metrics={
            "faithfulness": None,
            "answer_relevancy": None,
            "answer_correctness": None,
            "context_precision": None,
            "context_recall": None,
            "citation_precision": 0.0,
            "citation_coverage": 0.8,
            "citation_recall": None,
            "unsupported_claim_rate": 0.2,
            "abstention_accuracy": 1.0,
            "multi_hop_accuracy": None,
            "ragas_error": "429 quota exceeded",
        },
        latency_metrics={"end_to_end_ms": {"p50": 120.0, "p95": 180.0, "p99": 200.0, "count": 2}},
        cost_metrics={
            "total_cost_usd": 0.0,
            "avg_cost_per_query_usd": 0.0,
            "estimated_cost_per_1k_queries_usd": 0.0,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
        },
        status="partial",
        completed_at=datetime.now(UTC),
    )
    telemetry = QueryTelemetry(
        request_id=f"req-{uuid.uuid4().hex[:8]}",
        retrieval_mode="hybrid_rerank",
        cache_hit=False,
        cold_start=False,
        status_code=200,
        end_to_end_ms=110.0,
        ttft_ms=25.0,
        stage_latencies_ms={"vector": 12.0},
        input_tokens=100,
        output_tokens=20,
        embedding_tokens=10,
        estimated_cost_usd=0.0,
        llm_model="Qwen/Qwen2.5-7B-Instruct",
    )
    db_session.add_all([chunk, exp, telemetry])
    await db_session.commit()

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/api/v1/dashboard/summary")
    assert resp.status_code == 200
    data = resp.json()
    assert data["overview"]["total_papers"] == base_papers + 2
    assert data["overview"]["total_chunks"] == base_chunks + 1
    assert data["overview"]["latest_experiment_id"] == str(exp.id)
    assert data["overview"]["headline_metrics"]["recall@10"] == 0.0
    assert data["overview"]["headline_metrics"]["mrr@10"] is None
    assert data["generation"]["faithfulness"] is None
    assert data["generation"]["citation_precision"] == 0.0
    assert data["generation"]["ragas_error"] == "429 quota exceeded"
    assert data["cost"]["experiment_total_cost_usd"] == 0.0
    assert data["system"]["telemetry"]["total_requests"] >= 1
    assert any(item["id"] == str(exp.id) for item in data["experiments"])


async def test_concurrent_api_requests_succeed_cleanly() -> None:
    manager = DatabaseManager(TEST_DATABASE_URL)
    tag = uuid.uuid4().hex[:8]
    exp_a_id = uuid.uuid4()
    exp_b_id = uuid.uuid4()
    try:
        async with manager.async_session() as seed_session:
            seed_session.add_all(
                [
                    Experiment(
                        id=exp_a_id,
                        name=f"Concurrent A {tag}",
                        config_id=f"conc_a_{tag}",
                        dataset_version="v1",
                        dataset_split="test",
                        config_json={"retrieval_mode": "bm25"},
                        retrieval_metrics={"recall@10": 0.4},
                        generation_metrics={"citation_precision": 0.7},
                        latency_metrics={"end_to_end_ms": {"p50": 50.0, "p95": 80.0, "p99": 90.0}},
                        cost_metrics={"total_cost_usd": 0.0},
                        status="completed",
                        completed_at=datetime.now(UTC),
                    ),
                    Experiment(
                        id=exp_b_id,
                        name=f"Concurrent B {tag}",
                        config_id=f"conc_b_{tag}",
                        dataset_version="v1",
                        dataset_split="test",
                        config_json={"retrieval_mode": "dense"},
                        retrieval_metrics={"recall@10": 0.6},
                        generation_metrics={"citation_precision": 0.9},
                        latency_metrics={"end_to_end_ms": {"p50": 60.0, "p95": 95.0, "p99": 110.0}},
                        cost_metrics={"total_cost_usd": 0.0},
                        status="completed",
                        completed_at=datetime.now(UTC),
                    ),
                ]
            )
            await seed_session.commit()

        app = create_app(
            Settings(database_url=TEST_DATABASE_URL, hf_token=None),
            db_manager=manager,
            otel_exporter="none",
        )
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            responses = await asyncio.gather(
                client.get("/api/v1/experiments"),
                client.get(f"/api/v1/experiments/{exp_a_id}"),
                client.get(
                    "/api/v1/experiments/compare",
                    params={"a": str(exp_a_id), "b": str(exp_b_id)},
                ),
                client.get("/api/v1/dashboard/summary"),
                client.get("/api/v1/dashboard/summary"),
            )
        assert all(resp.status_code == 200 for resp in responses)
        compare_body = responses[2].json()
        assert compare_body["retrieval"]["recall@10"]["absolute_delta"] == pytest.approx(0.2)
    finally:
        async with manager.async_session() as cleanup_session:
            await cleanup_session.execute(
                delete(Experiment).where(Experiment.id.in_([exp_a_id, exp_b_id]))
            )
            await cleanup_session.commit()
        await manager.close()


def test_run_experiments_cli_parser_and_table_formatting() -> None:
    parser = run_experiments.build_parser()
    args = parser.parse_args(
        [
            "--mode",
            "bm25",
            "hybrid_rerank",
            "--dataset-version",
            "v1",
            "--split",
            "dev",
            "--retrieval-only",
            "--sample-limit",
            "12",
        ]
    )
    assert run_experiments.parse_modes(args.mode) == [
        RetrievalMode.BM25,
        RetrievalMode.HYBRID_RERANK,
    ]
    assert run_experiments.parse_modes(["all"]) == list(RetrievalMode)
    assert args.retrieval_only is True
    assert args.sample_limit == 12

    exp = Experiment(
        id=uuid.uuid4(),
        name="CLI Table Row",
        config_id="bm25_dev",
        dataset_version="v1",
        dataset_split="dev",
        config_json={"retrieval_mode": "bm25"},
        retrieval_metrics={"recall@10": 0.0, "mrr@10": 0.5, "ndcg@10": None},
        generation_metrics={"faithfulness": None, "citation_precision": 1.0},
        latency_metrics={"end_to_end_ms": {"p50": 12.3, "p95": 45.6}},
        cost_metrics={"estimated_cost_per_1k_queries_usd": 0.0},
        status="partial",
    )
    table = run_experiments.format_summary_table([exp])
    assert "bm25_dev" in table
    assert "0.0000" in table
    assert "N/A" in table
    assert not math.isnan(float(exp.retrieval_metrics["mrr@10"]))
    parsed_json = json.loads(json.dumps(exp.retrieval_metrics))
    assert parsed_json["ndcg@10"] is None


async def test_ragas_evaluator_evaluate_live_with_mocked_backends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: dict[str, Any] = {"closed": False, "base_init_called": False, "calls": []}

    class _FakeAsyncOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            events["openai_kwargs"] = kwargs

        async def close(self) -> None:
            events["closed"] = True

    class _FakeBaseRagasEmbedding:
        def __init__(self, cache: Any = None) -> None:
            events["base_init_called"] = True
            self.cache = cache

    class _FakeResult:
        def __init__(self, value: Any) -> None:
            self.value = value

    class _FakeMetric:
        def __init__(self, metric_name: str, return_value: Any) -> None:
            self._metric_name = metric_name
            self._return_value = return_value

        async def ascore(self, **kwargs: Any) -> _FakeResult:
            events["calls"].append((self._metric_name, kwargs))
            return _FakeResult(self._return_value)

    class _FakeFaithfulness(_FakeMetric):
        def __init__(self, llm: Any) -> None:
            _ = llm
            super().__init__("faithfulness", np.float32(0.85))

    class _FakeAnswerRelevancy(_FakeMetric):
        def __init__(self, llm: Any, embeddings: Any) -> None:
            _ = llm
            events["relevancy_embeddings"] = embeddings
            super().__init__("answer_relevancy", 0.75)

    class _FakeAnswerCorrectness(_FakeMetric):
        def __init__(self, llm: Any, embeddings: Any) -> None:
            _ = (llm, embeddings)
            super().__init__("answer_correctness", float("nan"))

    class _FakeContextPrecision(_FakeMetric):
        def __init__(self, llm: Any) -> None:
            _ = llm
            super().__init__("context_precision", np.float64(0.9))

    class _FakeContextRecall(_FakeMetric):
        def __init__(self, llm: Any) -> None:
            _ = llm
            super().__init__("context_recall", 1)

    class _FakeEmbedder:
        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            return [[0.5, 0.5] for _ in texts]

        def embed_query(self, query: str) -> list[float]:
            _ = query
            return [0.5, 0.5]

    fake_openai = types.ModuleType("openai")
    fake_openai.AsyncOpenAI = _FakeAsyncOpenAI
    fake_ragas_emb = types.ModuleType("ragas.embeddings.base")
    fake_ragas_emb.BaseRagasEmbedding = _FakeBaseRagasEmbedding
    fake_ragas_llms = types.ModuleType("ragas.llms")
    fake_ragas_llms.llm_factory = lambda model, provider, client: (model, provider, client)
    fake_ragas_metrics = types.ModuleType("ragas.metrics.collections")
    fake_ragas_metrics.Faithfulness = _FakeFaithfulness
    fake_ragas_metrics.AnswerRelevancy = _FakeAnswerRelevancy
    fake_ragas_metrics.AnswerCorrectness = _FakeAnswerCorrectness
    fake_ragas_metrics.ContextPrecision = _FakeContextPrecision
    fake_ragas_metrics.ContextRecall = _FakeContextRecall

    monkeypatch.setitem(sys.modules, "openai", fake_openai)
    monkeypatch.setitem(sys.modules, "ragas.embeddings.base", fake_ragas_emb)
    monkeypatch.setitem(sys.modules, "ragas.llms", fake_ragas_llms)
    monkeypatch.setitem(sys.modules, "ragas.metrics.collections", fake_ragas_metrics)

    evaluator = RagasEvaluator(
        llm_base_url="https://router.huggingface.co/v1",
        llm_api_key="hf_live_secret",
        llm_model="override-judge-model",
        embedder=_FakeEmbedder(),
        timeout_s=15.0,
    )
    result = await evaluator.evaluate_samples(
        [
            RagasSampleInput(
                sample_id="live-1",
                question="What is attention?",
                answer="Attention weights tokens.",
                contexts=["Attention computes weighted sums over values."],
                reference_answer="Attention maps queries and keys to weighted values.",
            )
        ]
    )
    assert events["closed"] is True
    assert events["base_init_called"] is True
    assert events["openai_kwargs"]["base_url"] == "https://router.huggingface.co/v1"
    assert events["openai_kwargs"]["api_key"] == "hf_live_secret"
    assert events["relevancy_embeddings"].cache is None
    assert await events["relevancy_embeddings"].aembed_text("hi") == [0.5, 0.5]
    assert [name for name, _ in events["calls"]] == list(RAGAS_METRIC_NAMES)
    assert result.faithfulness == pytest.approx(0.85, rel=1e-5)
    assert result.answer_relevancy == pytest.approx(0.75)
    assert result.answer_correctness is None
    assert result.context_precision == pytest.approx(0.9)
    assert result.context_recall == pytest.approx(1.0)
    assert result.ragas_error is None


async def test_experiment_runner_resumes_failed_generation_and_ragas_only(
    db_session: AsyncSession,
    tmp_path: Path,
) -> None:
    base_dir, test_samples = _build_eval_dataset(tmp_path, version="v1-partial-resume")
    c1 = _make_chunk(
        "1706.03762:p1:c0",
        str(uuid.uuid4()),
        "1706.03762",
        "Attention",
        "Scaled dot-product attention divides dot products by sqrt key dimension.",
        1,
    )
    c2 = _make_chunk(
        "2106.09685:p1:c0",
        str(uuid.uuid4()),
        "2106.09685",
        "LoRA",
        "LoRA injects trainable low-rank decomposition matrices.",
        2,
    )
    chunk_map = {
        test_samples[0].question: [c1],
        test_samples[1].question: [c1, c2],
        test_samples[2].question: [c1],
    }
    secret = "hf_generation_secret_xyz"

    class _SecretFailingLLM(_FakeLLMClient):
        async def complete(
            self,
            messages: Any,
            max_tokens: int = 1024,
            temperature: float = 0.0,
            timeout_s: float | None = None,
        ) -> LLMResponse:
            _ = (max_tokens, temperature, timeout_s)
            prompt = str(messages[-1]["content"])
            self.calls.append(prompt)
            if "LoRA adapters" in prompt:
                raise LLMProviderError(f"429 quota hit for {secret}", status_code=429)
            if "Mars rover" in prompt:
                return LLMResponse(
                    text="Mars accuracy is 99% [C1].",
                    input_tokens=100,
                    output_tokens=20,
                    ttft_ms=10.0,
                    generation_ms=20.0,
                    model="paid-eval-model",
                    provider="mock",
                )
            return LLMResponse(
                text=(
                    "Scaled dot-product attention divides dot products by sqrt key dimension [C1]."
                ),
                input_tokens=100,
                output_tokens=20,
                ttft_ms=10.0,
                generation_ms=20.0,
                model="paid-eval-model",
                provider="mock",
            )

    async def first_ragas(sample: RagasSampleInput) -> dict[str, float | None]:
        if sample.sample_id == "test-unans":
            raise RuntimeError("429 judge error")
        return dict.fromkeys(RAGAS_METRIC_NAMES, 0.9)

    first_runner = ExperimentRunner(
        session=db_session,
        retriever=_RecordingRetriever(chunk_map),
        llm_client=_SecretFailingLLM({}),
        claim_verifier=ClaimVerifier(),
        ragas_evaluator=RagasEvaluator(metric_scorer=first_ragas),
        cost_calculator=_make_cost_calculator(),
        dataset_loader=EvalDatasetLoader(base_dir=base_dir),
        secret_to_redact=secret,
    )
    spec = ExperimentSpec(
        name="Partial Gen/RAGAS Run",
        config_id="partial_resume_cfg",
        dataset_version="v1-partial-resume",
        dataset_split="test",
        retrieval_config=RetrievalConfig(mode=RetrievalMode.HYBRID_RRF),
        llm_model="paid-eval-model",
    )
    first_exp = await first_runner.run(spec)
    assert first_exp.status == "partial"

    rows_after_first = {
        row.sample_id: row
        for row in (
            await db_session.execute(
                select(ExperimentSample).where(ExperimentSample.experiment_id == first_exp.id)
            )
        )
        .scalars()
        .all()
    }
    failed_gen_row = rows_after_first["test-multi"]
    assert failed_gen_row.generated_answer is None
    assert failed_gen_row.input_tokens is None
    assert failed_gen_row.output_tokens is None
    assert failed_gen_row.estimated_cost_usd is None
    assert failed_gen_row.stage_latencies_ms["end_to_end"] is None
    assert secret not in str(failed_gen_row.metrics_json["generation"]["error"])
    assert "[REDACTED]" in str(failed_gen_row.metrics_json["generation"]["error"])
    assert first_exp.latency_metrics["end_to_end_ms"]["count"] == 2

    resume_retriever = _RecordingRetriever(chunk_map)
    resume_llm = _FakeLLMClient(
        {
            "LoRA adapters": (
                "Transformers use scaled dot-product attention [C1]. "
                "LoRA injects trainable low-rank decomposition matrices [C2]."
            )
        }
    )
    resume_ragas_ids: list[str] = []

    async def resume_ragas(sample: RagasSampleInput) -> dict[str, float | None]:
        resume_ragas_ids.append(sample.sample_id)
        return dict.fromkeys(RAGAS_METRIC_NAMES, 0.6)

    resume_runner = ExperimentRunner(
        session=db_session,
        retriever=resume_retriever,
        llm_client=resume_llm,
        claim_verifier=ClaimVerifier(),
        ragas_evaluator=RagasEvaluator(metric_scorer=resume_ragas),
        cost_calculator=_make_cost_calculator(),
        dataset_loader=EvalDatasetLoader(base_dir=base_dir),
    )
    resumed_exp = await resume_runner.run(
        ExperimentSpec(
            name="Partial Gen/RAGAS Run",
            config_id="partial_resume_cfg",
            dataset_version="v1-partial-resume",
            dataset_split="test",
            retrieval_config=RetrievalConfig(mode=RetrievalMode.HYBRID_RRF),
            resume_experiment_id=first_exp.id,
            llm_model="paid-eval-model",
        )
    )
    assert resumed_exp.status == "completed"
    assert resume_retriever.calls == []
    assert len(resume_llm.calls) == 1
    assert "LoRA adapters" in resume_llm.calls[0]
    assert set(resume_ragas_ids) == {"test-multi", "test-unans"}
    assert resumed_exp.generation_metrics["faithfulness"] == pytest.approx(0.7)
    assert resumed_exp.latency_metrics["end_to_end_ms"]["count"] == 3


async def test_experiment_runner_validates_resume_config_and_missing_llm_before_create(
    db_session: AsyncSession,
    tmp_path: Path,
) -> None:
    base_dir, test_samples = _build_eval_dataset(tmp_path, version="v1-validate")
    c1 = _make_chunk(
        "1706.03762:p1:c0",
        str(uuid.uuid4()),
        "1706.03762",
        "Attention",
        "Scaled dot-product attention.",
        1,
    )
    before_count = int((await db_session.execute(select(func.count(Experiment.id)))).scalar_one())
    missing_llm_runner = ExperimentRunner(
        session=db_session,
        retriever=_RecordingRetriever({s.question: [c1] for s in test_samples}),
        llm_client=None,
        dataset_loader=EvalDatasetLoader(base_dir=base_dir),
    )
    with pytest.raises(ValueError, match="llm_client is required"):
        await missing_llm_runner.run(
            ExperimentSpec(
                name="No LLM",
                config_id="no_llm_cfg",
                dataset_version="v1-validate",
                dataset_split="test",
                retrieval_config=RetrievalConfig(mode=RetrievalMode.BM25),
                run_generation=True,
                llm_model="paid-eval-model",
            )
        )
    after_count = int((await db_session.execute(select(func.count(Experiment.id)))).scalar_one())
    assert after_count == before_count

    base_runner = ExperimentRunner(
        session=db_session,
        retriever=_RecordingRetriever({s.question: [c1] for s in test_samples}),
        llm_client=_FakeLLMClient({}),
        ragas_evaluator=RagasEvaluator(metric_scorer=lambda s: _const_scores(s, 0.8)),
        dataset_loader=EvalDatasetLoader(base_dir=base_dir),
    )
    original = await base_runner.run(
        ExperimentSpec(
            name="Base",
            config_id="orig_cfg",
            dataset_version="v1-validate",
            dataset_split="test",
            retrieval_config=RetrievalConfig(
                mode=RetrievalMode.HYBRID_RERANK,
                top_k=10,
                candidate_k=50,
                use_reranker=True,
            ),
            llm_model="paid-eval-model",
        )
    )

    mismatches = [
        {"config_id": "other_cfg"},
        {"retrieval_config": RetrievalConfig(mode=RetrievalMode.BM25, top_k=10, candidate_k=50)},
        {
            "retrieval_config": RetrievalConfig(
                mode=RetrievalMode.HYBRID_RERANK, top_k=5, candidate_k=50, use_reranker=True
            )
        },
        {
            "retrieval_config": RetrievalConfig(
                mode=RetrievalMode.HYBRID_RERANK, top_k=10, candidate_k=20, use_reranker=True
            )
        },
        {
            "retrieval_config": RetrievalConfig(
                mode=RetrievalMode.HYBRID_RERANK, top_k=10, candidate_k=50, use_reranker=False
            )
        },
        {"llm_model": "different-model"},
    ]
    for override in mismatches:
        bad_spec = ExperimentSpec(
            name="Mismatch",
            config_id=override.get("config_id", "orig_cfg"),
            dataset_version="v1-validate",
            dataset_split="test",
            retrieval_config=override.get(
                "retrieval_config",
                RetrievalConfig(
                    mode=RetrievalMode.HYBRID_RERANK,
                    top_k=10,
                    candidate_k=50,
                    use_reranker=True,
                ),
            ),
            resume_experiment_id=original.id,
            llm_model=override.get("llm_model", "paid-eval-model"),
        )
        with pytest.raises(ValueError, match="mismatch"):
            await base_runner.run(bad_spec)


async def _const_scores(sample: RagasSampleInput, value: float) -> dict[str, float | None]:
    _ = sample
    return dict.fromkeys(RAGAS_METRIC_NAMES, value)


async def test_experiment_runner_cancelled_error_marks_failed(
    db_session: AsyncSession,
    tmp_path: Path,
) -> None:
    base_dir, _ = _build_eval_dataset(tmp_path, version="v1-cancel")

    class _CancellingRetriever:
        async def retrieve(self, query: str, config: RetrievalConfig) -> RetrievalResult:
            _ = (query, config)
            raise asyncio.CancelledError()

    runner = ExperimentRunner(
        session=db_session,
        retriever=_CancellingRetriever(),
        dataset_loader=EvalDatasetLoader(base_dir=base_dir),
    )
    with pytest.raises(asyncio.CancelledError):
        await runner.run(
            ExperimentSpec(
                name="Cancelled Run",
                config_id="cancelled_cfg",
                dataset_version="v1-cancel",
                dataset_split="test",
                retrieval_config=RetrievalConfig(mode=RetrievalMode.BM25),
                run_generation=False,
            )
        )
    exp = (
        await db_session.execute(select(Experiment).where(Experiment.config_id == "cancelled_cfg"))
    ).scalar_one()
    assert exp.status == "failed"


async def test_llm_model_override_forwarded_and_timeout_exempt_route(
    db_session: AsyncSession,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_dir, test_samples = _build_eval_dataset(tmp_path, version="v1-override")
    c1 = _make_chunk(
        "1706.03762:p1:c0",
        str(uuid.uuid4()),
        "1706.03762",
        "Attention",
        "Scaled dot-product attention divides dot products by sqrt key dimension.",
        1,
    )
    observed: dict[str, Any] = {}

    class _SlowLLM:
        def __init__(self, model: str, timeout_s: float | None) -> None:
            self._model = model
            self._timeout_s = timeout_s

        async def complete(
            self,
            messages: Any,
            max_tokens: int = 1024,
            temperature: float = 0.0,
            timeout_s: float | None = None,
        ) -> LLMResponse:
            _ = (messages, max_tokens, temperature)
            await asyncio.sleep(0.05)
            observed["llm_model"] = self._model
            observed["llm_timeout_s"] = timeout_s or self._timeout_s
            return LLMResponse(
                text="Scaled dot-product attention [C1].",
                input_tokens=50,
                output_tokens=10,
                ttft_ms=5.0,
                generation_ms=10.0,
                model=self._model,
                provider="mock",
            )

        async def stream(self, *args: Any, **kwargs: Any) -> AsyncIterator[StreamEvent]:
            _ = (args, kwargs)
            if False:
                yield StreamEvent(event_type="token")

    @asynccontextmanager
    async def _runtime_factory(
        llm_model: str | None,
        timeout_s: float | None,
    ) -> AsyncIterator[tuple[Any, RagasEvaluator]]:
        observed["factory_llm_model"] = llm_model
        observed["factory_timeout_s"] = timeout_s
        yield (
            _SlowLLM(llm_model or "default-model", timeout_s),
            RagasEvaluator(
                llm_model=llm_model,
                metric_scorer=lambda s: _const_scores(s, 0.8),
            ),
        )

    runner = ExperimentRunner(
        session=db_session,
        retriever=_RecordingRetriever({s.question: [c1] for s in test_samples}),
        llm_client=_SlowLLM("default-model", 30.0),
        cost_calculator=_make_cost_calculator(),
        dataset_loader=EvalDatasetLoader(base_dir=base_dir),
        runtime_factory=_runtime_factory,
    )
    app = create_app(
        Settings(database_url=TEST_DATABASE_URL, hf_token=None, request_timeout_s=0.05),
        db_manager=object(),
        otel_exporter="none",
    )

    async def _override_session() -> AsyncIterator[AsyncSession]:
        yield db_session

    app.dependency_overrides[get_db_session] = _override_session
    app.dependency_overrides[get_experiment_runner] = lambda: runner
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/experiments/run",
            json={
                "name": "Override Run",
                "config_id": "override_cfg",
                "dataset_version": "v1-override",
                "dataset_split": "test",
                "retrieval_mode": "bm25",
                "llm_model": "custom/eval-llm-7b",
                "timeout_s": 12.5,
            },
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["config_json"]["llm_model"] == "custom/eval-llm-7b"
    assert observed["factory_llm_model"] == "custom/eval-llm-7b"
    assert observed["llm_model"] == "custom/eval-llm-7b"
    assert observed["factory_timeout_s"] == pytest.approx(12.5)
    assert observed["llm_timeout_s"] == pytest.approx(12.5)

    cli_seen: dict[str, Any] = {}

    class _FakeDB:
        def __init__(self, url: str) -> None:
            _ = url

        @asynccontextmanager
        async def async_session(self) -> AsyncIterator[AsyncSession]:
            yield db_session

        async def close(self) -> None:
            return None

    class _FakeClient:
        @classmethod
        def from_settings(cls, settings: Settings, **kwargs: Any) -> "_FakeClient":
            _ = kwargs
            cli_seen["client_model"] = settings.llm_model
            return cls()

        async def aclose(self) -> None:
            return None

    class _FakeRagas:
        @classmethod
        def from_settings(cls, settings: Settings, **kwargs: Any) -> RagasEvaluator:
            _ = kwargs
            cli_seen["ragas_model"] = settings.llm_model
            return RagasEvaluator(llm_model=settings.llm_model)

    class _FakeRunner:
        def __init__(self, **kwargs: Any) -> None:
            _ = kwargs

        async def run(self, spec: ExperimentSpec) -> Experiment:
            cli_seen["spec_model"] = spec.llm_model
            return Experiment(
                id=uuid.uuid4(),
                name=spec.name,
                config_id=spec.config_id,
                dataset_version=spec.dataset_version,
                dataset_split=spec.dataset_split,
                config_json={"retrieval_mode": spec.retrieval_config.mode.value},
                status="completed",
            )

    monkeypatch.setattr(run_experiments, "DatabaseManager", _FakeDB)
    monkeypatch.setattr(run_experiments, "OpenAICompatLLMClient", _FakeClient)
    monkeypatch.setattr(run_experiments, "RagasEvaluator", _FakeRagas)
    monkeypatch.setattr(run_experiments, "ExperimentRunner", _FakeRunner)
    monkeypatch.setattr(run_experiments, "SentenceTransformerEmbedder", lambda **kw: object())
    monkeypatch.setattr(run_experiments, "CrossEncoderReranker", lambda **kw: object())
    monkeypatch.setattr(run_experiments, "BM25Retriever", lambda: object())
    monkeypatch.setattr(run_experiments, "RetrievalOrchestrator", lambda **kw: object())
    args = run_experiments.build_parser().parse_args(
        ["--mode", "bm25", "--llm-model", "cli-chosen-model"]
    )
    await run_experiments._main_async(args)
    assert cli_seen == {
        "client_model": "cli-chosen-model",
        "ragas_model": "cli-chosen-model",
        "spec_model": "cli-chosen-model",
    }
