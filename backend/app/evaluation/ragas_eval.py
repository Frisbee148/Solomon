import asyncio
import math
import numbers
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from app.config import Settings
from app.generation.llm_client import is_huggingface_router_url
from app.retrieval.embedder import (
    DEFAULT_EMBEDDING_MODEL,
    QueryEmbedderProtocol,
    SentenceTransformerEmbedder,
)

RAGAS_METRIC_NAMES: tuple[str, ...] = (
    "faithfulness",
    "answer_relevancy",
    "answer_correctness",
    "context_precision",
    "context_recall",
)

SampleMetricScorer = Callable[["RagasSampleInput"], Awaitable[Mapping[str, Any]]]


@dataclass(frozen=True)
class RagasSampleInput:
    sample_id: str
    question: str
    answer: str
    contexts: list[str]
    reference_answer: str | None = None


@dataclass(frozen=True)
class RagasResult:
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    answer_correctness: float | None = None
    context_precision: float | None = None
    context_recall: float | None = None
    per_sample: dict[str, dict[str, float | None]] = field(default_factory=dict)
    per_sample_errors: dict[str, str | None] = field(default_factory=dict)
    ragas_error: str | None = None
    evaluated_count: int = 0

    def to_metrics_dict(self) -> dict[str, float | None]:
        return {
            "faithfulness": self.faithfulness,
            "answer_relevancy": self.answer_relevancy,
            "answer_correctness": self.answer_correctness,
            "context_precision": self.context_precision,
            "context_recall": self.context_recall,
        }


def _sanitize_score(raw_value: Any) -> float | None:
    if hasattr(raw_value, "value"):
        raw_value = raw_value.value
    if raw_value is None or isinstance(raw_value, bool):
        return None
    if not isinstance(raw_value, numbers.Real):
        return None
    score = float(raw_value)
    if not math.isfinite(score):
        return None
    return score


def _empty_sample_scores() -> dict[str, float | None]:
    return dict.fromkeys(RAGAS_METRIC_NAMES, None)


def format_redacted_error(exc: Exception, secret: str | None = None, limit: int = 300) -> str:
    raw = f"{type(exc).__name__}: {exc}"
    if secret and secret.strip():
        raw = raw.replace(secret.strip(), "[REDACTED]")
    compact = " ".join(raw.split())
    if len(compact) <= limit:
        return compact
    return f"{compact[:limit]}..."


def _aggregate_scores(
    per_sample: Mapping[str, Mapping[str, float | None]],
) -> dict[str, float | None]:
    aggregated: dict[str, float | None] = {}
    for metric_name in RAGAS_METRIC_NAMES:
        values = [
            float(val)
            for scores in per_sample.values()
            if (val := _sanitize_score(scores.get(metric_name))) is not None
        ]
        aggregated[metric_name] = sum(values) / len(values) if values else None
    return aggregated


def _build_local_ragas_embedding(
    base_cls: type[Any],
    embedder: QueryEmbedderProtocol,
) -> Any:
    class _LocalEmbedderAdapter(base_cls):
        def __init__(self, backend: QueryEmbedderProtocol) -> None:
            super().__init__()
            self._backend = backend

        def embed_text(self, text: str, **kwargs: Any) -> list[float]:
            _ = kwargs
            return self._backend.embed_texts([text])[0]

        def embed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
            _ = kwargs
            return self._backend.embed_texts(texts)

        async def aembed_text(self, text: str, **kwargs: Any) -> list[float]:
            _ = kwargs
            vectors = await asyncio.to_thread(self._backend.embed_texts, [text])
            return vectors[0]

        async def aembed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
            _ = kwargs
            return await asyncio.to_thread(self._backend.embed_texts, texts)

    return _LocalEmbedderAdapter(embedder)


class RagasEvaluator:
    def __init__(
        self,
        *,
        llm_base_url: str | None = None,
        llm_api_key: str | None = None,
        llm_model: str | None = None,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        embedder: QueryEmbedderProtocol | None = None,
        metric_scorer: SampleMetricScorer | None = None,
        timeout_s: float = 60.0,
        max_retries: int = 1,
        max_concurrency: int = 2,
    ) -> None:
        if timeout_s <= 0.0:
            raise ValueError("timeout_s must be > 0.0")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        self._llm_base_url = llm_base_url
        self._llm_api_key = llm_api_key
        self._llm_model = llm_model
        self._embedding_model = embedding_model
        self._embedder = embedder
        self._metric_scorer = metric_scorer
        self._timeout_s = float(timeout_s)
        self._max_retries = max_retries
        self._max_concurrency = max_concurrency

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        embedder: QueryEmbedderProtocol | None = None,
        llm_model: str | None = None,
        timeout_s: float | None = None,
    ) -> "RagasEvaluator":
        return cls(
            llm_base_url=settings.llm_base_url,
            llm_api_key=settings.hf_token,
            llm_model=llm_model or settings.llm_model,
            embedding_model=settings.embedding_model,
            embedder=embedder,
            timeout_s=settings.request_timeout_s if timeout_s is None else timeout_s,
        )

    def _validate_live_config(self) -> str | None:
        if not self._llm_base_url or not self._llm_base_url.strip():
            return "RAGAS LLM base URL is not configured."
        if not self._llm_model or not self._llm_model.strip():
            return "RAGAS LLM model is not configured."
        if is_huggingface_router_url(self._llm_base_url) and not (
            self._llm_api_key and self._llm_api_key.strip()
        ):
            return "Missing hf_token (HF_TOKEN) required for Hugging Face Router RAGAS evaluation."
        return None

    async def evaluate_samples(self, samples: Sequence[RagasSampleInput]) -> RagasResult:
        if not samples:
            return RagasResult(
                per_sample={},
                per_sample_errors={},
                ragas_error=None,
                evaluated_count=0,
            )

        if self._metric_scorer is not None:
            return await self._evaluate_with_scorer(samples, self._metric_scorer)

        config_error = self._validate_live_config()
        if config_error is not None:
            return RagasResult(
                per_sample={sample.sample_id: _empty_sample_scores() for sample in samples},
                per_sample_errors={sample.sample_id: config_error for sample in samples},
                ragas_error=config_error,
                evaluated_count=0,
            )

        return await self._evaluate_live(samples)

    async def _evaluate_with_scorer(
        self,
        samples: Sequence[RagasSampleInput],
        scorer: SampleMetricScorer,
    ) -> RagasResult:
        semaphore = asyncio.Semaphore(self._max_concurrency)
        per_sample: dict[str, dict[str, float | None]] = {}
        per_sample_errors: dict[str, str | None] = {}
        errors: list[str] = []

        async def _run_one(sample: RagasSampleInput) -> None:
            async with semaphore:
                try:
                    raw_scores = await asyncio.wait_for(scorer(sample), timeout=self._timeout_s)
                    cleaned = {
                        name: _sanitize_score(raw_scores.get(name)) for name in RAGAS_METRIC_NAMES
                    }
                    per_sample[sample.sample_id] = cleaned
                    per_sample_errors[sample.sample_id] = None
                except Exception as exc:
                    message = format_redacted_error(exc, secret=self._llm_api_key)
                    per_sample[sample.sample_id] = _empty_sample_scores()
                    per_sample_errors[sample.sample_id] = message
                    if message not in errors:
                        errors.append(message)

        await asyncio.gather(*(_run_one(sample) for sample in samples))
        return self._build_result(per_sample, per_sample_errors, errors)

    async def _evaluate_live(self, samples: Sequence[RagasSampleInput]) -> RagasResult:
        openai_client: Any = None
        try:
            from openai import AsyncOpenAI
            from ragas.embeddings.base import BaseRagasEmbedding
            from ragas.llms import llm_factory
            from ragas.metrics.collections import (
                AnswerCorrectness,
                AnswerRelevancy,
                ContextPrecision,
                ContextRecall,
                Faithfulness,
            )

            resolved_key = (
                self._llm_api_key.strip()
                if self._llm_api_key and self._llm_api_key.strip()
                else "EMPTY"
            )
            openai_client = AsyncOpenAI(
                api_key=resolved_key,
                base_url=self._llm_base_url,
                timeout=self._timeout_s,
                max_retries=self._max_retries,
            )
            llm = llm_factory(
                model=str(self._llm_model),
                provider="openai",
                client=openai_client,
            )
            embedder = self._embedder or SentenceTransformerEmbedder(
                model_name=self._embedding_model
            )
            ragas_embeddings = _build_local_ragas_embedding(BaseRagasEmbedding, embedder)
            metrics = {
                "faithfulness": Faithfulness(llm=llm),
                "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=ragas_embeddings),
                "answer_correctness": AnswerCorrectness(llm=llm, embeddings=ragas_embeddings),
                "context_precision": ContextPrecision(llm=llm),
                "context_recall": ContextRecall(llm=llm),
            }
        except Exception as exc:
            message = format_redacted_error(exc, secret=self._llm_api_key)
            if openai_client is not None:
                await openai_client.close()
            return RagasResult(
                per_sample={sample.sample_id: _empty_sample_scores() for sample in samples},
                per_sample_errors={sample.sample_id: message for sample in samples},
                ragas_error=message,
                evaluated_count=0,
            )

        semaphore = asyncio.Semaphore(self._max_concurrency)
        per_sample: dict[str, dict[str, float | None]] = {}
        per_sample_errors: dict[str, str | None] = {}
        errors: list[str] = []

        async def _call_metric(
            metric_name: str,
            sample: RagasSampleInput,
        ) -> tuple[float | None, str | None]:
            question = sample.question.strip()
            answer = sample.answer.strip()
            contexts = [ctx for ctx in sample.contexts if ctx.strip()]
            reference = (sample.reference_answer or "").strip()
            try:
                if metric_name == "faithfulness":
                    if not question or not answer or not contexts:
                        return None, None
                    raw = await asyncio.wait_for(
                        metrics[metric_name].ascore(
                            user_input=question,
                            response=answer,
                            retrieved_contexts=contexts,
                        ),
                        timeout=self._timeout_s,
                    )
                elif metric_name == "answer_relevancy":
                    if not question or not answer:
                        return None, None
                    raw = await asyncio.wait_for(
                        metrics[metric_name].ascore(
                            user_input=question,
                            response=answer,
                        ),
                        timeout=self._timeout_s,
                    )
                elif metric_name == "answer_correctness":
                    if not question or not answer or not reference:
                        return None, None
                    raw = await asyncio.wait_for(
                        metrics[metric_name].ascore(
                            user_input=question,
                            response=answer,
                            reference=reference,
                        ),
                        timeout=self._timeout_s,
                    )
                elif metric_name == "context_precision":
                    if not question or not reference or not contexts:
                        return None, None
                    raw = await asyncio.wait_for(
                        metrics[metric_name].ascore(
                            user_input=question,
                            reference=reference,
                            retrieved_contexts=contexts,
                        ),
                        timeout=self._timeout_s,
                    )
                else:
                    if not question or not reference or not contexts:
                        return None, None
                    raw = await asyncio.wait_for(
                        metrics[metric_name].ascore(
                            user_input=question,
                            retrieved_contexts=contexts,
                            reference=reference,
                        ),
                        timeout=self._timeout_s,
                    )
                return _sanitize_score(raw), None
            except Exception as exc:
                err_text = format_redacted_error(exc, secret=self._llm_api_key)
                return None, f"{metric_name}: {err_text}"

        async def _score_one(sample: RagasSampleInput) -> None:
            async with semaphore:
                sample_scores = _empty_sample_scores()
                sample_errs: list[str] = []
                for metric_name in RAGAS_METRIC_NAMES:
                    score, err = await _call_metric(metric_name, sample)
                    sample_scores[metric_name] = score
                    if err is not None:
                        sample_errs.append(err)
                        if err not in errors:
                            errors.append(err)
                per_sample[sample.sample_id] = sample_scores
                per_sample_errors[sample.sample_id] = (
                    "; ".join(sample_errs) if sample_errs else None
                )

        try:
            await asyncio.gather(*(_score_one(sample) for sample in samples))
        finally:
            await openai_client.close()

        return self._build_result(per_sample, per_sample_errors, errors)

    def _build_result(
        self,
        per_sample: dict[str, dict[str, float | None]],
        per_sample_errors: dict[str, str | None],
        errors: list[str],
    ) -> RagasResult:
        agg = _aggregate_scores(per_sample)
        evaluated_count = sum(
            1 for scores in per_sample.values() if any(val is not None for val in scores.values())
        )
        combined_error = "; ".join(errors[:5]) if errors else None
        return RagasResult(
            faithfulness=agg["faithfulness"],
            answer_relevancy=agg["answer_relevancy"],
            answer_correctness=agg["answer_correctness"],
            context_precision=agg["context_precision"],
            context_recall=agg["context_recall"],
            per_sample=per_sample,
            per_sample_errors=per_sample_errors,
            ragas_error=combined_error,
            evaluated_count=evaluated_count,
        )
