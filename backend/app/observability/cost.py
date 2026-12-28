import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from app.config import Settings

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@dataclass(frozen=True)
class CostBreakdown:
    model: str | None
    embedding_model: str | None
    reranker_model: str | None
    input_tokens: int | None
    output_tokens: int | None
    embedding_tokens: int
    rerank_calls: int
    llm_input_cost_usd: float | None
    llm_output_cost_usd: float | None
    embedding_cost_usd: float | None
    rerank_cost_usd: float | None
    total_cost_usd: float | None
    estimated_cost_per_1k_queries_usd: float | None
    pricing_configured: bool
    is_local_compute_only: bool


def estimate_token_count(text: str) -> int:
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, len(stripped.split()))


def _validated_rate(raw_value: Any, model_name: str, rate_key: str) -> float:
    if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
        raise ValueError(f"Pricing rate '{rate_key}' for '{model_name}' must be numeric")
    rate = float(raw_value)
    if not math.isfinite(rate) or rate < 0.0:
        raise ValueError(f"Pricing rate '{rate_key}' for '{model_name}' must be finite and >= 0")
    return rate


def load_pricing_table(pricing_json: str) -> dict[str, dict[str, float]]:
    parsed = json.loads(pricing_json)
    if not isinstance(parsed, dict):
        raise ValueError("pricing_json must decode to a JSON object")
    normalized: dict[str, dict[str, float]] = {}
    for model_name, rates in parsed.items():
        if not isinstance(model_name, str) or not isinstance(rates, dict):
            raise ValueError("Each pricing table entry must map a model name string to an object")
        normalized[model_name] = {
            str(rate_key): _validated_rate(rate_value, model_name, str(rate_key))
            for rate_key, rate_value in rates.items()
        }
    return normalized


class CostCalculator:
    def __init__(
        self,
        pricing_table: Mapping[str, Mapping[str, float]],
        *,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        reranker_model: str = DEFAULT_RERANKER_MODEL,
    ) -> None:
        self._pricing_table: dict[str, dict[str, float]] = {
            str(model_name): {
                str(rate_key): _validated_rate(rate_value, str(model_name), str(rate_key))
                for rate_key, rate_value in rates.items()
            }
            for model_name, rates in pricing_table.items()
        }
        self._embedding_model = embedding_model
        self._reranker_model = reranker_model

    @classmethod
    def from_settings(cls, settings: Settings) -> "CostCalculator":
        return cls(
            load_pricing_table(settings.pricing_json),
            embedding_model=settings.embedding_model,
            reranker_model=settings.reranker_model,
        )

    def _lookup_rate(self, model_name: str | None, rate_key: str) -> float | None:
        if not model_name:
            return None
        entry = self._pricing_table.get(model_name)
        if entry is None or rate_key not in entry:
            return None
        return entry[rate_key]

    def estimate(
        self,
        model: str | None,
        input_tokens: int | None = 0,
        output_tokens: int | None = 0,
        embedding_tokens: int = 0,
        rerank_calls: int = 0,
        *,
        embedding_model: str | None = None,
        reranker_model: str | None = None,
    ) -> CostBreakdown:
        safe_input = None if input_tokens is None else max(0, int(input_tokens))
        safe_output = None if output_tokens is None else max(0, int(output_tokens))
        safe_embedding = max(0, int(embedding_tokens))
        safe_rerank = max(0, int(rerank_calls))

        resolved_embedding_model = (
            self._embedding_model if embedding_model is None else embedding_model
        )
        resolved_reranker_model = (
            self._reranker_model if reranker_model is None else reranker_model
        )

        pricing_configured = True
        if model is None and safe_input in (None, 0) and safe_output in (None, 0):
            if safe_input is None and safe_output is None or (
                safe_input == 0 and safe_output == 0
            ):
                llm_input_cost: float | None = 0.0
                llm_output_cost: float | None = 0.0
            else:
                llm_input_cost = None
                llm_output_cost = None
                pricing_configured = False
        elif safe_input is None or safe_output is None:
            llm_input_cost = None
            llm_output_cost = None
            pricing_configured = False
        else:
            in_rate = self._lookup_rate(model, "input_per_1m")
            out_rate = self._lookup_rate(model, "output_per_1m")
            if in_rate is None or out_rate is None:
                llm_input_cost = None
                llm_output_cost = None
                pricing_configured = False
            else:
                llm_input_cost = (safe_input / 1_000_000.0) * in_rate
                llm_output_cost = (safe_output / 1_000_000.0) * out_rate

        if safe_embedding == 0:
            embedding_cost: float | None = 0.0
        else:
            embed_rate = self._lookup_rate(resolved_embedding_model, "embedding_per_1m")
            if embed_rate is None:
                embedding_cost = None
                pricing_configured = False
            else:
                embedding_cost = (safe_embedding / 1_000_000.0) * embed_rate

        if safe_rerank == 0:
            rerank_cost: float | None = 0.0
        else:
            rerank_rate = self._lookup_rate(resolved_reranker_model, "rerank_per_1k")
            if rerank_rate is None:
                rerank_cost = None
                pricing_configured = False
            else:
                rerank_cost = (safe_rerank / 1_000.0) * rerank_rate

        if (
            pricing_configured
            and llm_input_cost is not None
            and llm_output_cost is not None
            and embedding_cost is not None
            and rerank_cost is not None
        ):
            total_cost: float | None = (
                llm_input_cost + llm_output_cost + embedding_cost + rerank_cost
            )
            cost_per_1k: float | None = total_cost * 1000.0
            local_only = total_cost == 0.0
        else:
            total_cost = None
            cost_per_1k = None
            local_only = False

        return CostBreakdown(
            model=model,
            embedding_model=resolved_embedding_model,
            reranker_model=resolved_reranker_model,
            input_tokens=safe_input,
            output_tokens=safe_output,
            embedding_tokens=safe_embedding,
            rerank_calls=safe_rerank,
            llm_input_cost_usd=llm_input_cost,
            llm_output_cost_usd=llm_output_cost,
            embedding_cost_usd=embedding_cost,
            rerank_cost_usd=rerank_cost,
            total_cost_usd=total_cost,
            estimated_cost_per_1k_queries_usd=cost_per_1k,
            pricing_configured=pricing_configured,
            is_local_compute_only=local_only,
        )
