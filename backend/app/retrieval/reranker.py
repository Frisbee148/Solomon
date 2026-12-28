import threading
from typing import Any, Protocol, runtime_checkable

from app.retrieval.config import RetrievedChunk, clone_chunk

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_RERANKER_CACHE: dict[tuple[str, str], Any] = {}
_RERANKER_LOCK = threading.Lock()


@runtime_checkable
class RerankerProtocol(Protocol):
    def score_pairs(self, query: str, passages: list[str]) -> list[float]: ...


def apply_rerank_scores(
    chunks: list[RetrievedChunk],
    scores: list[float],
    top_k: int,
) -> list[RetrievedChunk]:
    if not chunks or top_k <= 0:
        return []
    if len(scores) != len(chunks):
        raise ValueError(f"Reranker returned {len(scores)} scores for {len(chunks)} chunks")
    ranked = sorted(
        zip(chunks, scores, strict=True),
        key=lambda item: (-float(item[1]), item[0].rank, item[0].passage_id),
    )
    return [
        clone_chunk(chunk, score=float(score), rank=idx)
        for idx, (chunk, score) in enumerate(ranked[:top_k], start=1)
    ]


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        *,
        device: str = "cpu",
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self._device = device
        self._batch_size = batch_size

    def _load_model(self) -> Any:
        cache_key = (self.model_name, self._device)
        model = _RERANKER_CACHE.get(cache_key)
        if model is not None:
            return model
        with _RERANKER_LOCK:
            model = _RERANKER_CACHE.get(cache_key)
            if model is None:
                from sentence_transformers import CrossEncoder

                model = CrossEncoder(self.model_name, device=self._device)
                _RERANKER_CACHE[cache_key] = model
        return model

    def score_pairs(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        model = self._load_model()
        pairs = [(query, passage) for passage in passages]
        raw_scores = model.predict(
            pairs,
            batch_size=self._batch_size,
            show_progress_bar=False,
        )
        if hasattr(raw_scores, "tolist"):
            raw_scores = raw_scores.tolist()
        return [float(score) for score in raw_scores]

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        if not chunks or top_k <= 0:
            return []
        scores = self.score_pairs(query, [chunk.text for chunk in chunks])
        return apply_rerank_scores(chunks, scores, top_k)
