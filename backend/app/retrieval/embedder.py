import threading
from typing import Any, Protocol, runtime_checkable

from app.ingestion.pipeline import EmbedderProtocol

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

_MODEL_CACHE: dict[tuple[str, str], Any] = {}
_MODEL_LOCK = threading.Lock()


@runtime_checkable
class QueryEmbedderProtocol(EmbedderProtocol, Protocol):
    def embed_query(self, query: str) -> list[float]: ...


def _to_float_matrix(raw_vectors: Any) -> list[list[float]]:
    if hasattr(raw_vectors, "tolist"):
        rows = raw_vectors.tolist()
    else:
        rows = raw_vectors
    return [[float(value) for value in row] for row in rows]


class SentenceTransformerEmbedder:
    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        *,
        device: str = "cpu",
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        query_instruction: str | None = None,
    ) -> None:
        self.model_name = model_name
        self._device = device
        self._batch_size = batch_size
        self._normalize_embeddings = normalize_embeddings
        if query_instruction is None:
            self._query_instruction = (
                DEFAULT_BGE_QUERY_INSTRUCTION if "bge" in model_name.lower() else ""
            )
        else:
            self._query_instruction = query_instruction

    def _load_model(self) -> Any:
        cache_key = (self.model_name, self._device)
        model = _MODEL_CACHE.get(cache_key)
        if model is not None:
            return model
        with _MODEL_LOCK:
            model = _MODEL_CACHE.get(cache_key)
            if model is None:
                from sentence_transformers import SentenceTransformer

                model = SentenceTransformer(self.model_name, device=self._device)
                _MODEL_CACHE[cache_key] = model
        return model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load_model()
        raw_vectors = model.encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=self._normalize_embeddings,
            show_progress_bar=False,
        )
        return _to_float_matrix(raw_vectors)

    def embed_query(self, query: str) -> list[float]:
        cleaned = query.strip()
        prepared = f"{self._query_instruction}{cleaned}" if self._query_instruction else cleaned
        return self.embed_texts([prepared])[0]
