import threading
import time
from collections import OrderedDict
from collections.abc import Callable


def normalize_query(query: str) -> str:
    return " ".join(query.strip().lower().split())


def make_embedding_cache_key(model_name: str, query: str) -> tuple[str, str]:
    return (model_name, normalize_query(query))


def make_retrieval_cache_key(
    corpus_version: int,
    query: str,
    canonical_config: str,
) -> tuple[int, str, str]:
    return (corpus_version, normalize_query(query), canonical_config)


class TTLLRUCache[K, V]:
    def __init__(
        self,
        max_size: int = 512,
        ttl_seconds: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_size < 1:
            raise ValueError("max_size must be >= 1")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be > 0")
        self._max_size = max_size
        self._ttl_seconds = ttl_seconds
        self._clock = clock
        self._store: OrderedDict[K, tuple[float, V]] = OrderedDict()
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def get(self, key: K) -> V | None:
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self._misses += 1
                return None
            expires_at, value = entry
            if self._clock() >= expires_at:
                del self._store[key]
                self._misses += 1
                return None
            self._store.move_to_end(key)
            self._hits += 1
            return value

    def set(self, key: K, value: V) -> None:
        with self._lock:
            expires_at = self._clock() + self._ttl_seconds
            if key in self._store:
                self._store[key] = (expires_at, value)
                self._store.move_to_end(key)
                return
            self._store[key] = (expires_at, value)
            while len(self._store) > self._max_size:
                self._store.popitem(last=False)
                self._evictions += 1

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self._hits = 0
            self._misses = 0
            self._evictions = 0

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "size": len(self._store),
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
            }
