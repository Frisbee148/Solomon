from app.retrieval.config import RetrievedChunk, clone_chunk


def _deduplicate_list(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    deduped: list[RetrievedChunk] = []
    seen: set[str] = set()
    for chunk in chunks:
        if chunk.passage_id in seen:
            continue
        seen.add(chunk.passage_id)
        deduped.append(chunk)
    return deduped


def min_max_normalize(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    min_score = min(scores.values())
    max_score = max(scores.values())
    if max_score == min_score:
        return dict.fromkeys(scores, 1.0)
    span = max_score - min_score
    return {passage_id: (value - min_score) / span for passage_id, value in scores.items()}


def linear_fusion(
    dense_chunks: list[RetrievedChunk],
    bm25_chunks: list[RetrievedChunk],
    *,
    alpha: float = 0.5,
    top_k: int = 10,
) -> list[RetrievedChunk]:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0.0 and 1.0")
    if top_k <= 0:
        return []

    dense_deduped = _deduplicate_list(dense_chunks)
    bm25_deduped = _deduplicate_list(bm25_chunks)

    chunk_by_id: dict[str, RetrievedChunk] = {}
    best_rank: dict[str, int] = {}
    dense_scores: dict[str, float] = {}
    bm25_scores: dict[str, float] = {}

    for pos, chunk in enumerate(dense_deduped, start=1):
        pid = chunk.passage_id
        chunk_by_id.setdefault(pid, chunk)
        best_rank[pid] = min(best_rank.get(pid, pos), pos)
        dense_scores[pid] = float(chunk.score)

    for pos, chunk in enumerate(bm25_deduped, start=1):
        pid = chunk.passage_id
        chunk_by_id.setdefault(pid, chunk)
        best_rank[pid] = min(best_rank.get(pid, pos), pos)
        bm25_scores[pid] = float(chunk.score)

    if not chunk_by_id:
        return []

    dense_norm = min_max_normalize(dense_scores)
    bm25_norm = min_max_normalize(bm25_scores)

    combined = {
        pid: alpha * dense_norm.get(pid, 0.0) + (1.0 - alpha) * bm25_norm.get(pid, 0.0)
        for pid in chunk_by_id
    }
    ordered = sorted(
        combined.keys(),
        key=lambda pid: (-combined[pid], best_rank[pid], pid),
    )
    return [
        clone_chunk(chunk_by_id[pid], score=combined[pid], rank=idx)
        for idx, pid in enumerate(ordered[:top_k], start=1)
    ]


def rrf_fusion(
    ranked_lists: list[list[RetrievedChunk]],
    *,
    rrf_k: int = 60,
    top_k: int = 10,
) -> list[RetrievedChunk]:
    if rrf_k < 1:
        raise ValueError("rrf_k must be >= 1")
    if top_k <= 0:
        return []

    chunk_by_id: dict[str, RetrievedChunk] = {}
    best_rank: dict[str, int] = {}
    rrf_scores: dict[str, float] = {}

    for ranked_list in ranked_lists:
        deduped = _deduplicate_list(ranked_list)
        for pos, chunk in enumerate(deduped, start=1):
            pid = chunk.passage_id
            chunk_by_id.setdefault(pid, chunk)
            best_rank[pid] = min(best_rank.get(pid, pos), pos)
            rrf_scores[pid] = rrf_scores.get(pid, 0.0) + (1.0 / (rrf_k + pos))

    if not chunk_by_id:
        return []

    ordered = sorted(
        rrf_scores.keys(),
        key=lambda pid: (-rrf_scores[pid], best_rank[pid], pid),
    )
    return [
        clone_chunk(chunk_by_id[pid], score=rrf_scores[pid], rank=idx)
        for idx, pid in enumerate(ordered[:top_k], start=1)
    ]
