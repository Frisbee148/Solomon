import math

DEFAULT_KS: tuple[int, ...] = (5, 10, 20, 50)
METRIC_NAMES: tuple[str, ...] = ("precision", "recall", "hit_rate", "mrr", "ndcg", "map")


def _validate_ks(ks: tuple[int, ...]) -> tuple[int, ...]:
    unique_ks = tuple(dict.fromkeys(ks))
    for k in unique_ks:
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError(f"Cutoff k must be a positive integer, got {k!r}")
    return unique_ks


class RetrievalMetricSuite:
    @staticmethod
    def evaluate_query(
        retrieved_ids: list[str],
        relevant_ids: set[str],
        ks: tuple[int, ...] = DEFAULT_KS,
    ) -> dict[str, float | None]:
        validated_ks = _validate_ks(ks)
        if not validated_ks:
            return {}

        if not relevant_ids:
            return {
                f"{name}@{k}": None
                for k in validated_ks
                for name in METRIC_NAMES
            }

        deduped_ids = list(dict.fromkeys(retrieved_ids))
        num_relevant = len(relevant_ids)
        results: dict[str, float | None] = {}

        for k in validated_ks:
            top_k = deduped_ids[:k]
            hits = 0
            dcg = 0.0
            ap_sum = 0.0
            first_relevant_rank: int | None = None

            for rank, doc_id in enumerate(top_k, start=1):
                if doc_id in relevant_ids:
                    hits += 1
                    if first_relevant_rank is None:
                        first_relevant_rank = rank
                    dcg += 1.0 / math.log2(rank + 1)
                    ap_sum += hits / rank

            ideal_hits = min(num_relevant, k)
            idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))

            results[f"precision@{k}"] = hits / k
            results[f"recall@{k}"] = hits / num_relevant
            results[f"hit_rate@{k}"] = 1.0 if hits > 0 else 0.0
            results[f"mrr@{k}"] = (
                1.0 / first_relevant_rank if first_relevant_rank is not None else 0.0
            )
            results[f"ndcg@{k}"] = dcg / idcg
            results[f"map@{k}"] = ap_sum / ideal_hits

        return results

    @staticmethod
    def aggregate(per_query: list[dict[str, float | None]]) -> dict[str, float | None]:
        if not per_query:
            return {}

        keys: list[str] = []
        seen_keys: set[str] = set()
        for row in per_query:
            for key in row:
                if key not in seen_keys:
                    seen_keys.add(key)
                    keys.append(key)

        aggregated: dict[str, float | None] = {}
        for key in keys:
            values = [
                float(value)
                for row in per_query
                if (value := row.get(key)) is not None and math.isfinite(float(value))
            ]
            aggregated[key] = sum(values) / len(values) if values else None
        return aggregated
