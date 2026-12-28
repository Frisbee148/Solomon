import math
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Chunk, Paper
from app.retrieval.config import RetrievedChunk, normalize_filter_values


class DenseRetriever:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def search(
        self,
        query_embedding: list[float],
        top_k: int,
        *,
        category_filter: list[str] | None = None,
        year_from: int | None = None,
        arxiv_id_filter: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        if top_k <= 0 or not query_embedding:
            return []

        categories, resolved_year, arxiv_ids = normalize_filter_values(
            category_filter,
            year_from,
            arxiv_id_filter,
        )

        distance = Chunk.embedding.cosine_distance(query_embedding).label("distance")
        stmt = select(Chunk, Paper, distance).outerjoin(Paper, Chunk.paper_id == Paper.id)

        if categories:
            stmt = stmt.where(Paper.categories.overlap(categories))
        if resolved_year is not None:
            cutoff = datetime(resolved_year, 1, 1, tzinfo=UTC)
            stmt = stmt.where(Paper.published_at >= cutoff)
        if arxiv_ids:
            stmt = stmt.where(Paper.arxiv_id.in_(arxiv_ids))

        stmt = stmt.order_by(distance.asc(), Chunk.passage_id.asc()).limit(top_k)
        rows = (await self._session.execute(stmt)).all()

        results: list[RetrievedChunk] = []
        seen: set[str] = set()
        for chunk, paper, row_distance in rows:
            if row_distance is None or chunk.passage_id in seen:
                continue
            distance_val = float(row_distance)
            if not math.isfinite(distance_val):
                continue
            seen.add(chunk.passage_id)
            score = 1.0 - distance_val
            metadata = dict(chunk.chunk_metadata) if isinstance(chunk.chunk_metadata, dict) else {}
            results.append(
                RetrievedChunk(
                    passage_id=chunk.passage_id,
                    paper_id=str(chunk.paper_id),
                    arxiv_id=paper.arxiv_id if paper is not None and paper.arxiv_id else "",
                    title=paper.title if paper is not None and paper.title else "",
                    page_number=int(chunk.page_number),
                    section_title=chunk.section_title or "",
                    text=chunk.text or "",
                    score=score,
                    rank=len(results) + 1,
                    metadata=metadata,
                )
            )
        return results
