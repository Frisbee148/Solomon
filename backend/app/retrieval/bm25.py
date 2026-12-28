import asyncio
import re
from dataclasses import dataclass
from datetime import UTC
from typing import Any

from rank_bm25 import BM25Okapi
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Chunk, Paper
from app.retrieval.config import (
    RetrievedChunk,
    normalize_arxiv_filter_item,
    normalize_filter_values,
)

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def tokenize_text(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


@dataclass(frozen=True)
class _RawChunkRow:
    passage_id: str
    paper_id: str
    arxiv_id: str
    title: str
    page_number: int
    section_title: str
    text: str
    metadata: dict[str, Any]
    categories: frozenset[str]
    published_year: int | None


@dataclass(frozen=True)
class _IndexedChunk:
    passage_id: str
    paper_id: str
    arxiv_id: str
    title: str
    page_number: int
    section_title: str
    text: str
    metadata: dict[str, Any]
    categories: frozenset[str]
    published_year: int | None
    token_set: frozenset[str]


@dataclass(frozen=True)
class _BM25Snapshot:
    corpus_version: int
    bm25: BM25Okapi | None
    docs: tuple[_IndexedChunk, ...]


def _extract_raw_row(chunk: Chunk, paper: Paper | None) -> _RawChunkRow:
    section_title = chunk.section_title or ""
    text = chunk.text or ""
    arxiv_id = paper.arxiv_id if paper is not None and paper.arxiv_id else ""
    title = paper.title if paper is not None and paper.title else ""
    categories = (
        frozenset(cat for cat in paper.categories if cat)
        if paper is not None and paper.categories
        else frozenset()
    )
    published_year: int | None = None
    if paper is not None and paper.published_at is not None:
        dt = paper.published_at
        if dt.tzinfo is None:
            published_year = dt.year
        else:
            published_year = dt.astimezone(UTC).year
    metadata = dict(chunk.chunk_metadata) if isinstance(chunk.chunk_metadata, dict) else {}

    return _RawChunkRow(
        passage_id=chunk.passage_id,
        paper_id=str(chunk.paper_id),
        arxiv_id=arxiv_id,
        title=title,
        page_number=int(chunk.page_number),
        section_title=section_title,
        text=text,
        metadata=metadata,
        categories=categories,
        published_year=published_year,
    )


def _build_snapshot_from_rows(
    corpus_version: int,
    raw_rows: list[_RawChunkRow],
) -> _BM25Snapshot:
    if not raw_rows:
        return _BM25Snapshot(corpus_version=corpus_version, bm25=None, docs=())

    docs: list[_IndexedChunk] = []
    tokenized_corpus: list[list[str]] = []
    for row in raw_rows:
        combined_tokens = tokenize_text(f"{row.section_title} {row.text}")
        docs.append(
            _IndexedChunk(
                passage_id=row.passage_id,
                paper_id=row.paper_id,
                arxiv_id=row.arxiv_id,
                title=row.title,
                page_number=row.page_number,
                section_title=row.section_title,
                text=row.text,
                metadata=row.metadata,
                categories=row.categories,
                published_year=row.published_year,
                token_set=frozenset(combined_tokens),
            )
        )
        tokenized_corpus.append(combined_tokens)

    total_tokens = sum(len(tokens) for tokens in tokenized_corpus)
    if total_tokens == 0:
        return _BM25Snapshot(corpus_version=corpus_version, bm25=None, docs=tuple(docs))

    bm25 = BM25Okapi(tokenized_corpus)
    if bm25.average_idf <= 0:
        for term, idf_val in bm25.idf.items():
            if idf_val <= 0:
                bm25.idf[term] = 1e-6
    return _BM25Snapshot(corpus_version=corpus_version, bm25=bm25, docs=tuple(docs))


def _matches_filters(
    doc: _IndexedChunk,
    category_set: set[str] | None,
    year_from: int | None,
    arxiv_id_set: set[str] | None,
) -> bool:
    if category_set is not None and not (doc.categories & category_set):
        return False
    if year_from is not None and (doc.published_year is None or doc.published_year < year_from):
        return False
    if arxiv_id_set is not None:
        doc_arxiv = normalize_arxiv_filter_item(doc.arxiv_id) if doc.arxiv_id else ""
        if doc_arxiv not in arxiv_id_set:
            return False
    return True


class BM25Retriever:
    def __init__(self) -> None:
        self._snapshot: _BM25Snapshot | None = None
        self._sync_lock = asyncio.Lock()

    async def ensure_synced(self, session: AsyncSession, corpus_version: int) -> None:
        current = self._snapshot
        if current is not None and current.corpus_version >= corpus_version:
            return
        async with self._sync_lock:
            current = self._snapshot
            if current is not None and current.corpus_version >= corpus_version:
                return
            rows = (
                await session.execute(
                    select(Chunk, Paper)
                    .outerjoin(Paper, Chunk.paper_id == Paper.id)
                    .order_by(Chunk.passage_id.asc())
                )
            ).all()
            raw_rows = [_extract_raw_row(chunk, paper) for chunk, paper in rows]
            self._snapshot = await asyncio.to_thread(
                _build_snapshot_from_rows,
                corpus_version,
                raw_rows,
            )

    def search(
        self,
        query: str,
        top_k: int,
        *,
        category_filter: list[str] | None = None,
        year_from: int | None = None,
        arxiv_id_filter: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        if top_k <= 0:
            return []
        snapshot = self._snapshot
        if snapshot is None or snapshot.bm25 is None or not snapshot.docs:
            return []
        query_tokens = tokenize_text(query)
        if not query_tokens:
            return []

        categories, resolved_year, arxiv_ids = normalize_filter_values(
            category_filter,
            year_from,
            arxiv_id_filter,
        )
        category_set = set(categories) if categories else None
        arxiv_id_set = set(arxiv_ids) if arxiv_ids else None
        query_token_set = set(query_tokens)

        scores = snapshot.bm25.get_scores(query_tokens)
        candidates: list[tuple[float, _IndexedChunk]] = []
        for doc, raw_score in zip(snapshot.docs, scores, strict=True):
            if not _matches_filters(doc, category_set, resolved_year, arxiv_id_set):
                continue
            if not (query_token_set & doc.token_set):
                continue
            candidates.append((float(raw_score), doc))

        if not candidates:
            return []

        candidates.sort(key=lambda item: (-item[0], item[1].passage_id))
        return [
            RetrievedChunk(
                passage_id=doc.passage_id,
                paper_id=doc.paper_id,
                arxiv_id=doc.arxiv_id,
                title=doc.title,
                page_number=doc.page_number,
                section_title=doc.section_title,
                text=doc.text,
                score=score,
                rank=idx,
                metadata=dict(doc.metadata),
            )
            for idx, (score, doc) in enumerate(candidates[:top_k], start=1)
        ]
