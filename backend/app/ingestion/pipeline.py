import asyncio
import hashlib
from datetime import UTC, datetime
from typing import Protocol

from sqlalchemy import delete, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Chunk, IngestionJob, Paper
from app.db.repositories import CorpusStateRepository
from app.ingestion.arxiv_client import ArxivClient, ArxivPaperMeta, normalize_arxiv_id
from app.ingestion.chunker import SectionAwareChunker
from app.ingestion.pdf_parser import (
    MAX_PDF_BYTES,
    InvalidPDFError,
    PDFParser,
    PDFTooLargeError,
)


class EmbedderProtocol(Protocol):
    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...


class IngestionPipeline:
    def __init__(
        self,
        session: AsyncSession,
        embedder: EmbedderProtocol,
        pdf_parser: PDFParser | None = None,
        chunker: SectionAwareChunker | None = None,
        arxiv_client: ArxivClient | None = None,
        embedding_dim: int = 384,
        max_pdf_bytes: int = MAX_PDF_BYTES,
    ) -> None:
        self._session = session
        self._embedder = embedder
        self._parser = pdf_parser or PDFParser()
        self._chunker = chunker or SectionAwareChunker()
        self._arxiv_client = arxiv_client
        self._embedding_dim = embedding_dim
        self._max_pdf_bytes = max_pdf_bytes
        self._corpus_state = CorpusStateRepository(session)

    async def ingest_pdf_bytes(
        self,
        pdf_bytes: bytes,
        *,
        arxiv_id: str | None = None,
        title: str | None = None,
        abstract: str = "",
        authors: list[str] | None = None,
        categories: list[str] | None = None,
        published_at: datetime | None = None,
        pdf_url: str | None = None,
    ) -> Paper:
        if len(pdf_bytes) > self._max_pdf_bytes:
            raise PDFTooLargeError(
                f"PDF exceeds maximum allowed size of {self._max_pdf_bytes} bytes"
            )

        pages = self._parser.parse_bytes(pdf_bytes)
        content_hash = hashlib.sha256(pdf_bytes).hexdigest()
        canonical_id = normalize_arxiv_id(arxiv_id) if arxiv_id else f"upload-{content_hash[:16]}"
        resolved_title = (title or "").strip() or canonical_id
        resolved_authors = list(authors) if authors else []
        resolved_categories = list(categories) if categories else []

        existing = await self._find_existing_paper(canonical_id, content_hash)
        if existing is not None and existing.ingestion_status == "indexed":
            return existing

        drafts = self._chunker.chunk_pages(canonical_id, pages)
        if not drafts:
            raise InvalidPDFError("Invalid PDF: document contains no extractable text")

        try:
            texts = [draft.text for draft in drafts]
            vectors = await asyncio.to_thread(self._embedder.embed_texts, texts)
            self._validate_embeddings(vectors, len(drafts))
        except Exception as exc:
            await self._record_paper_failure(
                arxiv_id=canonical_id,
                title=resolved_title,
                abstract=abstract,
                authors=resolved_authors,
                categories=resolved_categories,
                published_at=published_at,
                pdf_url=pdf_url,
                error_message=str(exc),
            )
            raise

        try:
            paper = await self._prepare_paper_row(
                existing=existing,
                arxiv_id=canonical_id,
                title=resolved_title,
                abstract=abstract,
                authors=resolved_authors,
                categories=resolved_categories,
                published_at=published_at,
                pdf_url=pdf_url,
                page_count=len(pages),
            )
            await self._session.execute(delete(Chunk).where(Chunk.paper_id == paper.id))
            chunks = [
                Chunk(
                    paper_id=paper.id,
                    passage_id=draft.passage_id,
                    chunk_index=draft.chunk_index,
                    page_number=draft.page_number,
                    section_title=draft.section_title,
                    char_start=draft.char_start,
                    char_end=draft.char_end,
                    text=draft.text,
                    token_count=draft.token_count,
                    embedding=vector,
                    chunk_metadata=draft.chunk_metadata,
                )
                for draft, vector in zip(drafts, vectors, strict=True)
            ]
            self._session.add_all(chunks)
            paper.content_hash = content_hash
            paper.ingestion_status = "indexed"
            paper.error_message = None
            await self._corpus_state.bump_corpus_version()
            await self._session.commit()
        except Exception as exc:
            await self._session.rollback()
            await self._record_paper_failure(
                arxiv_id=canonical_id,
                title=resolved_title,
                abstract=abstract,
                authors=resolved_authors,
                categories=resolved_categories,
                published_at=published_at,
                pdf_url=pdf_url,
                error_message=str(exc),
            )
            raise

        await self._session.refresh(paper)
        return paper

    async def ingest_arxiv_ids(self, arxiv_ids: list[str]) -> IngestionJob:
        normalized_ids = list(dict.fromkeys(normalize_arxiv_id(item) for item in arxiv_ids))
        already_indexed: set[str] = set()
        pending_ids: list[str] = []
        if normalized_ids:
            indexed_result = await self._session.execute(
                select(Paper.arxiv_id).where(
                    Paper.arxiv_id.in_(normalized_ids),
                    Paper.ingestion_status == "indexed",
                )
            )
            already_indexed = set(indexed_result.scalars().all())
            pending_ids = [item for item in normalized_ids if item not in already_indexed]
            if pending_ids and self._arxiv_client is None:
                raise RuntimeError("ArxivClient is not configured for arXiv ingestion")

        job = IngestionJob(
            status="processing",
            requested_arxiv_ids=normalized_ids,
            total_count=len(normalized_ids),
            processed_count=0,
            failed_count=0,
            error_log=[],
        )
        self._session.add(job)
        await self._session.commit()

        if not normalized_ids:
            job.status = "completed"
            job.finished_at = datetime.now(UTC)
            await self._session.commit()
            return job

        metadata_by_id: dict[str, ArxivPaperMeta] = {}
        error_log: list[dict[str, str]] = []
        processed_count = 0
        failed_count = 0

        if pending_ids:
            try:
                metas = await self._arxiv_client.fetch_metadata(pending_ids)
                metadata_by_id = {meta.arxiv_id: meta for meta in metas}
            except Exception as exc:
                for arxiv_id in pending_ids:
                    await self._record_paper_failure(
                        arxiv_id=arxiv_id,
                        title=arxiv_id,
                        abstract="",
                        authors=[],
                        categories=[],
                        published_at=None,
                        pdf_url=None,
                        error_message=f"Metadata fetch failed: {exc}",
                    )
                    error_log.append({"arxiv_id": arxiv_id, "error": str(exc)})
                    failed_count += 1
                processed_count = len(already_indexed)
                await self._finalize_job(job, processed_count, failed_count, error_log)
                return job

        for arxiv_id in normalized_ids:
            if arxiv_id in already_indexed:
                processed_count += 1
                continue

            meta = metadata_by_id.get(arxiv_id)
            if meta is None:
                error_msg = f"No arXiv metadata returned for {arxiv_id}"
                await self._record_paper_failure(
                    arxiv_id=arxiv_id,
                    title=arxiv_id,
                    abstract="",
                    authors=[],
                    categories=[],
                    published_at=None,
                    pdf_url=None,
                    error_message=error_msg,
                )
                error_log.append({"arxiv_id": arxiv_id, "error": error_msg})
                failed_count += 1
                continue

            try:
                pdf_bytes = await self._arxiv_client.download_pdf(arxiv_id)
            except Exception as exc:
                await self._record_paper_failure(
                    arxiv_id=arxiv_id,
                    title=meta.title,
                    abstract=meta.abstract,
                    authors=meta.authors,
                    categories=meta.categories,
                    published_at=meta.published_at,
                    pdf_url=meta.pdf_url,
                    error_message=str(exc),
                )
                error_log.append({"arxiv_id": arxiv_id, "error": str(exc)})
                failed_count += 1
                continue

            try:
                await self.ingest_pdf_bytes(
                    pdf_bytes=pdf_bytes,
                    arxiv_id=meta.arxiv_id,
                    title=meta.title,
                    abstract=meta.abstract,
                    authors=meta.authors,
                    categories=meta.categories,
                    published_at=meta.published_at,
                    pdf_url=meta.pdf_url,
                )
                processed_count += 1
            except (InvalidPDFError, PDFTooLargeError) as exc:
                await self._record_paper_failure(
                    arxiv_id=meta.arxiv_id,
                    title=meta.title,
                    abstract=meta.abstract,
                    authors=meta.authors,
                    categories=meta.categories,
                    published_at=meta.published_at,
                    pdf_url=meta.pdf_url,
                    error_message=str(exc),
                )
                error_log.append({"arxiv_id": arxiv_id, "error": str(exc)})
                failed_count += 1
            except Exception as exc:
                error_log.append({"arxiv_id": arxiv_id, "error": str(exc)})
                failed_count += 1

        await self._finalize_job(job, processed_count, failed_count, error_log)
        return job

    async def _find_existing_paper(self, arxiv_id: str, content_hash: str) -> Paper | None:
        result = await self._session.execute(
            select(Paper).where(or_(Paper.arxiv_id == arxiv_id, Paper.content_hash == content_hash))
        )
        matches = list(result.scalars().all())
        if not matches:
            return None
        for paper in matches:
            if paper.ingestion_status == "indexed":
                return paper
        for paper in matches:
            if paper.arxiv_id == arxiv_id:
                return paper
        return matches[0]

    async def _prepare_paper_row(
        self,
        *,
        existing: Paper | None,
        arxiv_id: str,
        title: str,
        abstract: str,
        authors: list[str],
        categories: list[str],
        published_at: datetime | None,
        pdf_url: str | None,
        page_count: int,
    ) -> Paper:
        if existing is None:
            paper = Paper(
                arxiv_id=arxiv_id,
                title=title,
                abstract=abstract,
                authors=authors,
                categories=categories,
                published_at=published_at,
                pdf_url=pdf_url,
                page_count=page_count,
                ingestion_status="processing",
            )
            self._session.add(paper)
        else:
            paper = existing
            paper.title = title
            paper.abstract = abstract
            paper.authors = authors
            paper.categories = categories
            paper.published_at = published_at
            paper.pdf_url = pdf_url
            paper.page_count = page_count
            paper.ingestion_status = "processing"
        await self._session.flush()
        return paper

    def _validate_embeddings(self, vectors: list[list[float]], expected_count: int) -> None:
        if len(vectors) != expected_count:
            raise ValueError(
                f"Embedder returned {len(vectors)} vectors for {expected_count} chunks"
            )
        for vector in vectors:
            if len(vector) != self._embedding_dim:
                raise ValueError(
                    f"Expected embedding dim {self._embedding_dim}, got {len(vector)}"
                )

    async def _record_paper_failure(
        self,
        *,
        arxiv_id: str,
        title: str,
        abstract: str,
        authors: list[str],
        categories: list[str],
        published_at: datetime | None,
        pdf_url: str | None,
        error_message: str,
    ) -> None:
        truncated = error_message[:2000]
        result = await self._session.execute(select(Paper).where(Paper.arxiv_id == arxiv_id))
        paper = result.scalar_one_or_none()
        if paper is None:
            paper = Paper(
                arxiv_id=arxiv_id,
                title=title,
                abstract=abstract,
                authors=authors,
                categories=categories,
                published_at=published_at,
                pdf_url=pdf_url,
                ingestion_status="failed",
                error_message=truncated,
                retry_count=1,
            )
            self._session.add(paper)
        else:
            paper.ingestion_status = "failed"
            paper.error_message = truncated
            paper.retry_count = (paper.retry_count or 0) + 1
        await self._session.commit()

    async def _finalize_job(
        self,
        job: IngestionJob,
        processed_count: int,
        failed_count: int,
        error_log: list[dict[str, str]],
    ) -> None:
        job.processed_count = processed_count
        job.failed_count = failed_count
        job.error_log = error_log
        if failed_count == 0:
            job.status = "completed"
        elif processed_count == 0:
            job.status = "failed"
        else:
            job.status = "partial_failure"
        job.finished_at = datetime.now(UTC)
        await self._session.commit()
