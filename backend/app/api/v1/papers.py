from collections.abc import AsyncIterator
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Chunk, IngestionJob, Paper
from app.db.repositories import CorpusStateRepository
from app.ingestion.arxiv_client import normalize_arxiv_id
from app.ingestion.pdf_parser import MAX_PDF_BYTES, InvalidPDFError, PDFTooLargeError
from app.ingestion.pipeline import IngestionPipeline
from app.schemas.papers import (
    ArxivIngestRequest,
    ChunkSummary,
    IngestionJobResponse,
    PaperDetail,
    PaperListResponse,
    PaperSummary,
)

READ_CHUNK_BYTES = 1024 * 1024

router = APIRouter(prefix="/api/v1/papers", tags=["papers"])


async def get_db_session() -> AsyncIterator[AsyncSession]:
    raise NotImplementedError("Database session dependency is not configured")


SessionDep = Annotated[AsyncSession, Depends(get_db_session)]


def get_ingestion_pipeline(session: SessionDep) -> IngestionPipeline:
    raise NotImplementedError("Ingestion pipeline dependency is not configured")


PipelineDep = Annotated[IngestionPipeline, Depends(get_ingestion_pipeline)]


def _serialize_paper_summary(paper: Paper, chunk_count: int) -> PaperSummary:
    return PaperSummary(
        id=paper.id,
        arxiv_id=paper.arxiv_id,
        title=paper.title,
        abstract=paper.abstract,
        authors=paper.authors,
        categories=paper.categories,
        published_at=paper.published_at,
        pdf_url=paper.pdf_url,
        content_hash=paper.content_hash,
        page_count=paper.page_count,
        ingestion_status=paper.ingestion_status,
        error_message=paper.error_message,
        retry_count=paper.retry_count,
        created_at=paper.created_at,
        updated_at=paper.updated_at,
        chunk_count=chunk_count,
    )


async def _read_upload_bounded(upload: UploadFile, max_bytes: int = MAX_PDF_BYTES) -> bytes:
    buffer = bytearray()
    while True:
        chunk = await upload.read(READ_CHUNK_BYTES)
        if not chunk:
            break
        buffer.extend(chunk)
        if len(buffer) > max_bytes:
            raise PDFTooLargeError(f"Uploaded PDF exceeds {max_bytes} bytes")
    return bytes(buffer)


@router.get("/", response_model=PaperListResponse)
async def list_papers(
    session: SessionDep,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    ingestion_status: Literal["pending", "processing", "indexed", "failed"] | None = Query(
        default=None, alias="status"
    ),
) -> PaperListResponse:
    count_stmt = select(func.count(Paper.id))
    items_stmt = (
        select(Paper, func.count(Chunk.id).label("chunk_count"))
        .outerjoin(Chunk, Chunk.paper_id == Paper.id)
        .group_by(Paper.id)
    )
    if ingestion_status is not None:
        count_stmt = count_stmt.where(Paper.ingestion_status == ingestion_status)
        items_stmt = items_stmt.where(Paper.ingestion_status == ingestion_status)

    total = int((await session.execute(count_stmt)).scalar_one())
    offset = (page - 1) * page_size
    rows = (
        await session.execute(
            items_stmt.order_by(Paper.created_at.desc(), Paper.arxiv_id.asc())
            .offset(offset)
            .limit(page_size)
        )
    ).all()
    items = [_serialize_paper_summary(paper, int(chunk_count)) for paper, chunk_count in rows]
    corpus_version = await CorpusStateRepository(session).get_corpus_version()
    return PaperListResponse(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        corpus_version=corpus_version,
    )


@router.post("/ingest/arxiv", response_model=IngestionJobResponse)
async def ingest_arxiv_papers(
    payload: ArxivIngestRequest,
    pipeline: PipelineDep,
) -> IngestionJobResponse:
    try:
        normalized_ids = [normalize_arxiv_id(item) for item in payload.arxiv_ids]
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    job = await pipeline.ingest_arxiv_ids(normalized_ids)
    return IngestionJobResponse.model_validate(job)


@router.post("/ingest/upload", response_model=PaperSummary)
async def upload_pdf(
    file: Annotated[UploadFile, File()],
    session: SessionDep,
    pipeline: PipelineDep,
    arxiv_id: str | None = Form(default=None),
    title: str | None = Form(default=None),
    abstract: str = Form(default=""),
) -> PaperSummary:
    normalized_id: str | None = None
    if arxiv_id is not None and arxiv_id.strip():
        try:
            normalized_id = normalize_arxiv_id(arxiv_id)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc

    try:
        pdf_bytes = await _read_upload_bounded(file, max_bytes=MAX_PDF_BYTES)
    except PDFTooLargeError as exc:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=str(exc),
        ) from exc
    finally:
        await file.close()

    resolved_title = (title or "").strip()
    if not resolved_title and file.filename:
        safe_name = Path(file.filename).name
        resolved_title = safe_name[:-4] if safe_name.lower().endswith(".pdf") else safe_name

    try:
        paper = await pipeline.ingest_pdf_bytes(
            pdf_bytes=pdf_bytes,
            arxiv_id=normalized_id,
            title=resolved_title or None,
            abstract=abstract,
        )
    except PDFTooLargeError as exc:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=str(exc),
        ) from exc
    except (InvalidPDFError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    chunk_count = int(
        (
            await session.execute(select(func.count(Chunk.id)).where(Chunk.paper_id == paper.id))
        ).scalar_one()
    )
    return _serialize_paper_summary(paper, chunk_count)


@router.get("/jobs/{job_id}", response_model=IngestionJobResponse)
async def get_ingestion_job(
    job_id: UUID,
    session: SessionDep,
) -> IngestionJobResponse:
    job = (
        await session.execute(select(IngestionJob).where(IngestionJob.id == job_id))
    ).scalar_one_or_none()
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Ingestion job {job_id} not found",
        )
    return IngestionJobResponse.model_validate(job)


@router.get("/{arxiv_id:path}", response_model=PaperDetail)
async def get_paper(
    arxiv_id: str,
    session: SessionDep,
) -> PaperDetail:
    lookup_id = arxiv_id.strip()
    try:
        lookup_id = normalize_arxiv_id(lookup_id)
    except ValueError:
        pass

    paper = (
        await session.execute(select(Paper).where(Paper.arxiv_id == lookup_id))
    ).scalar_one_or_none()
    if paper is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Paper {arxiv_id} not found",
        )

    chunks = (
        await session.execute(
            select(Chunk).where(Chunk.paper_id == paper.id).order_by(Chunk.chunk_index.asc())
        )
    ).scalars().all()
    summary = _serialize_paper_summary(paper, len(chunks))
    return PaperDetail(
        **summary.model_dump(),
        chunks=[ChunkSummary.model_validate(chunk) for chunk in chunks],
    )
