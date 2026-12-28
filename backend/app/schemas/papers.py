from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class PaperSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    arxiv_id: str
    title: str
    abstract: str
    authors: list[str]
    categories: list[str]
    published_at: datetime | None
    pdf_url: str | None
    content_hash: str | None
    page_count: int
    ingestion_status: Literal["pending", "processing", "indexed", "failed"]
    error_message: str | None
    retry_count: int
    created_at: datetime
    updated_at: datetime
    chunk_count: int = 0


class ChunkSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    passage_id: str
    chunk_index: int
    page_number: int
    section_title: str
    char_start: int
    char_end: int
    text: str
    token_count: int
    chunk_metadata: dict[str, Any]


class PaperDetail(PaperSummary):
    chunks: list[ChunkSummary] = Field(default_factory=list)


class PaperListResponse(BaseModel):
    items: list[PaperSummary]
    total: int
    page: int
    page_size: int
    corpus_version: int


class ArxivIngestRequest(BaseModel):
    arxiv_ids: list[str] = Field(..., min_length=1, max_length=50)


class IngestionJobResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    status: Literal["pending", "processing", "completed", "partial_failure", "failed"]
    requested_arxiv_ids: list[str]
    total_count: int
    processed_count: int
    failed_count: int
    error_log: list[dict[str, Any]]
    started_at: datetime
    finished_at: datetime | None
