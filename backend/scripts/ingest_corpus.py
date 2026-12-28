import argparse
import asyncio
import json
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.models import IngestionJob
from app.db.session import DatabaseManager
from app.ingestion.arxiv_client import ArxivClient, normalize_arxiv_id
from app.ingestion.chunker import SectionAwareChunker
from app.ingestion.pipeline import EmbedderProtocol, IngestionPipeline
from app.retrieval.embedder import SentenceTransformerEmbedder

DEFAULT_ARXIV_IDS: tuple[str, ...] = (
    "1706.03762",
    "1810.04805",
    "2005.11401",
    "2004.04906",
    "2106.09685",
    "2006.11239",
    "2203.02155",
    "2305.18290",
    "2205.14135",
    "2203.15556",
    "2201.11903",
    "2010.11929",
    "2302.13971",
    "2307.09288",
    "2312.10997",
    "2310.11511",
    "2401.04088",
    "2212.10496",
    "2305.14314",
    "2005.14165",
    "1910.10683",
    "2103.00020",
    "2104.09864",
    "2210.03629",
    "2309.06180",
    "2402.03300",
)


def _expand_csv_args(values: list[str] | None) -> list[str] | None:
    if not values:
        return None
    expanded: list[str] = []
    for raw in values:
        for item in raw.split(","):
            stripped = item.strip()
            if stripped:
                expanded.append(stripped)
    return expanded or None


def select_arxiv_ids(
    arxiv_ids: list[str] | None = None,
    limit: int | None = None,
) -> list[str]:
    if limit is not None and limit <= 0:
        raise ValueError("limit must be a positive integer")
    source_ids = arxiv_ids if arxiv_ids else list(DEFAULT_ARXIV_IDS)
    normalized = list(dict.fromkeys(normalize_arxiv_id(item) for item in source_ids))
    if limit is not None:
        return normalized[:limit]
    return normalized


async def run_corpus_ingestion(
    session: AsyncSession,
    embedder: EmbedderProtocol,
    arxiv_client: ArxivClient,
    *,
    arxiv_ids: list[str] | None = None,
    limit: int | None = None,
    embedding_dim: int = 384,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> IngestionJob:
    selected_ids = select_arxiv_ids(arxiv_ids=arxiv_ids, limit=limit)
    chunker = SectionAwareChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    pipeline = IngestionPipeline(
        session=session,
        embedder=embedder,
        chunker=chunker,
        arxiv_client=arxiv_client,
        embedding_dim=embedding_dim,
    )
    return await pipeline.ingest_arxiv_ids(selected_ids)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ingest curated arXiv corpus into Solomon")
    parser.add_argument(
        "--arxiv-ids",
        nargs="*",
        default=None,
        help="Optional arXiv IDs (space- or comma-separated) overriding the 26-paper default list",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of arXiv papers to ingest from the selected list",
    )
    return parser


async def _main_async(args: argparse.Namespace) -> dict[str, Any]:
    settings = get_settings()
    db_manager = DatabaseManager(settings.database_url)
    arxiv_client = ArxivClient()
    embedder = SentenceTransformerEmbedder(model_name=settings.embedding_model)
    explicit_ids = _expand_csv_args(args.arxiv_ids)
    try:
        async with db_manager.async_session() as session:
            job = await run_corpus_ingestion(
                session=session,
                embedder=embedder,
                arxiv_client=arxiv_client,
                arxiv_ids=explicit_ids,
                limit=args.limit,
                embedding_dim=settings.embedding_dim,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
            )
            return {
                "job_id": str(job.id),
                "status": job.status,
                "total_count": job.total_count,
                "processed_count": job.processed_count,
                "failed_count": job.failed_count,
                "error_log": job.error_log,
            }
    finally:
        await arxiv_client.aclose()
        await db_manager.close()


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    summary = asyncio.run(_main_async(args))
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
