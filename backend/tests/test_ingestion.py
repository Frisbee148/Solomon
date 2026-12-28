import hashlib
import uuid
from datetime import UTC, datetime

import httpx
import pymupdf
import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy import func, select

from app.api.v1.papers import get_db_session, get_ingestion_pipeline
from app.api.v1.papers import router as papers_router
from app.db.models import Chunk, IngestionJob, Paper
from app.db.repositories import CorpusStateRepository
from app.ingestion.arxiv_client import ArxivClient, ArxivClientError, normalize_arxiv_id
from app.ingestion.chunker import SectionAwareChunker
from app.ingestion.pdf_parser import MAX_PDF_BYTES, InvalidPDFError, PDFParser, PDFTooLargeError
from app.ingestion.pipeline import IngestionPipeline


class DeterministicEmbedder:
    def __init__(self, dim: int = 384, fail_times: int = 0) -> None:
        self._dim = dim
        self._fail_times = fail_times
        self.calls = 0

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        if self.calls <= self._fail_times:
            raise RuntimeError("embedder unavailable")
        vectors: list[list[float]] = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            vec = [((digest[i % len(digest)] / 255.0) * 2.0 - 1.0) for i in range(self._dim)]
            norm = sum(v * v for v in vec) ** 0.5
            vectors.append([v / norm for v in vec])
        return vectors


def build_sample_pdf_bytes() -> bytes:
    doc = pymupdf.open()

    page1 = doc.new_page()
    page1.insert_text(
        (72, 72),
        "Attention Mechanisms in Sequence Models",
        fontsize=16,
        fontname="hebo",
    )
    page1.insert_text((72, 110), "Abstract", fontsize=13, fontname="hebo")
    page1.insert_text(
        (72, 130),
        "Self-attention replaces recurrence with parallel pairwise token weighting. "
        "This design shortens gradient paths and improves scaling on long sequences.",
        fontsize=10,
        fontname="helv",
    )
    page1.insert_text((72, 190), "1 Introduction", fontsize=13, fontname="hebo")
    intro_lines = [
        "Recurrent networks process symbols sequentially along time steps.",
        "Sequential dependency prevents parallelization across sequence positions.",
        "Attention mechanisms compute interactions directly between any two tokens.",
        "Positional encodings inject order information into token representations.",
        "Multi-head projections allow attending to diverse representation subspaces.",
    ]
    y = 212
    for line in intro_lines:
        page1.insert_text((72, y), line, fontsize=10, fontname="helv")
        y += 18

    page2 = doc.new_page()
    page2.insert_text((72, 72), "2 Method", fontsize=13, fontname="hebo")
    method_lines = [
        "Queries, keys, and values are projected linearly from input embeddings.",
        "Scaled dot-product attention divides logits by square root of dimension.",
        "Layer normalization and residual connections stabilize deep transformer stacks.",
        "Feed-forward blocks apply two linear transformations with ReLU activation.",
        "Empirical results confirm lower perplexity and faster training convergence.",
    ]
    y = 94
    for line in method_lines:
        page2.insert_text((72, y), line, fontsize=10, fontname="helv")
        y += 18

    data = doc.tobytes()
    doc.close()
    return data


def build_atom_feed(arxiv_id: str, title: str, summary: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">'
        "<entry>"
        f"<id>http://arxiv.org/abs/{arxiv_id}v1</id>"
        "<published>2017-06-12T17:57:34Z</published>"
        f"<title>{title}</title>"
        f"<summary>{summary}</summary>"
        "<author><name>Ashish Vaswani</name></author>"
        "<author><name>Noam Shazeer</name></author>"
        '<category term="cs.CL"/>'
        '<category term="cs.LG"/>'
        f'<link title="pdf" href="https://arxiv.org/pdf/{arxiv_id}v1"'
        ' rel="related" type="application/pdf"/>'
        "</entry>"
        "</feed>"
    )


def test_pdf_parser_extracts_pages_and_sections() -> None:
    pdf_bytes = build_sample_pdf_bytes()
    parser = PDFParser()
    pages = parser.parse_bytes(pdf_bytes)

    assert [page.page_number for page in pages] == [1, 2]
    page1_titles = [section.title for section in pages[0].sections]
    page2_titles = [section.title for section in pages[1].sections]

    assert "Abstract" in page1_titles
    assert "1 Introduction" in page1_titles
    assert "2 Method" in page2_titles

    for page in pages:
        for section in page.sections:
            assert section.text.strip() != ""
            assert section.char_start >= 0
            assert section.char_end >= section.char_start
            assert section.char_end - section.char_start == len(section.text)

    abstract_section = next(s for s in pages[0].sections if s.title == "Abstract")
    assert "Self-attention replaces recurrence" in abstract_section.text
    method_section = next(s for s in pages[1].sections if s.title == "2 Method")
    assert "Scaled dot-product attention" in method_section.text


def test_pdf_parser_rejects_corrupt_or_non_pdf_bytes() -> None:
    parser = PDFParser()

    with pytest.raises(InvalidPDFError):
        parser.parse_bytes(b"")

    with pytest.raises(InvalidPDFError):
        parser.parse_bytes(b"not a pdf document at all")

    with pytest.raises(InvalidPDFError):
        parser.parse_bytes(b"%PDF-1.7\ncompletely broken body bytes")


def test_pdf_parser_whitespace_spans_encrypted_and_lowercase_numbers() -> None:
    parser = PDFParser()

    encrypted_doc = pymupdf.open()
    enc_page = encrypted_doc.new_page()
    enc_page.insert_text((72, 72), "Secret text", fontsize=10, fontname="helv")
    encrypted_bytes = encrypted_doc.tobytes(
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        owner_pw="owner-pw",
        user_pw="user-pw",
    )
    encrypted_doc.close()
    with pytest.raises(InvalidPDFError):
        parser.parse_bytes(encrypted_bytes)

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "2 Method", fontsize=13, fontname="hebo")
    page.insert_text((72, 96), "16 layers in our encoder stack", fontsize=10, fontname="helv")
    page.insert_text((72, 114), "Following line stays in method.", fontsize=10, fontname="helv")
    pdf_bytes = doc.tobytes()
    doc.close()

    parsed = parser.parse_bytes(pdf_bytes)
    assert [s.title for s in parsed[0].sections] == ["2 Method"]
    assert "16 layers in our encoder stack" in parsed[0].sections[0].text
    assert "Following line stays in method." in parsed[0].sections[0].text

    class FakePage:
        def get_text(self, mode: str) -> dict:
            assert mode == "dict"
            return {
                "blocks": [
                    {
                        "type": 0,
                        "lines": [
                            {
                                "spans": [
                                    {"text": "Hello", "size": 10.0, "font": "helv", "flags": 0},
                                    {"text": " ", "size": 10.0, "font": "helv", "flags": 0},
                                    {"text": "world", "size": 10.0, "font": "helv", "flags": 0},
                                ]
                            }
                        ],
                    }
                ]
            }

    lines = parser._extract_page_lines(FakePage())
    assert len(lines) == 1
    assert lines[0].text == "Hello world"


def test_chunker_produces_deterministic_passage_ids_and_respects_bounds() -> None:
    parser = PDFParser()
    pages = parser.parse_bytes(build_sample_pdf_bytes())
    chunker = SectionAwareChunker(chunk_size=180, chunk_overlap=40)

    first = chunker.chunk_pages("1706.03762", pages)
    second = chunker.chunk_pages("1706.03762", pages)

    assert len(first) >= 4
    assert [c.passage_id for c in first] == [c.passage_id for c in second]
    assert [c.chunk_index for c in first] == list(range(len(first)))
    assert any(c.section_title == "Abstract" and c.page_number == 1 for c in first)
    assert any(c.section_title == "1 Introduction" and c.page_number == 1 for c in first)
    assert any(c.section_title == "2 Method" and c.page_number == 2 for c in first)

    for chunk in first:
        expected_id = f"1706.03762:p{chunk.page_number}:c{chunk.chunk_index}"
        assert chunk.passage_id == expected_id
        assert chunk.char_end >= chunk.char_start
        assert chunk.token_count > 0
        assert len(chunk.text) <= 180

    with pytest.raises(ValueError):
        SectionAwareChunker(chunk_size=100, chunk_overlap=100)


def test_normalize_arxiv_id_rejects_traversal_and_invalid_values() -> None:
    assert normalize_arxiv_id("1706.03762v7") == "1706.03762"
    assert normalize_arxiv_id("arXiv:2005.11401") == "2005.11401"
    assert normalize_arxiv_id("https://arxiv.org/abs/2310.06825v1") == "2310.06825"
    assert normalize_arxiv_id("cs/0112017v2") == "cs/0112017"

    with pytest.raises(ValueError):
        normalize_arxiv_id("../../etc/passwd")

    with pytest.raises(ValueError):
        normalize_arxiv_id("not-an-arxiv-id")


async def test_arxiv_client_retries_and_validates_pdf() -> None:
    valid_pdf = build_sample_pdf_bytes()
    attempts: dict[str, int] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "export.arxiv.org":
            attempts["meta"] = attempts.get("meta", 0) + 1
            if attempts["meta"] == 1:
                return httpx.Response(503, text="Service Unavailable")
            assert request.url.path == "/api/query"
            xml = build_atom_feed(
                "1706.03762",
                "Attention Is All You Need",
                "Transformer architecture using self-attention.",
            )
            return httpx.Response(200, text=xml, headers={"content-type": "application/atom+xml"})

        if request.url.host == "arxiv.org":
            path = request.url.path
            attempts[path] = attempts.get(path, 0) + 1
            if path == "/pdf/1706.03762.pdf":
                if attempts[path] == 1:
                    return httpx.Response(429, text="Too Many Requests")
                return httpx.Response(200, content=valid_pdf)
            if path == "/pdf/2005.11401.pdf":
                return httpx.Response(200, content=b"<html>not a pdf</html>")
            if path == "/pdf/2005.11402.pdf":
                return httpx.Response(200, content=b"%PDF-1.7" + b"0" * 1024)
            return httpx.Response(404, text="Not Found")

        return httpx.Response(400, text="Unexpected host")

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        client = ArxivClient(
            client=http_client,
            courtesy_delay_seconds=0.0,
            backoff_base_seconds=0.0,
            max_retries=2,
            max_pdf_bytes=512,
        )
        metas = await client.fetch_metadata(["1706.03762"])
        assert len(metas) == 1
        assert metas[0].arxiv_id == "1706.03762"
        assert metas[0].title == "Attention Is All You Need"
        assert metas[0].authors == ["Ashish Vaswani", "Noam Shazeer"]
        assert metas[0].categories == ["cs.CL", "cs.LG"]
        assert metas[0].published_at == datetime(2017, 6, 12, 17, 57, 34, tzinfo=UTC)
        assert attempts["meta"] == 2

        with pytest.raises(InvalidPDFError):
            await client.download_pdf("2005.11401")

        with pytest.raises(PDFTooLargeError):
            await client.download_pdf("2005.11402")

        with pytest.raises(ArxivClientError):
            await client.download_pdf("2005.99999")

    async with httpx.AsyncClient(transport=transport) as http_client:
        large_client = ArxivClient(
            client=http_client,
            courtesy_delay_seconds=0.0,
            backoff_base_seconds=0.0,
            max_retries=2,
        )
        downloaded = await large_client.download_pdf("1706.03762")
        assert downloaded == valid_pdf
        assert attempts["/pdf/1706.03762.pdf"] == 2


async def test_pipeline_ingests_idempotently_and_bumps_corpus_version(db_session) -> None:
    pdf_bytes = build_sample_pdf_bytes()
    embedder = DeterministicEmbedder()
    repo = CorpusStateRepository(db_session)
    v0 = await repo.get_corpus_version()

    pipeline = IngestionPipeline(
        session=db_session,
        embedder=embedder,
        chunker=SectionAwareChunker(chunk_size=240, chunk_overlap=40),
    )

    paper = await pipeline.ingest_pdf_bytes(
        pdf_bytes=pdf_bytes,
        arxiv_id="1706.03762",
        title="Attention Is All You Need",
        abstract="Transformer architecture.",
        authors=["Ashish Vaswani"],
        categories=["cs.CL"],
    )
    assert paper.ingestion_status == "indexed"
    assert paper.page_count == 2
    assert paper.content_hash == hashlib.sha256(pdf_bytes).hexdigest()

    v1 = await repo.get_corpus_version()
    assert v1 == v0 + 1

    chunk_count = (
        await db_session.execute(select(func.count(Chunk.id)).where(Chunk.paper_id == paper.id))
    ).scalar_one()
    assert chunk_count >= 3

    calls_after_first = embedder.calls
    same_id_paper = await pipeline.ingest_pdf_bytes(
        pdf_bytes=pdf_bytes,
        arxiv_id="1706.03762",
        title="Attention Is All You Need Duplicate",
    )
    same_hash_paper = await pipeline.ingest_pdf_bytes(
        pdf_bytes=pdf_bytes,
        arxiv_id="1706.99999",
        title="Different ID Same PDF",
    )
    assert same_id_paper.id == paper.id
    assert same_hash_paper.id == paper.id
    assert embedder.calls == calls_after_first
    assert await repo.get_corpus_version() == v1

    total_chunks = (
        await db_session.execute(select(func.count(Chunk.id)).where(Chunk.paper_id == paper.id))
    ).scalar_one()
    assert total_chunks == chunk_count


async def test_pipeline_rolls_back_chunks_on_failure_and_recovers_on_retry(db_session) -> None:
    pdf_bytes = build_sample_pdf_bytes()
    embedder = DeterministicEmbedder(fail_times=1)
    repo = CorpusStateRepository(db_session)
    v0 = await repo.get_corpus_version()

    pipeline = IngestionPipeline(
        session=db_session,
        embedder=embedder,
        chunker=SectionAwareChunker(chunk_size=240, chunk_overlap=40),
    )

    with pytest.raises(RuntimeError, match="embedder unavailable"):
        await pipeline.ingest_pdf_bytes(
            pdf_bytes=pdf_bytes,
            arxiv_id="2005.11401",
            title="RAG Paper",
        )

    failed_paper = (
        await db_session.execute(select(Paper).where(Paper.arxiv_id == "2005.11401"))
    ).scalar_one()
    assert failed_paper.ingestion_status == "failed"
    assert failed_paper.retry_count == 1
    assert failed_paper.error_message is not None
    assert "embedder unavailable" in failed_paper.error_message

    partial_chunks = (
        await db_session.execute(
            select(func.count(Chunk.id)).where(Chunk.paper_id == failed_paper.id)
        )
    ).scalar_one()
    assert partial_chunks == 0
    assert await repo.get_corpus_version() == v0

    recovered = await pipeline.ingest_pdf_bytes(
        pdf_bytes=pdf_bytes,
        arxiv_id="2005.11401",
        title="RAG Paper",
    )
    assert recovered.id == failed_paper.id
    assert recovered.ingestion_status == "indexed"
    assert recovered.retry_count == 1
    assert recovered.error_message is None
    assert await repo.get_corpus_version() == v0 + 1

    recovered_chunks = (
        await db_session.execute(select(func.count(Chunk.id)).where(Chunk.paper_id == recovered.id))
    ).scalar_one()
    assert recovered_chunks >= 3


async def test_pipeline_embeds_before_db_writes_and_guards_missing_arxiv_client(
    db_session,
) -> None:
    pdf_bytes = build_sample_pdf_bytes()
    jobs_before = (await db_session.execute(select(func.count(IngestionJob.id)))).scalar_one()
    unconfigured_pipeline = IngestionPipeline(
        session=db_session,
        embedder=DeterministicEmbedder(),
        arxiv_client=None,
    )
    with pytest.raises(RuntimeError, match="ArxivClient is not configured"):
        await unconfigured_pipeline.ingest_arxiv_ids(["2102.00001"])
    jobs_after = (await db_session.execute(select(func.count(IngestionJob.id)))).scalar_one()
    assert jobs_after == jobs_before

    call_order: list[str] = []
    delegate = DeterministicEmbedder()

    class InspectingEmbedder:
        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            call_order.append("embed_texts")
            return delegate.embed_texts(texts)

    pipeline = IngestionPipeline(
        session=db_session,
        embedder=InspectingEmbedder(),
        chunker=SectionAwareChunker(chunk_size=240, chunk_overlap=40),
    )
    original_prepare = pipeline._prepare_paper_row

    async def tracked_prepare(**kwargs):
        call_order.append("prepare_paper_row")
        return await original_prepare(**kwargs)

    pipeline._prepare_paper_row = tracked_prepare
    await pipeline.ingest_pdf_bytes(
        pdf_bytes=pdf_bytes,
        arxiv_id="2102.00002",
        title="Ordering Check",
    )
    assert call_order == ["embed_texts", "prepare_paper_row"]


async def test_pipeline_rejects_invalid_and_oversized_pdf_before_db_write(db_session) -> None:
    initial_papers = (await db_session.execute(select(func.count(Paper.id)))).scalar_one()
    pipeline = IngestionPipeline(
        session=db_session,
        embedder=DeterministicEmbedder(),
        max_pdf_bytes=64,
    )

    with pytest.raises(InvalidPDFError):
        await pipeline.ingest_pdf_bytes(
            pdf_bytes=b"plain text not pdf",
            arxiv_id="2101.00001",
            title="Bad File",
        )

    with pytest.raises(PDFTooLargeError):
        await pipeline.ingest_pdf_bytes(
            pdf_bytes=b"%PDF-1.7" + b"x" * 128,
            arxiv_id="2101.00002",
            title="Too Large",
        )

    after_papers = (await db_session.execute(select(func.count(Paper.id)))).scalar_one()
    assert after_papers == initial_papers


async def test_pipeline_ingest_arxiv_ids_partial_failure_and_idempotency(db_session) -> None:
    pdf_bytes = build_sample_pdf_bytes()
    download_calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "export.arxiv.org":
            xml = (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<feed xmlns="http://www.w3.org/2005/Atom">'
                "<entry>"
                "<id>http://arxiv.org/abs/1706.03762v1</id>"
                "<published>2017-06-12T17:57:34Z</published>"
                "<title>Good Paper</title>"
                "<summary>Valid abstract.</summary>"
                "<author><name>Author One</name></author>"
                '<category term="cs.CL"/>'
                "</entry>"
                "<entry>"
                "<id>http://arxiv.org/abs/1810.04805v1</id>"
                "<published>2018-10-11T00:00:00Z</published>"
                "<title>Corrupt PDF Paper</title>"
                "<summary>Broken download.</summary>"
                "<author><name>Author Two</name></author>"
                '<category term="cs.CL"/>'
                "</entry>"
                "</feed>"
            )
            return httpx.Response(200, text=xml)
        download_calls.append(request.url.path)
        if request.url.path == "/pdf/1706.03762.pdf":
            return httpx.Response(200, content=pdf_bytes)
        if request.url.path == "/pdf/1810.04805.pdf":
            return httpx.Response(200, content=b"corrupt html payload")
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        arxiv_client = ArxivClient(
            client=http_client,
            courtesy_delay_seconds=0.0,
            backoff_base_seconds=0.0,
            max_retries=1,
        )
        pipeline = IngestionPipeline(
            session=db_session,
            embedder=DeterministicEmbedder(),
            arxiv_client=arxiv_client,
        )
        job = await pipeline.ingest_arxiv_ids(["1706.03762", "1810.04805"])
        repeat_job = await pipeline.ingest_arxiv_ids(["1706.03762"])

    assert job.status == "partial_failure"
    assert job.total_count == 2
    assert job.processed_count == 1
    assert job.failed_count == 1
    assert len(job.error_log) == 1
    assert job.finished_at is not None

    assert repeat_job.status == "completed"
    assert repeat_job.processed_count == 1
    assert repeat_job.failed_count == 0
    assert download_calls.count("/pdf/1706.03762.pdf") == 1

    failed = (
        await db_session.execute(select(Paper).where(Paper.arxiv_id == "1810.04805"))
    ).scalar_one()
    assert failed.ingestion_status == "failed"
    assert failed.retry_count == 1

    stored_job = (
        await db_session.execute(select(IngestionJob).where(IngestionJob.id == job.id))
    ).scalar_one()
    assert stored_job.status == "partial_failure"


async def test_papers_api_upload_validation_pagination_and_jobs(db_session) -> None:
    pdf_bytes = build_sample_pdf_bytes()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "export.arxiv.org":
            xml = build_atom_feed("2005.11401", "RAG", "Retrieval augmented generation.")
            return httpx.Response(200, text=xml)
        if request.url.path == "/pdf/2005.11401.pdf":
            return httpx.Response(200, content=pdf_bytes)
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        arxiv_client = ArxivClient(
            client=http_client,
            courtesy_delay_seconds=0.0,
            backoff_base_seconds=0.0,
            max_retries=1,
        )
        pipeline = IngestionPipeline(
            session=db_session,
            embedder=DeterministicEmbedder(),
            arxiv_client=arxiv_client,
        )

        app = FastAPI()
        app.include_router(papers_router)

        async def override_db():
            yield db_session

        def override_pipeline():
            return pipeline

        app.dependency_overrides[get_db_session] = override_db
        app.dependency_overrides[get_ingestion_pipeline] = override_pipeline

        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as api_client:
            initial_papers = (
                await db_session.execute(select(func.count(Paper.id)))
            ).scalar_one()

            bad_upload = await api_client.post(
                "/api/v1/papers/ingest/upload",
                files={"file": ("broken.pdf", b"not-a-pdf", "application/pdf")},
                data={"arxiv_id": "2301.00001", "title": "Broken"},
            )
            assert bad_upload.status_code == 422

            bad_id_upload = await api_client.post(
                "/api/v1/papers/ingest/upload",
                files={"file": ("valid.pdf", pdf_bytes, "application/pdf")},
                data={"arxiv_id": "../../etc/passwd", "title": "Bad ID"},
            )
            assert bad_id_upload.status_code == 422

            oversized_upload = await api_client.post(
                "/api/v1/papers/ingest/upload",
                files={
                    "file": (
                        "huge.pdf",
                        b"%PDF-1.7" + b"0" * (MAX_PDF_BYTES + 1),
                        "application/pdf",
                    )
                },
                data={"arxiv_id": "2301.00002", "title": "Huge"},
            )
            assert oversized_upload.status_code == 413

            papers_after_rejects = (
                await db_session.execute(select(func.count(Paper.id)))
            ).scalar_one()
            assert papers_after_rejects == initial_papers

            good_upload = await api_client.post(
                "/api/v1/papers/ingest/upload",
                files={"file": ("attention.pdf", pdf_bytes, "application/pdf")},
                data={"arxiv_id": "1706.03762", "title": "Attention Is All You Need"},
            )
            assert good_upload.status_code == 200
            uploaded = good_upload.json()
            assert uploaded["arxiv_id"] == "1706.03762"
            assert uploaded["ingestion_status"] == "indexed"
            assert uploaded["chunk_count"] >= 2

            listing = await api_client.get("/api/v1/papers/?page=1&page_size=10&status=indexed")
            assert listing.status_code == 200
            list_body = listing.json()
            assert list_body["total"] == 1
            assert list_body["page"] == 1
            assert list_body["page_size"] == 10
            assert list_body["corpus_version"] >= 1
            assert list_body["items"][0]["arxiv_id"] == "1706.03762"

            detail = await api_client.get("/api/v1/papers/1706.03762")
            assert detail.status_code == 200
            detail_body = detail.json()
            assert detail_body["chunk_count"] == len(detail_body["chunks"])
            assert detail_body["chunks"][0]["passage_id"].startswith("1706.03762:p")

            missing_paper = await api_client.get("/api/v1/papers/9999.99999")
            assert missing_paper.status_code == 404

            arxiv_resp = await api_client.post(
                "/api/v1/papers/ingest/arxiv",
                json={"arxiv_ids": ["2005.11401"]},
            )
            assert arxiv_resp.status_code == 200
            job_body = arxiv_resp.json()
            assert job_body["status"] == "completed"
            assert job_body["processed_count"] == 1

            job_get = await api_client.get(f"/api/v1/papers/jobs/{job_body['id']}")
            assert job_get.status_code == 200
            assert job_get.json()["id"] == job_body["id"]

            missing_job = await api_client.get(f"/api/v1/papers/jobs/{uuid.uuid4()}")
            assert missing_job.status_code == 404
