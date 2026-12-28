import asyncio
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime

import httpx

from app.ingestion.pdf_parser import (
    MAX_PDF_BYTES,
    PDFTooLargeError,
    validate_pdf_header,
)

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ARXIV_PDF_URL_TEMPLATE = "https://arxiv.org/pdf/{arxiv_id}.pdf"
DEFAULT_USER_AGENT = "SolomonRAG/0.1 (research intelligence platform)"
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
ARXIV_ID_PATTERN = re.compile(
    r"^(?:\d{4}\.\d{4,5}|[a-zA-Z\-]+(?:\.[A-Z]{2})?/\d{7})$"
)
ARXIV_URL_PREFIX_PATTERN = re.compile(r"^https?://(?:export\.)?arxiv\.org/(?:abs|pdf)/")
VERSION_SUFFIX_PATTERN = re.compile(r"v\d+$", re.IGNORECASE)


class ArxivClientError(RuntimeError):
    pass


@dataclass(frozen=True)
class ArxivPaperMeta:
    arxiv_id: str
    title: str
    abstract: str
    authors: list[str]
    categories: list[str]
    published_at: datetime | None
    pdf_url: str


def normalize_arxiv_id(raw_id: str) -> str:
    value = raw_id.strip()
    if value.lower().startswith("arxiv:"):
        value = value[6:].strip()
    value = ARXIV_URL_PREFIX_PATTERN.sub("", value)
    if value.lower().endswith(".pdf"):
        value = value[:-4]
    value = value.strip().rstrip("/")
    value = VERSION_SUFFIX_PATTERN.sub("", value)
    if not ARXIV_ID_PATTERN.match(value):
        raise ValueError(f"Invalid arXiv identifier: {raw_id}")
    return value


def _collapse_whitespace(value: str | None) -> str:
    if not value:
        return ""
    return " ".join(value.split())


def _parse_published_at(value: str | None) -> datetime | None:
    if not value or not value.strip():
        return None
    try:
        return datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None


class ArxivClient:
    def __init__(
        self,
        client: httpx.AsyncClient | None = None,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        backoff_base_seconds: float = 0.5,
        courtesy_delay_seconds: float = 3.0,
        max_pdf_bytes: int = MAX_PDF_BYTES,
    ) -> None:
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            timeout=timeout_seconds,
            headers={"User-Agent": DEFAULT_USER_AGENT},
            follow_redirects=True,
        )
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._backoff_base_seconds = backoff_base_seconds
        self._courtesy_delay_seconds = courtesy_delay_seconds
        self._max_pdf_bytes = max_pdf_bytes
        self._last_request_at: float | None = None

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def fetch_metadata(self, arxiv_ids: list[str]) -> list[ArxivPaperMeta]:
        unique_ids = list(dict.fromkeys(normalize_arxiv_id(item) for item in arxiv_ids))
        if not unique_ids:
            return []
        response = await self._request_with_retry(
            ARXIV_API_URL,
            params={"id_list": ",".join(unique_ids), "max_results": len(unique_ids)},
        )
        return self._parse_atom_feed(response.text)

    async def download_pdf(self, arxiv_id: str) -> bytes:
        normalized = normalize_arxiv_id(arxiv_id)
        url = ARXIV_PDF_URL_TEMPLATE.format(arxiv_id=normalized)
        response = await self._request_with_retry(url, check_content_length=True)
        pdf_bytes = response.content
        if len(pdf_bytes) > self._max_pdf_bytes:
            raise PDFTooLargeError(
                f"Downloaded PDF for {normalized} exceeds {self._max_pdf_bytes} bytes"
            )
        validate_pdf_header(pdf_bytes)
        return pdf_bytes

    async def _respect_courtesy_delay(self) -> None:
        if self._courtesy_delay_seconds > 0 and self._last_request_at is not None:
            elapsed = time.monotonic() - self._last_request_at
            remaining = self._courtesy_delay_seconds - elapsed
            if remaining > 0:
                await asyncio.sleep(remaining)
        self._last_request_at = time.monotonic()

    async def _request_with_retry(
        self,
        url: str,
        params: dict[str, str | int] | None = None,
        check_content_length: bool = False,
    ) -> httpx.Response:
        last_error: Exception | None = None
        for attempt in range(self._max_retries + 1):
            await self._respect_courtesy_delay()
            try:
                response = await self._client.get(
                    url,
                    params=params,
                    timeout=self._timeout_seconds,
                    follow_redirects=True,
                )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = exc
                if attempt < self._max_retries:
                    await self._sleep_backoff(attempt)
                    continue
                raise ArxivClientError(f"Request to {url} failed: {exc}") from exc

            if response.status_code in RETRYABLE_STATUS_CODES:
                last_error = ArxivClientError(
                    f"Transient HTTP {response.status_code} from {url}"
                )
                if attempt < self._max_retries:
                    await self._sleep_backoff(attempt)
                    continue
                raise last_error

            if response.status_code >= 400:
                raise ArxivClientError(f"HTTP {response.status_code} from {url}")

            if check_content_length:
                header_value = response.headers.get("content-length")
                if header_value and header_value.isdigit():
                    if int(header_value) > self._max_pdf_bytes:
                        raise PDFTooLargeError(
                            f"PDF content-length exceeds {self._max_pdf_bytes} bytes"
                        )
            return response

        raise ArxivClientError(f"Request to {url} exhausted retries: {last_error}")

    async def _sleep_backoff(self, attempt: int) -> None:
        delay = self._backoff_base_seconds * (2**attempt)
        if delay > 0:
            await asyncio.sleep(delay)

    def _parse_atom_feed(self, xml_payload: str) -> list[ArxivPaperMeta]:
        try:
            root = ET.fromstring(xml_payload)
        except ET.ParseError as exc:
            raise ArxivClientError(f"Malformed arXiv Atom XML: {exc}") from exc

        papers: list[ArxivPaperMeta] = []
        for entry in root.findall("atom:entry", ATOM_NS):
            title = _collapse_whitespace(
                entry.findtext("atom:title", default="", namespaces=ATOM_NS)
            )
            if title.lower() == "error":
                continue
            raw_id = entry.findtext("atom:id", default="", namespaces=ATOM_NS)
            if not raw_id:
                continue
            try:
                arxiv_id = normalize_arxiv_id(raw_id)
            except ValueError:
                continue
            abstract = _collapse_whitespace(
                entry.findtext("atom:summary", default="", namespaces=ATOM_NS)
            )
            authors = [
                _collapse_whitespace(author.findtext("atom:name", default="", namespaces=ATOM_NS))
                for author in entry.findall("atom:author", ATOM_NS)
            ]
            authors = [name for name in authors if name]
            categories = [
                str(category.attrib.get("term", "")).strip()
                for category in entry.findall("atom:category", ATOM_NS)
                if str(category.attrib.get("term", "")).strip()
            ]
            published_at = _parse_published_at(
                entry.findtext("atom:published", default=None, namespaces=ATOM_NS)
            )
            pdf_url = ARXIV_PDF_URL_TEMPLATE.format(arxiv_id=arxiv_id)
            for link in entry.findall("atom:link", ATOM_NS):
                if link.attrib.get("title") == "pdf" and link.attrib.get("href"):
                    pdf_url = link.attrib["href"]
                    break
            papers.append(
                ArxivPaperMeta(
                    arxiv_id=arxiv_id,
                    title=title,
                    abstract=abstract,
                    authors=authors,
                    categories=categories,
                    published_at=published_at,
                    pdf_url=pdf_url,
                )
            )
        return papers
