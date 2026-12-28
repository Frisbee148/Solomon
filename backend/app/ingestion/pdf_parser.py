import re
from dataclasses import dataclass
from statistics import median

import pymupdf

PDF_MAGIC_BYTES = b"%PDF-"
MAX_PDF_BYTES = 50 * 1024 * 1024

KNOWN_SECTION_PATTERN = re.compile(
    r"^(?:"
    r"abstract|introduction|background|related work|methodology|methods?|approach|"
    r"architecture|model|experiments?|experimental setup|evaluation|results?|"
    r"discussion|limitations|conclusions?|acknowledg(?:e)?ments?|references|appendix"
    r")$",
    re.IGNORECASE,
)
NUMBERED_SECTION_PATTERN = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+)[A-Z][A-Za-z0-9 ,:\-/()]{1,100}$"
)
APPENDIX_SECTION_PATTERN = re.compile(
    r"^appendix\s+[A-Z](?:[:.\s].{0,80})?$",
    re.IGNORECASE,
)


class InvalidPDFError(ValueError):
    pass


class PDFTooLargeError(ValueError):
    pass


@dataclass(frozen=True)
class ParsedSection:
    title: str
    text: str
    char_start: int
    char_end: int


@dataclass(frozen=True)
class ParsedPage:
    page_number: int
    sections: list[ParsedSection]


@dataclass(frozen=True)
class _LineEntry:
    text: str
    font_size: float
    is_bold: bool
    block_index: int


def validate_pdf_header(pdf_bytes: bytes) -> None:
    if not pdf_bytes or not pdf_bytes.startswith(PDF_MAGIC_BYTES):
        raise InvalidPDFError("Invalid PDF: missing %PDF- magic header")


class PDFParser:
    def __init__(self, default_section_title: str = "Document") -> None:
        self._default_section_title = default_section_title

    def parse_bytes(self, pdf_bytes: bytes) -> list[ParsedPage]:
        validate_pdf_header(pdf_bytes)
        try:
            with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
                if document.needs_pass:
                    raise InvalidPDFError("Invalid PDF: document is encrypted")
                if document.page_count == 0:
                    raise InvalidPDFError("Invalid PDF: document contains no pages")
                raw_pages = [self._extract_page_lines(page) for page in document]
        except InvalidPDFError:
            raise
        except (RuntimeError, ValueError, pymupdf.FileDataError) as exc:
            raise InvalidPDFError(f"Failed to parse PDF bytes: {exc}") from exc

        font_sizes = [
            line.font_size
            for page_lines in raw_pages
            for line in page_lines
            if line.font_size > 0
        ]
        body_font_size = float(median(font_sizes)) if font_sizes else 10.0

        parsed_pages: list[ParsedPage] = []
        current_title = self._default_section_title
        for page_index, page_lines in enumerate(raw_pages, start=1):
            sections, current_title = self._build_page_sections(
                page_lines=page_lines,
                body_font_size=body_font_size,
                starting_title=current_title,
            )
            parsed_pages.append(ParsedPage(page_number=page_index, sections=sections))
        return parsed_pages

    def _extract_page_lines(self, page: pymupdf.Page) -> list[_LineEntry]:
        text_dict = page.get_text("dict")
        entries: list[_LineEntry] = []
        for block_index, block in enumerate(text_dict.get("blocks", [])):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                parts: list[str] = []
                max_size = 0.0
                bold_chars = 0
                total_chars = 0
                for span in line.get("spans", []):
                    span_text = span.get("text", "")
                    if not span_text:
                        continue
                    parts.append(span_text)
                    if not span_text.strip():
                        continue
                    size = float(span.get("size", 0.0))
                    if size > max_size:
                        max_size = size
                    char_count = len(span_text.strip())
                    total_chars += char_count
                    font_name = str(span.get("font", "")).lower()
                    flags = int(span.get("flags", 0))
                    if (flags & 16) or "bold" in font_name:
                        bold_chars += char_count
                normalized = " ".join("".join(parts).split())
                if not normalized:
                    continue
                is_bold = total_chars > 0 and bold_chars >= total_chars * 0.6
                entries.append(
                    _LineEntry(
                        text=normalized,
                        font_size=max_size,
                        is_bold=is_bold,
                        block_index=block_index,
                    )
                )
        return entries

    def _is_heading(self, line: _LineEntry, body_font_size: float) -> bool:
        text = line.text.strip()
        if len(text) < 2 or len(text) > 120:
            return False
        if not any(ch.isalpha() for ch in text):
            return False
        if text[-1] in {",", ";", "?"}:
            return False

        cleaned = text.rstrip(":").strip()
        if KNOWN_SECTION_PATTERN.match(cleaned):
            return True

        word_count = len(cleaned.split())
        if NUMBERED_SECTION_PATTERN.match(cleaned) and word_count <= 14:
            return True
        if APPENDIX_SECTION_PATTERN.match(cleaned) and word_count <= 14:
            return True

        if text.endswith("."):
            return False
        if line.font_size >= body_font_size * 1.15 and word_count <= 12:
            return True
        if line.is_bold and line.font_size >= body_font_size * 1.05 and word_count <= 10:
            return True
        return False

    def _build_page_sections(
        self,
        page_lines: list[_LineEntry],
        body_font_size: float,
        starting_title: str,
    ) -> tuple[list[ParsedSection], str]:
        sections: list[ParsedSection] = []
        current_title = starting_title
        paragraphs: list[str] = []
        active_block_lines: list[str] = []
        active_block_index: int | None = None
        cursor = 0

        def flush_block() -> None:
            nonlocal active_block_lines, active_block_index
            if active_block_lines:
                paragraphs.append(" ".join(active_block_lines))
                active_block_lines = []
                active_block_index = None

        def flush_section() -> None:
            nonlocal cursor, paragraphs
            flush_block()
            body = "\n\n".join(paragraph for paragraph in paragraphs if paragraph)
            paragraphs = []
            if not body:
                return
            char_start = cursor
            char_end = char_start + len(body)
            sections.append(
                ParsedSection(
                    title=current_title,
                    text=body,
                    char_start=char_start,
                    char_end=char_end,
                )
            )
            cursor = char_end + 2

        for entry in page_lines:
            if self._is_heading(entry, body_font_size):
                flush_section()
                current_title = entry.text.rstrip(":").strip()
                continue
            if active_block_index is not None and entry.block_index != active_block_index:
                flush_block()
            active_block_index = entry.block_index
            active_block_lines.append(entry.text)

        flush_section()
        return sections, current_title
