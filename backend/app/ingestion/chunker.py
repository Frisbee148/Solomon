from dataclasses import dataclass
from typing import Any

from app.ingestion.pdf_parser import ParsedPage

DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", "? ", "! ", "; ", " ")
KEEP_PREFIX_SEPARATORS: frozenset[str] = frozenset({". ", "? ", "! ", "; "})


@dataclass(frozen=True)
class ChunkDraft:
    passage_id: str
    chunk_index: int
    page_number: int
    section_title: str
    char_start: int
    char_end: int
    text: str
    token_count: int
    chunk_metadata: dict[str, Any]


class SectionAwareChunker:
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 64) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap must be non-negative")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_pages(self, arxiv_id: str, pages: list[ParsedPage]) -> list[ChunkDraft]:
        drafts: list[ChunkDraft] = []
        chunk_index = 0
        for page in pages:
            for section in page.sections:
                spans = self._chunk_text_spans(section.text)
                for rel_start, rel_end in spans:
                    text = section.text[rel_start:rel_end]
                    if not text.strip():
                        continue
                    char_start = section.char_start + rel_start
                    char_end = section.char_start + rel_end
                    passage_id = f"{arxiv_id}:p{page.page_number}:c{chunk_index}"
                    drafts.append(
                        ChunkDraft(
                            passage_id=passage_id,
                            chunk_index=chunk_index,
                            page_number=page.page_number,
                            section_title=section.title,
                            char_start=char_start,
                            char_end=char_end,
                            text=text,
                            token_count=max(1, len(text.split())),
                            chunk_metadata={
                                "arxiv_id": arxiv_id,
                                "chunk_size": self.chunk_size,
                                "chunk_overlap": self.chunk_overlap,
                            },
                        )
                    )
                    chunk_index += 1
        return drafts

    def _chunk_text_spans(self, text: str) -> list[tuple[int, int]]:
        trimmed = self._trim_span(text, 0, len(text))
        if trimmed is None:
            return []
        start, end = trimmed
        if end - start <= self.chunk_size:
            return [(start, end)]
        atoms = self._atomic_spans(text, start, end, DEFAULT_SEPARATORS)
        return self._pack_spans(text, atoms)

    def _trim_span(self, text: str, start: int, end: int) -> tuple[int, int] | None:
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if start >= end:
            return None
        return (start, end)

    def _atomic_spans(
        self,
        text: str,
        start: int,
        end: int,
        separators: tuple[str, ...],
    ) -> list[tuple[int, int]]:
        trimmed = self._trim_span(text, start, end)
        if trimmed is None:
            return []
        start, end = trimmed
        if end - start <= self.chunk_size:
            return [(start, end)]
        if not separators:
            return self._hard_slice(text, start, end)

        separator = separators[0]
        remaining = separators[1:]
        keep_prefix = separator in KEEP_PREFIX_SEPARATORS

        parts: list[tuple[int, int]] = []
        cursor = start
        while cursor < end:
            pos = text.find(separator, cursor, end)
            if pos == -1:
                parts.append((cursor, end))
                break
            part_end = pos + (1 if keep_prefix else 0)
            parts.append((cursor, part_end))
            cursor = pos + len(separator)

        if len(parts) == 1:
            return self._atomic_spans(text, start, end, remaining)

        atoms: list[tuple[int, int]] = []
        for part_start, part_end in parts:
            atoms.extend(self._atomic_spans(text, part_start, part_end, remaining))
        return atoms

    def _hard_slice(self, text: str, start: int, end: int) -> list[tuple[int, int]]:
        step = self.chunk_size - self.chunk_overlap
        spans: list[tuple[int, int]] = []
        cursor = start
        while cursor < end:
            slice_end = min(end, cursor + self.chunk_size)
            trimmed = self._trim_span(text, cursor, slice_end)
            if trimmed is not None:
                spans.append(trimmed)
            if slice_end >= end:
                break
            cursor += step
        return spans

    def _pack_spans(self, text: str, atoms: list[tuple[int, int]]) -> list[tuple[int, int]]:
        packed: list[tuple[int, int]] = []
        idx = 0
        count = len(atoms)
        while idx < count:
            window_start = atoms[idx][0]
            end_idx = idx
            while (
                end_idx + 1 < count
                and atoms[end_idx + 1][1] - window_start <= self.chunk_size
            ):
                end_idx += 1
            window_end = atoms[end_idx][1]
            trimmed = self._trim_span(text, window_start, window_end)
            if trimmed is not None:
                packed.append(trimmed)
            if end_idx + 1 >= count:
                break
            next_idx = end_idx + 1
            candidate = end_idx
            while candidate > idx:
                candidate_start = atoms[candidate][0]
                if window_end - candidate_start >= self.chunk_overlap:
                    if atoms[end_idx + 1][1] - candidate_start <= self.chunk_size:
                        next_idx = candidate
                    break
                if atoms[end_idx + 1][1] - candidate_start <= self.chunk_size:
                    next_idx = candidate
                candidate -= 1
            idx = max(idx + 1, next_idx)
        return packed
