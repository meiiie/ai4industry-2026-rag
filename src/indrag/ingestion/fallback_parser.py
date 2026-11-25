"""Local Fallback Document Parsers: PyMuPDF (PDF) and Native Text/Markdown/JSON/CSV.

Zero cloud dependencies, zero MinIO upload gate.
"""

from __future__ import annotations

import asyncio
import csv
import json
import re
import time
from pathlib import Path

from indrag.ingestion.liteparse_adapter import _build_section_map, _extract_title, _make_doc_id
from indrag.ingestion.page_triage import IndustrialPageTriage
from indrag.ingestion.parser_port import DocumentParserPort
from indrag.schemas import ParsedDocument, ParsedPage


class PyMuPDFParserAdapter(DocumentParserPort):
    """Fast local PDF parser via PyMuPDF (fitz) with industrial page triage."""

    def __init__(self) -> None:
        self._triage = IndustrialPageTriage()
        self._available: bool | None = None

    @property
    def name(self) -> str:
        return "pymupdf"

    @property
    def is_available(self) -> bool:
        if self._available is None:
            try:
                import fitz  # noqa: F401

                self._available = True
            except Exception:
                self._available = False
        return self._available

    def supported_formats(self) -> set[str]:
        return {".pdf"}

    def _parse_sync(self, file_path: Path) -> ParsedDocument:
        import fitz

        t0 = time.perf_counter()
        pages: list[ParsedPage] = []
        with fitz.open(str(file_path)) as doc:
            for idx, page in enumerate(doc, start=1):
                text = page.get_text("text").strip()
                img_count = len(page.get_images())
                triage = self._triage.analyze_text(text, page_number=idx, image_count=img_count)
                pages.append(
                    ParsedPage(
                        page_number=idx,
                        markdown=text,
                        has_tables=triage.has_tables,
                        has_figures=triage.has_images or triage.has_diagrams,
                        used_ocr=False,
                        parser_name=self.name,
                    )
                )

        combined_md = "\n\n".join(
            f"<!-- page:{p.page_number} -->\n{p.markdown}" for p in pages if p.markdown
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ParsedDocument(
            doc_id=_make_doc_id(file_path),
            source_path=str(file_path.resolve()),
            title=_extract_title(combined_md, file_path.stem),
            markdown=combined_md,
            page_count=len(pages),
            pages=pages,
            section_map=_build_section_map(pages),
            parser_used=self.name,
            parse_time_ms=round(elapsed_ms, 2),
        )

    async def parse(self, file_path: Path, options: dict | None = None) -> ParsedDocument:
        return await asyncio.to_thread(self._parse_sync, file_path)


class NativeTextParserAdapter(DocumentParserPort):
    """Zero-overhead parser for Markdown, plain text, CSV, and JSON technical docs."""

    SUPPORTED = {".md", ".markdown", ".txt", ".rst", ".csv", ".json", ".jsonl"}

    @property
    def name(self) -> str:
        return "native_text"

    @property
    def is_available(self) -> bool:
        return True

    def supported_formats(self) -> set[str]:
        return set(self.SUPPORTED)

    def _parse_sync(self, file_path: Path) -> ParsedDocument:
        t0 = time.perf_counter()
        ext = file_path.suffix.lower()
        raw = file_path.read_text(encoding="utf-8", errors="replace")

        if ext == ".csv":
            md = _csv_to_markdown(raw)
        elif ext == ".json":
            try:
                obj = json.loads(raw)
                md = f"```json\n{json.dumps(obj, ensure_ascii=False, indent=2)}\n```"
            except json.JSONDecodeError:
                md = raw
        else:
            md = raw

        # Support explicit page breaks (<!-- page:N --> or form feed)
        raw_pages = re.split(r"\f|<!--\s*page:\s*\d+\s*-->", md)
        pages = [
            ParsedPage(
                page_number=idx,
                markdown=segment.strip(),
                has_tables=("|" in segment and "---" in segment),
                used_ocr=False,
                parser_name=self.name,
            )
            for idx, segment in enumerate(raw_pages, start=1)
            if segment.strip()
        ]
        if not pages:
            pages = [ParsedPage(page_number=1, markdown=md.strip(), parser_name=self.name)]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ParsedDocument(
            doc_id=_make_doc_id(file_path),
            source_path=str(file_path.resolve()),
            title=_extract_title(md, file_path.stem),
            markdown=md,
            page_count=len(pages),
            pages=pages,
            section_map=_build_section_map(pages),
            parser_used=self.name,
            parse_time_ms=round(elapsed_ms, 2),
        )

    async def parse(self, file_path: Path, options: dict | None = None) -> ParsedDocument:
        return await asyncio.to_thread(self._parse_sync, file_path)


def _csv_to_markdown(raw: str) -> str:
    rows = list(csv.reader(raw.splitlines()))
    if not rows:
        return ""
    header = rows[0]
    lines = [
        "| " + " | ".join(c.strip() for c in header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for row in rows[1:]:
        padded = row + [""] * max(0, len(header) - len(row))
        lines.append("| " + " | ".join(c.strip() for c in padded[: len(header)]) + " |")
    return "\n".join(lines)
