"""LiteParse + OCRia-nano-1 (8.1M CPU) Document Parser Adapter.

Uses LlamaIndex LiteParse (Apache-2.0) with the local CPU-only OCRia-nano-1
ONNX model stack (8.1M params, ~426ms/page, native table & layout reconstruction,
791-char Latin recognizer covering Vietnamese diacritics).
Zero GPU VRAM consumption — runs safely alongside a <=7B LLM on 4GB+ GPUs.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import time
from pathlib import Path
from typing import Any

from indrag.ingestion.parser_port import DocumentParserPort
from indrag.schemas import ParsedDocument, ParsedPage

logger = logging.getLogger(__name__)

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)
_TABLE_RE = re.compile(r"\|[^|\n]+\|[^|\n]+\|")
_OHM_OCR_FIX_RE = re.compile(r"(\d+)\s*Ω2\b")


def _clean_ocr_artifacts(text: str) -> str:
    """Fix systematic high-precision OCR artifacts on scanned technical PDFs (e.g. '120Ω2' -> '120Ω')."""
    if not text:
        return ""
    return _OHM_OCR_FIX_RE.sub(r"\1Ω", text)


def _make_doc_id(file_path: Path) -> str:
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", file_path.stem).strip("_")[:48]
    digest = hashlib.sha1(str(file_path.resolve()).encode("utf-8")).hexdigest()[:8]
    return f"{stem}_{digest}" if stem else digest


def _build_section_map(pages: list[ParsedPage]) -> dict[str, list[int]]:
    section_map: dict[str, list[int]] = {}
    for page in pages:
        for m in _HEADING_RE.finditer(page.markdown):
            heading = m.group(2).strip()
            if heading:
                section_map.setdefault(heading, [])
                if page.page_number not in section_map[heading]:
                    section_map[heading].append(page.page_number)
    return section_map


class LiteParseOcriaAdapter(DocumentParserPort):
    """Document parser backed by LiteParse + OCRia-nano-1 on CPU."""

    SUPPORTED = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}

    def __init__(
        self,
        ocr_backend: str = "ocria-nano",
        dpi: int = 200,
        num_workers: int = 2,
        page_batch_size: int = 25,
    ):
        self.ocr_backend = ocr_backend
        self.dpi = dpi
        self.num_workers = max(1, min(num_workers, 4))
        self.page_batch_size = max(5, page_batch_size)
        self._available: bool | None = None

    @property
    def name(self) -> str:
        return f"liteparse:{self.ocr_backend}"

    @property
    def is_available(self) -> bool:
        if self._available is None:
            try:
                import liteparse  # noqa: F401

                self._available = True
            except Exception:
                self._available = False
        return self._available

    def supported_formats(self) -> set[str]:
        return set(self.SUPPORTED)

    @staticmethod
    def _get_pdf_page_count(file_path: Path) -> int | None:
        if file_path.suffix.lower() != ".pdf":
            return None
        try:
            import pymupdf

            with pymupdf.open(str(file_path)) as doc:
                return len(doc)
        except Exception:
            return None

    def _parse_single_range(
        self,
        file_path: Path,
        *,
        ocr_backend: str,
        dpi: int,
        target_pages: str | None = None,
        page_offset: int = 0,
    ) -> list[ParsedPage]:
        from liteparse import LiteParse

        ocr_enabled = ocr_backend != "none"
        init_kwargs: dict[str, Any] = {
            "output_format": "markdown",
            "ocr_enabled": ocr_enabled,
            "dpi": float(dpi),
            "extract_blocks": True,
            "include_complexity": True,
            "num_workers": self.num_workers,
            "quiet": True,
        }
        if ocr_enabled and ocr_backend:
            init_kwargs["ocr_backend"] = ocr_backend
        if target_pages:
            init_kwargs["target_pages"] = target_pages

        parser = LiteParse(**init_kwargs)
        result = parser.parse(file_path)

        pages: list[ParsedPage] = []
        raw_pages = getattr(result, "pages", None)
        full_text = getattr(result, "text", None) or getattr(result, "markdown", None) or ""

        if raw_pages:
            for idx, rp in enumerate(raw_pages, start=1):
                page_num = (
                    getattr(rp, "page_num", None)
                    or getattr(rp, "page_number", None)
                    or getattr(rp, "page", None)
                    or (page_offset + idx)
                )
                page_md = _clean_ocr_artifacts(
                    (
                        getattr(rp, "markdown", None)
                        or getattr(rp, "text", None)
                        or ""
                    ).strip()
                )
                blocks = getattr(rp, "blocks", None) or []
                has_tables = bool(_TABLE_RE.search(page_md)) or any(
                    (b.get("kind") == "table" if isinstance(b, dict) else getattr(b, "kind", "") == "table")
                    for b in blocks
                )
                has_figures = any(
                    (b.get("kind") == "figure" if isinstance(b, dict) else getattr(b, "kind", "") == "figure")
                    for b in blocks
                )
                pages.append(
                    ParsedPage(
                        page_number=int(page_num),
                        markdown=page_md,
                        has_tables=has_tables,
                        has_figures=has_figures,
                        used_ocr=ocr_enabled,
                        parser_name=self.name,
                        blocks=[b if isinstance(b, dict) else {} for b in blocks[:50]],
                    )
                )

        if not pages and full_text.strip():
            chunks = [p.strip() for p in full_text.split("\f") if p.strip()] or [full_text.strip()]
            for idx, page_md in enumerate(chunks, start=1):
                pages.append(
                    ParsedPage(
                        page_number=page_offset + idx,
                        markdown=page_md,
                        has_tables=bool(_TABLE_RE.search(page_md)),
                        used_ocr=ocr_enabled,
                        parser_name=self.name,
                    )
                )
        return pages

    def _parse_sync(self, file_path: Path, options: dict[str, Any]) -> ParsedDocument:
        t0 = time.perf_counter()
        ocr_backend = options.get("ocr_backend", self.ocr_backend)
        dpi = int(options.get("dpi", self.dpi))
        batch_size = int(options.get("page_batch_size", self.page_batch_size))
        total_pdf_pages = self._get_pdf_page_count(file_path)

        pages: list[ParsedPage] = []
        if total_pdf_pages is not None and total_pdf_pages > batch_size:
            # Stream large PDFs in bounded page ranges to avoid Rust/ONNX OOM on 16GB hosts
            for start in range(1, total_pdf_pages + 1, batch_size):
                end = min(total_pdf_pages, start + batch_size - 1)
                tb = time.perf_counter()
                batch_pages = self._parse_single_range(
                    file_path,
                    ocr_backend=ocr_backend,
                    dpi=dpi,
                    target_pages=f"{start}-{end}",
                    page_offset=start - 1,
                )
                pages.extend(batch_pages)
                batch_chars = sum(len(p.markdown) for p in batch_pages)
                logger.info(
                    "LiteParse batch %d-%d/%d finished in %.1fs (%d pages, %d chars)",
                    start,
                    end,
                    total_pdf_pages,
                    time.perf_counter() - tb,
                    len(batch_pages),
                    batch_chars,
                )
        else:
            pages = self._parse_single_range(
                file_path,
                ocr_backend=ocr_backend,
                dpi=dpi,
            )

        combined_md = "\n\n".join(
            f"<!-- page:{p.page_number} -->\n{p.markdown}" for p in pages if p.markdown
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        title = _extract_title(combined_md, file_path.stem)

        return ParsedDocument(
            doc_id=_make_doc_id(file_path),
            source_path=str(file_path.resolve()),
            title=title,
            markdown=combined_md,
            page_count=len(pages),
            pages=pages,
            section_map=_build_section_map(pages),
            parser_used=self.name,
            parse_time_ms=round(elapsed_ms, 2),
            metadata={
                "ocr_backend": ocr_backend,
                "dpi": dpi,
                "page_batch_size": batch_size,
                "tables_detected_pages": sum(1 for p in pages if p.has_tables),
            },
        )

    async def parse(self, file_path: Path, options: dict | None = None) -> ParsedDocument:
        return await asyncio.to_thread(self._parse_sync, file_path, options or {})


def _extract_title(markdown: str, fallback: str) -> str:
    m = _HEADING_RE.search(markdown or "")
    if m:
        return m.group(2).strip()[:160]
    return fallback.replace("_", " ").replace("-", " ").strip()
