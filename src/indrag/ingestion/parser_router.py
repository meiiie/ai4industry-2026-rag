"""Hybrid DocumentParserRouter (adapted from Wiii `document_parser_router.py`).

Routes:
- Native text formats (.md, .txt, .csv, .json) -> NativeTextParserAdapter (instant).
- PDF & image formats (.pdf, .png, .jpg...) -> LiteParse + OCRia-nano-1 (primary,
  CPU-only, table/layout aware) with automatic PyMuPDF fallback if unavailable or
  if text extraction fails.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

from indrag.ingestion.fallback_parser import NativeTextParserAdapter, PyMuPDFParserAdapter
from indrag.ingestion.liteparse_adapter import LiteParseOcriaAdapter
from indrag.ingestion.parser_port import DocumentParserPort
from indrag.schemas import ParsedDocument

logger = logging.getLogger(__name__)

ParserMode = Literal["auto", "liteparse", "pymupdf"]


class DocumentParserRouter(DocumentParserPort):
    """Selects the best offline document parser for each file format."""

    def __init__(
        self,
        mode: ParserMode = "auto",
        ocr_backend: str = "ocria-nano",
        dpi: int = 200,
        num_workers: int = 4,
    ):
        self.mode = mode
        self._native = NativeTextParserAdapter()
        self._liteparse = LiteParseOcriaAdapter(
            ocr_backend=ocr_backend,
            dpi=dpi,
            num_workers=num_workers,
        )
        self._pymupdf = PyMuPDFParserAdapter()

    @property
    def name(self) -> str:
        return f"router({self.mode})"

    @property
    def is_available(self) -> bool:
        return True

    def supported_formats(self) -> set[str]:
        return (
            self._native.supported_formats()
            | self._liteparse.supported_formats()
            | self._pymupdf.supported_formats()
        )

    async def parse(self, file_path: Path, options: dict | None = None) -> ParsedDocument:
        path = Path(file_path)
        ext = path.suffix.lower()

        if ext in self._native.supported_formats():
            return await self._native.parse(path, options)

        if self.mode == "pymupdf" and ext in self._pymupdf.supported_formats():
            return await self._pymupdf.parse(path, options)

        if ext in self._liteparse.supported_formats() and self._liteparse.is_available:
            try:
                parsed = await self._liteparse.parse(path, options)
                if parsed.markdown.strip():
                    return parsed
                logger.warning("LiteParse returned empty text for %s; falling back to PyMuPDF", path.name)
            except Exception as exc:
                logger.warning("LiteParse failed on %s (%s); falling back to PyMuPDF", path.name, exc)

        if ext in self._pymupdf.supported_formats() and self._pymupdf.is_available:
            return await self._pymupdf.parse(path, options)

        raise RuntimeError(f"No offline parser available for extension '{ext}' ({path.name})")
