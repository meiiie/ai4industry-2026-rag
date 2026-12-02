"""Hybrid DocumentParserRouter (adapted from Wiii `document_parser_router.py`).

Routes:
- Native text formats (.md, .txt, .csv, .json) -> NativeTextParserAdapter (instant).
- PDF & image formats (.pdf, .png, .jpg...):
  1. `llamaindex/OCRia-1` (4B Qwen3.5 VLM Q8_0 via local llama-server/vLLM) when
     `ocria_vlm_base_url` is configured and reachable (34/34 = 100%, 0 Vietnamese
     typos, structured tables + Mermaid diagrams; Phase-0 preprocessing outside 7B cap).
  2. `LiteParse + OCRia-nano-1` (8.1M CPU) automatic fallback if VLM server is off.
  3. `PyMuPDF` final fallback for born-digital PDFs.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

from indrag.ingestion.fallback_parser import NativeTextParserAdapter, PyMuPDFParserAdapter
from indrag.ingestion.liteparse_adapter import LiteParseOcriaAdapter
from indrag.ingestion.ocria_vlm_adapter import OcriaVlmAdapter
from indrag.ingestion.parser_port import DocumentParserPort
from indrag.schemas import ParsedDocument

logger = logging.getLogger(__name__)

ParserMode = Literal["auto", "ocria_vlm", "liteparse", "pymupdf"]


class DocumentParserRouter(DocumentParserPort):
    """Selects the best offline document parser for each file format."""

    def __init__(
        self,
        mode: ParserMode = "auto",
        ocr_backend: str = "ocria-nano",
        dpi: int = 200,
        num_workers: int = 4,
        *,
        ocria_vlm_base_url: str = "",
        ocria_vlm_model: str = "llamaindex/OCRia-1-Q8_0",
        ocria_vlm_concurrency: int = 4,
        ocria_vlm_timeout_sec: float = 300.0,
        ocria_vlm_max_tokens: int = 3072,
        ocria_vlm_force_all_pages: bool = False,
        offline_only: bool = True,
    ):
        self.mode = mode
        self._native = NativeTextParserAdapter()
        self._liteparse = LiteParseOcriaAdapter(
            ocr_backend=ocr_backend,
            dpi=dpi,
            num_workers=num_workers,
        )
        self._pymupdf = PyMuPDFParserAdapter()
        self._ocria_vlm: OcriaVlmAdapter | None = (
            OcriaVlmAdapter(
                base_url=ocria_vlm_base_url,
                model=ocria_vlm_model,
                dpi=dpi,
                concurrency=ocria_vlm_concurrency,
                timeout_sec=ocria_vlm_timeout_sec,
                max_tokens=ocria_vlm_max_tokens,
                force_all_pages=ocria_vlm_force_all_pages,
                fallback_liteparse=self._liteparse,
                offline_only=offline_only,
            )
            if ocria_vlm_base_url and ocria_vlm_base_url.strip()
            else None
        )

    @property
    def name(self) -> str:
        return f"router({self.mode})"

    @property
    def is_available(self) -> bool:
        return True

    def supported_formats(self) -> set[str]:
        fmts = (
            self._native.supported_formats()
            | self._liteparse.supported_formats()
            | self._pymupdf.supported_formats()
        )
        if self._ocria_vlm is not None:
            fmts |= self._ocria_vlm.supported_formats()
        return fmts

    async def parse(self, file_path: Path, options: dict | None = None) -> ParsedDocument:
        path = Path(file_path)
        ext = path.suffix.lower()

        if ext in self._native.supported_formats():
            return await self._native.parse(path, options)

        if self.mode == "pymupdf" and ext in self._pymupdf.supported_formats():
            return await self._pymupdf.parse(path, options)

        # Primary GPU OCR path: llamaindex/OCRia-1 (Q8_0 / BF16) when explicitly selected or reachable in auto mode
        if self._ocria_vlm is not None and ext in self._ocria_vlm.supported_formats():
            if self.mode == "ocria_vlm":
                return await self._ocria_vlm.parse(path, options)
            if self.mode == "auto":
                if await self._ocria_vlm.healthcheck():
                    try:
                        parsed = await self._ocria_vlm.parse(path, options)
                        if parsed.markdown.strip():
                            return parsed
                        logger.warning("OCRia-1 VLM returned empty text for %s; falling back to LiteParse", path.name)
                    except Exception as exc:
                        logger.warning("OCRia-1 VLM failed on %s (%s); falling back to LiteParse", path.name, exc)
                else:
                    logger.info(
                        "OCRia-1 VLM server (%s) not reachable; falling back to LiteParse for %s",
                        self._ocria_vlm.base_url,
                        path.name,
                    )
        elif self.mode == "ocria_vlm":
            raise RuntimeError(
                "parser_backend='ocria_vlm' requires INDRAG_OCRIA_VLM_BASE_URL (e.g. http://ocria-vlm:8095/v1)"
            )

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
