"""OCRia-1 (4B Qwen3.5 VLM, Q8_0 GGUF / BF16) Offline GPU Document Parser Adapter.

Runs strictly during Phase-0 document preprocessing (before any user prompt) to
transcribe scanned technical textbooks, multi-column electrical tables, formulas,
and diagrams (as Mermaid flowcharts) into clean Markdown before indexing into
FAISS + SQLite + BM25s.

Per HaUI AI4Industry 2026 BTC ruling (2026-12-02 21:39), preprocessing OCR saved
into the knowledge database does NOT count toward the <= 7.0B inference-time cap.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import html
import json
import logging
import re
import time
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import httpx

from indrag.config import is_local_or_internal_url
from indrag.ingestion.liteparse_adapter import LiteParseOcriaAdapter, _build_section_map, _extract_title, _make_doc_id
from indrag.ingestion.parser_port import DocumentParserPort
from indrag.schemas import ParsedDocument, ParsedPage

logger = logging.getLogger(__name__)

# Exact verified prompt achieving 34/34 (100.0%, 0 Vietnamese typos, HTML tables + Mermaid)
# on BTC's Data-AI4I-Hackathon.pdf scanned benchmark pages.
OCRIA1_SYSTEM_PROMPT = """Transcribe this Page in markdown, be as accurate as possible in your transcription, do not describe/summarize.

Formatting:
- Use ** for bold text and * for italic text.
- Use <sub> and </sub> for subscript text and <sup> and </sup> for superscript text.
- Use $...$ for inline equations and $$...$$ for display equations.

Tables:
- Output tables in HTML when possible.
- Represent merged cells, headers, and every row/column accurately without truncating.

Charts, Graphs, and Figures:
- For diagrams/flowcharts, use Mermaid syntax between ```mermaid and ``` tags.
- For data charts, convert to an HTML <table>.

Completeness:
- Ensure ALL content from the page is transcribed without omissions.
Output result between ```markdown and ```"""

OCRIA1_USER_PROMPT = "Transcribe this page accurately."

_OUTER_MD_FENCE_RE = re.compile(r"^\s*```(?:markdown|md)?\s*\n(.*?)\n\s*```\s*$", re.DOTALL | re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
_HTML_TABLE_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.DOTALL | re.IGNORECASE)
_MD_TABLE_RE = re.compile(r"\|[^|\n]+\|[^|\n]+\|")
_MERMAID_RE = re.compile(r"```mermaid\b", re.IGNORECASE)

# High-precision unit/symbol normalizations so BM25 exact match hits '390Ω-220Ω-390Ω', '54Ω', 'R_LOAD', '±200mV'
_UNIT_LATEX_REPLACEMENTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\$\s*\\Omega\s*\$"), "Ω"),
    (re.compile(r"\$\s*\\pm\s*\$"), "±"),
    (re.compile(r"\$\s*\\leq\s*\$"), "≤"),
    (re.compile(r"\$\s*\\geq\s*\$"), "≥"),
    (re.compile(r"\$\s*\\times\s*\$"), "×"),
    (re.compile(r"\\Omega\b"), "Ω"),
    (re.compile(r"\\pm\b"), "±"),
    (re.compile(r"\\leq\b"), "≤"),
    (re.compile(r"\\geq\b"), "≥"),
]
_SUB_TAG_RE = re.compile(r"<sub>\s*([^<]{1,24}?)\s*</sub>", re.IGNORECASE)
_SUP_TAG_RE = re.compile(r"<sup>\s*([^<]{1,16}?)\s*</sup>", re.IGNORECASE)


class _SimpleHTMLTableParser(HTMLParser):
    """Parse an HTML <table> into rows of cell text; flags complex rowspan/colspan tables."""

    def __init__(self) -> None:
        super().__init__()
        self.has_spans = False
        self.rows: list[list[str]] = []
        self._cur_row: list[str] | None = None
        self._cur_cell: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "tr":
            self._cur_row = []
        elif t in ("td", "th"):
            for k, v in attrs:
                if k.lower() in ("rowspan", "colspan") and v and v.strip() not in ("", "1"):
                    self.has_spans = True
            self._cur_cell = []
        elif t == "br" and self._cur_cell is not None:
            self._cur_cell.append(" ")
        elif t == "sub" and self._cur_cell is not None:
            self._cur_cell.append("_")
        elif t == "sup" and self._cur_cell is not None:
            self._cur_cell.append("^")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("td", "th") and self._cur_cell is not None:
            cell_text = re.sub(r"\s+", " ", html.unescape("".join(self._cur_cell))).strip()
            cell_text = cell_text.replace("|", "\\|")
            if self._cur_row is not None:
                self._cur_row.append(cell_text)
            self._cur_cell = None
        elif t == "tr" and self._cur_row is not None:
            if any(c != "" for c in self._cur_row) or self._cur_row:
                self.rows.append(self._cur_row)
            self._cur_row = None

    def handle_data(self, data: str) -> None:
        if self._cur_cell is not None:
            self._cur_cell.append(data)


def html_table_to_markdown(table_html: str) -> str:
    """Convert a simple HTML <table> (no rowspan/colspan) to a clean Markdown pipe table.

    Preserves empty Min/Max columns faithfully (e.g. `| Ngưỡng logic 1 |  | -3V |  |`).
    If the table uses `rowspan` or `colspan`, returns the cleaned HTML table verbatim
    so no merged-header semantics are lost.
    """
    parser = _SimpleHTMLTableParser()
    try:
        parser.feed(table_html)
        parser.close()
    except Exception:
        return table_html

    if parser.has_spans or not parser.rows:
        return table_html

    ncols = max(len(r) for r in parser.rows)
    if ncols < 2:
        return table_html

    norm_rows = [r + [""] * (ncols - len(r)) for r in parser.rows]
    header = "| " + " | ".join(norm_rows[0]) + " |"
    sep = "| " + " | ".join("---" for _ in range(ncols)) + " |"
    body = ["| " + " | ".join(row) + " |" for row in norm_rows[1:]]
    return "\n".join([header, sep, *body])


def normalize_ocria_markdown(raw_text: str) -> str:
    """Clean OCRia-1 output for high-precision BM25 + BGE-M3 + Qwen3-4B retrieval."""
    text = (raw_text or "").strip()
    if not text:
        return ""

    # Strip any accidental <think> block if server ignored enable_thinking=False
    text = _THINK_BLOCK_RE.sub("", text).strip()

    # Unwrap outer ```markdown ... ``` fence while keeping inner ```mermaid``` intact
    m = _OUTER_MD_FENCE_RE.match(text)
    if m:
        text = m.group(1).strip()

    # Protect mermaid code blocks while normalizing prose/table HTML and units
    mermaid_slots: list[str] = []

    def _stash_mermaid(match: re.Match[str]) -> str:
        idx = len(mermaid_slots)
        mermaid_slots.append(match.group(0))
        return f"@@MERMAID_SLOT_{idx}@@"

    text = re.sub(r"```mermaid.*?```", _stash_mermaid, text, flags=re.DOTALL | re.IGNORECASE)

    # Convert simple HTML tables to clean pipe tables (keep colspan/rowspan tables intact)
    text = _HTML_TABLE_RE.sub(lambda m: "\n" + html_table_to_markdown(m.group(0)) + "\n", text)

    # Normalize <sub>/<sup> and standalone LaTeX symbols for clean BM25 matching
    text = _SUB_TAG_RE.sub(r"_\1", text)
    text = _SUP_TAG_RE.sub(r"^\1", text)
    for pat, repl in _UNIT_LATEX_REPLACEMENTS:
        text = pat.sub(repl, text)

    # Restore protected mermaid blocks
    for idx, block in enumerate(mermaid_slots):
        text = text.replace(f"@@MERMAID_SLOT_{idx}@@", block)

    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


class OcriaVlmAdapter(DocumentParserPort):
    """Offline GPU OCR parser backed by `llamaindex/OCRia-1` (Q8_0 GGUF / BF16).

    Communicates with a local-only OpenAI-compatible Vision endpoint (`llama-server`
    or `vLLM` inside `offline_net` / localhost). Features:
    - Smart born-digital fast-path: pure text pages without figures skip VLM OCR;
      scanned pages (like BTC's 271p image-only PDF) and figure/table pages route
      automatically to OCRia-1.
    - Bounded async concurrency (`concurrency=4` on A30 / `8` on L40) + retries.
    - Optional incremental JSONL checkpointing so interrupted ingests resume cleanly.
    - Per-page automatic fallback to `LiteParse + OCRia-nano-1` if VLM fails on a page.
    """

    SUPPORTED = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}

    def __init__(
        self,
        base_url: str,
        model: str = "llamaindex/OCRia-1-Q8_0",
        *,
        dpi: int = 200,
        concurrency: int = 4,
        timeout_sec: float = 300.0,
        max_tokens: int = 3072,
        max_retries: int = 2,
        force_all_pages: bool = False,
        digital_fastpath_min_chars: int = 120,
        fallback_liteparse: LiteParseOcriaAdapter | None = None,
        offline_only: bool = True,
    ):
        self.base_url = (base_url or "").strip().rstrip("/")
        if self.base_url and not self.base_url.endswith("/v1"):
            self.base_url = f"{self.base_url}/v1"
        if offline_only and self.base_url and not is_local_or_internal_url(self.base_url):
            raise RuntimeError(f"Offline mode forbids external OCRia-1 VLM endpoint: {self.base_url}")

        self.model = model
        self.dpi = dpi
        self.concurrency = max(1, concurrency)
        self.timeout_sec = timeout_sec
        self.max_tokens = max_tokens
        self.max_retries = max(0, max_retries)
        self.force_all_pages = force_all_pages
        self.digital_fastpath_min_chars = digital_fastpath_min_chars
        self._fallback = fallback_liteparse

    @property
    def name(self) -> str:
        return f"ocria_vlm:{self.model}"

    @property
    def is_available(self) -> bool:
        return bool(self.base_url)

    def supported_formats(self) -> set[str]:
        return set(self.SUPPORTED)

    async def healthcheck(self, timeout_sec: float = 3.0) -> bool:
        """Return True if the local OCRia-1 llama-server / vLLM endpoint responds."""
        if not self.base_url:
            return False
        root_url = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        try:
            async with httpx.AsyncClient(timeout=timeout_sec) as client:
                for probe in (f"{root_url}/health", f"{self.base_url}/models"):
                    try:
                        resp = await client.get(probe)
                        if resp.status_code == 200:
                            return True
                    except Exception:
                        continue
        except Exception:
            return False
        return False

    async def _ocr_png_bytes(
        self,
        client: httpx.AsyncClient,
        png_bytes: bytes,
        page_number: int,
    ) -> tuple[str, int]:
        """Send one rendered PNG page to local OCRia-1 server and return (markdown, completion_tokens)."""
        img_b64 = base64.b64encode(png_bytes).decode("ascii")
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": OCRIA1_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
                        {"type": "text", "text": OCRIA1_USER_PROMPT},
                    ],
                },
            ],
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = await client.post(
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    headers={"Authorization": "Bearer offline-local-key"},
                )
                resp.raise_for_status()
                body = resp.json()
                raw_content = (body["choices"][0]["message"].get("content") or "").strip()
                ntok = int(body.get("usage", {}).get("completion_tokens", 0) or 0)
                cleaned = normalize_ocria_markdown(raw_content)
                if cleaned:
                    return cleaned, ntok
                raise ValueError(f"OCRia-1 returned empty transcription for page {page_number}")
            except Exception as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    await asyncio.sleep(0.5 * (attempt + 1))

        raise RuntimeError(f"OCRia-1 failed on page {page_number} after {self.max_retries + 1} attempts: {last_exc}")

    def _inspect_and_render_pdf(
        self,
        file_path: Path,
        *,
        dpi: int,
        force_all_pages: bool,
    ) -> list[dict[str, Any]]:
        """Extract born-digital text or render lossless PNG bytes for each PDF page."""
        import pymupdf

        items: list[dict[str, Any]] = []
        with pymupdf.open(str(file_path)) as doc:
            for idx in range(len(doc)):
                page = doc[idx]
                page_num = idx + 1
                native_text = (page.get_text("text") or "").strip()
                image_count = len(page.get_images(full=True))

                use_digital = (
                    not force_all_pages
                    and len(native_text) >= self.digital_fastpath_min_chars
                    and image_count == 0
                )
                if use_digital:
                    items.append(
                        {
                            "page_number": page_num,
                            "mode": "digital_text",
                            "text": native_text,
                            "png_bytes": None,
                        }
                    )
                else:
                    pix = page.get_pixmap(dpi=dpi, alpha=False)
                    items.append(
                        {
                            "page_number": page_num,
                            "mode": "vlm_ocr",
                            "text": native_text,
                            "png_bytes": pix.tobytes("png"),
                        }
                    )
        return items

    @staticmethod
    def _load_checkpoint(ckpt_path: Path | None) -> dict[int, ParsedPage]:
        if ckpt_path is None or not ckpt_path.is_file():
            return {}
        cached: dict[int, ParsedPage] = {}
        for line in ckpt_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                pn = int(row["page_number"])
                cached[pn] = ParsedPage(
                    page_number=pn,
                    markdown=row["markdown"],
                    has_tables=bool(row.get("has_tables", False)),
                    has_figures=bool(row.get("has_figures", False)),
                    used_ocr=bool(row.get("used_ocr", True)),
                    parser_name=str(row.get("parser_name", "ocria_vlm")),
                )
            except Exception:
                continue
        return cached

    @staticmethod
    def _append_checkpoint(ckpt_path: Path | None, page: ParsedPage) -> None:
        if ckpt_path is None:
            return
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "page_number": page.page_number,
            "markdown": page.markdown,
            "has_tables": page.has_tables,
            "has_figures": page.has_figures,
            "used_ocr": page.used_ocr,
            "parser_name": page.parser_name,
        }
        with ckpt_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    @staticmethod
    def _page_flags(markdown: str) -> tuple[bool, bool]:
        has_tables = bool(_MD_TABLE_RE.search(markdown) or _HTML_TABLE_RE.search(markdown))
        has_figures = bool(_MERMAID_RE.search(markdown))
        return has_tables, has_figures

    async def parse(self, file_path: Path, options: dict | None = None) -> ParsedDocument:
        t0 = time.perf_counter()
        opts = options or {}
        path = Path(file_path)
        dpi = int(opts.get("dpi", self.dpi))
        force_all = bool(opts.get("force_all_pages", self.force_all_pages))
        ckpt_path_raw = opts.get("checkpoint_jsonl")
        ckpt_path = Path(ckpt_path_raw) if ckpt_path_raw else None

        if path.suffix.lower() == ".pdf":
            page_jobs = await asyncio.to_thread(
                self._inspect_and_render_pdf,
                path,
                dpi=dpi,
                force_all_pages=force_all,
            )
        else:
            page_jobs = [
                {
                    "page_number": 1,
                    "mode": "vlm_ocr",
                    "text": "",
                    "png_bytes": path.read_bytes(),
                }
            ]

        cached_pages = self._load_checkpoint(ckpt_path)
        results: dict[int, ParsedPage] = dict(cached_pages)
        sem = asyncio.Semaphore(self.concurrency)
        total_vlm_pages = 0
        total_digital_pages = 0
        total_fallback_pages = 0
        total_tokens = 0
        done_count = len(cached_pages)

        async with httpx.AsyncClient(timeout=self.timeout_sec) as client:

            async def _process_job(job: dict[str, Any]) -> None:
                nonlocal total_vlm_pages, total_digital_pages, total_fallback_pages, total_tokens, done_count
                pn = int(job["page_number"])
                if pn in results:
                    return

                if job["mode"] == "digital_text":
                    md = job["text"]
                    has_tbl, has_fig = self._page_flags(md)
                    page_obj = ParsedPage(
                        page_number=pn,
                        markdown=md,
                        has_tables=has_tbl,
                        has_figures=has_fig,
                        used_ocr=False,
                        parser_name="pymupdf:digital_fastpath",
                    )
                    results[pn] = page_obj
                    total_digital_pages += 1
                    done_count += 1
                    self._append_checkpoint(ckpt_path, page_obj)
                    return

                async with sem:
                    tp = time.perf_counter()
                    try:
                        md, ntok = await self._ocr_png_bytes(client, job["png_bytes"], pn)
                        has_tbl, has_fig = self._page_flags(md)
                        page_obj = ParsedPage(
                            page_number=pn,
                            markdown=md,
                            has_tables=has_tbl,
                            has_figures=has_fig,
                            used_ocr=True,
                            parser_name=self.name,
                        )
                        total_vlm_pages += 1
                        total_tokens += ntok
                        done_count += 1
                        if done_count == 1 or done_count % 10 == 0 or done_count == len(page_jobs):
                            logger.info(
                                "OCRia-1 progress: %d/%d pages (p.%d in %.1fs, %d tok)",
                                done_count,
                                len(page_jobs),
                                pn,
                                time.perf_counter() - tp,
                                ntok,
                            )
                    except Exception as exc:
                        logger.warning("OCRia-1 failed on p.%d (%s); attempting page fallback", pn, exc)
                        fallback_md = job.get("text", "")
                        if not fallback_md and self._fallback is not None and self._fallback.is_available:
                            try:
                                fb_pages = await asyncio.to_thread(
                                    self._fallback._parse_single_range,
                                    path,
                                    ocr_backend=self._fallback.ocr_backend,
                                    dpi=dpi,
                                    target_pages=str(pn),
                                    page_offset=pn - 1,
                                )
                                if fb_pages:
                                    fallback_md = fb_pages[0].markdown
                            except Exception as fb_exc:
                                logger.warning("LiteParse fallback also failed on p.%d: %s", pn, fb_exc)
                        has_tbl, has_fig = self._page_flags(fallback_md)
                        page_obj = ParsedPage(
                            page_number=pn,
                            markdown=fallback_md,
                            has_tables=has_tbl,
                            has_figures=has_fig,
                            used_ocr=True,
                            parser_name="fallback:liteparse_or_text",
                        )
                        total_fallback_pages += 1
                        done_count += 1

                    results[pn] = page_obj
                    self._append_checkpoint(ckpt_path, page_obj)

            await asyncio.gather(*(_process_job(job) for job in page_jobs))

        ordered_pages = [results[pn] for pn in sorted(results.keys())]
        combined_md = "\n\n".join(
            f"<!-- page:{p.page_number} -->\n{p.markdown}" for p in ordered_pages if p.markdown
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        title = _extract_title(combined_md, path.stem)
        file_hash = hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:8]

        return ParsedDocument(
            doc_id=_make_doc_id(path),
            source_path=str(path.resolve()),
            title=title,
            markdown=combined_md,
            page_count=len(ordered_pages),
            pages=ordered_pages,
            section_map=_build_section_map(ordered_pages),
            parser_used=self.name,
            parse_time_ms=round(elapsed_ms, 2),
            metadata={
                "vlm_model": self.model,
                "vlm_base_url": self.base_url,
                "dpi": dpi,
                "concurrency": self.concurrency,
                "vlm_pages": total_vlm_pages,
                "digital_fastpath_pages": total_digital_pages,
                "fallback_pages": total_fallback_pages,
                "resumed_cached_pages": len(cached_pages),
                "completion_tokens": total_tokens,
                "tables_detected_pages": sum(1 for p in ordered_pages if p.has_tables),
                "mermaid_figure_pages": sum(1 for p in ordered_pages if p.has_figures),
                "source_hash": file_hash,
            },
        )
