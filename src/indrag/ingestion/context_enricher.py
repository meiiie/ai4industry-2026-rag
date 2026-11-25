"""Offline Industrial Contextual Chunk Enricher (Anthropic Contextual Retrieval).

Adapted from Wiii `app/engine/context_enricher.py` (MIT License) with:
1. All maritime prompts removed -> industrial equipment, protocol, and error-code framing.
2. Two clean offline modes:
   - `heuristic` (default, 0 ms LLM overhead, deterministic): prepends structured
     document/section/page/technical-code header to every chunk.
   - `llm` (offline index-time enrichment via local <=7B model): uses local LLM
     once during indexing so query-time latency stays 0 ms.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Literal

from indrag.schemas import Chunk

if TYPE_CHECKING:
    from indrag.llm.client import LocalLLMClient

logger = logging.getLogger(__name__)

INDUSTRIAL_CONTEXT_PROMPT = """Bạn đang hỗ trợ hệ thống RAG kỹ thuật công nghiệp tạo ngữ cảnh ngắn cho một đoạn tài liệu.

<document>
Tài liệu: {doc_title}
Mục: {heading}
Trang: {page_number}
Mã kỹ thuật phát hiện: {codes}
</document>

<chunk>
{chunk_content}
</chunk>

Viết ĐÚNG 1-2 câu ngắn (30-55 từ tiếng Việt) nêu rõ:
1. Đoạn này thuộc tài liệu/thiết bị/giao thức nào (mạng, phần cứng/OS, PLC/SCADA, hay an toàn công nghiệp).
2. Triệu chứng, mã lỗi hoặc quy trình chẩn đoán/khắc phục chính trong đoạn này.

Chỉ trả về đoạn ngữ cảnh ngắn, không tiêu đề, không gạch đầu dòng."""


class IndustrialContextEnricher:
    """Prepends offline contextual metadata to chunks before BM25 + Dense indexing."""

    def __init__(
        self,
        mode: Literal["heuristic", "llm", "none"] = "heuristic",
        llm_client: LocalLLMClient | None = None,
        concurrency: int = 4,
    ):
        self.mode = mode
        self.llm_client = llm_client
        self.concurrency = max(1, concurrency)

    def build_heuristic_prefix(self, chunk: Chunk) -> str:
        parts = [f"Tài liệu: {chunk.doc_title}"]
        if chunk.heading and chunk.heading != chunk.doc_title:
            parts.append(f"Mục: {chunk.heading}")
        parts.append(f"Trang: {chunk.page_number}")
        if chunk.content_type != "text":
            parts.append(f"Loại: {chunk.content_type}")
        if chunk.technical_codes:
            parts.append("Mã/Giao thức: " + ", ".join(chunk.technical_codes[:10]))
        return "[Ngữ cảnh: " + " | ".join(parts) + "]"

    async def enrich_chunks(self, chunks: list[Chunk]) -> list[Chunk]:
        if self.mode == "none" or not chunks:
            for c in chunks:
                c.contextual_content = c.content
            return chunks

        if self.mode == "heuristic" or self.llm_client is None:
            for c in chunks:
                prefix = self.build_heuristic_prefix(c)
                c.contextual_prefix = prefix
                c.contextual_content = f"{prefix}\n{c.content}"
            return chunks

        # Offline local LLM enrichment (runs once at index time, 0 query-time cost)
        sem = asyncio.Semaphore(self.concurrency)

        async def _enrich_one(chunk: Chunk) -> None:
            h_prefix = self.build_heuristic_prefix(chunk)
            async with sem:
                try:
                    prompt = INDUSTRIAL_CONTEXT_PROMPT.format(
                        doc_title=chunk.doc_title,
                        heading=chunk.heading or chunk.doc_title,
                        page_number=chunk.page_number,
                        codes=", ".join(chunk.technical_codes[:8]) or "không có",
                        chunk_content=chunk.content[:1400],
                    )
                    resp = await self.llm_client.chat(
                        messages=[{"role": "user", "content": prompt}],
                        max_tokens=96,
                        temperature=0.0,
                    )
                    summary = resp.text.strip().replace("\n", " ")
                    prefix = f"{h_prefix} {summary}" if summary else h_prefix
                except Exception as exc:
                    logger.warning("LLM context enrich failed for %s: %s", chunk.chunk_id, exc)
                    prefix = h_prefix
            chunk.contextual_prefix = prefix
            chunk.contextual_content = f"{prefix}\n{chunk.content}"

        await asyncio.gather(*(_enrich_one(c) for c in chunks))
        return chunks
