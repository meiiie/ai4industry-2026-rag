"""Typed data contracts for the Offline Industrial RAG-MCQ Engine."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

ChoiceLetter = Literal["A", "B", "C", "D"]


class ParsedPage(BaseModel):
    """Single parsed document page with layout/OCR provenance."""

    page_number: int
    markdown: str
    has_tables: bool = False
    has_figures: bool = False
    used_ocr: bool = False
    parser_name: str = "liteparse"
    blocks: list[dict[str, Any]] = Field(default_factory=list)


class ParsedDocument(BaseModel):
    """Structured document output from any DocumentParserPort implementation.

    Adapted from Wiii `app/ports/document_parser.py` (MIT License) with
    explicit per-page provenance and LiteParse/OCRia-nano-1 block metadata.
    """

    doc_id: str
    source_path: str
    title: str
    markdown: str
    page_count: int
    pages: list[ParsedPage] = Field(default_factory=list)
    section_map: dict[str, list[int]] = Field(default_factory=dict)
    parser_used: str = "liteparse"
    parse_time_ms: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class ParentChunk(BaseModel):
    """Larger parent context window preserved for parent-document expansion."""

    parent_id: str
    doc_id: str
    doc_title: str
    page_start: int
    page_end: int
    heading: str = ""
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    """Retrievable child chunk with fixed overlap, table preservation, and offline context."""

    chunk_id: str
    parent_id: str
    doc_id: str
    doc_title: str
    chunk_index: int
    page_number: int = 1
    heading: str = ""
    content_type: Literal["text", "table", "code", "heading", "diagram_reference", "error_table"] = "text"
    content: str
    contextual_prefix: str = ""
    contextual_content: str = ""
    technical_codes: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def searchable_text(self) -> str:
        return self.contextual_content or self.content


class RetrievedChunk(BaseModel):
    """A retrieved chunk with transparent multi-stage scores for audit & jury demo."""

    chunk_id: str
    parent_id: str
    doc_id: str
    doc_title: str
    page_number: int
    heading: str = ""
    content_type: str = "text"
    content: str
    parent_content: str = ""
    contextual_prefix: str = ""
    bm25_score: float = 0.0
    dense_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0
    final_score: float = 0.0
    matched_codes: list[str] = Field(default_factory=list)


class MCQQuestion(BaseModel):
    """Competition multiple-choice question (A/B/C/D), with optional diagram images."""

    id: str
    question: str
    options: dict[ChoiceLetter, str]
    answer: ChoiceLetter | None = None
    category: str = "general"
    source_doc: str | None = None
    image_paths: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class MCQPrediction(BaseModel):
    """Full structured prediction with confidence, routing path, latency, and evidence."""

    id: str
    predicted_answer: ChoiceLetter
    choice_probs: dict[ChoiceLetter, float] = Field(default_factory=dict)
    confidence_margin: float = 0.0
    retrieval_confidence: float = 0.0
    route_taken: Literal["fast_logprob", "fast_direct", "deep_cot", "d1_multimodal", "fallback"] = "fast_direct"
    reasoning: str = ""
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    retrieval_ms: float = 0.0
    llm_ms: float = 0.0
    total_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str | None = None
