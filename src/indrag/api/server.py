"""FastAPI Competition Inference API & Live Duel Operator Console."""

from __future__ import annotations

import base64
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pymupdf
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field

from harness.compliance_audit import run_compliance_audit
from indrag.config import Settings
from indrag.pipeline import IndustrialRAGPipeline
from indrag.schemas import MCQPrediction, MCQQuestion
from indrag.solver.live_qa_solver import LiveQARequest, LiveQAResponse

app = FastAPI(
    title="AI4Industry 2026 — Offline Live Duel RAG Console (<=7B)",
    version="0.2.0",
)

_pipeline: IndustrialRAGPipeline | None = None
_DASHBOARD_PATH = Path(__file__).parent / "dashboard.html"


def get_pipeline() -> IndustrialRAGPipeline:
    global _pipeline
    if _pipeline is None:
        cfg = Settings()
        _pipeline = IndustrialRAGPipeline(cfg)
        try:
            _pipeline.load_index()
        except FileNotFoundError:
            pass
    return _pipeline


class BatchSolveRequest(BaseModel):
    questions: list[MCQQuestion]
    adaptive_deep: bool = True
    retrieval_mode: str = "hybrid"


class SearchRequest(BaseModel):
    query: str
    top_k: int = Field(default=6, ge=1, le=20)
    mode: str = "hybrid"


class IngestRequest(BaseModel):
    kb_dir: str


class UploadPdfRequest(BaseModel):
    filename: str = Field(..., min_length=1)
    content_base64: str = Field(..., min_length=1)


def _resolve_pdf_for_doc(pipe: IndustrialRAGPipeline, doc_id: str) -> Path | None:
    """Resolve the original PDF path for `doc_id` to render exact scanned page previews."""
    direct = pipe.store.get_doc_source_path(doc_id)
    if direct is not None and direct.suffix.lower() == ".pdf":
        return direct
    # Fallback search under data/raw_pdfs and data/kb_* matching doc_id prefix
    prefix = re.sub(r"_[0-9a-f]{8}$", "", doc_id).lower()
    for base in (pipe.settings.data_dir / "raw_pdfs", pipe.settings.data_dir):
        if not base.exists():
            continue
        for cand in sorted(base.rglob("*.pdf")):
            norm_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", cand.stem).strip("_").lower()
            if norm_stem == prefix or prefix in norm_stem or norm_stem in prefix:
                return cand
    return None


@app.get("/", response_class=HTMLResponse)
async def dashboard() -> str:
    return _DASHBOARD_PATH.read_text(encoding="utf-8")


@app.get("/health")
async def health() -> dict[str, Any]:
    pipe = get_pipeline()
    audit = run_compliance_audit(Path.cwd(), settings=pipe.settings)
    cap_detail = next((c.detail for c in audit.checks if "param_cap" in c.name), "")
    return {
        "status": "ok",
        "offline_only": pipe.settings.offline_only,
        "index_loaded": pipe.store.is_loaded,
        "llm_backend": pipe.settings.llm_backend,
        "llm_model": pipe.settings.llm_model,
        "llm_declared_params_b": pipe.settings.llm_declared_params_b,
        "inference_budget_detail": cap_detail,
        "compliance_passed": audit.passed,
        "parser_backend": pipe.parser.name,
        "embedding_backend": pipe.settings.embedding_backend,
        "embedding_model": pipe.settings.embedding_model,
        "reranker_backend": pipe.settings.reranker_backend,
        "reranker_model": pipe.settings.reranker_model,
    }


@app.get("/api/v1/compliance-audit")
async def compliance_audit() -> dict[str, Any]:
    pipe = get_pipeline()
    report = run_compliance_audit(Path.cwd(), settings=pipe.settings)
    return asdict(report)


@app.post("/api/v1/ingest")
async def ingest(req: IngestRequest) -> dict[str, Any]:
    pipe = get_pipeline()
    kb_path = Path(req.kb_dir)
    if not kb_path.exists():
        raise HTTPException(status_code=404, detail=f"Directory not found: {kb_path}")
    stats = await pipe.ingest_directory(kb_path)
    pipe.load_index()
    return asdict(stats)


@app.post("/api/v1/upload-ingest")
async def upload_and_ingest(req: UploadPdfRequest) -> dict[str, Any]:
    """One-click live document upload + ingest for sealed PDFs handed out on competition day."""
    pipe = get_pipeline()
    safe_name = Path(req.filename).name
    if not safe_name.lower().endswith((".pdf", ".md", ".txt")):
        raise HTTPException(status_code=400, detail="Only .pdf, .md, .txt files are supported")
    live_dir = pipe.settings.data_dir / "raw_pdfs" / "live_match"
    live_dir.mkdir(parents=True, exist_ok=True)
    # Clear old match files so sealed match index contains strictly the drawn BTC document
    for old in live_dir.iterdir():
        if old.is_file():
            old.unlink()
    target = live_dir / safe_name
    try:
        raw_bytes = base64.b64decode(req.content_base64)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 payload: {exc}") from exc
    target.write_bytes(raw_bytes)
    stats = await pipe.ingest_directory(live_dir)
    pipe.load_index()
    return {"filename": safe_name, "bytes": len(raw_bytes), "stats": asdict(stats)}


@app.post("/api/v1/search")
async def search(req: SearchRequest) -> dict[str, Any]:
    pipe = get_pipeline()
    if not pipe.store.is_loaded:
        raise HTTPException(status_code=400, detail="Index not loaded. Run ingest first.")
    out = pipe.retriever.search_text(req.query, top_k=req.top_k, mode=req.mode)  # type: ignore[arg-type]
    return {
        "retrieval_ms": out.retrieval_ms,
        "query_codes": out.query_codes,
        "reranker_used": out.reranker_used,
        "chunks": [c.model_dump() for c in out.chunks],
    }


@app.post("/api/v1/ask", response_model=LiveQAResponse)
async def ask_live(req: LiveQARequest) -> LiveQAResponse:
    """Live Duel Free-Form Concise QA endpoint (supports freeform, MCQ, multi-select, T/F, PoT math)."""
    pipe = get_pipeline()
    if not pipe.store.is_loaded:
        raise HTTPException(status_code=400, detail="Index not loaded. Run ingest first.")
    return await pipe.ask_live(req)


@app.get("/api/v1/page-image/{doc_id}/{page_number}")
async def get_page_image(doc_id: str, page_number: int, dpi: int = 150) -> Response:
    """Render the exact original scanned PDF page as PNG in <50ms for 1-second visual verification."""
    pipe = get_pipeline()
    pdf_path = _resolve_pdf_for_doc(pipe, doc_id)
    if pdf_path is None or not pdf_path.is_file():
        raise HTTPException(status_code=404, detail=f"Original PDF not found for doc_id={doc_id}")
    safe_dpi = max(96, min(int(dpi), 240))
    try:
        with pymupdf.open(str(pdf_path)) as doc:
            idx = max(0, min(page_number - 1, len(doc) - 1))
            pix = doc[idx].get_pixmap(dpi=safe_dpi)
            png_bytes = pix.tobytes("png")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"PDF render error: {exc}") from exc
    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@app.post("/api/v1/solve", response_model=MCQPrediction)
async def solve_one(mcq: MCQQuestion) -> MCQPrediction:
    pipe = get_pipeline()
    if not pipe.store.is_loaded:
        raise HTTPException(status_code=400, detail="Index not loaded. Run ingest first.")
    return await pipe.solve_one(mcq)


@app.post("/api/v1/solve-batch")
async def solve_batch(req: BatchSolveRequest) -> dict[str, Any]:
    pipe = get_pipeline()
    if not pipe.store.is_loaded:
        raise HTTPException(status_code=400, detail="Index not loaded. Run ingest first.")
    preds = await pipe.solve_batch(
        req.questions,
        adaptive_deep=req.adaptive_deep,
        retrieval_mode=req.retrieval_mode,
    )
    return {
        "count": len(preds),
        "predictions": [p.model_dump() for p in preds],
    }
