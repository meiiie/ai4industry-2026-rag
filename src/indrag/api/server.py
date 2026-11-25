"""FastAPI Competition Inference API & Jury Evidence Inspector Server."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from harness.compliance_audit import run_compliance_audit
from indrag.config import Settings
from indrag.pipeline import IndustrialRAGPipeline
from indrag.schemas import MCQPrediction, MCQQuestion

app = FastAPI(
    title="AI4Industry 2026 — Offline Industrial RAG-MCQ Engine",
    version="0.1.0",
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


@app.get("/", response_class=HTMLResponse)
async def dashboard() -> str:
    return _DASHBOARD_PATH.read_text(encoding="utf-8")


@app.get("/health")
async def health() -> dict[str, Any]:
    pipe = get_pipeline()
    return {
        "status": "ok",
        "offline_only": pipe.settings.offline_only,
        "index_loaded": pipe.store.is_loaded,
        "llm_backend": pipe.settings.llm_backend,
        "llm_model": pipe.settings.llm_model,
        "llm_declared_params_b": pipe.settings.llm_declared_params_b,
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
    return asdict(stats)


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
