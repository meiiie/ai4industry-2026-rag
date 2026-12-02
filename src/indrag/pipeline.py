"""End-to-End Offline Industrial RAG-MCQ Pipeline Orchestrator."""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from indrag.config import Settings
from indrag.ingestion.chunker import IndustrialParentChildChunker
from indrag.ingestion.context_enricher import IndustrialContextEnricher
from indrag.ingestion.parser_router import DocumentParserRouter
from indrag.llm.client import LocalLLMClient
from indrag.retrieval.bm25_index import IndustrialBM25Index
from indrag.retrieval.embeddings import BaseEmbedder, create_embedder
from indrag.retrieval.hybrid_retriever import IndustrialHybridRetriever, RetrievalMode
from indrag.retrieval.reranker import BaseReranker, create_reranker
from indrag.retrieval.vector_store import LocalVectorStore
from indrag.schemas import Chunk, MCQPrediction, MCQQuestion, ParentChunk, ParsedDocument
from indrag.solver.live_qa_solver import LiveQARequest, LiveQAResponse, LiveQASolver
from indrag.solver.mcq_solver import AdaptiveMCQSolver

logger = logging.getLogger(__name__)


@dataclass
class IngestStats:
    files_processed: int
    total_pages: int
    parent_chunks: int
    child_chunks: int
    parse_ms: float
    embed_ms: float
    total_ms: float
    parsers_used: dict[str, int]


class IndustrialRAGPipeline:
    """Unified offline pipeline for KB ingestion, index loading, single & batch MCQ solving."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        embedder: BaseEmbedder | None = None,
        reranker: BaseReranker | None = None,
        llm: LocalLLMClient | None = None,
    ):
        self.settings = settings or Settings()
        self.parser = DocumentParserRouter(
            mode=self.settings.parser_backend,
            ocr_backend=self.settings.liteparse_ocr_backend,
            dpi=self.settings.liteparse_dpi,
            num_workers=self.settings.liteparse_num_workers,
            ocria_vlm_base_url=self.settings.ocria_vlm_base_url,
            ocria_vlm_model=self.settings.ocria_vlm_model,
            ocria_vlm_concurrency=self.settings.ocria_vlm_concurrency,
            ocria_vlm_timeout_sec=self.settings.ocria_vlm_timeout_sec,
            ocria_vlm_max_tokens=self.settings.ocria_vlm_max_tokens,
            ocria_vlm_force_all_pages=self.settings.ocria_vlm_force_all_pages,
            offline_only=self.settings.offline_only,
        )
        self.chunker = IndustrialParentChildChunker(
            child_chunk_size=self.settings.child_chunk_size,
            child_chunk_overlap=self.settings.child_chunk_overlap,
            parent_chunk_size=self.settings.parent_chunk_size,
            min_chunk_size=self.settings.min_chunk_size,
        )
        self.store = LocalVectorStore(self.settings.index_dir)
        self.bm25 = IndustrialBM25Index(self.settings.index_dir)

        self._embedder = embedder
        self._reranker = reranker
        self._llm = llm
        self._deep_llm: LocalLLMClient | None = None
        self._deep_llm_initialized = False
        self._retriever: IndustrialHybridRetriever | None = None
        self._solver: AdaptiveMCQSolver | None = None
        self._live_qa: LiveQASolver | None = None

    @property
    def embedder(self) -> BaseEmbedder:
        if self._embedder is None:
            self._embedder = create_embedder(self.settings)
        return self._embedder

    @property
    def reranker(self) -> BaseReranker:
        if self._reranker is None:
            self._reranker = create_reranker(self.settings)
        return self._reranker

    @property
    def llm(self) -> LocalLLMClient:
        if self._llm is None:
            self._llm = LocalLLMClient(self.settings)
        return self._llm

    @property
    def retriever(self) -> IndustrialHybridRetriever:
        if self._retriever is None:
            self._retriever = IndustrialHybridRetriever(
                settings=self.settings,
                store=self.store,
                bm25=self.bm25,
                embedder=self.embedder,
                reranker=self.reranker,
            )
        return self._retriever

    @property
    def deep_llm(self) -> LocalLLMClient | None:
        if not self._deep_llm_initialized:
            self._deep_llm = LocalLLMClient.for_deep_stage(self.settings)
            self._deep_llm_initialized = True
        return self._deep_llm

    @property
    def solver(self) -> AdaptiveMCQSolver:
        if self._solver is None:
            self._solver = AdaptiveMCQSolver(
                settings=self.settings,
                retriever=self.retriever,
                llm=self.llm,
                deep_llm=self.deep_llm,
            )
        return self._solver

    @property
    def live_qa(self) -> LiveQASolver:
        if self._live_qa is None:
            self._live_qa = LiveQASolver(
                settings=self.settings,
                retriever=self.retriever,
                llm=self.llm,
            )
        return self._live_qa

    async def ask_live(self, req: LiveQARequest) -> LiveQAResponse:
        if not self.store.is_loaded:
            self.load_index()
        return await self.live_qa.answer(req)

    def load_index(self) -> dict:
        manifest = self.store.load()
        self.bm25.load()
        return manifest

    def release_retrieval_vram(self) -> None:
        """Unload PyTorch retrieval/reranker models cleanly after Phase-1 batch retrieval.

        Prevents single-GPU VRAM oversubscription when llama.cpp / vLLM servers run in Phase 2.
        """
        for obj in (
            self._embedder,
            self._reranker,
            getattr(self._retriever, "embedder", None),
            getattr(self._retriever, "reranker", None),
        ):
            if obj is not None and hasattr(obj, "unload"):
                obj.unload()
        gc.collect()

    async def ingest_directory(self, kb_dir: Path) -> IngestStats:
        """Parse all supported files in `kb_dir`, chunk, enrich, and build FAISS + BM25s index."""
        t0 = time.perf_counter()
        kb_path = Path(kb_dir)
        supported = self.parser.supported_formats()
        files = sorted(
            p for p in kb_path.rglob("*") if p.is_file() and p.suffix.lower() in supported
        )
        if not files:
            raise FileNotFoundError(f"No supported KB files found under {kb_path}")

        all_parents: list[ParentChunk] = []
        all_chunks: list[Chunk] = []
        parsers_used: dict[str, int] = {}
        doc_sources: dict[str, str] = {}
        total_pages = 0
        parse_ms = 0.0

        ckpt_dir = Path(self.settings.index_dir) / "ocr_checkpoints"
        for fpath in files:
            parse_opts = {"checkpoint_jsonl": str(ckpt_dir / f"{fpath.stem}.jsonl")}
            doc: ParsedDocument = await self.parser.parse(fpath, options=parse_opts)
            parse_ms += doc.parse_time_ms
            total_pages += doc.page_count
            parsers_used[doc.parser_used] = parsers_used.get(doc.parser_used, 0) + 1
            doc_sources[doc.doc_id] = doc.source_path

            parents, chunks = self.chunker.chunk_document(doc)
            all_parents.extend(parents)
            all_chunks.extend(chunks)

        # Offline contextual enrichment (runs once at index time, 0 query-time cost)
        enricher = IndustrialContextEnricher(
            mode=self.settings.context_enricher_mode,
            llm_client=self.llm if self.settings.context_enricher_mode == "llm" else None,
            concurrency=self.settings.llm_concurrency,
        )
        all_chunks = await enricher.enrich_chunks(all_chunks)

        # Build Dense FAISS (+ optional BGE-M3 Learned Sparse) + Industrial BM25s indices
        t_emb = time.perf_counter()
        texts = [c.searchable_text for c in all_chunks]
        sparse_weights: list[dict[int, float]] | None = None
        if self.embedder.supports_sparse:
            embeddings, sparse_weights = self.embedder.embed_with_sparse(texts, is_query=False)
        else:
            embeddings = self.embedder.embed_documents(texts)
        embed_ms = (time.perf_counter() - t_emb) * 1000.0

        self.store.build(
            parents=all_parents,
            chunks=all_chunks,
            embeddings=embeddings,
            embedding_model=self.embedder.model_name,
            sparse_weights=sparse_weights,
            doc_sources=doc_sources,
        )
        self.bm25.build(all_chunks)

        total_ms = (time.perf_counter() - t0) * 1000.0
        return IngestStats(
            files_processed=len(files),
            total_pages=total_pages,
            parent_chunks=len(all_parents),
            child_chunks=len(all_chunks),
            parse_ms=round(parse_ms, 2),
            embed_ms=round(embed_ms, 2),
            total_ms=round(total_ms, 2),
            parsers_used=parsers_used,
        )

    async def solve_one(
        self,
        mcq: MCQQuestion,
        *,
        retrieval_mode: RetrievalMode = "hybrid",
        use_reranker: bool | None = None,
        use_choice_aware: bool | None = None,
        use_parent_expansion: bool | None = None,
        adaptive_deep: bool | None = None,
        force_deep: bool = False,
        disable_rag: bool = False,
        precomputed_retrieval: Any = None,
    ) -> MCQPrediction:
        if not disable_rag and not self.store.is_loaded:
            self.load_index()
        return await self.solver.solve(
            mcq,
            retrieval_mode=retrieval_mode,
            use_reranker=use_reranker,
            use_choice_aware=use_choice_aware,
            use_parent_expansion=use_parent_expansion,
            adaptive_deep=adaptive_deep,
            force_deep=force_deep,
            disable_rag=disable_rag,
            precomputed_retrieval=precomputed_retrieval,
        )

    async def solve_batch(
        self,
        questions: list[MCQQuestion],
        *,
        concurrency: int | None = None,
        checkpoint_path: Path | None = None,
        two_phase: bool = True,
        **solve_kwargs: Any,
    ) -> list[MCQPrediction]:
        """Crash-resilient Two-Phase async batch inference (zero VRAM thrashing on single GPU).

        Phase 1: Batch-embed & retrieve evidence for all questions in one vectorized pass.
        Phase 2: Keep the <=7B LLM pinned in GPU VRAM while solving all questions continuously.
        """
        disable_rag = bool(solve_kwargs.get("disable_rag", False))
        if not disable_rag and not self.store.is_loaded:
            self.load_index()

        # Phase 1: Vectorized Batch Retrieval (eliminates Embedder <-> LLM VRAM swapping!)
        pre_ret: list[Any] = [None] * len(questions)
        if two_phase and not disable_rag and questions:
            pre_ret = await asyncio.to_thread(
                self.retriever.retrieve_batch,
                questions,
                mode=solve_kwargs.get("retrieval_mode", "hybrid"),
                use_reranker=solve_kwargs.get("use_reranker"),
                use_choice_aware=solve_kwargs.get("use_choice_aware"),
                use_parent_expansion=solve_kwargs.get("use_parent_expansion"),
            )
            self.release_retrieval_vram()

        # Phase 2: Continuous LLM Inference Pass
        sem = asyncio.Semaphore(max(1, concurrency or self.settings.llm_concurrency))
        results: list[MCQPrediction | None] = [None] * len(questions)
        write_lock = asyncio.Lock()

        if checkpoint_path is not None:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            checkpoint_path.write_text("", encoding="utf-8")

        async def _worker(idx: int, q: MCQQuestion) -> None:
            async with sem:
                pred = await self.solve_one(
                    q,
                    precomputed_retrieval=pre_ret[idx],
                    **solve_kwargs,
                )
                results[idx] = pred
                if checkpoint_path is not None:
                    async with write_lock:
                        with checkpoint_path.open("a", encoding="utf-8") as fh:
                            fh.write(
                                json.dumps(
                                    {
                                        "id": pred.id,
                                        "predicted_answer": pred.predicted_answer,
                                        "route_taken": pred.route_taken,
                                        "total_ms": pred.total_ms,
                                    },
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )

        await asyncio.gather(*(_worker(i, q) for i, q in enumerate(questions)))
        return [r for r in results if r is not None]
