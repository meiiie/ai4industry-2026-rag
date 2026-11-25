"""Industrial Hybrid Retriever: BM25s + FAISS Dense -> RRF -> Cross-Encoder -> Parent Expand.

Adapted & upgraded from Wiii `hybrid_search_service.py` + `rrf_reranker.py` +
`render_workbench_knowledge_context` (MIT License).
Fixes Wiii's limitations:
- True Okapi BM25 with technical-symbol preservation instead of destructive `ts_rank`.
- Neural Cross-Encoder reranking (`BAAI/bge-reranker-v2-m3-int8`) instead of RRF-only.
- Choice-aware A/B/C/D query expansion.
- Parent-document expansion without Wiii's hardcoded `nodes[:3]` cap.
- Built-in ablation knobs (`mode="hybrid" | "bm25" | "dense"`, `use_reranker`, `use_choice_aware`).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal

from indrag.config import Settings
from indrag.retrieval.bm25_index import IndustrialBM25Index
from indrag.retrieval.choice_aware import build_choice_aware_queries
from indrag.retrieval.embeddings import BaseEmbedder
from indrag.retrieval.reranker import BaseReranker
from indrag.retrieval.vector_store import LocalVectorStore
from indrag.schemas import MCQQuestion, RetrievedChunk

RetrievalMode = Literal["hybrid", "bm25", "dense"]


@dataclass
class RetrievalOutput:
    chunks: list[RetrievedChunk]
    context_text: str
    retrieval_ms: float
    query_codes: list[str] = field(default_factory=list)
    mode: str = "hybrid"
    reranker_used: str = "none"


class IndustrialHybridRetriever:
    """Fast in-process hybrid retrieval + neural cross-encoder reranking pipeline."""

    def __init__(
        self,
        settings: Settings,
        store: LocalVectorStore,
        bm25: IndustrialBM25Index,
        embedder: BaseEmbedder,
        reranker: BaseReranker,
    ):
        self.settings = settings
        self.store = store
        self.bm25 = bm25
        self.embedder = embedder
        self.reranker = reranker

    def retrieve_for_mcq(
        self,
        mcq: MCQQuestion,
        *,
        mode: RetrievalMode = "hybrid",
        use_reranker: bool | None = None,
        use_choice_aware: bool | None = None,
        use_parent_expansion: bool | None = None,
        top_k: int | None = None,
        extra_query: str = "",
        precomputed_query_vecs: list | None = None,
        precomputed_query_sparse: list[dict[int, float]] | None = None,
    ) -> RetrievalOutput:
        """Retrieve ranked evidence chunks & formatted provenance context for an MCQ."""
        t0 = time.perf_counter()
        choice_aware = self.settings.use_choice_aware if use_choice_aware is None else use_choice_aware
        do_rerank = (self.reranker.name != "none") if use_reranker is None else use_reranker
        do_parent = self.settings.use_parent_expansion if use_parent_expansion is None else use_parent_expansion
        final_k = top_k or self.settings.rerank_top_k

        queries = build_choice_aware_queries(mcq)
        stem_q = f"{queries.stem_query}\n{extra_query}".strip() if extra_query else queries.stem_query
        choice_q = (
            f"{queries.choice_enriched_query}\n{extra_query}".strip()
            if extra_query
            else queries.choice_enriched_query
        )

        # Stage 1: Candidate generation (BM25 + Dense)
        bm25_scores: dict[str, float] = {}
        dense_scores: dict[str, float] = {}
        rrf_scores: dict[str, float] = {}
        k_rrf = self.settings.rrf_k

        if mode in ("hybrid", "bm25"):
            bm25_stem = self.bm25.search(stem_q, top_k=self.settings.bm25_top_k, expand_synonyms=True)
            self._accumulate_rrf(bm25_stem, rrf_scores, bm25_scores, weight=self.settings.bm25_weight * (1.0 - (self.settings.choice_query_weight if choice_aware else 0.0)), k_rrf=k_rrf)
            if choice_aware:
                bm25_choice = self.bm25.search(choice_q, top_k=self.settings.bm25_top_k, expand_synonyms=True)
                self._accumulate_rrf(bm25_choice, rrf_scores, bm25_scores, weight=self.settings.bm25_weight * self.settings.choice_query_weight, k_rrf=k_rrf)

        if mode in ("hybrid", "dense"):
            use_learned_sparse = self.store.has_learned_sparse and self.embedder.supports_sparse
            q_sparse: list[dict[int, float]] = []
            if precomputed_query_vecs is not None:
                q_vecs = precomputed_query_vecs
                q_sparse = precomputed_query_sparse or []
            else:
                q_list = [stem_q, choice_q] if choice_aware else [stem_q]
                if use_learned_sparse:
                    q_vecs, q_sparse = self.embedder.embed_with_sparse(q_list, is_query=True)
                else:
                    q_vecs = self.embedder.embed_queries(q_list)
            dense_stem = self.store.search_dense(q_vecs[0], top_k=self.settings.dense_top_k)
            self._accumulate_rrf(dense_stem, rrf_scores, dense_scores, weight=self.settings.dense_weight * (1.0 - (self.settings.choice_query_weight if choice_aware else 0.0)), k_rrf=k_rrf)
            if choice_aware and len(q_vecs) > 1:
                dense_choice = self.store.search_dense(q_vecs[1], top_k=self.settings.dense_top_k)
                self._accumulate_rrf(dense_choice, rrf_scores, dense_scores, weight=self.settings.dense_weight * self.settings.choice_query_weight, k_rrf=k_rrf)
            if use_learned_sparse and q_sparse and self.settings.learned_sparse_weight > 0:
                sp_stem = self.store.search_learned_sparse(q_sparse[0], top_k=self.settings.learned_sparse_top_k)
                self._accumulate_rrf(sp_stem, rrf_scores, bm25_scores, weight=self.settings.learned_sparse_weight * (1.0 - (self.settings.choice_query_weight if choice_aware else 0.0)), k_rrf=k_rrf)
                if choice_aware and len(q_sparse) > 1:
                    sp_choice = self.store.search_learned_sparse(q_sparse[1], top_k=self.settings.learned_sparse_top_k)
                    self._accumulate_rrf(sp_choice, rrf_scores, bm25_scores, weight=self.settings.learned_sparse_weight * self.settings.choice_query_weight, k_rrf=k_rrf)

        if not rrf_scores:
            return RetrievalOutput(
                chunks=[],
                context_text="",
                retrieval_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                query_codes=queries.extracted_codes,
                mode=mode,
                reranker_used=self.reranker.name if do_rerank else "none",
            )

        # Hydrate top RRF candidates
        ranked_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)[
            : self.settings.rrf_top_k
        ]
        chunks_map = self.store.get_chunks_by_ids(ranked_ids)
        candidates = [chunks_map[cid] for cid in ranked_ids if cid in chunks_map]

        # Exact industrial technical-code overlap bonus (deterministic, high precision)
        q_codes_lower = {c.lower() for c in queries.extracted_codes}
        code_matches: dict[str, list[str]] = {}
        for ch in candidates:
            ch_codes_lower = {c.lower(): c for c in ch.technical_codes}
            overlap = [ch_codes_lower[k] for k in q_codes_lower if k in ch_codes_lower]
            code_matches[ch.chunk_id] = overlap
            if overlap:
                # Modest deterministic boost in RRF space before rerank
                rrf_scores[ch.chunk_id] *= 1.0 + min(0.30, 0.10 * len(overlap))

        # Re-sort candidates after code bonus
        candidates.sort(key=lambda c: rrf_scores[c.chunk_id], reverse=True)

        # Stage 2: Neural Cross-Encoder Reranking
        rerank_map: dict[str, float] = {}
        if do_rerank and candidates and self.reranker.name != "none":
            rerank_query = queries.rerank_query if choice_aware else stem_q
            max_r_chars = self.settings.rerank_max_chars
            passages = [c.searchable_text[:max_r_chars] for c in candidates]
            scores = self.reranker.score(rerank_query, passages)
            for ch, sc in zip(candidates, scores):
                rerank_map[ch.chunk_id] = float(sc)

        # Combine final score: cross-encoder dominant + RRF tie-break + exact code signal
        max_rrf = max((rrf_scores[c.chunk_id] for c in candidates), default=1.0) or 1.0
        retrieved: list[RetrievedChunk] = []
        for ch in candidates:
            norm_rrf = rrf_scores[ch.chunk_id] / max_rrf
            r_score = rerank_map.get(ch.chunk_id, 0.0)
            code_bonus = min(0.12, 0.04 * len(code_matches.get(ch.chunk_id, [])))
            if do_rerank and self.reranker.name != "none":
                final = 0.78 * r_score + 0.18 * norm_rrf + code_bonus
            else:
                final = 0.88 * norm_rrf + code_bonus

            retrieved.append(
                RetrievedChunk(
                    chunk_id=ch.chunk_id,
                    parent_id=ch.parent_id,
                    doc_id=ch.doc_id,
                    doc_title=ch.doc_title,
                    page_number=ch.page_number,
                    heading=ch.heading,
                    content_type=ch.content_type,
                    content=ch.content,
                    contextual_prefix=ch.contextual_prefix,
                    bm25_score=round(bm25_scores.get(ch.chunk_id, 0.0), 4),
                    dense_score=round(dense_scores.get(ch.chunk_id, 0.0), 4),
                    rrf_score=round(rrf_scores[ch.chunk_id], 6),
                    rerank_score=round(r_score, 4),
                    final_score=round(final, 4),
                    matched_codes=code_matches.get(ch.chunk_id, []),
                )
            )

        retrieved.sort(key=lambda r: r.final_score, reverse=True)
        top_chunks = retrieved[:final_k]

        # CRAG Relevance Filter: drop irrelevant distractor chunks on out-of-KB questions
        if self.settings.enable_relevance_filter and top_chunks:
            if do_rerank and self.reranker.name != "none":
                top_chunks = [
                    c for c in top_chunks
                    if c.rerank_score >= self.settings.min_rerank_score or len(c.matched_codes) >= 2
                ]
            else:
                top_chunks = [
                    c for c in top_chunks
                    if (
                        c.dense_score >= self.settings.min_dense_score
                        or c.bm25_score >= self.settings.min_bm25_score
                        or len(c.matched_codes) >= 2
                    )
                ]

        # Stage 3: Parent-Document Expansion (deduplicated)
        if do_parent and top_chunks:
            parent_ids = list({c.parent_id for c in top_chunks})
            parents_map = self.store.get_parents_by_ids(parent_ids)
            for item in top_chunks:
                parent = parents_map.get(item.parent_id)
                if parent:
                    item.parent_content = parent.content

        context_text = self.format_evidence_context(
            top_chunks,
            use_parent=do_parent,
            max_chars=self.settings.max_context_chars,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return RetrievalOutput(
            chunks=top_chunks,
            context_text=context_text,
            retrieval_ms=round(elapsed_ms, 2),
            query_codes=queries.extracted_codes,
            mode=mode,
            reranker_used=self.reranker.name if do_rerank else "none",
        )

    def retrieve_batch(
        self,
        questions: list[MCQQuestion],
        *,
        mode: RetrievalMode = "hybrid",
        use_reranker: bool | None = None,
        use_choice_aware: bool | None = None,
        use_parent_expansion: bool | None = None,
        top_k: int | None = None,
    ) -> list[RetrievalOutput]:
        """Two-Phase Batch Retrieval: vectorize ALL queries in 1 GPU/CPU pass (zero VRAM thrashing)."""
        if not questions:
            return []
        choice_aware = self.settings.use_choice_aware if use_choice_aware is None else use_choice_aware

        per_q_vecs: list[list | None] = [None] * len(questions)
        per_q_sparse: list[list[dict[int, float]] | None] = [None] * len(questions)
        embed_per_q_ms = 0.0
        if mode in ("hybrid", "dense"):
            t_emb = time.perf_counter()
            all_texts: list[str] = []
            for mcq in questions:
                qs = build_choice_aware_queries(mcq)
                all_texts.append(qs.stem_query)
                if choice_aware:
                    all_texts.append(qs.choice_enriched_query)
            if self.store.has_learned_sparse and self.embedder.supports_sparse:
                all_vecs, all_sparse = self.embedder.embed_with_sparse(all_texts, is_query=True)
            else:
                all_vecs = self.embedder.embed_queries(all_texts)
                all_sparse = []
            embed_per_q_ms = ((time.perf_counter() - t_emb) * 1000.0) / max(1, len(questions))

            stride = 2 if choice_aware else 1
            for i in range(len(questions)):
                start = i * stride
                per_q_vecs[i] = [all_vecs[start + j] for j in range(stride)]
                if all_sparse:
                    per_q_sparse[i] = [all_sparse[start + j] for j in range(stride)]

        outputs: list[RetrievalOutput] = []
        for i, mcq in enumerate(questions):
            out = self.retrieve_for_mcq(
                mcq,
                mode=mode,
                use_reranker=use_reranker,
                use_choice_aware=choice_aware,
                use_parent_expansion=use_parent_expansion,
                top_k=top_k,
                precomputed_query_vecs=per_q_vecs[i],
                precomputed_query_sparse=per_q_sparse[i],
            )
            out.retrieval_ms = round(out.retrieval_ms + embed_per_q_ms, 2)
            outputs.append(out)
        return outputs

    def search_text(self, query: str, top_k: int = 6, mode: RetrievalMode = "hybrid") -> RetrievalOutput:
        """Convenience text search (used by API `/api/v1/search` and Jury Demo UI)."""
        dummy = MCQQuestion(
            id="search",
            question=query,
            options={"A": "", "B": "", "C": "", "D": ""},
        )
        return self.retrieve_for_mcq(dummy, mode=mode, use_choice_aware=False, top_k=top_k)

    @staticmethod
    def format_evidence_context(
        chunks: list[RetrievedChunk],
        use_parent: bool = True,
        max_chars: int = 10000,
    ) -> str:
        """Provenance-preserving context formatter (adapted from Wiii workbench-context)."""
        blocks: list[str] = []
        seen_parents: set[str] = set()
        used_chars = 0

        for idx, ch in enumerate(chunks, start=1):
            if use_parent and ch.parent_content:
                if ch.parent_id in seen_parents:
                    continue
                seen_parents.add(ch.parent_id)
                body = ch.parent_content.strip()
            else:
                body = ch.content.strip()

            header = f"[{idx}] {ch.doc_title}"
            if ch.heading and ch.heading != ch.doc_title:
                header += f" | {ch.heading}"
            header += f" | Trang {ch.page_number}"
            if ch.matched_codes:
                header += f" | Mã khớp: {', '.join(ch.matched_codes[:5])}"

            block = f"{header}\n{body}"
            if used_chars + len(block) > max_chars and blocks:
                remaining = max_chars - used_chars
                if remaining > 250:
                    blocks.append(block[:remaining].rstrip() + "...")
                break
            blocks.append(block)
            used_chars += len(block) + 2

        return "\n\n---\n\n".join(blocks)

    @staticmethod
    def _accumulate_rrf(
        ranked: list[tuple[str, float]],
        rrf_scores: dict[str, float],
        raw_scores: dict[str, float],
        weight: float,
        k_rrf: int,
    ) -> None:
        if weight <= 0:
            return
        for rank, (cid, raw) in enumerate(ranked, start=1):
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + weight / (k_rrf + rank)
            if cid not in raw_scores or raw > raw_scores[cid]:
                raw_scores[cid] = raw
