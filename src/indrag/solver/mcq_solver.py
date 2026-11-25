"""Adaptive Two-Stage MCQ Solver (Fast Logprob/Direct -> Deep Elimination CoT).

Optimizes BOTH competition criteria simultaneously:
- 70% Accuracy: Choice-aware hybrid retrieval + cross-encoder + Deep CoT on uncertain/hard items.
- 15% Latency & Stability: Single-pass Fast resolution (~70-80% items), zero crash guarantees,
  100% parseability (always returns a valid A/B/C/D).
"""

from __future__ import annotations

import logging
import time

from indrag.config import Settings
from indrag.llm.client import CHOICES, LocalLLMClient, extract_choice_letter, solve_diagram_with_d1
from indrag.llm.confidence_gate import compute_retrieval_confidence, evaluate_adaptive_gate
from indrag.retrieval.hybrid_retriever import IndustrialHybridRetriever, RetrievalMode, RetrievalOutput
from indrag.schemas import ChoiceLetter, MCQPrediction, MCQQuestion
from indrag.solver.prompts import build_deep_messages, build_fast_messages

logger = logging.getLogger(__name__)


class AdaptiveMCQSolver:
    """Three-path RAG-MCQ solver:
    - Path 0 (Multimodal Schematics): `LiquidAI/d1-2B + mmproj` `/v1/systemone` (222 ms, 0 output tokens).
    - Path 1 (Stage-1 Fast): `Qwen3-4B-Instruct-2507` logprobs + guided_choice/GBNF (~80-85% items).
    - Path 2 (Stage-2 Deep): Escalated CoT on primary LLM or dedicated `deep_llm` (e.g. `LFM3-1.7B-Q8_0`).
    """

    def __init__(
        self,
        settings: Settings,
        retriever: IndustrialHybridRetriever,
        llm: LocalLLMClient,
        *,
        deep_llm: LocalLLMClient | None = None,
    ):
        self.settings = settings
        self.retriever = retriever
        self.llm = llm
        self.deep_llm = deep_llm

    def _effective_d1_multimodal_url(self) -> str:
        if self.settings.d1_multimodal_url:
            return self.settings.d1_multimodal_url
        if self.settings.reranker_backend == "d1_systemone" and self.settings.reranker_url:
            return self.settings.reranker_url
        return ""

    async def solve(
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
        precomputed_retrieval: RetrievalOutput | None = None,
    ) -> MCQPrediction:
        t0 = time.perf_counter()
        use_deep_gate = self.settings.adaptive_deep_enabled if adaptive_deep is None else adaptive_deep

        # 1. Retrieval stage (reuses Two-Phase Batch output when provided -> zero VRAM swapping!)
        if disable_rag:
            ret_chunks = []
            context_text = ""
            retrieval_ms = 0.0
            query_codes: list[str] = []
        elif precomputed_retrieval is not None:
            ret_chunks = precomputed_retrieval.chunks
            context_text = precomputed_retrieval.context_text
            retrieval_ms = precomputed_retrieval.retrieval_ms
            query_codes = precomputed_retrieval.query_codes
        else:
            ret_out = self.retriever.retrieve_for_mcq(
                mcq,
                mode=retrieval_mode,
                use_reranker=use_reranker,
                use_choice_aware=use_choice_aware,
                use_parent_expansion=use_parent_expansion,
            )
            ret_chunks = ret_out.chunks
            context_text = ret_out.context_text
            retrieval_ms = ret_out.retrieval_ms
            query_codes = ret_out.query_codes

        total_llm_ms = 0.0
        prompt_tokens = 0
        completion_tokens = 0

        try:
            # 1b. Path 0 — Multimodal Schematic Questions -> LiquidAI d1-2B `/v1/systemone` (91.7%, 222 ms)
            d1_mm_url = self._effective_d1_multimodal_url()
            if mcq.image_paths and d1_mm_url and self.llm.backend != "mock":
                pred_mm, probs_mm, margin_mm, mm_ms = await solve_diagram_with_d1(
                    d1_mm_url,
                    mcq,
                    context_text,
                    offline_only=self.settings.offline_only,
                    timeout_sec=self.settings.llm_timeout_sec,
                )
                ret_conf_mm = compute_retrieval_confidence(ret_chunks, query_codes)
                elapsed_mm = (time.perf_counter() - t0) * 1000.0
                total_ms_mm = (retrieval_ms + elapsed_mm) if precomputed_retrieval is not None else elapsed_mm
                return MCQPrediction(
                    id=mcq.id,
                    predicted_answer=pred_mm,
                    choice_probs=probs_mm,
                    confidence_margin=margin_mm,
                    retrieval_confidence=ret_conf_mm,
                    route_taken="d1_multimodal",
                    reasoning=f"d1-2B multimodal decision (margin={margin_mm:.3f})",
                    retrieved_chunks=ret_chunks,
                    retrieval_ms=round(retrieval_ms, 2),
                    llm_ms=round(mm_ms, 2),
                    total_ms=round(total_ms_mm, 2),
                    prompt_tokens=0,
                    completion_tokens=0,
                )

            # 2. Stage 1 — Fast Pass (logprobs + guided_choice when vLLM; ultra-short answer on Ollama)
            if not force_deep:
                fast_msgs = build_fast_messages(mcq, context_text)
                fast_resp = await self.llm.chat(
                    fast_msgs,
                    max_tokens=self.settings.fast_max_tokens,
                    temperature=0.0,
                    enable_thinking=False,
                    request_logprobs=True,
                    guided_choice=list(CHOICES),
                )
                total_llm_ms += fast_resp.latency_ms
                prompt_tokens += fast_resp.prompt_tokens
                completion_tokens += fast_resp.completion_tokens

                fast_choice: ChoiceLetter | None = None
                if fast_resp.has_logprobs and fast_resp.choice_probs:
                    fast_choice = max(CHOICES, key=lambda c: fast_resp.choice_probs.get(c, 0.0))
                else:
                    fast_choice = extract_choice_letter(fast_resp.text)

                gate = evaluate_adaptive_gate(
                    mcq=mcq,
                    chunks=ret_chunks,
                    query_codes=query_codes,
                    choice_probs=fast_resp.choice_probs,
                    has_logprobs=fast_resp.has_logprobs,
                    parsed_fast_choice=fast_choice,
                    retrieval_threshold=self.settings.retrieval_confidence_threshold,
                    margin_threshold=self.settings.logprob_margin_threshold,
                    adaptive_deep_enabled=use_deep_gate,
                )

                if not gate.should_escalate_deep and fast_choice is not None:
                    route = "fast_logprob" if fast_resp.has_logprobs else "fast_direct"
                    llm_elapsed = (time.perf_counter() - t0) * 1000.0
                    total_ms = (retrieval_ms + llm_elapsed) if precomputed_retrieval is not None else llm_elapsed
                    return MCQPrediction(
                        id=mcq.id,
                        predicted_answer=fast_choice,
                        choice_probs=fast_resp.choice_probs,
                        confidence_margin=gate.logprob_margin,
                        retrieval_confidence=gate.retrieval_confidence,
                        route_taken=route,
                        reasoning=fast_resp.text.strip(),
                        retrieved_chunks=ret_chunks,
                        retrieval_ms=round(retrieval_ms, 2),
                        llm_ms=round(total_llm_ms, 2),
                        total_ms=round(total_ms, 2),
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                    )
            else:
                fast_choice = None
                fast_resp = None
                gate = evaluate_adaptive_gate(
                    mcq=mcq,
                    chunks=ret_chunks,
                    query_codes=query_codes,
                    choice_probs={},
                    has_logprobs=False,
                    parsed_fast_choice=None,
                    adaptive_deep_enabled=True,
                )

            # 3. Stage 2 — Deep Pass (broader retrieval only if in-KB chunks exist with weak conf; never undo CRAG empty filter)
            deep_context = context_text
            if (
                not disable_rag
                and precomputed_retrieval is None
                and ret_chunks
                and gate.retrieval_confidence < self.settings.retrieval_confidence_threshold
            ):
                expanded = self.retriever.retrieve_for_mcq(
                    mcq,
                    mode=retrieval_mode,
                    use_reranker=use_reranker,
                    use_choice_aware=True,
                    use_parent_expansion=True,
                    top_k=min(self.settings.rerank_top_k + 3, 10),
                )
                ret_chunks = expanded.chunks
                deep_context = expanded.context_text
                retrieval_ms += expanded.retrieval_ms

            deep_msgs = build_deep_messages(mcq, deep_context)
            stage2_llm = self.deep_llm or self.llm
            if self.deep_llm is not None:
                deep_resp = await stage2_llm.chat(
                    deep_msgs,
                    max_tokens=self.settings.deep_max_tokens,
                    temperature=self.settings.deep_llm_temperature,
                    top_k=self.settings.deep_llm_top_k,
                    repeat_penalty=self.settings.deep_llm_repeat_penalty,
                    enable_thinking=self.settings.deep_llm_enable_thinking,
                    request_logprobs=False,
                )
            else:
                deep_resp = await stage2_llm.chat(
                    deep_msgs,
                    max_tokens=self.settings.deep_max_tokens,
                    temperature=0.0,
                    enable_thinking=self.settings.llm_enable_thinking,
                    request_logprobs=False,
                )
            total_llm_ms += deep_resp.latency_ms
            prompt_tokens += deep_resp.prompt_tokens
            completion_tokens += deep_resp.completion_tokens

            deep_choice = extract_choice_letter(deep_resp.text)
            final_choice: ChoiceLetter = (
                deep_choice
                or fast_choice
                or (max(CHOICES, key=lambda c: fast_resp.choice_probs.get(c, 0.0)) if fast_resp and fast_resp.choice_probs else "A")
            )
            route_taken = "deep_cot" if deep_choice is not None else "fallback"

            deep_elapsed = (time.perf_counter() - t0) * 1000.0
            total_ms_deep = (retrieval_ms + deep_elapsed) if precomputed_retrieval is not None else deep_elapsed
            return MCQPrediction(
                id=mcq.id,
                predicted_answer=final_choice,
                choice_probs=fast_resp.choice_probs if fast_resp else {},
                confidence_margin=gate.logprob_margin,
                retrieval_confidence=gate.retrieval_confidence,
                route_taken=route_taken,
                reasoning=deep_resp.text.strip(),
                retrieved_chunks=ret_chunks,
                retrieval_ms=round(retrieval_ms, 2),
                llm_ms=round(total_llm_ms, 2),
                total_ms=round(total_ms_deep, 2),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )

        except Exception as exc:
            logger.exception("Solver error on question %s: %s", mcq.id, exc)
            return MCQPrediction(
                id=mcq.id,
                predicted_answer="A",
                route_taken="fallback",
                retrieved_chunks=ret_chunks,
                retrieval_ms=round(retrieval_ms, 2),
                llm_ms=round(total_llm_ms, 2),
                total_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                error=str(exc),
            )
