# System Architecture (`ai4industry-2026-rag`)

This document describes the production architecture of the **AI4Industry Challenge 2026** offline RAG-MCQ engine, capturing the engineering constraints and empirical decisions verified across 596 real questions on a single 15 GB Tesla T4 GPU.

---

## 1. Hard Competition Constraints

| Constraint | Enforcement Mechanism |
|---|---|
| Mandatory Retrieval-Augmented Generation | Hybrid 3-way RAG (`BM25s + BGE-M3 Dense + Native VI Sparse`) + CRAG reranking + source citation payload |
| `<= 7.0B` LLM Parameter Budget | Runtime Pydantic validator in [config.py](../src/indrag/config.py) checking both declared and regex-inferred size; static + runtime gate in `indrag audit-offline` |
| 100% Offline / On-Premises | `INDRAG_OFFLINE_ONLY=true`, runtime hostname allowlist blocking all cloud LLM/search endpoints, `HF_HUB_OFFLINE=1`, Docker `offline_net` with `internal: true` |
| License Hygiene & Originality | MIT project license, full attributions in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md), zero AGPL files, zero external branding |

---

## 2. Four-Stage Production Pipeline

### Stage 0: CPU-First Ingestion & Table-Atomic Chunking (`src/indrag/ingestion/`)
- **Parser Routing (`DocumentParserRouter` + `PageTriage`):** Routes PDFs/tables/scans to `LiteParse + OCRia-nano-1` (8.1M params, CPU-only, 0 VRAM, ~93 ms/page) with PyMuPDF/Markdown fallback.
- **25-Page Streaming Batch Cap:** Multi-hundred-page manuals (such as the 316-page `NIST SP 800-82r3`) are parsed in 25-page batches (`num_workers=2`) to avoid Rust allocator OOMs (verified 29.45s full parse vs OOM at 6 workers).
- **Table-Atomic Parent-Child Chunker:** Preserves Markdown table headers across chunk boundaries so error-code lookup tables (`Modbus`, `S7-1200`, `CIDR`) never lose column context; links 700-char child chunks (140-char overlap) to 1,800-char parents with deterministic offline heading/equipment enrichment.

### Stage 1: Three-Way Industrial Retrieval (`src/indrag/retrieval/`)
- **`IndustrialTokenizer`:** Preserves compound industrial literals (`192.168.10.0/26`, `RS-485`, `TCP/502`, `0x80070005`, `S7-1200`, `IEC-62443`, `4-20mA`) intact and applies Vietnamese-English technical synonym expansion.
- **Choice-Aware Query Expansion:** Combines question stem (`0.65`) and option-augmented `A/B/C/D` query (`0.35`) so answer-side error codes and protocols surface the exact troubleshooting table row.
- **3-Way RRF Fusion + Exact Code Boost:**
  1. `BM25s` lexical retrieval (`0.40`)
  2. `BAAI/bge-m3` 1024-d Dense FAISS cosine search (`0.35`)
  3. `BAAI/bge-m3` Native Multilingual Learned Sparse dot-product search (`0.25`, persisted in `sparse_index.json`)
  - Exact technical-code overlap bonus boosts chunks containing the query's specific error/model codes (`100% Recall@1 / 1.0000 MRR` on 2,966 Heavy-KB chunks).

### Stage 2: Neural Reranking, CRAG Filtering & VRAM Handoff
- **Preset A (Text-First Default):** In-process `TorchCrossEncoderReranker` (`BAAI/bge-reranker-v2-m3` CUDA FP16, `128 ms/query`, CRAG `AUROC = 1.0000`, `min_rerank_score = 0.25`).
- **Preset B (Multimodal / Top-1 Precision):** `SystemOneDecisionReranker` (`LiquidAI/d1-2B-Q8_0` `/v1/systemone`, `pairwise` mode `891 ms/query`, `MRR@4 = 0.9792`, `min_rerank_score = 0.50`).
- **CRAG Relevance Filtering:** Drops all retrieved passages below threshold when a question is outside the KB, preventing distractor context from degrading the solver's pretrained engineering knowledge.
- **Zero-Thrashing Two-Phase Execution (`solve_batch(two_phase=True)`):**
  1. **Phase 1:** Vectorized `retrieve_batch()` embeds and reranks all questions in one continuous GPU sweep (~105-115s for 596 questions).
  2. **VRAM Release (`release_retrieval_vram()`):** Invokes `.unload()` on lazy PyTorch `BGEM3TorchEmbedder` and `TorchCrossEncoderReranker` + `gc.collect()` + `torch.cuda.empty_cache()`, verified dropping PyTorch T4 VRAM from `1,823 MiB` down to `169 MiB` before Phase 2 starts.
  3. **Phase 2:** Keeps the `<= 7B` LLM server pinned continuously in VRAM with zero swapping.

### Stage 3: Three-Path Adaptive MCQ Solver (`src/indrag/solver/`, `src/indrag/llm/`)
- **Path 0 (Multimodal Schematics):** Questions containing `image_paths` route directly to `LiquidAI/d1-2B-Q8_0 + mmproj` via `/v1/systemone` `choice` primitive (0 output tokens, `222 ms/img`, `91.67%` on Vietnamese industrial PNG schematics).
- **Path 1 (Stage-1 Fast, ~86.5% of text questions):** `Qwen3-4B-Instruct-2507` with constrained 1-token decoding (`guided_choice=["A","B","C","D"]` on vLLM or GBNF `grammar` on `llama.cpp`) + exact `top_logprobs` extraction (~0.43s median latency, `86.7%` accuracy on high-margin items).
- **Calibrated Confidence Gate (`margin < 0.97`):** Under sharp 1-token constrained softmax, probability margin `p1 - p2` is strongly bimodal. Escalating strictly the `~13.5%` tail with `margin < 0.97` captures `41%+` of all Stage-1 errors (where Fast accuracy drops to `42.4%`) while leaving `~86.5%` of easy/grounded items untouched.
- **Path 2 (Stage-2 Shared Deep CoT, ~13.5% of text questions):** Reuses the same resident `Qwen3-4B-Instruct-2507` server (`max_tokens=1024`, zero extra VRAM) for structured step-by-step elimination CoT, lifting accuracy on the uncertain tail by `+15.5%` (`42.9% -> 58.3%`) with only `3.6%` fallback rate. An unclosed-`<think>` parser guard safely falls back to Stage-1 `fast_choice` if any reasoning model ever exhausts token budget.
