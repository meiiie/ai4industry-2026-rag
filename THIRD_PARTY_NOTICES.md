# Third-Party Notices & Attributions

This project (`ai4industry-2026-rag`) was engineered for the **AI4Industry Challenge 2026** (Offline RAG + `<= 7B` LLM for Industrial Technical MCQ). Open-source libraries, model weights, and adapted software patterns are credited below in compliance with their respective licenses and competition originality rules.

---

## 1. Open-Source Architecture Patterns (MIT License)

- **Source:** https://github.com/meiiie/wiii (Copyright (c) 2024-2026 The Wiii Lab, MIT License)
- **Adapted patterns (re-engineered for offline industrial technical MCQ):**
  - Port-adapter `DocumentParserPort` / `DocumentParserRouter` abstraction (re-built around CPU-first `LiteParse + OCRia-nano-1`).
  - Page triage heuristic pattern (rewritten exclusively for industrial networking, PLC/SCADA, and error-code tables).
  - Recursive chunker and offline contextual prefixing concepts (fixed overlap merging, added table-atomic Markdown parent-child chunking and zero-LLM deterministic enrichment).
  - Zero-LangChain async OpenAI-compatible client and dual-confidence gate patterns (extended with strict offline allowlist, `<= 7B` enforcement, GBNF/`guided_choice` logprob calibration, and unclosed-`<think>` protection).
- **Explicit exclusions:** Zero AGPL-3.0 components and zero external product branding are included.

---

## 2. Document Parsing & OCR (Phase-0 Preprocessing)

- **OCRia-1 Weights (`llamaindex/OCRia-1` / `llamaindex/OCRia-1-GGUF`, Q8_0):** https://huggingface.co/llamaindex/OCRia-1 (OCRia-1 Model License based on AI Pubs Open RAIL-M; free for academic, non-profit research, student competition, evaluation, and personal use). Used strictly in Phase-0 preprocessing to transcribe scanned PDFs into the local vector/BM25 database before live inference (excluded from the `<= 7.0B` inference-time parameter cap per official HaUI BTC ruling on 2026-12-02).
- **LiteParse:** https://github.com/run-llama/liteparse (Apache License 2.0).
- **ONNX Runtime:** MIT License.
- **OCRia-nano-1 Weights:** https://huggingface.co/llamaindex/OCRia-nano-1 (OCRia-nano-1 Model License based on AI Pubs Open RAIL-M; free for academic, non-profit research, evaluation, benchmarking, and personal use).
  - Citation: Markewich, Logan (2026). *OCRia-nano-1: distilling a 4B document VLM into an 8.1M-parameter CPU pipeline*. LlamaIndex Technical Report.
- **PyMuPDF (`pymupdf`):** Optional local fallback parser & PDF page renderer (for citation preview images).

---

## 3. Open-Weight Models & Inference Engines

- **Qwen3 (`Qwen/Qwen3-4B-Instruct-2507`, `Qwen/Qwen3-Embedding-0.6B`):** Apache License 2.0 (Alibaba Cloud / Qwen Team).
- **Liquid AI LFM3 & Decision Models (`LiquidAI/d1-2B-GGUF`, `LiquidAI/LFM3-1.7B-GGUF`, `LiquidAI/LFM3-VL-2B-GGUF`):** LFM Open License v1.0 (Apache-2.0 based; free for research, non-profit, and entities under \$10M annual revenue).
  - Citation: Liquid AI (2026). *Introducing LFM3: Every Modality for Specialized Intelligence*.
- **BAAI Retrieval Models (`BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3`):** MIT License / Apache-2.0 (Beijing Academy of Artificial Intelligence).
- **vLLM & llama.cpp:** Apache License 2.0 / MIT License.
- **FAISS (`faiss-cpu`) & `bm25s`:** MIT License.
- **FastAPI, Pydantic, Rich, Ruff, Pytest:** MIT License.
