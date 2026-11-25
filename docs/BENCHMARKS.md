# Benchmark & Empirical Evidence Archive

All architectural and hyperparameter decisions in `ai4industry-2026-rag` were validated empirically under `pstack/benchmark-checklist` rules (identical datasets, fair model tuning, explicit `error_count` & `fallback_count`, P50/P95 latency, wall time, and VRAM telemetry). Verified JSON/JSONL artifacts live under [results/](../results/).

---

## 1. Stage-1 & Stage-2 Retrieval Shootout (2,966 Heavy-KB Chunks, Tesla T4)

Source artifact: [t4_shootout_results.json](../results/kaggle_t4_shootout_v2/t4_shootout_results.json)

### Stage-1 Retrieval (Vietnamese Industrial Dev24 amidst 2,966 Chunks)

| Stage-1 Retriever | Recall@1 | Recall@4 | MRR@4 | Notes |
|---|---:|---:|---:|---|
| `IndustrialTokenizer + BM25s` only | 1.0000 | 1.0000 | 1.0000 | Preserves IP/CIDR, hex error codes, PLC SKUs |
| `BAAI/bge-m3` Dense only (1024d FP16) | 0.9167 | 0.9583 | 0.9306 | Strong semantic recall, misses exact error hex |
| `BAAI/bge-m3` Native VI Learned Sparse | 1.0000 | 1.0000 | 1.0000 | 0 fine-tuning required; replaces English-only `SPARSEUP-v2` (0/12 VI hits) |
| **3-Way Hybrid (`BM25s + BGE-M3 Dense + VI Sparse`)** | **1.0000** | **1.0000** | **1.0000** | Locked Stage-1 production retriever (35.3s T4 indexing) |

### Stage-2 GPU-vs-GPU Reranker & CRAG Calibration (Dev24 In-KB vs VMLU-20 Out-of-KB)

| Reranker (CUDA T4) | Recall@1 | MRR@4 | P50 Latency | CRAG AUROC | In-KB Kept | Out-KB Dropped | Recommended Use |
|---|---:|---:|---:|---:|---:|---:|---|
| **`BAAI/bge-reranker-v2-m3` (FP16)** | 91.67% | 0.9514 | **128.5 ms** | **1.0000** | **24/24** (`>=0.25`) | **20/20** (`<0.25`) | **Preset A (Text-Only Champion)** |
| `LiquidAI/d1-2B-Q8_0` (`pairwise`) | **95.83%** | **0.9792** | 896.4 ms | 0.9708 | 23/24 (`>=0.50`) | **20/20** (`<0.50`) | **Preset B (Multimodal + Top-1)** |
| `LiquidAI/d1-2B-Q8_0` (`cascade` top-4) | 91.67% | 0.9514 | 540.9 ms | 0.9708 | 23/24 (`>=0.50`) | 20/20 (`<0.50`) | Balanced mid-VRAM GPU option |
| `LiquidAI/d1-2B-Q8_0` (`fanout` 1-pass) | 83.33% | 0.8958 | 194.2 ms | 0.8979 | 21/24 (`>=0.50`) | 18/20 (`<0.50`) | Fast shortlist only |

### Multimodal Vietnamese Schematic PNGs (12 Real Technical Diagrams)

| Multimodal Model (CUDA T4) | Accuracy | P50 Latency | Output Tokens | Fallbacks |
|---|---:|---:|---:|---:|
| **`LiquidAI/d1-2B-Q8_0 + mmproj` (`/v1/systemone` choice)** | **91.67% (11/12)** | **222 ms** | **0** | **0** |
| `LiquidAI/LFM3-VL-2B-Q8_0 + mmproj-F16` (tuned thinking) | 75.00% (9/12) | 19,942 ms | ~1,100 | 3 |

---

## 2. 596-Question Hard Production Marathon (Single Tesla T4 15 GB)

Source artifacts:
- v3 baseline & uncalibrated gate: [champion_marathon_results.json (v3)](../results/kaggle_champion_marathon_v3/champion_marathon_results.json)
- v5 calibrated gate head-to-head: [champion_marathon_results.json (v5)](../results/kaggle_champion_marathon_v5/champion_marathon_results.json)

All runs executed the real production `src/indrag/` package (`IndustrialRAGPipeline`, 6/6 live `run_compliance_audit` PASS, `0/596` errors, index build `86.9s`, Phase-1 vectorized retrieval `105.4s = 176.8 ms/Q`):

| Run / Configuration | Overall (596) | Gain vs Fast | In-KB (24) | PNGs (12) | VMLU VI (110) | CyberMetric (300) | MMLU CS/EE (150) | Escalated | Fallbacks | E2E Wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RUN 0: Stage-1 Fast Only + `d1` MM | 79.87% (476) | baseline | 100.0% | 91.67% | 77.27% | 81.33% | 74.67% | 0% | 0 | 4.4 min |
| RUN 1 (v3): Old Gate `0.25`, Shared `Qwen3-4B` CoT | 80.03% (477) | +1 | 100.0% | 91.67% | 78.18% | 81.33% | 74.67% | 2.6% (15) | 2 | 4.7 min |
| RUN 2 (v3): Old Gate `0.25`, Hybrid `LFM3-1.7B` | 80.03% (477) | +1 | 100.0% | 91.67% | 77.27% | 81.33% | 75.33% | 2.9% (17) | 8 | 7.0 min |
| **Champion A Live (`margin < 0.98`, Shared `Qwen3-4B` CoT)** | **82.05% (489)** | **+13** | **100.0%** | **91.67%** | **80.00%** | **82.67%** | **78.67%** | **14.4% (84)** | **3 (3.6%)** | **8.9 min** |
| **Champion A Locked (`margin < 0.97`, paired exact)** | **82.21% (490)** | **+14** | **100.0%** | **91.67%** | **80.00%** | **82.67%** | **79.33%** | **13.5% (79)** | **3 (3.8%)** | **~8.5 min** |
| Champion B (`margin < 0.98`, Hybrid `LFM3-1.7B` Thinking) | 81.54% (486) | +10 | 100.0% | 91.67% | 80.91% | 81.67% | 78.00% | 14.4% (84) | 34 (40.5%) | 15.2 min |

### Paired Margin Calibration Curve (Exact Same 596 Questions)

| `INDRAG_LOGPROB_MARGIN_THRESHOLD` | Escalated Qs | Champion A (`Qwen3-4B` CoT) | Net Gain | Champion B (`LFM3-1.7B` Thinking) | Net Gain |
|---:|---:|---:|---:|---:|---:|
| `0.25` | 5 (0.9%) | 476/596 (79.87%) | +0 | 477/596 (80.03%) | +1 |
| `0.50` | 18 (3.1%) | 476/596 (79.87%) | +0 | 477/596 (80.03%) | +1 |
| `0.70` | 33 (5.7%) | 476/596 (79.87%) | +0 | 478/596 (80.20%) | +2 |
| `0.85` | 47 (8.0%) | 481/596 (80.70%) | +5 | 479/596 (80.37%) | +3 |
| `0.90` | 55 (9.4%) | 483/596 (81.04%) | +7 | 479/596 (80.37%) | +3 |
| `0.95` | 65 (11.1%) | 485/596 (81.38%) | +9 | 482/596 (80.87%) | +6 |
| **`0.97` (Locked Production Default)** | **79 (13.5%)** | **490/596 (82.21%)** | **+14** | 486/596 (81.54%) | +10 |
| `0.98` | 84 (14.4%) | 489/596 (82.05%) | +13 | 486/596 (81.54%) | +10 |

### CRAG Effectiveness & Single-GPU VRAM Telemetry
- **CRAG Grounding Lift:** On `cybermetric_expert_300`, 109 questions matched Heavy-KB evidence (`NIST SP 800-82r3`, `CCNA`, `ICSThreatQA`) and achieved **86.2% accuracy** vs **78.5%** on the 191 CRAG-filtered questions (**+7.7% net RAG lift**). Meanwhile CRAG cleanly dropped **90.9% (100/110)** of out-of-KB VMLU questions and **86.7% (130/150)** of MMLU questions.
- **Single-GPU VRAM Telemetry (Tesla T4 14.9 GB):**
  - End of Phase 1 (before unload): `1,823 MiB used / 13,089 MiB free`.
  - After `release_retrieval_vram()`: **`169 MiB used / 14,743 MiB free`**.
  - Phase 2 live (`Qwen3-4B-Q8_0` `-np 4 --ctx-size 12288` + `d1-2B-Q8_0 + mmproj`): **`9,153 MiB used / 5,759 MiB free`**.

---

## 3. Rejected Alternatives (With Measured Reasons)

| Candidate | Measured Result | Decision |
|---|---|---|
| `SPARSEUP-v2` (ModernBERT sparse) | 0/12 Vietnamese industrial whole-token hits (English-only vocab) | Rejected -> replaced by `BAAI/bge-m3` native VI sparse (`100% R@1`) |
| `NandhaKishorM/laya` router | `0.340` acc / `0.464` ECE on VI MASSIVE; requires 40-120 online feedback labels | Rejected -> replaced by zero-shot calibrated GBNF logprob gate (`margin < 0.97`) |
| `Gemma3-4B` (Ollama Q4) | `66.7%` Heavy-KB, `60.9%` VMLU-110, `72.0%` CyberMetric-100 | Rejected -> beaten by `+19%` to `+33%` by `Qwen3-4B-Instruct-2507` |
| `LFM3-VL-2B-Q8_0` (VLM) | `75.0%` (9/12) schematics in `19.9s/img`, `64.5%` VMLU (`37/110` fallbacks) | Rejected -> crushed by `d1-2B + mmproj` (`91.7%` in `222 ms/img`, 90x faster) |
| `LFM3-1.7B-Q8_0` Stage-2 Escalator | `81.54%` (486/596), `40.5%` (34/84) fallbacks, `15.2 min` E2E | Kept optional (`--profile lfm3`), disabled by default in favor of Shared `Qwen3-4B` CoT |
