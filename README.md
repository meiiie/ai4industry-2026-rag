# AI4Industry RAG-MCQ Engine (`ai4industry-2026-rag`)

[![CI](https://github.com/meiiie/ai4industry-2026-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/meiiie/ai4industry-2026-rag/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![Offline 100%](https://img.shields.io/badge/network-100%25%20offline-brightgreen.svg)](SECURITY.md)
[![LLM Cap <=7B](https://img.shields.io/badge/LLM-%E2%89%A4%207.0B%20params-orange.svg)](configs/competition_gpu_text.env)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey.svg)](LICENSE)

100% offline, on-premises **RAG + `<= 7B` Adaptive MCQ Engine** engineered for **AI4Industry Challenge 2026** (HaUI / FISU Vietnam) covering industrial networking, hardware/OS repair, PLC/SCADA troubleshooting, OT/ICS cybersecurity, and technical schematic reading.

Validated end-to-end on a **596-question hard multilingual & multimodal marathon** on a single **15 GB Tesla T4 GPU**: **82.05% (489/596)** live at `margin < 0.98` (peaking **82.21% = 490/596** at locked `margin < 0.97`), **100.0% (24/24)** on Vietnamese Heavy-KB industrial troubleshooting, **91.67% (11/12)** on Vietnamese schematic PNGs, **0/596 errors**, **8.9 min** total E2E wall time, and **9.15 GB** peak VRAM.

---

## Architecture Overview

```mermaid
flowchart LR
    KB["Industrial KB<br/>PDF / MD / Tables"] --> LP["LiteParse + OCRia-nano-1<br/>25p batch, CPU 93 ms/p, 0 VRAM"]
    LP --> CH["Table-Atomic Parent-Child<br/>+ Deterministic Enricher"]
    CH --> IDX["3-Way Offline Index<br/>BM25s + BGE-M3 Dense + VI Sparse"]

    Q["MCQ Question<br/>Text + Optional PNG"] --> CA["Choice-Aware Query<br/>+ IndustrialTokenizer"]
    CA --> RET["Phase-1 Batch Retrieval<br/>3-Way RRF + Code Boost"]
    IDX --> RET
    RET --> RR["Stage-2 Reranker + CRAG<br/>BGE-Reranker-v2-m3 FP16 (128ms)<br/>or d1-2B Pairwise (891ms)"]
    RR --> VRAM["release_retrieval_vram()<br/>Frees 100% PyTorch VRAM"]

    VRAM --> P0{"Has Schematic<br/>PNG?"}
    P0 -- Yes --> D1["Path 0: d1-2B + mmproj<br/>/v1/systemone (222 ms, 91.7%)"]
    P0 -- No --> S1["Stage-1 Fast (86.5% Qs)<br/>Qwen3-4B-Instruct-2507<br/>1-Token GBNF / guided_choice"]
    S1 --> GATE{"margin < 0.97<br/>(~13.5% hard tail)?"}
    GATE -- No --> OUT["Final A/B/C/D + Evidence"]
    GATE -- Yes --> S2["Stage-2 Shared Deep CoT<br/>Qwen3-4B (max_tokens=1024)<br/>+15.5% on uncertain slice"]
    S2 --> OUT
    D1 --> OUT
```

### Locked Competition Presets

| Component | Preset A: Text-First ([competition_gpu_text.env](configs/competition_gpu_text.env)) | Preset B: Multimodal + Top-1 ([competition_gpu_multimodal.env](configs/competition_gpu_multimodal.env)) |
|---|---|---|
| Document Ingestion | LiteParse + OCRia-nano-1 (CPU, 25p/batch, 0 VRAM) | LiteParse + OCRia-nano-1 (CPU, 25p/batch, 0 VRAM) |
| Stage-1 Retrieval | IndustrialTokenizer + BM25s + `BAAI/bge-m3` (Dense + VI Sparse) | IndustrialTokenizer + BM25s + `BAAI/bge-m3` (Dense + VI Sparse) |
| Stage-2 Rerank + CRAG | `BAAI/bge-reranker-v2-m3` CUDA FP16 (`min=0.25`, 128 ms, AUROC `1.0000`) | `LiquidAI/d1-2B-Q8_0` Pairwise (`min=0.50`, 891 ms, MRR `0.9792`) |
| Path-0 Schematic Reader | Optional `d1-2B + mmproj` (`222 ms/img`, `91.7%`) | `LiquidAI/d1-2B-Q8_0 + mmproj` (`/v1/systemone`, `222 ms/img`, `91.7%`) |
| Stage-3 Adaptive Solver | `Qwen3-4B-Instruct-2507` (Fast 1-tok + Shared CoT, `margin < 0.97`, `1024 tok`) | `Qwen3-4B-Instruct-2507` (Fast 1-tok + Shared CoT, `margin < 0.97`, `1024 tok`) |
| Parameter Budget | **4.0B LLM** (`5.14B` all models combined `<= 7.0B`) | **4.0B LLM** (`6.57B` all models combined `<= 7.0B`) |
| Single-GPU Peak VRAM | **~6.8 GB** (or **9.15 GB** with `d1-2B`) | **9.15 GB** (fits cleanly on 1x 16 GB GPU) |

---

## Verified 596-Question Hard Marathon Results (Single Tesla T4 15 GB)

Evaluated across **596 real questions** (24 Vietnamese Heavy-KB Industrial amidst 2,966 chunks, 12 real Vietnamese schematic PNGs, 110 VMLU Vietnamese University Tech, 300 CyberMetric Expert Net/OT/Sec, 150 MMLU Hard CS/Security/EE) with **0 errors**:

| Configuration | Total (596 Qs) | In-KB VI (24) | Schematics (12) | VMLU VI (110) | CyberMetric (300) | MMLU CS/EE (150) | Stage-2 Rate | Fallbacks | E2E Wall Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage-1 Fast Only (`Qwen3-4B` + `d1` MM) | 79.87% (476) | 100.0% | 91.67% | 77.27% | 81.33% | 74.67% | 0% | 0 | 4.4 min |
| Uncalibrated Gate (`margin < 0.25`) | 80.03% (477) | 100.0% | 91.67% | 78.18% | 81.33% | 74.67% | 2.6% | 2 | 4.7 min |
| **Champion A Live (`margin < 0.98`, Shared `Qwen3-4B` CoT)** | **82.05% (489)** | **100.0%** | **91.67%** | **80.00%** | **82.67%** | **78.67%** | **14.4%** | **3 (3.6%)** | **8.9 min** |
| **Champion A Locked (`margin < 0.97`, paired exact)** | **82.21% (490)** | **100.0%** | **91.67%** | **80.00%** | **82.67%** | **79.33%** | **13.5%** | **3 (3.8%)** | **~8.5 min** |
| Champion B (`margin < 0.98`, Hybrid `LFM3-1.7B` Thinking) | 81.54% (486) | 100.0% | 91.67% | 80.91% | 81.67% | 78.00% | 14.4% | 34 (40.5%) | 15.2 min |

Full breakdown, CRAG lift (`+7.7%` on KB-overlapping CyberMetric questions), margin calibration curve, and VRAM telemetry are documented in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

---

## Quickstart

### 1. Local Development Setup

```bash
# Install with dev & GPU extras (uv recommended)
uv venv .venv && uv pip install --python .venv -e ".[dev]"

# Pull CPU OCRia-nano-1 weights once (~70 MB, SHA-256 verified)
lit models pull ocria-nano

# Configure local environment
cp .env.example .env

# Run offline compliance audit + full zero-GPU unit/integration suite
indrag audit-offline
pytest -q
```

### 2. Core CLI Commands

```bash
# Verify competition compliance against any preset
indrag audit-offline --env-file configs/competition_gpu_text.env
indrag audit-offline --env-file configs/competition_gpu_multimodal.env

# Ingest KB directory -> FAISS + BGE-M3 Sparse + BM25s + SQLite index
indrag ingest ./data/kb_sample --index ./data/index

# Batch solve an unlabeled MCQ file (crash-resilient checkpoint + CSV output)
indrag solve ./data/eval_sample/dev_benchmark.jsonl --index ./data/index --out ./results/predictions.csv

# Evaluate Accuracy, Recall@K, MRR, P50/P95 Latency, and Fallbacks
indrag eval ./data/eval_sample/dev_benchmark.jsonl --index ./data/index --out-dir ./results/eval

# Run 6-configuration RAG ablation study (generates ablation_summary.md)
indrag ablation ./data/eval_sample/dev_benchmark.jsonl --index ./data/index --out-dir ./results/ablation

# Launch FastAPI server + Vietnamese Jury Evidence Inspector UI
indrag serve --host 127.0.0.1 --port 8080
```

### 3. Isolated Offline Docker Stack (Competition Server)

```bash
# Preset A (Text-Only Champion)
cp configs/competition_gpu_text.env .env
docker compose --profile vllm up -d

# Preset B (Multimodal Schematics + d1-2B + Qwen3-4B)
cp configs/competition_gpu_multimodal.env .env
docker compose --profile vllm --profile d1 up -d
```

All containers run inside `offline_net` (`internal: true`) with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`, guaranteeing zero external internet egress.

---

## Repository Layout

```text
ai4industry-2026-rag/
├── .github/                  # CI workflow (ruff + pytest + compliance + compose), templates, dependabot
├── .claude/rules/            # Path-scoped engineering & compliance guardrails
├── configs/                  # Locked competition GPU presets (text & multimodal)
├── data/                     # Sample KB, dev_benchmark (24), VMLU-110, CyberMetric-100
├── docs/                     # Architecture, Benchmark Evidence, and Competition Runbook
├── harness/                  # Evaluator, 6-config ablation, compliance auditor, shootout drivers
├── results/                  # Verified JSON/JSONL benchmark artifacts (GTX 1650 & Kaggle T4)
├── scripts/                  # Local helper scripts (d1-2B server launcher)
├── src/indrag/               # Production Python package
│   ├── ingestion/            # LiteParse + OCRia-nano-1 (25p batch), table-atomic Parent-Child chunker
│   ├── retrieval/            # IndustrialTokenizer, BM25s, BGE-M3 Dense+Sparse, CRAG rerankers
│   ├── llm/                  # Zero-LangChain offline AsyncOpenAI client, logprobs, calibrated gate
│   ├── solver/               # Three-path AdaptiveMCQSolver (d1 MM / Fast 1-tok / Shared Deep CoT)
│   └── api/                  # FastAPI endpoints + single-file Vietnamese Jury Evidence Inspector
├── tests/                    # 18 zero-GPU deterministic unit & integration tests
├── AGENTS.md / CLAUDE.md     # Decentralized agent context & pstack engineering protocol
├── docker-compose.yml        # Air-gapped Docker Compose (`internal: true`)
├── Dockerfile                # Pre-baked offline container image
└── THIRD_PARTY_NOTICES.md    # Open-source & model license attributions
```

---

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): End-to-end design, Two-Phase VRAM handoff, 3-way RRF, CRAG, and bimodal logprob calibration.
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md): Full experimental progression from local GTX 1650 to Kaggle T4 596-question marathon.
- [docs/COMPETITION_RUNBOOK.md](docs/COMPETITION_RUNBOOK.md): Step-by-step operations playbook for Public Set (`01/12/2026`), Checkpoint, and Final Defense.
- [AGENTS.md](AGENTS.md): Repository engineering invariants, subsystem ownership, and verification commands.
- [SECURITY.md](SECURITY.md) & [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md): Offline enforcement guarantees and model licenses.
