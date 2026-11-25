"""Comprehensive 3-Model & Real Public Benchmark Shootout for AI4Industry Challenge 2026.

Evaluates head-to-head on REAL unseen public benchmarks + Heavy Industrial KB (~2,000+ chunks):
1. Heavy-KB Vietnamese Industrial Troubleshooting (24 Qs amidst 2,000+ distractor chunks)
   + 6-config RAG Ablation Study.
2. VMLU Vietnamese University Tech MCQs (110 REAL Vietnamese MCQs across Computer Network,
   Computer Architecture, Operating System, Electrical Engineering, Applied Informatics, Metrology).
3. CyberMetric Network/OT/Security MCQs (100 REAL expert-verified MCQs: Zero-Shot vs Heavy RAG
   grounded in 316-page NIST SP 800-82r3 + 400 CCNA docs + 516 ICSThreatQA docs).

Models compared (all strictly <= 7B, 100% offline):
- LiquidAI/LFM3-1.7B (1.73B, Q4_K_M on llama.cpp Vulkan GPU)
- qwen3:4b-instruct-2507-q4_K_M (4.0B, Q4_K_M on Ollama GPU)
- gemma3:4b (4.0B, Q4_K_M on Ollama GPU)
"""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from harness.evaluator import run_evaluation
from indrag.config import Settings
from indrag.pipeline import IndustrialRAGPipeline
from indrag.retrieval.embeddings import FastEmbedder
from indrag.retrieval.reranker import FastEmbedCrossEncoderReranker, NoOpReranker

ROOT = Path(__file__).resolve().parents[1]
INDEX_HEAVY = ROOT / "data" / "index_heavy"
OUT_DIR = ROOT / "results" / "shootout_2026"

MODELS = [
    {
        "tag": "LFM3-1.7B",
        "backend": "openai_compat",
        "base_url": "http://127.0.0.1:8081/v1",
        "model": "LiquidAI/LFM3-1.7B",
        "params_b": 1.73,
    },
    {
        "tag": "Qwen3-4B-Instruct-2507",
        "backend": "ollama",
        "base_url": "http://127.0.0.1:11434/v1",
        "model": "qwen3:4b-instruct-2507-q4_K_M",
        "params_b": 4.0,
    },
    {
        "tag": "Gemma3-4B",
        "backend": "ollama",
        "base_url": "http://127.0.0.1:11434/v1",
        "model": "gemma3:4b",
        "params_b": 4.0,
    },
]


def _make_pipeline(
    model_cfg: dict[str, Any],
    embedder: FastEmbedder,
    reranker: Any,
    *,
    max_context_chars: int = 3600,
    rerank_top_k: int = 4,
    adaptive_deep: bool = True,
) -> IndustrialRAGPipeline:
    cfg = Settings(
        offline_only=True,
        index_dir=INDEX_HEAVY,
        embedding_backend="fastembed",
        embedding_model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        fastembed_cache_dir=ROOT / ".models_cache",
        reranker_backend="none" if isinstance(reranker, NoOpReranker) else "fastembed",
        reranker_model="BAAI/bge-reranker-v2-m3-int8",
        rrf_top_k=10,
        rerank_top_k=rerank_top_k,
        rerank_max_chars=750,
        max_context_chars=max_context_chars,
        use_choice_aware=True,
        use_parent_expansion=True,
        llm_backend=model_cfg["backend"],
        llm_base_url=model_cfg["base_url"],
        llm_model=model_cfg["model"],
        llm_declared_params_b=model_cfg["params_b"],
        llm_temperature=0.0,
        llm_concurrency=1,
        adaptive_deep_enabled=adaptive_deep,
        logprob_margin_threshold=0.97,
        retrieval_confidence_threshold=0.45,
        deep_max_tokens=1024,
    )
    pipe = IndustrialRAGPipeline(cfg, embedder=embedder, reranker=reranker)
    pipe.load_index()
    return pipe


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=str, default="all", help="Comma-separated model tags or 'all'")
    parser.add_argument("--with-ablation", action="store_true", help="Run 6-config heavy-KB ablation on Qwen3-4B")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = OUT_DIR / "shootout_summary.json"
    if summary_path.exists():
        summary: dict[str, list[dict[str, Any]]] = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        summary = {
            "heavy_kb_vi_24": [],
            "vmlu_vi_tech_110": [],
            "cybermetric_100": [],
            "heavy_kb_ablation_qwen3": [],
        }

    selected_tags = None if args.models == "all" else {t.strip() for t in args.models.split(",") if t.strip()}
    run_models = [m for m in MODELS if selected_tags is None or m["tag"] in selected_tags]

    embedder = FastEmbedder(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        batch_size=64,
        cache_dir=ROOT / ".models_cache",
    )
    noop_reranker = NoOpReranker()
    bge_reranker = FastEmbedCrossEncoderReranker(
        "BAAI/bge-reranker-v2-m3-int8",
        cache_dir=ROOT / ".models_cache",
    )

    dev_24 = ROOT / "data" / "eval_sample" / "dev_benchmark.jsonl"
    vmlu_110 = ROOT / "data" / "public_benchmarks" / "vmlu_vi_tech.jsonl"
    cyber_100 = ROOT / "data" / "public_benchmarks" / "cybermetric_100.jsonl"

    def _upsert(bucket: str, row: dict[str, Any], key_fields: tuple[str, ...]) -> None:
        summary[bucket] = [
            x for x in summary[bucket] if not all(x.get(k) == row.get(k) for k in key_fields)
        ]
        summary[bucket].append(row)

    print("\n=== [1/4] Heavy-KB Vietnamese Industrial Troubleshooting (24 Qs amidst 2,966 chunks) ===")
    for m in run_models:
        pipe_no = _make_pipeline(m, embedder, noop_reranker, adaptive_deep=False)
        rep_no, _ = await run_evaluation(
            pipe_no, dev_24, config_name=f"dev24_zeroshot_{m['tag']}", out_dir=OUT_DIR, disable_rag=True, adaptive_deep=False
        )
        pipe_rag = _make_pipeline(m, embedder, bge_reranker, adaptive_deep=True)
        rep_rag, _ = await run_evaluation(
            pipe_rag, dev_24, config_name=f"dev24_heavyrag_{m['tag']}", out_dir=OUT_DIR, adaptive_deep=True
        )
        for rep, mode_lbl in [(rep_no, "Zero-Shot (No RAG)"), (rep_rag, "Heavy RAG + Rerank + Adaptive")]:
            print(
                f"  {m['tag']:22s} | {mode_lbl:30s} | Acc={rep.accuracy*100:5.1f}% ({rep.correct}/{rep.evaluated_with_gold}) "
                f"| R@4={f'{rep.retrieval_recall_at_k*100:.0f}%' if rep.retrieval_recall_at_k is not None else '-':>4s} "
                f"| LLM={rep.mean_llm_ms:6.0f}ms | Wall={rep.wall_time_sec:5.1f}s | Routes={rep.route_counts}",
                flush=True,
            )
            _upsert("heavy_kb_vi_24", {"model": m["tag"], "params_b": m["params_b"], "mode": mode_lbl, **asdict(rep)}, ("model", "mode"))

    print("\n=== [2/4] REAL Public Benchmark: VMLU Vietnamese University Tech (110 MCQs) ===")
    for m in run_models:
        pipe_zs = _make_pipeline(m, embedder, noop_reranker, adaptive_deep=False)
        rep_zs, _ = await run_evaluation(
            pipe_zs, vmlu_110, config_name=f"vmlu110_zeroshot_{m['tag']}", out_dir=OUT_DIR, disable_rag=True, adaptive_deep=False
        )
        pipe_rag = _make_pipeline(m, embedder, noop_reranker, adaptive_deep=False)
        rep_rag, _ = await run_evaluation(
            pipe_rag, vmlu_110, config_name=f"vmlu110_rag_{m['tag']}", out_dir=OUT_DIR, adaptive_deep=False
        )
        for rep, mode_lbl in [(rep_zs, "Zero-Shot (Fast Logprob)"), (rep_rag, "Heavy RAG (Hybrid RRF)")]:
            print(
                f"  {m['tag']:22s} | {mode_lbl:25s} | Acc={rep.accuracy*100:5.1f}% ({rep.correct}/{rep.evaluated_with_gold}) "
                f"| LLM={rep.mean_llm_ms:6.0f}ms | P95={rep.p95_total_ms:6.0f}ms | Wall={rep.wall_time_sec:5.1f}s",
                flush=True,
            )
            _upsert("vmlu_vi_tech_110", {"model": m["tag"], "params_b": m["params_b"], "mode": mode_lbl, **asdict(rep)}, ("model", "mode"))

    print("\n=== [3/4] REAL Public Benchmark: CyberMetric Net/OT/Sec (100 Expert MCQs — Zero-Shot vs NIST+CCNA+ICS RAG) ===")
    for m in run_models:
        pipe_zs = _make_pipeline(m, embedder, noop_reranker, adaptive_deep=False)
        rep_zs, _ = await run_evaluation(
            pipe_zs, cyber_100, config_name=f"cyber100_zeroshot_{m['tag']}", out_dir=OUT_DIR, disable_rag=True, adaptive_deep=False
        )
        pipe_rag = _make_pipeline(m, embedder, noop_reranker, adaptive_deep=True)
        rep_rag, _ = await run_evaluation(
            pipe_rag, cyber_100, config_name=f"cyber100_rag_{m['tag']}", out_dir=OUT_DIR, adaptive_deep=True
        )
        for rep, mode_lbl in [(rep_zs, "Zero-Shot (Fast Logprob)"), (rep_rag, "Heavy RAG (NIST+CCNA+ICS)")]:
            print(
                f"  {m['tag']:22s} | {mode_lbl:25s} | Acc={rep.accuracy*100:5.1f}% ({rep.correct}/{rep.evaluated_with_gold}) "
                f"| LLM={rep.mean_llm_ms:6.0f}ms | Wall={rep.wall_time_sec:5.1f}s | Routes={rep.route_counts}",
                flush=True,
            )
            _upsert("cybermetric_100", {"model": m["tag"], "params_b": m["params_b"], "mode": mode_lbl, **asdict(rep)}, ("model", "mode"))

    if args.with_ablation:
        print("\n=== [4/4] 6-Config RAG Ablation Study on Heavy Index (2,966 chunks) with Qwen3-4B ===")
        qwen_cfg = MODELS[1]
        ablation_specs = [
            ("1_zero_shot_no_rag", noop_reranker, {"disable_rag": True, "adaptive_deep": False}),
            ("2_bm25_only", noop_reranker, {"retrieval_mode": "bm25", "use_reranker": False, "use_choice_aware": False, "adaptive_deep": False}),
            ("3_dense_only", noop_reranker, {"retrieval_mode": "dense", "use_reranker": False, "use_choice_aware": False, "adaptive_deep": False}),
            ("4_hybrid_rrf", noop_reranker, {"retrieval_mode": "hybrid", "use_reranker": False, "use_choice_aware": False, "adaptive_deep": False}),
            ("5_hybrid_rerank_choice_fast", bge_reranker, {"retrieval_mode": "hybrid", "use_reranker": True, "use_choice_aware": True, "adaptive_deep": False}),
            ("6_full_adaptive_fast_deep", bge_reranker, {"retrieval_mode": "hybrid", "use_reranker": True, "use_choice_aware": True, "adaptive_deep": True}),
        ]
        summary["heavy_kb_ablation_qwen3"] = []
        for name, rr, kwargs in ablation_specs:
            pipe_ab = _make_pipeline(qwen_cfg, embedder, rr, adaptive_deep=kwargs.get("adaptive_deep", False))
            rep, _ = await run_evaluation(pipe_ab, dev_24, config_name=f"ablation_{name}", out_dir=OUT_DIR, **kwargs)
            print(
                f"  {name:28s} | Acc={rep.accuracy*100:5.1f}% ({rep.correct}/{rep.evaluated_with_gold}) "
                f"| R@4={f'{rep.retrieval_recall_at_k*100:.1f}%' if rep.retrieval_recall_at_k is not None else '-':>5s} "
                f"| MRR={f'{rep.retrieval_mrr:.3f}' if rep.retrieval_mrr is not None else '-':>5s} "
                f"| Ret={rep.mean_retrieval_ms:6.0f}ms | LLM={rep.mean_llm_ms:5.0f}ms",
                flush=True,
            )
            summary["heavy_kb_ablation_qwen3"].append(asdict(rep))

    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nSAVED FULL SHOOTOUT SUMMARY ->", summary_path, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
