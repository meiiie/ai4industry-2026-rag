"""CLI Entrypoint for AI4Industry Offline RAG-MCQ Engine (`indrag`)."""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import asdict
from pathlib import Path

from rich.console import Console
from rich.table import Table

from indrag.config import Settings
from indrag.pipeline import IndustrialRAGPipeline

console = Console()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="indrag",
        description="AI4Industry Challenge 2026 — Offline Industrial RAG-MCQ Engine (<=7B)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ingest
    p_ing = sub.add_parser("ingest", help="Parse KB directory (OCRia-1 VLM / LiteParse) and build FAISS + BM25s index")
    p_ing.add_argument("kb_dir", type=Path, help="Directory containing KB documents (PDF, MD, TXT, CSV, images)")
    p_ing.add_argument("--index", type=Path, default=None, help="Output index directory")
    p_ing.add_argument("--parser", choices=["auto", "ocria_vlm", "liteparse", "pymupdf"], default=None)
    p_ing.add_argument("--ocria-vlm-url", type=str, default=None, help="Local OCRia-1 server URL (e.g. http://127.0.0.1:8095/v1)")
    p_ing.add_argument("--embedding-backend", choices=["fastembed", "bge_m3", "ollama", "openai_compat", "hash"], default=None)
    p_ing.add_argument("--context-mode", choices=["heuristic", "llm", "none"], default=None)

    # solve
    p_solve = sub.add_parser("solve", help="Run batch inference on an MCQ dataset (JSONL/JSON/CSV)")
    p_solve.add_argument("dataset", type=Path, help="Input MCQ dataset file")
    p_solve.add_argument("--index", type=Path, default=None)
    p_solve.add_argument("--out", type=Path, default=Path("./results/predictions.csv"))
    p_solve.add_argument("--llm-backend", choices=["ollama", "vllm", "openai_compat", "mock"], default=None)
    p_solve.add_argument("--model", type=str, default=None)
    p_solve.add_argument("--embedding-backend", choices=["fastembed", "bge_m3", "ollama", "openai_compat", "hash"], default=None)
    p_solve.add_argument("--reranker-backend", choices=["fastembed", "torch_cross_encoder", "http_rerank", "d1_systemone", "none"], default=None)

    # eval
    p_eval = sub.add_parser("eval", help="Evaluate Accuracy, Recall@K, MRR, and P50/P95 Latency on a labeled set")
    p_eval.add_argument("dataset", type=Path)
    p_eval.add_argument("--index", type=Path, default=None)
    p_eval.add_argument("--out-dir", type=Path, default=Path("./results/eval"))
    p_eval.add_argument("--name", type=str, default="full_adaptive")
    p_eval.add_argument("--mode", choices=["hybrid", "bm25", "dense"], default="hybrid")
    p_eval.add_argument("--llm-backend", choices=["ollama", "vllm", "openai_compat", "mock"], default=None)
    p_eval.add_argument("--model", type=str, default=None)
    p_eval.add_argument("--embedding-backend", choices=["fastembed", "bge_m3", "ollama", "openai_compat", "hash"], default=None)
    p_eval.add_argument("--reranker-backend", choices=["fastembed", "torch_cross_encoder", "http_rerank", "d1_systemone", "none"], default=None)
    p_eval.add_argument("--no-deep", action="store_true", help="Disable Stage-2 Deep Pass")

    # eval-duel
    p_duel = sub.add_parser(
        "eval-duel",
        help="Honest Live Duel 90s evaluation harness (free-form, multi-select, T/F, Python PoT math)",
    )
    p_duel.add_argument("dataset", type=Path, help="JSONL file of LiveDuelCase test cases")
    p_duel.add_argument("--index", type=Path, default=None)
    p_duel.add_argument("--out-dir", type=Path, default=Path("./results/live_duel"))
    p_duel.add_argument("--name", type=str, default="live_duel")
    p_duel.add_argument("--llm-backend", choices=["ollama", "vllm", "openai_compat", "mock"], default=None)
    p_duel.add_argument("--model", type=str, default=None)
    p_duel.add_argument("--embedding-backend", choices=["fastembed", "bge_m3", "ollama", "openai_compat", "hash"], default=None)
    p_duel.add_argument("--reranker-backend", choices=["fastembed", "torch_cross_encoder", "http_rerank", "d1_systemone", "none"], default=None)

    # ablation
    p_abl = sub.add_parser("ablation", help="Run full 6-config ablation study for the 10%% technical report")
    p_abl.add_argument("dataset", type=Path)
    p_abl.add_argument("--index", type=Path, default=None)
    p_abl.add_argument("--out-dir", type=Path, default=Path("./results/ablation"))
    p_abl.add_argument("--llm-backend", choices=["ollama", "vllm", "openai_compat", "mock"], default=None)
    p_abl.add_argument("--model", type=str, default=None)
    p_abl.add_argument("--embedding-backend", choices=["fastembed", "bge_m3", "ollama", "openai_compat", "hash"], default=None)
    p_abl.add_argument("--reranker-backend", choices=["fastembed", "torch_cross_encoder", "http_rerank", "d1_systemone", "none"], default=None)

    # benchmark
    p_bench = sub.add_parser("benchmark", help="Benchmark local <=7B model latency & logprob support")
    p_bench.add_argument("--runs", type=int, default=3)
    p_bench.add_argument("--llm-backend", choices=["ollama", "vllm", "openai_compat", "mock"], default=None)
    p_bench.add_argument("--model", type=str, default=None)

    # audit-offline
    p_aud = sub.add_parser("audit-offline", help="Verify strict <=7B and 100%% offline competition compliance")
    p_aud.add_argument("--root", type=Path, default=Path("."))
    p_aud.add_argument("--env-file", type=Path, default=None, help="Optional .env preset file to validate")

    # serve
    p_srv = sub.add_parser("serve", help="Run FastAPI competition API + Jury Demo Evidence Dashboard")
    p_srv.add_argument("--host", type=str, default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8080)

    return parser


def _settings_from_args(args: argparse.Namespace) -> Settings:
    overrides = {}
    if getattr(args, "index", None) is not None:
        overrides["index_dir"] = args.index
    if getattr(args, "parser", None) is not None:
        overrides["parser_backend"] = args.parser
    if getattr(args, "ocria_vlm_url", None) is not None:
        overrides["ocria_vlm_base_url"] = args.ocria_vlm_url
    if getattr(args, "embedding_backend", None) is not None:
        overrides["embedding_backend"] = args.embedding_backend
    if getattr(args, "reranker_backend", None) is not None:
        overrides["reranker_backend"] = args.reranker_backend
    if getattr(args, "context_mode", None) is not None:
        overrides["context_enricher_mode"] = args.context_mode
    if getattr(args, "llm_backend", None) is not None:
        overrides["llm_backend"] = args.llm_backend
    if getattr(args, "model", None) is not None:
        overrides["llm_model"] = args.model
    return Settings(**overrides)


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.command == "audit-offline":
        from harness.compliance_audit import run_compliance_audit

        if args.env_file is not None and not args.env_file.is_file():
            console.print(f"[red]Env file not found: {args.env_file}[/red]")
            raise SystemExit(2)
        aud_settings = Settings(_env_file=args.env_file) if args.env_file else None
        report = run_compliance_audit(args.root, settings=aud_settings)
        title = (
            f"AI4Industry 2026 Offline Compliance Audit ({args.env_file})"
            if args.env_file
            else "AI4Industry 2026 Offline Compliance Audit"
        )
        table = Table(title=title)
        table.add_column("Check")
        table.add_column("Status")
        table.add_column("Detail")
        for c in report.checks:
            table.add_row(c.name, "[green]PASS[/green]" if c.passed else "[red]FAIL[/red]", c.detail)
        console.print(table)
        if not report.passed:
            raise SystemExit(1)
        return

    if args.command == "serve":
        import uvicorn

        uvicorn.run("indrag.api.server:app", host=args.host, port=args.port, reload=False)
        return

    cfg = _settings_from_args(args)

    if args.command == "ingest":
        pipe = IndustrialRAGPipeline(cfg)
        stats = asyncio.run(pipe.ingest_directory(args.kb_dir))
        console.print_json(json.dumps(asdict(stats), ensure_ascii=False))
        return

    if args.command == "solve":
        from harness.evaluator import load_mcq_dataset, save_predictions_csv

        pipe = IndustrialRAGPipeline(cfg)
        questions = load_mcq_dataset(args.dataset)
        ckpt = args.out.with_suffix(".checkpoint.jsonl")
        preds = asyncio.run(pipe.solve_batch(questions, checkpoint_path=ckpt))
        save_predictions_csv(preds, args.out)
        console.print(f"[green]Solved {len(preds)} questions -> {args.out}[/green]")
        return

    if args.command == "eval":
        from harness.evaluator import run_evaluation

        pipe = IndustrialRAGPipeline(cfg)
        report, _ = asyncio.run(
            run_evaluation(
                pipe,
                args.dataset,
                config_name=args.name,
                out_dir=args.out_dir,
                retrieval_mode=args.mode,
                adaptive_deep=not args.no_deep,
            )
        )
        console.print_json(json.dumps(asdict(report), ensure_ascii=False))
        return

    if args.command == "eval-duel":
        from harness.live_duel_harness import run_live_duel_eval

        pipe = IndustrialRAGPipeline(cfg)
        report, _ = asyncio.run(
            run_live_duel_eval(
                pipe,
                args.dataset,
                run_name=args.name,
                out_dir=args.out_dir,
            )
        )
        console.print_json(json.dumps(asdict(report), ensure_ascii=False))
        return

    if args.command == "ablation":
        from harness.evaluator import run_ablation_suite

        pipe = IndustrialRAGPipeline(cfg)
        reports = asyncio.run(run_ablation_suite(pipe, args.dataset, args.out_dir))
        table = Table(title="Ablation Study Summary")
        table.add_column("Config")
        table.add_column("Accuracy", justify="right")
        table.add_column("Recall@K", justify="right")
        table.add_column("Mean ms", justify="right")
        table.add_column("P95 ms", justify="right")
        for r in reports:
            rec = f"{r.retrieval_recall_at_k * 100:.1f}%" if r.retrieval_recall_at_k is not None else "-"
            table.add_row(
                r.config_name,
                f"{r.accuracy * 100:.1f}% ({r.correct}/{r.evaluated_with_gold})",
                rec,
                f"{r.mean_total_ms:.0f}",
                f"{r.p95_total_ms:.0f}",
            )
        console.print(table)
        console.print(f"[green]Saved Markdown report -> {args.out_dir / 'ablation_summary.md'}[/green]")
        return

    if args.command == "benchmark":
        from harness.benchmark_models import benchmark_local_model

        res = asyncio.run(benchmark_local_model(cfg, runs=args.runs))
        console.print_json(json.dumps(asdict(res), ensure_ascii=False))
        return


if __name__ == "__main__":
    main()
