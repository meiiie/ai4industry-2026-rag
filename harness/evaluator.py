"""Full Evaluation & Ablation Harness for AI4Industry Challenge 2026.

Computes:
- Overall & per-category MCQ accuracy (70% rubric)
- Mean / P50 / P95 latency & throughput + crash count (15% rubric)
- Retrieval Recall@K & MRR (when `source_doc` ground-truth is annotated)
- Fast vs Deep route distribution & token usage
- Automated multi-config Ablation Suite table (ready for 10% technical report!)
"""

from __future__ import annotations

import csv
import json
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from indrag.pipeline import IndustrialRAGPipeline
from indrag.schemas import ChoiceLetter, MCQPrediction, MCQQuestion


def load_mcq_dataset(path: Path) -> list[MCQQuestion]:
    """Load MCQ dataset from `.jsonl`, `.json`, or `.csv`."""
    p = Path(path)
    ext = p.suffix.lower()
    raw_items: list[dict[str, Any]] = []

    if ext == ".jsonl":
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                raw_items.append(json.loads(line))
    elif ext == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        raw_items = data if isinstance(data, list) else data.get("questions", data.get("items", []))
    elif ext == ".csv":
        with p.open("r", encoding="utf-8-sig", newline="") as fh:
            raw_items = list(csv.DictReader(fh))
    else:
        raise ValueError(f"Unsupported dataset extension: {ext}")

    questions: list[MCQQuestion] = []
    for idx, item in enumerate(raw_items, start=1):
        qid = str(item.get("id") or item.get("question_id") or f"Q{idx:04d}")
        q_text = str(item.get("question") or item.get("prompt") or item.get("stem") or "").strip()

        if isinstance(item.get("options"), dict):
            opts = {k.upper(): str(v).strip() for k, v in item["options"].items() if k.upper() in ("A", "B", "C", "D")}
        elif isinstance(item.get("choices"), list) and len(item["choices"]) >= 4:
            opts = {
                "A": str(item["choices"][0]).strip(),
                "B": str(item["choices"][1]).strip(),
                "C": str(item["choices"][2]).strip(),
                "D": str(item["choices"][3]).strip(),
            }
        else:
            opts = {
                k: str(item.get(k) or item.get(f"option_{k.lower()}") or item.get(k.lower()) or "").strip()
                for k in ("A", "B", "C", "D")
            }

        raw_ans = item.get("answer") or item.get("label") or item.get("correct_answer")
        ans: ChoiceLetter | None = None
        if raw_ans is not None and str(raw_ans).strip():
            s = str(raw_ans).strip().upper()
            if s in ("A", "B", "C", "D"):
                ans = s  # type: ignore[assignment]
            elif s in ("0", "1", "2", "3"):
                ans = ("A", "B", "C", "D")[int(s)]  # type: ignore[assignment]

        # Resolve optional multimodal schematic image paths (supports `image_paths` list or `image` string)
        raw_imgs: list[str] = []
        if isinstance(item.get("image_paths"), list):
            raw_imgs = [str(x).strip() for x in item["image_paths"] if str(x).strip()]
        elif item.get("image"):
            raw_imgs = [str(item["image"]).strip()]
        resolved_imgs: list[str] = []
        for raw_p in raw_imgs:
            img_p = Path(raw_p)
            if not img_p.is_absolute():
                candidate = (p.parent / img_p).resolve()
                resolved_imgs.append(str(candidate) if candidate.exists() else raw_p)
            else:
                resolved_imgs.append(str(img_p))

        questions.append(
            MCQQuestion(
                id=qid,
                question=q_text,
                options=opts,  # type: ignore[arg-type]
                answer=ans,
                category=str(item.get("category") or item.get("domain") or "general"),
                source_doc=item.get("source_doc"),
                image_paths=resolved_imgs,
                metadata={
                    k: v
                    for k, v in item.items()
                    if k
                    not in {
                        "id",
                        "question_id",
                        "question",
                        "prompt",
                        "stem",
                        "options",
                        "choices",
                        "A",
                        "B",
                        "C",
                        "D",
                        "answer",
                        "label",
                        "correct_answer",
                        "category",
                        "domain",
                        "source_doc",
                        "image",
                        "image_paths",
                    }
                },
            )
        )
    return questions


def save_predictions_csv(predictions: list[MCQPrediction], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["id", "answer", "route_taken", "confidence_margin", "retrieval_confidence", "total_ms"])
        for p in predictions:
            writer.writerow([p.id, p.predicted_answer, p.route_taken, p.confidence_margin, p.retrieval_confidence, p.total_ms])


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(ordered) - 1)
    if f == c:
        return round(ordered[f], 2)
    return round(ordered[f] + (ordered[c] - ordered[f]) * (k - f), 2)


@dataclass
class EvalReport:
    config_name: str
    total_questions: int
    evaluated_with_gold: int
    correct: int
    accuracy: float
    parseable_rate: float
    error_count: int
    fallback_count: int
    mean_total_ms: float
    p50_total_ms: float
    p95_total_ms: float
    mean_retrieval_ms: float
    mean_llm_ms: float
    wall_time_sec: float
    retrieval_recall_at_k: float | None = None
    retrieval_mrr: float | None = None
    route_counts: dict[str, int] = field(default_factory=dict)
    per_category_accuracy: dict[str, dict[str, Any]] = field(default_factory=dict)
    wrong_examples: list[dict[str, Any]] = field(default_factory=list)


def compute_metrics(
    config_name: str,
    questions: list[MCQQuestion],
    predictions: list[MCQPrediction],
    wall_time_sec: float,
) -> EvalReport:
    pred_map = {p.id: p for p in predictions}
    total = len(questions)
    with_gold = 0
    correct = 0
    errors = 0
    parseable = 0

    total_latencies: list[float] = []
    ret_latencies: list[float] = []
    llm_latencies: list[float] = []
    route_counts: dict[str, int] = {}
    cat_stats: dict[str, dict[str, int]] = {}
    wrong_examples: list[dict[str, Any]] = []

    source_annotated = 0
    source_hits = 0
    rr_sum = 0.0

    for q in questions:
        p = pred_map.get(q.id)
        if p is None:
            errors += 1
            continue
        if p.error:
            errors += 1
        if p.predicted_answer in ("A", "B", "C", "D"):
            parseable += 1

        total_latencies.append(p.total_ms)
        ret_latencies.append(p.retrieval_ms)
        llm_latencies.append(p.llm_ms)
        route_counts[p.route_taken] = route_counts.get(p.route_taken, 0) + 1

        if q.source_doc:
            source_annotated += 1
            expected = q.source_doc.lower()
            hit_rank = 0
            for rank, ch in enumerate(p.retrieved_chunks, start=1):
                if expected in ch.doc_id.lower() or expected in ch.doc_title.lower():
                    hit_rank = rank
                    break
            if hit_rank > 0:
                source_hits += 1
                rr_sum += 1.0 / hit_rank

        if q.answer is not None:
            with_gold += 1
            cat = cat_stats.setdefault(q.category, {"correct": 0, "total": 0})
            cat["total"] += 1
            if p.predicted_answer == q.answer:
                correct += 1
                cat["correct"] += 1
            else:
                wrong_examples.append(
                    {
                        "id": q.id,
                        "category": q.category,
                        "gold": q.answer,
                        "predicted": p.predicted_answer,
                        "route": p.route_taken,
                        "retrieval_conf": p.retrieval_confidence,
                        "top_doc": p.retrieved_chunks[0].doc_title if p.retrieved_chunks else None,
                        "question": q.question[:160],
                    }
                )

    per_cat = {
        k: {
            "correct": v["correct"],
            "total": v["total"],
            "accuracy": round(v["correct"] / max(1, v["total"]), 4),
        }
        for k, v in sorted(cat_stats.items())
    }

    return EvalReport(
        config_name=config_name,
        total_questions=total,
        evaluated_with_gold=with_gold,
        correct=correct,
        accuracy=round(correct / max(1, with_gold), 4) if with_gold else 0.0,
        parseable_rate=round(parseable / max(1, total), 4),
        error_count=errors,
        fallback_count=route_counts.get("fallback", 0),
        mean_total_ms=round(statistics.fmean(total_latencies), 2) if total_latencies else 0.0,
        p50_total_ms=_percentile(total_latencies, 50),
        p95_total_ms=_percentile(total_latencies, 95),
        mean_retrieval_ms=round(statistics.fmean(ret_latencies), 2) if ret_latencies else 0.0,
        mean_llm_ms=round(statistics.fmean(llm_latencies), 2) if llm_latencies else 0.0,
        wall_time_sec=round(wall_time_sec, 2),
        retrieval_recall_at_k=round(source_hits / source_annotated, 4) if source_annotated else None,
        retrieval_mrr=round(rr_sum / source_annotated, 4) if source_annotated else None,
        route_counts=route_counts,
        per_category_accuracy=per_cat,
        wrong_examples=wrong_examples[:20],
    )


async def run_evaluation(
    pipeline: IndustrialRAGPipeline,
    dataset_path: Path,
    *,
    config_name: str = "full_adaptive",
    out_dir: Path | None = None,
    **solve_kwargs: Any,
) -> tuple[EvalReport, list[MCQPrediction]]:
    questions = load_mcq_dataset(dataset_path)
    t0 = time.perf_counter()
    preds = await pipeline.solve_batch(questions, **solve_kwargs)
    wall_sec = time.perf_counter() - t0
    report = compute_metrics(config_name, questions, preds, wall_sec)

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{config_name}_report.json").write_text(
            json.dumps(asdict(report), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        save_predictions_csv(preds, out_dir / f"{config_name}_predictions.csv")

    return report, preds


async def run_ablation_suite(
    pipeline: IndustrialRAGPipeline,
    dataset_path: Path,
    out_dir: Path,
) -> list[EvalReport]:
    """Run controlled ablations for the 10% technical report."""
    configs: list[tuple[str, dict[str, Any]]] = [
        ("1_zero_shot_no_rag", {"disable_rag": True, "adaptive_deep": False}),
        ("2_bm25_only", {"retrieval_mode": "bm25", "use_reranker": False, "use_choice_aware": False, "adaptive_deep": False}),
        ("3_dense_only", {"retrieval_mode": "dense", "use_reranker": False, "use_choice_aware": False, "adaptive_deep": False}),
        ("4_hybrid_rrf", {"retrieval_mode": "hybrid", "use_reranker": False, "use_choice_aware": False, "adaptive_deep": False}),
        ("5_hybrid_rerank_choice_fast", {"retrieval_mode": "hybrid", "use_reranker": True, "use_choice_aware": True, "adaptive_deep": False}),
        ("6_full_adaptive_fast_deep", {"retrieval_mode": "hybrid", "use_reranker": True, "use_choice_aware": True, "adaptive_deep": True}),
    ]

    reports: list[EvalReport] = []
    for name, kwargs in configs:
        rep, _ = await run_evaluation(
            pipeline,
            dataset_path,
            config_name=name,
            out_dir=out_dir,
            **kwargs,
        )
        reports.append(rep)

    md_lines = [
        "# Ablation Study Report — AI4Industry RAG-MCQ",
        "",
        "| Configuration | Accuracy | Correct | Recall@K | MRR | Mean ms | P95 ms | Ret ms | LLM ms | Errors |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in reports:
        rec = f"{r.retrieval_recall_at_k * 100:.1f}%" if r.retrieval_recall_at_k is not None else "-"
        mrr = f"{r.retrieval_mrr:.3f}" if r.retrieval_mrr is not None else "-"
        md_lines.append(
            f"| `{r.config_name}` | **{r.accuracy * 100:.1f}%** | {r.correct}/{r.evaluated_with_gold} | "
            f"{rec} | {mrr} | {r.mean_total_ms:.0f} | {r.p95_total_ms:.0f} | "
            f"{r.mean_retrieval_ms:.0f} | {r.mean_llm_ms:.0f} | {r.error_count} |"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ablation_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return reports
