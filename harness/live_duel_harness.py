"""Honest, Zero-Cheating Live Duel (90s) Evaluation Harness for AI4Industry 2026.

Evaluates `IndustrialRAGPipeline.ask_live()` (LiveQASolver + SafePythonSandbox +
Hybrid Retrieval + Reranker) under real on-site head-to-head duel conditions:
- Zero oracle hints passed to solver (only the raw free-form Vietnamese prompt).
- Covers all official BTC Slide 7 formats:
    1. Free-form technical & table lookup (negative signs, ohm/kΩ, subscripts)
    2. Single-choice & Multi-select (anti-false-positive checks)
    3. True/False (Đúng / Sai)
    4. Unseen numerical calculations (requires `python_verified=True` via SafePythonSandbox)
    5. Diagram/schematic lookup (e.g., 10BASE5 Mermaid annotations)
- Deterministic regex + anti-hallucination grading (no soft LLM-as-judge inflation).
- Tracks Page Near±1@K Recall, 90s SLA pass rate, Python PoT verification rate,
  and logs EVERY failure verbatim for honest error analysis.
"""

from __future__ import annotations

import json
import re
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from indrag.pipeline import IndustrialRAGPipeline
from indrag.solver.live_qa_solver import LiveQARequest


@dataclass
class LiveDuelCase:
    id: str
    category: str
    prompt: str
    gold_pages: list[int] = field(default_factory=list)
    must_match_all: list[str] = field(default_factory=list)
    must_match_any: list[str] = field(default_factory=list)
    must_not_match: list[str] = field(default_factory=list)
    require_python_verified: bool = False
    note: str = ""


@dataclass
class LiveDuelItemResult:
    id: str
    category: str
    passed: bool
    within_90s: bool
    page_hit_near1: bool | None
    detected_type: str
    mode_used: str
    python_verified: bool
    total_ms: float
    retrieval_ms: float
    llm_ms: float
    python_ms: float
    retrieved_pages: list[int]
    gold_pages: list[int]
    failed_rules: list[str]
    answer: str
    python_output: str | None = None
    python_error: str | None = None
    prompt: str = ""


@dataclass
class LiveDuelReport:
    run_name: str
    total_cases: int
    passed_cases: int
    accuracy: float
    within_90s_rate: float
    page_recall_near1: float | None
    python_calc_total: int
    python_calc_verified: int
    mean_total_ms: float
    p50_total_ms: float
    p95_total_ms: float
    wall_time_sec: float
    per_category: dict[str, dict[str, Any]] = field(default_factory=dict)
    failures: list[dict[str, Any]] = field(default_factory=list)


def load_live_duel_cases(path: Path) -> list[LiveDuelCase]:
    p = Path(path)
    cases: list[LiveDuelCase] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        raw = json.loads(line)
        cases.append(
            LiveDuelCase(
                id=str(raw["id"]),
                category=str(raw.get("category", "freeform")),
                prompt=str(raw["prompt"]),
                gold_pages=[int(x) for x in raw.get("gold_pages", [])],
                must_match_all=list(raw.get("must_match_all", [])),
                must_match_any=list(raw.get("must_match_any", [])),
                must_not_match=list(raw.get("must_not_match", [])),
                require_python_verified=bool(raw.get("require_python_verified", False)),
                note=str(raw.get("note", "")),
            )
        )
    return cases


def grade_live_duel_answer(
    case: LiveDuelCase,
    answer: str,
    *,
    python_verified: bool,
) -> tuple[bool, list[str]]:
    """Deterministic, auditable grading against required patterns and forbidden hallucinations."""
    failed: list[str] = []
    text = answer or ""

    for pat in case.must_match_all:
        if not re.search(pat, text, flags=re.IGNORECASE | re.DOTALL):
            failed.append(f"MISSING:{pat}")

    if case.must_match_any:
        if not any(re.search(pat, text, flags=re.IGNORECASE | re.DOTALL) for pat in case.must_match_any):
            failed.append(f"MISSING_ANY:{case.must_match_any}")

    for pat in case.must_not_match:
        if re.search(pat, text, flags=re.IGNORECASE | re.DOTALL):
            failed.append(f"FORBIDDEN_MATCH:{pat}")

    if case.require_python_verified and not python_verified:
        failed.append("PYTHON_NOT_VERIFIED")

    return len(failed) == 0, failed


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


async def run_live_duel_eval(
    pipeline: IndustrialRAGPipeline,
    dataset_path: Path,
    *,
    run_name: str = "live_duel",
    out_dir: Path | None = None,
    top_k: int = 6,
) -> tuple[LiveDuelReport, list[LiveDuelItemResult]]:
    """Run honest end-to-end Live Duel evaluation across all cases."""
    cases = load_live_duel_cases(dataset_path)
    results: list[LiveDuelItemResult] = []
    t_wall = time.perf_counter()

    for case in cases:
        resp = await pipeline.ask_live(LiveQARequest(prompt=case.prompt, mode="auto", top_k=top_k))
        passed, failed_rules = grade_live_duel_answer(
            case,
            resp.answer,
            python_verified=resp.python_verified,
        )
        ret_pages = [int(ch.page_number) for ch in resp.retrieved_chunks]
        page_hit: bool | None = None
        if case.gold_pages:
            page_hit = any(abs(rp - gp) <= 1 for rp in ret_pages for gp in case.gold_pages)

        results.append(
            LiveDuelItemResult(
                id=case.id,
                category=case.category,
                passed=passed,
                within_90s=resp.total_ms <= 90_000.0,
                page_hit_near1=page_hit,
                detected_type=resp.detected_type,
                mode_used=resp.mode_used,
                python_verified=resp.python_verified,
                total_ms=resp.total_ms,
                retrieval_ms=resp.retrieval_ms,
                llm_ms=resp.llm_ms,
                python_ms=resp.python_ms,
                retrieved_pages=ret_pages,
                gold_pages=case.gold_pages,
                failed_rules=failed_rules,
                answer=resp.answer,
                python_output=resp.python_output,
                python_error=resp.python_error,
                prompt=case.prompt,
            )
        )

    wall_sec = round(time.perf_counter() - t_wall, 2)
    total = len(results)
    passed_cnt = sum(1 for r in results if r.passed)
    within_90s_cnt = sum(1 for r in results if r.within_90s)
    page_annotated = [r for r in results if r.page_hit_near1 is not None]
    page_recall = (
        round(sum(1 for r in page_annotated if r.page_hit_near1) / len(page_annotated), 4)
        if page_annotated
        else None
    )
    calc_cases = [c for c in cases if c.require_python_verified]
    calc_ids = {c.id for c in calc_cases}
    calc_verified = sum(1 for r in results if r.id in calc_ids and r.python_verified)

    latencies = [r.total_ms for r in results]
    cat_map: dict[str, dict[str, int]] = {}
    for r in results:
        entry = cat_map.setdefault(r.category, {"passed": 0, "total": 0})
        entry["total"] += 1
        if r.passed:
            entry["passed"] += 1

    per_cat = {
        k: {"passed": v["passed"], "total": v["total"], "accuracy": round(v["passed"] / max(1, v["total"]), 4)}
        for k, v in sorted(cat_map.items())
    }
    failures = [
        {
            "id": r.id,
            "category": r.category,
            "failed_rules": r.failed_rules,
            "gold_pages": r.gold_pages,
            "retrieved_pages": r.retrieved_pages,
            "python_verified": r.python_verified,
            "python_error": r.python_error,
            "total_ms": r.total_ms,
            "prompt": r.prompt,
            "answer": r.answer,
        }
        for r in results
        if not r.passed
    ]

    report = LiveDuelReport(
        run_name=run_name,
        total_cases=total,
        passed_cases=passed_cnt,
        accuracy=round(passed_cnt / max(1, total), 4),
        within_90s_rate=round(within_90s_cnt / max(1, total), 4),
        page_recall_near1=page_recall,
        python_calc_total=len(calc_cases),
        python_calc_verified=calc_verified,
        mean_total_ms=round(statistics.fmean(latencies), 2) if latencies else 0.0,
        p50_total_ms=_percentile(latencies, 50),
        p95_total_ms=_percentile(latencies, 95),
        wall_time_sec=wall_sec,
        per_category=per_cat,
        failures=failures,
    )

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{run_name}_report.json").write_text(
            json.dumps(asdict(report), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        with (out_dir / f"{run_name}_items.jsonl").open("w", encoding="utf-8") as fh:
            for item in results:
                fh.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")

    return report, results
