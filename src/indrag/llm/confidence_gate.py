"""Dual Confidence Gate (Adapted from Wiii `HybridConfidenceEvaluator`, MIT License).

Zero-LLM (<1ms) gate combining:
1. Retrieval evidence confidence (cross-encoder / RRF top scores + technical-code match ratio).
2. Choice probability margin (`p1 - p2`) from Stage 1 Fast Pass + complex-question triggers
   (multi-step subnetting, raw multi-line logs, negation traps like "KHÔNG đúng" / "ngoại trừ").
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from indrag.schemas import ChoiceLetter, MCQQuestion, RetrievedChunk

_HARD_QUESTION_HINTS = (
    re.compile(r"\b(?:không\s+đúng|ngoại\s+trừ|sai|ngoài\s+trừ|except|not\s+true|incorrect)\b", re.I),
    re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}/\d{1,2}\b"),          # Subnet / CIDR math
    re.compile(r"(?:log|syslog|dmesg|traceback|wireshark|pcap)", re.I),
    re.compile(r"\b(?:thứ\s+tự|đầu\s+tiên|first\s+step|root\s+cause|nguyên\s+nhân\s+gốc)\b", re.I),
    # Calculation / base-conversion / code-trace triggers (measured +20% with Deep thinking)
    re.compile(r"(?:\((?:2|8|10|16)\)|nhị\s+phân|thập\s+lục\s+phân|bát\s+phân)", re.I),
    re.compile(r"(?:\bint\s+[a-z]|for\s*\(|\+\+|--|\?\s*\d+\s*:)", re.I),
    re.compile(r"\b(?:sai\s+số|tính\s+toán|công\s+suất|hiệu\s+suất|điện\s+trở\s+tương\s+đương)\b", re.I),
)


@dataclass
class GateDecision:
    retrieval_confidence: float
    logprob_margin: float
    should_escalate_deep: bool
    reasons: list[str]


def compute_retrieval_confidence(
    chunks: list[RetrievedChunk],
    query_codes: list[str],
) -> float:
    """Fast zero-LLM score in [0.0, 1.0] measuring evidence quality."""
    if not chunks:
        return 0.0
    top1 = chunks[0].rerank_score if chunks[0].rerank_score > 0 else chunks[0].final_score
    top3_avg = sum(
        (c.rerank_score if c.rerank_score > 0 else c.final_score) for c in chunks[:3]
    ) / min(3, len(chunks))

    code_ratio = 0.0
    if query_codes:
        matched_set = {m.lower() for c in chunks[:5] for m in c.matched_codes}
        code_ratio = len(matched_set) / max(1, len(query_codes))
        score = 0.55 * top1 + 0.25 * top3_avg + 0.20 * code_ratio
    else:
        score = 0.65 * top1 + 0.35 * top3_avg

    return round(max(0.0, min(1.0, score)), 4)


def compute_logprob_margin(choice_probs: dict[ChoiceLetter, float]) -> float:
    if len(choice_probs) < 2:
        return 0.0
    vals = sorted(choice_probs.values(), reverse=True)
    return round(vals[0] - vals[1], 4)


def is_complex_question(mcq: MCQQuestion) -> bool:
    """Detect negation traps, subnet calculations, or multi-line log diagnostics."""
    q = mcq.question
    if len(q) >= 360 or q.count("\n") >= 3:
        return True
    return any(p.search(q) for p in _HARD_QUESTION_HINTS)


def evaluate_adaptive_gate(
    *,
    mcq: MCQQuestion,
    chunks: list[RetrievedChunk],
    query_codes: list[str],
    choice_probs: dict[ChoiceLetter, float],
    has_logprobs: bool,
    parsed_fast_choice: ChoiceLetter | None,
    retrieval_threshold: float = 0.45,
    margin_threshold: float = 0.25,
    adaptive_deep_enabled: bool = True,
) -> GateDecision:
    ret_conf = compute_retrieval_confidence(chunks, query_codes)
    margin = compute_logprob_margin(choice_probs) if has_logprobs else 0.0
    reasons: list[str] = []

    if not adaptive_deep_enabled:
        return GateDecision(ret_conf, margin, False, ["adaptive_deep_disabled"])

    if parsed_fast_choice is None:
        reasons.append("fast_parse_failed")

    if has_logprobs:
        if margin < margin_threshold:
            reasons.append(f"low_logprob_margin={margin:.2f}<{margin_threshold:.2f}")
        elif is_complex_question(mcq) and margin < min(0.75, margin_threshold + 0.35):
            reasons.append(f"complex_question_moderate_margin={margin:.2f}")
    else:
        # When server omits logprobs (e.g. older Ollama), escalate hard/low-retrieval items
        if is_complex_question(mcq):
            reasons.append("complex_question_no_logprobs")

    # Only escalate for weak retrieval when evidence was actually kept (non-empty) AND model isn't highly certain,
    # so CRAG-filtered out-of-KB questions with high logprob confidence stay on the ultra-fast Stage-1 path.
    if chunks and ret_conf < retrieval_threshold and (not has_logprobs or margin < 0.60):
        reasons.append(f"low_retrieval_conf={ret_conf:.2f}<{retrieval_threshold:.2f}")

    return GateDecision(
        retrieval_confidence=ret_conf,
        logprob_margin=margin,
        should_escalate_deep=bool(reasons),
        reasons=reasons,
    )
