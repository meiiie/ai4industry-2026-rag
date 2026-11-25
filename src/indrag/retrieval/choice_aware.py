"""Choice-Aware Query Builder for Industrial Troubleshooting MCQs.

In technical MCQs, the question stem often describes symptoms/logs while the
discriminating protocols, error codes, or root causes appear inside options A/B/C/D.
Building separate stem + choice-enriched queries lets retrieval pull passages
that explicitly verify or refute each distractor.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from indrag.ingestion.chunker import extract_technical_codes
from indrag.schemas import MCQQuestion


@dataclass
class ChoiceAwareQueries:
    stem_query: str
    choice_enriched_query: str
    rerank_query: str
    extracted_codes: list[str] = field(default_factory=list)


def build_choice_aware_queries(mcq: MCQQuestion) -> ChoiceAwareQueries:
    stem = mcq.question.strip()
    opt_parts = [f"{k}: {v.strip()}" for k, v in sorted(mcq.options.items()) if v and v.strip()]
    all_opts_text = " | ".join(opt_parts)

    stem_codes = extract_technical_codes(stem, max_codes=12)
    opt_codes = extract_technical_codes(all_opts_text, max_codes=16)

    merged_codes: list[str] = []
    seen: set[str] = set()
    for code in [*stem_codes, *opt_codes]:
        key = code.lower()
        if key not in seen:
            seen.add(key)
            merged_codes.append(code)

    # Compact choice-enriched query (stem + concise options for dense/BM25 recall)
    choice_enriched = f"{stem}\nCác phương án: {all_opts_text}"
    if merged_codes:
        choice_enriched += "\nMã kỹ thuật: " + " ".join(merged_codes[:12])

    # Cross-encoder rerank query balances stem + compact option keywords (capped cleanly)
    rerank_opts = " ; ".join(f"{k}) {v.strip()[:120]}" for k, v in sorted(mcq.options.items()))
    rerank_query = f"{stem}\nPhương án: {rerank_opts}"

    return ChoiceAwareQueries(
        stem_query=stem,
        choice_enriched_query=choice_enriched,
        rerank_query=rerank_query,
        extracted_codes=merged_codes,
    )
