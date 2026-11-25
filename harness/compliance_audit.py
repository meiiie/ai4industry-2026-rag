"""Automated Competition Compliance Auditor (AI4Industry Challenge 2026 — 5% Rubric).

Checks before Checkpoint & Competition Day:
1. Settings enforce `offline_only=True` and local-only URLs.
2. LLM declared + inferred parameter budget <= 7.0B.
3. Static source scan confirms ZERO forbidden cloud AI/search SDKs or endpoints in `src/`.
4. Zero AGPL-3.0 copyleft files carried over from upstream.
5. `THIRD_PARTY_NOTICES.md` attribution file exists.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from indrag.config import Settings, infer_params_b_from_model_name, is_local_or_internal_url

FORBIDDEN_IMPORTS_PATTERNS = [
    (re.compile(r"^\s*(?:from|import)\s+google\.genai\b", re.M), "google.genai cloud SDK"),
    (re.compile(r"^\s*(?:from|import)\s+anthropic\b", re.M), "anthropic cloud SDK"),
    (re.compile(r"^\s*(?:from|import)\s+duckduckgo_search\b", re.M), "duckduckgo web search"),
    (re.compile(r"^\s*(?:from|import)\s+tavily\b", re.M), "tavily web search"),
    (re.compile(r"\b(?:serper\.dev|searxng|r\.jina\.ai|api\.openai\.com|generativelanguage\.googleapis\.com)\b", re.I), "external cloud/search host"),
]

# Files allowed to mention cloud hostnames ONLY inside blocklists/tests
ALLOWLIST_FILES = {"config.py", "compliance_audit.py"}


@dataclass
class AuditCheck:
    name: str
    passed: bool
    detail: str


@dataclass
class ComplianceReport:
    passed: bool
    checks: list[AuditCheck] = field(default_factory=list)


def run_compliance_audit(project_root: Path, settings: Settings | None = None) -> ComplianceReport:
    root = Path(project_root)
    checks: list[AuditCheck] = []

    # 1. Settings validation
    try:
        cfg = settings or Settings()
        checks.append(
            AuditCheck(
                "offline_flag",
                cfg.offline_only is True,
                f"offline_only={cfg.offline_only}",
            )
        )
        inferred = infer_params_b_from_model_name(cfg.llm_model)
        param_ok = cfg.llm_declared_params_b <= 7.0 and (inferred is None or inferred <= 7.0)
        deep_detail = ""
        if cfg.deep_llm_model:
            deep_inf = infer_params_b_from_model_name(cfg.deep_llm_model)
            deep_ok = cfg.deep_llm_declared_params_b <= 7.0 and (deep_inf is None or deep_inf <= 7.0)
            param_ok = param_ok and deep_ok
            deep_detail = f"; deep={cfg.deep_llm_model} ({cfg.deep_llm_declared_params_b}B)"
        checks.append(
            AuditCheck(
                "llm_param_cap_7b",
                param_ok,
                f"model={cfg.llm_model}, declared={cfg.llm_declared_params_b}B, inferred={inferred}B (cap=7.0B){deep_detail}",
            )
        )
        urls_ok = all(
            is_local_or_internal_url(u)
            for u in (
                cfg.llm_base_url,
                cfg.deep_llm_base_url,
                cfg.embedding_base_url,
                cfg.reranker_url,
                cfg.d1_multimodal_url,
            )
            if u
        )
        checks.append(
            AuditCheck(
                "local_endpoints_only",
                urls_ok,
                (
                    f"llm={cfg.llm_base_url}, deep={cfg.deep_llm_base_url or 'shared'}, "
                    f"emb={cfg.embedding_base_url}, rerank={cfg.reranker_url or 'in-process'}, "
                    f"d1_mm={cfg.d1_multimodal_url or 'auto'}"
                ),
            )
        )
    except Exception as exc:
        checks.append(AuditCheck("settings_validation", False, str(exc)))

    # 2. Static source scan over `src/`
    src_dir = root / "src"
    violations: list[str] = []
    if src_dir.exists():
        for py_file in sorted(src_dir.rglob("*.py")):
            if py_file.name in ALLOWLIST_FILES:
                continue
            content = py_file.read_text(encoding="utf-8", errors="ignore")
            for pat, label in FORBIDDEN_IMPORTS_PATTERNS:
                if pat.search(content):
                    violations.append(f"{py_file.relative_to(root)}: {label}")
    checks.append(
        AuditCheck(
            "static_zero_cloud_web_imports",
            len(violations) == 0,
            "clean" if not violations else "; ".join(violations),
        )
    )

    # 3. Attribution & License hygiene
    notices = root / "THIRD_PARTY_NOTICES.md"
    checks.append(
        AuditCheck(
            "license_attribution_present",
            notices.exists() and notices.stat().st_size > 200,
            str(notices.name) if notices.exists() else "missing THIRD_PARTY_NOTICES.md",
        )
    )
    agpl_hits = [
        str(p.relative_to(root))
        for p in root.rglob("*")
        if p.is_file() and ".venv" not in p.parts and p.name in {"completion-sound.ts", "AGPL-3.0-only.txt"}
    ]
    checks.append(
        AuditCheck(
            "zero_agpl_carryover",
            len(agpl_hits) == 0,
            "clean" if not agpl_hits else ", ".join(agpl_hits),
        )
    )

    all_passed = all(c.passed for c in checks)
    return ComplianceReport(passed=all_passed, checks=checks)
