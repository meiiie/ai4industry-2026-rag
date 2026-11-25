"""Industrial Page Analyzer for fast text vs OCR/table/diagram triage.

Adapted from Wiii `app/engine/page_analyzer.py` (MIT License).
All maritime keywords removed and replaced with industrial networking,
hardware/software, PLC/SCADA, and OT cybersecurity signals.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class PageTriageResult:
    page_number: int
    has_images: bool = False
    has_tables: bool = False
    has_diagrams: bool = False
    has_industrial_signals: bool = False
    text_length: int = 0
    needs_ocr_or_layout: bool = False
    reasons: list[str] = field(default_factory=list)


class IndustrialPageTriage:
    """Inspects page text/structure to flag pages requiring OCRia-nano-1 / table parsing."""

    TABLE_PATTERNS = [
        re.compile(r"\|[^|\n]+\|[^|\n]+\|"),
        re.compile(r"[┌┐└┘├┤─│┬┴┼]"),
        re.compile(r"\+[-=]{2,}\+"),
        re.compile(r"(?:mã\s*lỗi|error\s*code|exception\s*code|register|pinout|port\s*number)", re.IGNORECASE),
    ]

    DIAGRAM_KEYWORDS = (
        "sơ đồ",
        "hình ",
        "figure",
        "diagram",
        "topology",
        "wiring",
        "ladder",
        "schematic",
        "mạch điện",
        "bản vẽ",
        "kiến trúc mạng",
        "purdue",
    )

    INDUSTRIAL_SIGNALS = (
        "plc",
        "scada",
        "modbus",
        "profinet",
        "profibus",
        "s7-1200",
        "s7-1500",
        "rs-485",
        "rs-232",
        "4-20ma",
        "24vdc",
        "vlan",
        "ospf",
        "stp",
        "rstp",
        "iec 62443",
        "opc ua",
        "hmi",
        "sf led",
        "bf led",
    )

    def __init__(self, min_text_length: int = 100):
        self.min_text_length = min_text_length

    def analyze_text(self, text: str, page_number: int = 1, image_count: int = 0) -> PageTriageResult:
        res = PageTriageResult(page_number=page_number, text_length=len(text or ""))
        lower = (text or "").lower()

        if image_count > 0:
            res.has_images = True
            res.reasons.append(f"embedded_images={image_count}")

        if res.text_length < self.min_text_length:
            res.reasons.append(f"sparse_text={res.text_length}")

        for pat in self.TABLE_PATTERNS:
            if pat.search(text or ""):
                res.has_tables = True
                res.reasons.append("table_or_code_grid")
                break

        for kw in self.DIAGRAM_KEYWORDS:
            if kw in lower:
                res.has_diagrams = True
                res.reasons.append(f"diagram_kw:{kw.strip()}")
                break

        for kw in self.INDUSTRIAL_SIGNALS:
            if kw in lower:
                res.has_industrial_signals = True
                break

        res.needs_ocr_or_layout = (
            res.has_images
            or res.has_tables
            or res.has_diagrams
            or res.text_length < self.min_text_length
        )
        return res
