"""Live test for LiteParse + OCRia-nano-1 (8.1M CPU) on Vietnamese industrial PDF with tables."""

from pathlib import Path

import pytest

from harness.build_dev_dataset import generate_plc_scada_pdf
from indrag.ingestion.liteparse_adapter import LiteParseOcriaAdapter, _clean_ocr_artifacts


def test_clean_ocr_artifacts_fixes_ohm_doubling() -> None:
    raw = "Trở kháng 300Ω2, tải song song 60Ω2 (120Ω2 tại mỗi đầu) và 54Ω."
    cleaned = _clean_ocr_artifacts(raw)
    assert "300Ω" in cleaned and "300Ω2" not in cleaned
    assert "60Ω" in cleaned and "120Ω" in cleaned
    assert "54Ω" in cleaned


@pytest.mark.asyncio
async def test_liteparse_ocria_nano_parses_vietnamese_table_pdf(tmp_path: Path) -> None:
    pdf_path = tmp_path / "plc_scada_vi.pdf"
    generate_plc_scada_pdf(pdf_path)

    adapter = LiteParseOcriaAdapter(ocr_backend="ocria-nano", dpi=200, num_workers=2)
    assert adapter.is_available, "liteparse must be installed"

    doc = await adapter.parse(pdf_path)
    assert doc.page_count >= 1
    assert doc.parse_time_ms > 0
    md = doc.markdown

    # Verify key Vietnamese diacritics and critical technical tokens survived intact
    for needle in ["S7-1200", "TCP/502", "TCP/102", "RS-485", "4-20mA", "120 Ohm", "0x02"]:
        assert needle.lower() in md.lower(), f"Missing token '{needle}' in LiteParse output:\n{md[:800]}"
    assert "Chẩn đoán" in md or "chẩn đoán" in md.lower()
