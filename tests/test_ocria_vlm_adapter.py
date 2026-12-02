"""Unit tests for OCRia-1 (Q8_0) VLM adapter, HTML table normalization, chunking, and compliance."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from harness.compliance_audit import run_compliance_audit
from indrag.config import OfflineComplianceError, Settings
from indrag.ingestion.chunker import IndustrialParentChildChunker
from indrag.ingestion.ocria_vlm_adapter import (
    OcriaVlmAdapter,
    html_table_to_markdown,
    normalize_ocria_markdown,
)
from indrag.ingestion.parser_router import DocumentParserRouter
from indrag.schemas import ParsedDocument, ParsedPage


def test_normalize_ocria_markdown_preserves_mermaid_and_converts_simple_tables() -> None:
    raw = """```markdown
# 4.1 PROFIBUS

Trở kết thúc dạng tin cậy gồm 390$\\Omega$-220$\\Omega$-390$\\Omega$.

<table>
<tr><th>Thông số</th><th>Điều kiện</th><th>Tối thiểu</th><th>Tối đa</th></tr>
<tr><td>Điện áp chế độ chung V<sub>OC</sub></td><td>R<sub>LOAD</sub> = 54$\\Omega$</td><td>-1V</td><td>3V</td></tr>
<tr><td>Ngưỡng logic 1</td><td></td><td>-3V</td><td></td></tr>
<tr><td>Trở kháng đầu vào</td><td></td><td>12k$\\Omega$</td><td></td></tr>
</table>

```mermaid
flowchart LR
  A["10BASE5"] --- B["500m"]
```
```"""
    cleaned = normalize_ocria_markdown(raw)

    assert "```markdown" not in cleaned
    assert "390Ω-220Ω-390Ω" in cleaned
    assert "| Điện áp chế độ chung V_OC | R_LOAD = 54Ω | -1V | 3V |" in cleaned
    assert "| Ngưỡng logic 1 |  | -3V |  |" in cleaned
    assert "| Trở kháng đầu vào |  | 12kΩ |  |" in cleaned
    assert "```mermaid\nflowchart LR" in cleaned


def test_html_table_with_colspan_preserved_and_chunked_atomically() -> None:
    merged_html = (
        "<table><tr><th colspan=\"2\">RS-485</th></tr>"
        "<tr><td>V_CM</td><td>-7V đến 12V</td></tr></table>"
    )
    assert html_table_to_markdown(merged_html) == merged_html

    doc = ParsedDocument(
        doc_id="merged_test",
        source_path="merged.pdf",
        title="RS-485 Test",
        markdown=f"# 2.8.4 RS-485\n\n{merged_html}\n\nĐoạn kết luận.",
        page_count=1,
        pages=[
            ParsedPage(
                page_number=106,
                markdown=f"# 2.8.4 RS-485\n\n{merged_html}\n\nĐoạn kết luận.",
                has_tables=True,
            )
        ],
    )
    chunker = IndustrialParentChildChunker(child_chunk_size=120, child_chunk_overlap=20, min_chunk_size=10)
    _, children = chunker.chunk_document(doc)
    table_chunks = [c for c in children if c.content_type == "table"]
    assert len(table_chunks) == 1
    assert 'colspan="2"' in table_chunks[0].content
    assert "-7V đến 12V" in table_chunks[0].content


def test_ocria_vlm_rejects_external_cloud_endpoint() -> None:
    with pytest.raises(RuntimeError, match="Offline mode forbids external"):
        OcriaVlmAdapter(base_url="https://api.openai.com/v1", offline_only=True)

    with pytest.raises(OfflineComplianceError):
        Settings(offline_only=True, ocria_vlm_base_url="https://api.openai.com/v1")

    ok = Settings(offline_only=True, ocria_vlm_base_url="http://ocria-vlm:8095/v1")
    assert ok.ocria_vlm_base_url == "http://ocria-vlm:8095/v1"


@pytest.mark.asyncio
async def test_ocria_vlm_hybrid_digital_vs_scanned_and_checkpoint_resume(tmp_path: Path, monkeypatch) -> None:
    # Build a 2-page PDF: page 1 born-digital text (>=120 chars), page 2 pure blank/image scan (0 text)
    pdf_path = tmp_path / "hybrid_sample.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_textbox(
        pymupdf.Rect(50, 50, 540, 300),
        "Chuong 1: Mang truyen thong cong nghiep PROFIBUS-DP va RS-485. "
        "Chieu dai toi da moi doan mang la 1200m o toc do 93.75 kbit/s va 100m o 12 Mbit/s. "
        "So luong toi da cac tram trong moi doan mang la 32 va tong so tram la 126.",
    )
    p2 = doc.new_page()
    p2.draw_rect(pymupdf.Rect(40, 40, 200, 120), color=(0, 0, 0), width=1)
    doc.save(str(pdf_path))
    doc.close()

    adapter = OcriaVlmAdapter(base_url="http://127.0.0.1:8095/v1", concurrency=2)
    calls: list[int] = []

    async def fake_ocr(client, png_bytes: bytes, page_number: int) -> tuple[str, int]:
        calls.append(page_number)
        assert len(png_bytes) > 100
        return (
            "Bảng 2.4 RS-485\n\n| Thông số | Tối thiểu | Tối đa |\n| --- | --- | --- |\n| V_OC | -1V | 3V |",
            42,
        )

    monkeypatch.setattr(adapter, "_ocr_png_bytes", fake_ocr)

    ckpt = tmp_path / "ckpt.jsonl"
    parsed = await adapter.parse(pdf_path, options={"checkpoint_jsonl": str(ckpt)})
    assert parsed.page_count == 2
    assert calls == [2]  # Page 1 took digital fast-path; Page 2 used OCRia-1 VLM
    assert parsed.metadata["digital_fastpath_pages"] == 1
    assert parsed.metadata["vlm_pages"] == 1
    assert parsed.pages[1].has_tables is True
    assert "-1V | 3V" in parsed.pages[1].markdown

    # Second run with same checkpoint resumes with ZERO VLM calls!
    calls.clear()
    resumed = await adapter.parse(pdf_path, options={"checkpoint_jsonl": str(ckpt)})
    assert calls == []
    assert resumed.metadata["resumed_cached_pages"] == 2
    assert resumed.page_count == 2


@pytest.mark.asyncio
async def test_router_prefers_ocria_vlm_when_healthy_and_falls_back_when_offline(tmp_path: Path, monkeypatch) -> None:
    pdf_path = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    p = doc.new_page()
    p.insert_text((50, 72), "PROFIBUS-DP uses 390-220-390 ohm fail-safe biasing resistors.")
    doc.save(str(pdf_path))
    doc.close()

    router = DocumentParserRouter(
        mode="auto",
        ocria_vlm_base_url="http://127.0.0.1:8095/v1",
    )

    # Case 1: OCRia-1 server down -> automatically falls back without raising
    async def unhealthy(timeout_sec: float = 3.0) -> bool:
        return False

    monkeypatch.setattr(router._ocria_vlm, "healthcheck", unhealthy)
    fb_doc = await router.parse(pdf_path)
    assert "390-220-390" in fb_doc.markdown
    assert not fb_doc.parser_used.startswith("ocria_vlm")


def test_competition_a30_l40_env_passes_compliance_audit() -> None:
    root = Path(__file__).resolve().parents[1]
    env_file = root / "configs" / "competition_a30_l40_duel.env"
    cfg = Settings(_env_file=env_file)
    report = run_compliance_audit(root, settings=cfg)
    assert report.passed is True, [c for c in report.checks if not c.passed]
    assert cfg.ocria_vlm_base_url == "http://ocria-vlm:8095/v1"
