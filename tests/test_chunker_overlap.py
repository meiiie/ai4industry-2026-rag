"""Verify recursive overlap chunking & Markdown table atomicity."""

from indrag.ingestion.chunker import (
    FixedRecursiveSplitter,
    IndustrialParentChildChunker,
    extract_technical_codes,
)
from indrag.schemas import ParsedDocument, ParsedPage


def test_extract_technical_codes_fieldbus_and_ethernet() -> None:
    text = (
        "Mạng PROFIBUS-DP (RS-485, DB-9), MBP theo IEC 1158-2 tốc độ 31,25 kbit/s, "
        "DeviceNet, INTERBUS, AS-i, Foundation Fieldbus, 100BASE-TX dùng 4B5B và CSMA/CD."
    )
    codes = {c.lower() for c in extract_technical_codes(text)}
    for expected in (
        "profibus-dp",
        "rs-485",
        "db-9",
        "iec 1158-2",
        "31,25 kbit/s",
        "devicenet",
        "interbus",
        "as-i",
        "foundation fieldbus",
        "100base-tx",
        "4b5b",
        "csma/cd",
    ):
        assert expected in codes, f"Missing {expected} in {codes}"


def test_fixed_splitter_actually_applies_overlap() -> None:
    sentences = [f"Bước chẩn đoán số {i:02d}: kiểm tra kết nối RS-485 và nguồn 24VDC cho PLC S7-1200." for i in range(25)]
    text = "\n".join(sentences)
    splitter = FixedRecursiveSplitter(chunk_size=300, chunk_overlap=90)
    chunks = splitter.split_text(text)

    assert len(chunks) >= 4
    # Every pair of consecutive chunks MUST share overlapping trailing/leading text!
    overlaps = 0
    for a, b in zip(chunks, chunks[1:]):
        tail_lines = set(a.splitlines()[-2:])
        head_lines = set(b.splitlines()[:2])
        if tail_lines & head_lines:
            overlaps += 1
    assert overlaps == len(chunks) - 1, "Adjacent chunks must overlap!"


def test_table_atomic_and_header_repetition() -> None:
    rows = "\n".join(f"| 0x{i:02X} | Lỗi giao thức thứ {i} | Kiểm tra PLC S7-1200 và TCP/502 |" for i in range(1, 25))
    md = (
        "# Bảng Mã Lỗi PLC\n\n"
        "| Mã lỗi | Mô tả | Cách xử lý |\n"
        "| --- | --- | --- |\n"
        f"{rows}\n"
    )
    doc = ParsedDocument(
        doc_id="plc_tbl",
        source_path="plc_tbl.md",
        title="Bảng Mã Lỗi PLC",
        markdown=md,
        page_count=1,
        pages=[ParsedPage(page_number=1, markdown=md, has_tables=True)],
    )
    chunker = IndustrialParentChildChunker(child_chunk_size=400, child_chunk_overlap=80, parent_chunk_size=1200)
    parents, children = chunker.chunk_document(doc)

    assert len(parents) >= 1
    assert len(children) >= 2
    for ch in children:
        assert ch.content_type == "error_table"
        # Every split table chunk MUST retain its header!
        assert "| Mã lỗi | Mô tả | Cách xử lý |" in ch.content
        assert "TCP/502" in ch.technical_codes or "S7-1200" in ch.technical_codes
