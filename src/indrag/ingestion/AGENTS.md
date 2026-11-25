# Ingestion Subsystem (`src/indrag/ingestion/`)

## Ownership
- `parser_router.py` + `page_triage.py`: routes PDFs/tables/scans to `LiteParseAdapter`, plain text/MD/CSV/JSON or fallback to `FallbackParser` (PyMuPDF).
- `liteparse_adapter.py`: wraps `LiteParse` + `OCRia-nano-1` (8.1M params, CPU-only, 0 VRAM).
- `chunker.py`: table-atomic Markdown chunking with header repetition, real `chunk_overlap`, Parent-Child hierarchy, and industrial code extraction.
- `context_enricher.py`: deterministic offline document/heading prefixing (no LLM calls).

## Local Invariants & Gotchas
- **25-page streaming cap:** Never feed a >25-page PDF to `LiteParse` in one call with >2 workers; Rust allocator OOMs on 300+ page manuals (`nist_sp_800_82r3_ot_security.pdf` crashed at `num_workers=6`, passed in 29.45s at 25 pages/batch, `num_workers=2`).
- **Table atomicity:** Never split inside a Markdown table without repeating the header row; troubleshooting lookup tables (Modbus codes, subnet masks, PLC error LEDs) lose meaning if decapitated.
- **Domain purity:** Keep zero maritime/Wiii regexes or terminology in `page_triage.py`.

## Verify
```powershell
.venv\Scripts\pytest.exe tests/test_chunker_overlap.py tests/test_liteparse_ocria.py -v
```
