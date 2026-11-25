"""Verify IndustrialTokenizer preserves technical symbols destroyed by Wiii's regex."""

from indrag.retrieval.tokenizer import IndustrialTokenizer


def test_preserves_industrial_codes_and_symbols() -> None:
    tok = IndustrialTokenizer(include_ascii_fold=True, expand_synonyms=False)
    sample = (
        "PLC Siemens S7-1200 tại 192.168.10.0/26 mất Modbus TCP/502, "
        "bus RS-485 dùng cảm biến 4-20mA báo 0x80070005 theo chuẩn IEC-62443."
    )
    tokens = set(tok.tokenize(sample))

    for expected in [
        "192.168.10.0/26",
        "tcp/502",
        "502",
        "rs-485",
        "rs485",
        "4-20ma",
        "0x80070005",
        "s7-1200",
        "s71200",
        "iec-62443",
    ]:
        assert expected in tokens, f"Expected preserved token '{expected}' in {tokens}"


def test_bilingual_vietnamese_english_synonym_expansion() -> None:
    tok = IndustrialTokenizer(include_ascii_fold=True, expand_synonyms=True)
    tokens = set(tok.tokenize("Đèn SF nháy đỏ và thiếu điện trở đầu cuối trên bus"))
    assert "system fault" in tokens or "sf led" in tokens
    assert "120 ohm" in tokens or "rs-485" in tokens
