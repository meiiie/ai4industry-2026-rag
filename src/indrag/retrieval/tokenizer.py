"""Industrial-Symbol-Preserving Tokenizer & Bilingual VI/EN Synonym Expander.

Fixes Wiii `sparse_search_repository.py:190` which stripped `/.-:` and destroyed
CIDR ranges, serial standards, hex error codes, PLC models, and electrical units.
"""

from __future__ import annotations

import re
import unicodedata

# Preserve compound industrial symbols intact before general word tokenization
_COMPOUND_TECH_RE = re.compile(
    r"""
    (?:\d{1,3}\.){3}\d{1,3}(?:/\d{1,2})?            # IPv4 / CIDR (192.168.1.0/24)
    | 0x[0-9a-fA-F]{2,16}                           # Hex codes (0x80070005)
    | (?:TCP|UDP)/\d{1,5}                           # Transport ports (TCP/502)
    | \d+(?:\.\d+)?-\d+(?:\.\d+)?(?:mA|VDC|VAC|V|Hz) # Signal ranges (4-20mA, 0-10V)
    | [A-Za-z][A-Za-z0-9]{0,5}-\d{2,5}[A-Za-z0-9-]* # RS-485, S7-1200, IEC-62443, RJ-45, FX3U-32M
    | \d{2,4}\.\d+[A-Za-z]{0,2}                     # IEEE 802.1Q, 802.3af, 802.11ax
    | [A-Za-z]+_[A-Za-z0-9_]+                       # ERR_TIMEOUT, BAD_QUALITY
    """,
    re.VERBOSE | re.IGNORECASE,
)

_WORD_RE = re.compile(r"[^\W_]+(?:[-/.:][^\W_]+)*", re.UNICODE)

_STOPWORDS = {
    "và", "của", "là", "có", "trong", "cho", "với", "được", "các", "một",
    "những", "này", "đó", "khi", "để", "tại", "từ", "theo", "về", "như",
    "bị", "hay", "hoặc", "nào", "sau", "đây", "trên", "dưới", "nếu", "thì",
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "into", "which", "what", "when", "where", "following", "most", "likely",
}

# Bilingual Vietnamese <-> English industrial troubleshooting synonym map
INDUSTRIAL_SYNONYMS: dict[str, tuple[str, ...]] = {
    "mất gói": ("packet loss", "timeout", "dropped packets"),
    "vòng lặp": ("loop", "switching loop", "stp", "rstp", "broadcast storm"),
    "bão quảng bá": ("broadcast storm", "stp", "rstp"),
    "cổng mặc định": ("default gateway", "gateway"),
    "mặt nạ mạng": ("subnet mask", "cidr", "netmask"),
    "trùng ip": ("duplicate ip", "ip conflict", "arp"),
    "đèn sf": ("sf led", "system fault", "cpu fault"),
    "đèn bf": ("bf led", "bus fault", "profibus", "profinet"),
    "điện trở đầu cuối": ("terminating resistor", "termination resistor", "trở kết thúc", "120 ohm", "rs-485"),
    "trở kết thúc": ("terminating resistor", "fail-safe biasing", "điện trở đầu cuối", "390", "220"),
    "nhồi bit": ("bit stuffing", "can", "5 bit"),
    "bộ lặp": ("repeater", "đoạn mạng"),
    "cầu nối": ("bridge", "lớp 2"),
    "chủ/tớ": ("master/slave", "polling", "scanner"),
    "thẻ bài": ("token passing", "token", "profibus"),
    "bức điện": ("telegram", "frame", "khung"),
    "khoảng cách hamming": ("hamming distance", "hd", "crc", "fcs"),
    "mạch vòng": ("ring", "interbus", "full-duplex"),
    "đôi dây xoắn": ("twisted pair", "stp", "utp", "10base-t"),
    "nhiễu điện từ": ("emi", "shielding", "grounding", "twisted pair"),
    "sụt áp": ("voltage drop", "brownout", "24vdc", "power supply"),
    "mất kết nối": ("comm fail", "communication timeout", "bad quality", "link down"),
    "màn hình xanh": ("bsod", "stop code", "bugcheck", "kernel panic"),
    "quá nhiệt": ("overheating", "thermal throttling", "fan failure"),
    "tường lửa": ("firewall", "acl", "port blocked", "dmz"),
    "phân vùng mạng": ("network segmentation", "vlan", "purdue", "iec 62443", "dmz"),
    "xâm nhập": ("intrusion", "mitm", "unauthorized access", "ids", "ips"),
    "khởi động lại": ("reboot", "boot loop", "watchdog", "post"),
    "ổ cứng": ("disk", "ssd", "hdd", "smart", "raid", "bad sector"),
    "bộ nhớ": ("ram", "memory", "ecc", "oom", "dimm"),
    "modbus": ("tcp/502", "rtu", "rs-485", "exception code", "holding register"),
    "s7comm": ("tcp/102", "s7-1200", "s7-1500", "siemens", "profinet"),
    "opc ua": ("tcp/4840", "scada", "certificate", "endpoint"),
    "dnp3": ("tcp/20000", "substation", "scada"),
    "iec 104": ("tcp/2404", "iec-104", "substation"),
}


def fold_vietnamese(text: str) -> str:
    """Accent-folded lowercase string for resilient fallback matching."""
    text = text.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return stripped.lower()


class IndustrialTokenizer:
    """Tokenizer designed for industrial troubleshooting text, logs, and technical tables."""

    def __init__(self, include_ascii_fold: bool = True, expand_synonyms: bool = False):
        self.include_ascii_fold = include_ascii_fold
        self.expand_synonyms = expand_synonyms

    def tokenize(self, text: str, expand_synonyms: bool | None = None) -> list[str]:
        if not text:
            return []
        use_syn = self.expand_synonyms if expand_synonyms is None else expand_synonyms
        tokens: list[str] = []

        # 1. Extract intact compound industrial tokens first (high precision)
        for m in _COMPOUND_TECH_RE.finditer(text):
            raw = m.group(0).lower().strip()
            if raw:
                tokens.append(raw)
                # Also emit compacted form (e.g. rs-485 -> rs485, s7-1200 -> s71200)
                compact = re.sub(r"[-_]", "", raw)
                if compact != raw:
                    tokens.append(compact)
                # Also emit port / prefix suffix for TCP/502 or 192.168.1.0/24
                if "/" in raw:
                    for sub in raw.split("/"):
                        if sub:
                            tokens.append(sub)

        # 2. General Unicode word tokens (keeps Vietnamese diacritics + hyphenated terms)
        lowered = text.lower()
        for m in _WORD_RE.finditer(lowered):
            tok = m.group(0).strip(".-/:")
            if not tok or len(tok) < 2 or tok in _STOPWORDS:
                continue
            tokens.append(tok)
            if "-" in tok or "/" in tok:
                for sub in re.split(r"[-/]", tok):
                    if len(sub) >= 2 and sub not in _STOPWORDS:
                        tokens.append(sub)
            if self.include_ascii_fold:
                folded = fold_vietnamese(tok)
                if folded != tok and len(folded) >= 2 and folded not in _STOPWORDS:
                    tokens.append(folded)

        # 3. Optional bilingual industrial synonym expansion (used at query time!)
        if use_syn:
            for trigger, syns in INDUSTRIAL_SYNONYMS.items():
                if trigger in lowered:
                    for syn in syns:
                        tokens.append(syn.lower())
                        for part in syn.lower().split():
                            if len(part) >= 2:
                                tokens.append(part)

        return tokens

    def tokenize_corpus(self, texts: list[str]) -> list[list[str]]:
        return [self.tokenize(t, expand_synonyms=False) for t in texts]
