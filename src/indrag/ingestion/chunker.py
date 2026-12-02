"""Industrial Parent-Child & Table-Atomic Semantic Chunker.

Adapted from Wiii `app/services/chunking_service.py` (MIT License) with
critical engineering upgrades for industrial technical manuals:
1. FIXES Wiii's `chunk_overlap` bug (`chunking_service.py:104-120` never applied
   overlap during merge). Now enforces exact sliding-window overlap along clean
   line/sentence boundaries.
2. TABLE-ATOMIC PRESERVATION: Markdown tables (error-code tables, pinouts,
   port matrices, VLAN/routing tables) are kept intact whenever possible; if a
   giant table exceeds `child_chunk_size`, every split chunk repeats the table
   header row so no row loses its column meanings!
3. PARENT-CHILD HIERARCHY: Splits documents first into section-aware Parents
   (`parent_chunk_size`, default 1800 chars) and overlapping Children
   (`child_chunk_size`, default 700 chars, overlap 140 chars), preserving full
   heading breadcrumbs (`# Chapter > ## Section`).
4. INDUSTRIAL CODE EXTRACTION: Tags each chunk with preserved technical symbols
   (IP/CIDR, hex error codes, PLC models, protocols, standards).
"""

from __future__ import annotations

import hashlib
import re
from typing import Literal

from indrag.schemas import Chunk, ParentChunk, ParsedDocument

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$")
_CODE_FENCE_RE = re.compile(r"^\s*```")
_HTML_TABLE_OPEN_RE = re.compile(r"^\s*<table\b", re.IGNORECASE)
_HTML_TABLE_CLOSE_RE = re.compile(r"</table>", re.IGNORECASE)

# Industrial technical identifier extraction (IP/CIDR, hex codes, PLC models, standards, electrical)
INDUSTRIAL_CODE_PATTERNS = [
    re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?:/\d{1,2})?\b"),                     # IPv4 / CIDR
    re.compile(r"\b0x[0-9a-fA-F]{2,16}\b"),                                       # Hex error codes
    re.compile(r"\b(?:RS-?485IS|RS-?485|RS-?232|RS-?422|RJ-?45|RJ-?11|DB-?9|DB-?25)\b", re.IGNORECASE),
    re.compile(r"\b\d+(?:\.\d+)?-\d+(?:\.\d+)?\s*(?:mA|VDC|VAC|V|Hz)\b", re.I),   # 4-20mA, 0-10V
    re.compile(r"\b\d+(?:[.,]\d+)?\s*(?:VDC|VAC|kV|mA|Ohm|Ω|kbit/s|Mbit/s|Gbit/s|Mbps|Gbps|bps)\b", re.I),
    re.compile(r"\b(?:TCP|UDP)/\d{1,5}\b", re.IGNORECASE),                        # TCP/502, UDP/161
    re.compile(r"\b(?:10BASE5|10BASE2|10BASE-T|10BASE-F|100BASE-TX|100BASE-T4|100BASE-FX|1000BASE-T)\b", re.I),
    re.compile(r"\b(?:IEC|IEEE|ISO|EIA/TIA|DIN|NIST|RFC)[-\s]?\d+(?:[.-]\d+)*(?:[A-Za-z])?\b", re.I),
    re.compile(r"\b(?:S7-\d{3,4}|FX\d[A-Z]?|Q\d{2}[A-Z]+|CompactLogix|ControlLogix|Modicon\s*[A-Z]?\d+)\b", re.I),
    re.compile(
        r"\b(?:ERR[-_]?\d+|FAULT[-_]?\d+|FC\d{2}|VLAN\s*\d+|OSPF|BGP|RSTP|STP|DHCP|DNS|ARP|NAT|ACL|SNMP"
        r"|Modbus(?:\s*Plus|\s*RTU|\s*ASCII)?|PROFINET|PROFIBUS(?:-(?:DP|PA|FMS))?|OPC(?:\s*UA)?"
        r"|DNP3|IEC[- ]?104|CANopen|DeviceNet|INTERBUS|AS-i|AS-Interface|Foundation\s*Fieldbus"
        r"|CSMA/CD|CSMA/CA|TDMA|HDLC|UART|MBP|FISCO|4B5B|NRZ|Manchester|FSK)\b",
        re.I,
    ),
]

_ERROR_TABLE_HINT = re.compile(
    r"(?:mã\s*lỗi|error\s*code|exception\s*code|alarm\s*code|sf\s*led|bf\s*led|status\s*code|exit\s*code|0x[0-9a-f]+)",
    re.IGNORECASE,
)


def extract_technical_codes(text: str, max_codes: int = 24) -> list[str]:
    """Extract normalized unique technical identifiers from industrial text."""
    seen: dict[str, str] = {}
    for pat in INDUSTRIAL_CODE_PATTERNS:
        for m in pat.finditer(text or ""):
            raw = re.sub(r"\s+", " ", m.group(0).strip())
            key = raw.lower()
            if key not in seen:
                seen[key] = raw
                if len(seen) >= max_codes:
                    return list(seen.values())
    return list(seen.values())


class FixedRecursiveSplitter:
    """Recursive text splitter with TRUE sliding-window overlap (fixing Wiii's bug)."""

    DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""]

    def __init__(
        self,
        chunk_size: int = 700,
        chunk_overlap: int = 140,
        separators: list[str] | None = None,
    ):
        if chunk_overlap >= chunk_size:
            raise ValueError(f"chunk_overlap ({chunk_overlap}) must be < chunk_size ({chunk_size})")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or list(self.DEFAULT_SEPARATORS)

    def split_text(self, text: str) -> list[str]:
        text = (text or "").strip()
        if not text:
            return []
        if len(text) <= self.chunk_size:
            return [text]

        atoms = self._split_into_atoms(text, 0)
        return self._merge_with_overlap(atoms)

    def _split_into_atoms(self, text: str, sep_idx: int) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text]
        if sep_idx >= len(self.separators):
            # Hard window split with overlap
            step = max(1, self.chunk_size - self.chunk_overlap)
            return [text[i : i + self.chunk_size] for i in range(0, len(text), step)]

        sep = self.separators[sep_idx]
        if sep == "":
            step = max(1, self.chunk_size - self.chunk_overlap)
            return [text[i : i + self.chunk_size] for i in range(0, len(text), step)]

        if sep not in text:
            return self._split_into_atoms(text, sep_idx + 1)

        parts = text.split(sep)
        atoms: list[str] = []
        for idx, part in enumerate(parts):
            piece = part + (sep if idx < len(parts) - 1 and sep.strip() else "")
            if not piece.strip():
                continue
            if len(piece) <= self.chunk_size:
                atoms.append(piece.strip())
            else:
                atoms.extend(self._split_into_atoms(piece, sep_idx + 1))
        return atoms

    def _merge_with_overlap(self, atoms: list[str]) -> list[str]:
        chunks: list[str] = []
        current: list[str] = []
        current_len = 0

        for atom in atoms:
            atom_len = len(atom)
            sep_len = 1 if current else 0
            if current and current_len + sep_len + atom_len > self.chunk_size:
                chunk_text = "\n".join(current).strip()
                if chunk_text:
                    chunks.append(chunk_text)
                # Carry trailing atoms/tail up to `chunk_overlap` chars into next chunk!
                overlap_items: list[str] = []
                overlap_len = 0
                if self.chunk_overlap > 0:
                    for prev in reversed(current):
                        add_len = len(prev) + (1 if overlap_items else 0)
                        if overlap_len + add_len <= self.chunk_overlap:
                            overlap_items.insert(0, prev)
                            overlap_len += add_len
                        else:
                            if not overlap_items:
                                # Take clean tail slice of the last item
                                tail = prev[-self.chunk_overlap :].lstrip()
                                if tail:
                                    overlap_items.insert(0, tail)
                                    overlap_len = len(tail)
                            break
                current = overlap_items
                current_len = overlap_len

            current.append(atom)
            current_len += (1 if len(current) > 1 else 0) + atom_len

        if current:
            last = "\n".join(current).strip()
            if last and (not chunks or last != chunks[-1]):
                chunks.append(last)

        return chunks


class IndustrialParentChildChunker:
    """Section-, Table-, and Code-block-aware Parent-Child Chunker for technical manuals."""

    def __init__(
        self,
        child_chunk_size: int = 700,
        child_chunk_overlap: int = 140,
        parent_chunk_size: int = 1800,
        min_chunk_size: int = 40,
    ):
        self.child_chunk_size = child_chunk_size
        self.child_chunk_overlap = child_chunk_overlap
        self.parent_chunk_size = parent_chunk_size
        self.min_chunk_size = min_chunk_size
        self._child_splitter = FixedRecursiveSplitter(
            chunk_size=child_chunk_size,
            chunk_overlap=child_chunk_overlap,
        )
        self._parent_splitter = FixedRecursiveSplitter(
            chunk_size=parent_chunk_size,
            chunk_overlap=min(200, parent_chunk_size // 6),
        )

    def chunk_document(self, doc: ParsedDocument) -> tuple[list[ParentChunk], list[Chunk]]:
        """Produce linked ParentChunks and Child Chunks for a ParsedDocument."""
        parents: list[ParentChunk] = []
        children: list[Chunk] = []

        # Group document into heading-scoped structural blocks with page numbers
        sections = self._extract_sections(doc)
        global_child_idx = 0

        for sec_idx, sec in enumerate(sections):
            heading = sec["heading"]
            page_start = sec["page_start"]
            page_end = sec["page_end"]
            blocks = sec["blocks"]  # list of (kind, text, page_num)

            # Build parent chunks preserving table/code boundaries
            parent_groups = self._group_blocks_into_parents(blocks)

            for p_idx, p_blocks in enumerate(parent_groups):
                parent_text = "\n\n".join(b_text for _, b_text, _ in p_blocks).strip()
                if not parent_text:
                    continue
                if heading and not parent_text.lstrip().startswith("#"):
                    parent_full = f"## {heading}\n\n{parent_text}"
                else:
                    parent_full = parent_text

                p_page_start = p_blocks[0][2]
                p_page_end = p_blocks[-1][2]
                parent_id = self._make_id(doc.doc_id, f"p_{sec_idx}_{p_idx}", parent_full)
                parents.append(
                    ParentChunk(
                        parent_id=parent_id,
                        doc_id=doc.doc_id,
                        doc_title=doc.title,
                        page_start=p_page_start,
                        page_end=p_page_end,
                        heading=heading,
                        content=parent_full,
                        metadata={"section_index": sec_idx},
                    )
                )

                # Split parent blocks into children (tables stay atomic or repeat headers!)
                child_segments = self._blocks_to_children(p_blocks)
                for kind, text, page_num in child_segments:
                    cleaned = text.strip()
                    if len(cleaned) < self.min_chunk_size and len(child_segments) > 1:
                        continue
                    content_type = self._classify_content_type(kind, cleaned)
                    codes = extract_technical_codes(cleaned)
                    chunk_id = self._make_id(doc.doc_id, f"c_{global_child_idx}", cleaned)
                    children.append(
                        Chunk(
                            chunk_id=chunk_id,
                            parent_id=parent_id,
                            doc_id=doc.doc_id,
                            doc_title=doc.title,
                            chunk_index=global_child_idx,
                            page_number=page_num,
                            heading=heading,
                            content_type=content_type,
                            content=cleaned,
                            technical_codes=codes,
                            metadata={
                                "page_start": page_start,
                                "page_end": page_end,
                                "parser_used": doc.parser_used,
                            },
                        )
                    )
                    global_child_idx += 1

        return parents, children

    def _extract_sections(self, doc: ParsedDocument) -> list[dict]:
        """Parse pages into heading-scoped sections of typed blocks (text/table/code)."""
        heading_stack: list[tuple[int, str]] = []
        sections: list[dict] = []

        def current_heading() -> str:
            return " > ".join(h for _, h in heading_stack) if heading_stack else doc.title

        cur_sec: dict | None = None

        def ensure_section(page_num: int) -> dict:
            nonlocal cur_sec
            if cur_sec is None:
                cur_sec = {
                    "heading": current_heading(),
                    "page_start": page_num,
                    "page_end": page_num,
                    "blocks": [],
                }
                sections.append(cur_sec)
            cur_sec["page_end"] = max(cur_sec["page_end"], page_num)
            return cur_sec

        pages = doc.pages if doc.pages else []
        for page in pages:
            lines = page.markdown.splitlines()
            i = 0
            buf_text: list[str] = []

            def flush_text() -> None:
                if buf_text:
                    txt = "\n".join(buf_text).strip()
                    buf_text.clear()
                    if txt:
                        ensure_section(page.page_number)["blocks"].append(("text", txt, page.page_number))

            while i < len(lines):
                line = lines[i]

                # 1. Markdown heading starts a new logical section
                hm = _HEADING_RE.match(line.strip())
                if hm:
                    flush_text()
                    level = len(hm.group(1))
                    title = hm.group(2).strip()
                    while heading_stack and heading_stack[-1][0] >= level:
                        heading_stack.pop()
                    heading_stack.append((level, title))
                    cur_sec = {
                        "heading": current_heading(),
                        "page_start": page.page_number,
                        "page_end": page.page_number,
                        "blocks": [],
                    }
                    sections.append(cur_sec)
                    i += 1
                    continue

                # 2. Fenced code/log block — keep atomic
                if _CODE_FENCE_RE.match(line):
                    flush_text()
                    code_lines = [line]
                    i += 1
                    while i < len(lines):
                        code_lines.append(lines[i])
                        if _CODE_FENCE_RE.match(lines[i]):
                            i += 1
                            break
                        i += 1
                    ensure_section(page.page_number)["blocks"].append(
                        ("code", "\n".join(code_lines).strip(), page.page_number)
                    )
                    continue

                # 3. Markdown table block — keep atomic!
                if "|" in line and i + 1 < len(lines) and _TABLE_SEP_RE.match(lines[i + 1]):
                    flush_text()
                    tbl_lines = [line, lines[i + 1]]
                    i += 2
                    while i < len(lines) and "|" in lines[i] and lines[i].strip():
                        tbl_lines.append(lines[i])
                        i += 1
                    ensure_section(page.page_number)["blocks"].append(
                        ("table", "\n".join(tbl_lines).strip(), page.page_number)
                    )
                    continue

                # 4. HTML <table> block (e.g. merged-cell tables from OCRia-1) — keep atomic!
                if _HTML_TABLE_OPEN_RE.match(line):
                    flush_text()
                    html_tbl_lines = [line]
                    if _HTML_TABLE_CLOSE_RE.search(line):
                        i += 1
                    else:
                        i += 1
                        while i < len(lines):
                            html_tbl_lines.append(lines[i])
                            if _HTML_TABLE_CLOSE_RE.search(lines[i]):
                                i += 1
                                break
                            i += 1
                    ensure_section(page.page_number)["blocks"].append(
                        ("table", "\n".join(html_tbl_lines).strip(), page.page_number)
                    )
                    continue

                buf_text.append(line)
                i += 1

            flush_text()

        return [s for s in sections if s["blocks"]]

    def _group_blocks_into_parents(
        self, blocks: list[tuple[str, str, int]]
    ) -> list[list[tuple[str, str, int]]]:
        groups: list[list[tuple[str, str, int]]] = []
        cur: list[tuple[str, str, int]] = []
        cur_len = 0

        for kind, text, page_num in blocks:
            if kind == "text" and len(text) > self.parent_chunk_size:
                if cur:
                    groups.append(cur)
                    cur = []
                    cur_len = 0
                for sub in self._parent_splitter.split_text(text):
                    groups.append([("text", sub, page_num)])
                continue

            if cur and cur_len + len(text) + 2 > self.parent_chunk_size:
                groups.append(cur)
                cur = []
                cur_len = 0
            cur.append((kind, text, page_num))
            cur_len += len(text) + 2

        if cur:
            groups.append(cur)
        return groups

    def _blocks_to_children(
        self, blocks: list[tuple[str, str, int]]
    ) -> list[tuple[str, str, int]]:
        out: list[tuple[str, str, int]] = []
        text_acc: list[str] = []
        text_page = blocks[0][2] if blocks else 1

        def flush_text_acc() -> None:
            if not text_acc:
                return
            joined = "\n\n".join(text_acc).strip()
            text_acc.clear()
            for part in self._child_splitter.split_text(joined):
                out.append(("text", part, text_page))

        for kind, text, page_num in blocks:
            if kind == "table":
                flush_text_acc()
                for tbl_part in self._split_table_preserving_header(text):
                    out.append(("table", tbl_part, page_num))
            elif kind == "code":
                flush_text_acc()
                if len(text) <= int(self.child_chunk_size * 1.4):
                    out.append(("code", text, page_num))
                else:
                    for part in self._child_splitter.split_text(text):
                        out.append(("code", part, page_num))
            else:
                if not text_acc:
                    text_page = page_num
                text_acc.append(text)

        flush_text_acc()
        return out

    def _split_table_preserving_header(self, table_md: str) -> list[str]:
        """Keep table intact if <= 1.5x child_chunk_size; else split repeating header rows."""
        limit = int(self.child_chunk_size * 1.5)
        if len(table_md) <= limit or _HTML_TABLE_OPEN_RE.match(table_md):
            return [table_md]

        lines = table_md.splitlines()
        if len(lines) <= 3:
            return [table_md]

        header = lines[:2]
        body = lines[2:]
        header_len = sum(len(h) + 1 for h in header)
        parts: list[str] = []
        cur_rows: list[str] = []
        cur_len = header_len

        for row in body:
            if cur_rows and cur_len + len(row) + 1 > limit:
                parts.append("\n".join(header + cur_rows))
                cur_rows = [cur_rows[-1]] if self.child_chunk_overlap > 0 else []
                cur_len = header_len + sum(len(r) + 1 for r in cur_rows)
            cur_rows.append(row)
            cur_len += len(row) + 1

        if cur_rows:
            parts.append("\n".join(header + cur_rows))
        return parts

    @staticmethod
    def _classify_content_type(
        kind: str, text: str
    ) -> Literal["text", "table", "code", "heading", "diagram_reference", "error_table"]:
        if kind == "table":
            return "error_table" if _ERROR_TABLE_HINT.search(text) else "table"
        if kind == "code":
            return "code"
        lower = text.lower()
        if any(k in lower for k in ("sơ đồ", "hình ", "figure ", "topology", "wiring", "ladder")):
            return "diagram_reference"
        return "text"

    @staticmethod
    def _make_id(doc_id: str, tag: str, content: str) -> str:
        h = hashlib.sha1(f"{doc_id}:{tag}:{content[:120]}".encode("utf-8")).hexdigest()[:12]
        return f"{doc_id}_{tag}_{h}"
