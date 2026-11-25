"""Fetch REAL Public Benchmarks & Heavy Industrial PDFs for Thorough Pre-Competition Testing.

Downloads & normalizes (strictly open/academic sources):
1. `tridm/VMLU` (Vietnamese STEM/IT MCQs: Computer Network, Computer Architecture,
   Operating System, Electrical Engineering, Applied Informatics, Metrology Engineer).
2. `khangmacon/cybermetric-10000` (Expert-verified Cybersecurity & Network MCQs).
3. `Rzkoohi/CCNA_medium` (Cisco networking technical Q&A -> structured KB docs).
4. `mahend72/ICSThreatQA-Dataset` (PLC/SCADA/ICS threat intelligence QA -> structured KB docs).
5. Official `Modbus_Application_Protocol_V1_1b3.pdf` & `NIST.SP.800-82r3.pdf` (real multi-dozen/
   multi-hundred-page industrial PDFs to stress-test LiteParse + OCRia-nano-1!).
"""

from __future__ import annotations

import csv
import io
import json
import re
import shutil
import urllib.request
from pathlib import Path
from typing import Any

VMLU_TECH_SUBJECTS = {
    "11": "applied_informatics",
    "12": "computer_architecture",
    "13": "computer_network",
    "15": "electrical_engineering",
    "19": "metrology_engineer",
    "20": "operating_system",
}

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; AI4IndustryEval/1.0)"}


def _http_get(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _fetch_hf_rows(dataset: str, split: str, max_rows: int = 1000, config: str = "default") -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    offset = 0
    page = 100
    while offset < max_rows:
        length = min(page, max_rows - offset)
        url = (
            f"https://datasets-server.huggingface.co/rows"
            f"?dataset={dataset}&config={config}&split={split}&offset={offset}&length={length}"
        )
        data = json.loads(_http_get(url, timeout=30).decode("utf-8", "ignore"))
        batch = data.get("rows", [])
        if not batch:
            break
        rows.extend(item["row"] for item in batch)
        offset += len(batch)
        if len(batch) < length:
            break
    return rows


def fetch_vmlu_vi_tech(out_jsonl: Path) -> int:
    """Download labeled Vietnamese IT/Network/Hardware/EE MCQs from tridm/VMLU."""
    items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for split, cap in [("validation", 800), ("train", 400)]:
        rows = _fetch_hf_rows("tridm/VMLU", split=split, max_rows=cap)
        for row in rows:
            qid = str(row.get("id", ""))
            prefix = qid.split("-")[0] if "-" in qid else ""
            if prefix not in VMLU_TECH_SUBJECTS:
                continue
            if qid in seen_ids:
                continue
            choices = row.get("choices") or []
            ans = str(row.get("answer", "")).strip().upper()
            if len(choices) < 4 or ans not in ("A", "B", "C", "D"):
                continue

            opts: dict[str, str] = {}
            for idx, letter in enumerate(("A", "B", "C", "D")):
                raw_opt = str(choices[idx]).strip()
                raw_opt = re.sub(rf"^{letter}[\.\)\:]\s*", "", raw_opt)
                opts[letter] = raw_opt

            seen_ids.add(qid)
            items.append(
                {
                    "id": f"VMLU-{qid}",
                    "category": VMLU_TECH_SUBJECTS[prefix],
                    "question": str(row.get("question", "")).strip(),
                    "options": opts,
                    "answer": ans,
                }
            )

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    return len(items)


def _parse_cybermetric_row(idx: int, row: dict[str, Any]) -> dict[str, Any] | None:
    raw_in = str(row.get("input", "")).strip()
    raw_out = str(row.get("output", "")).strip()
    m_ans = re.match(r"^\s*([ABCD])\s*[:\.\)]", raw_out)
    if not m_ans:
        return None
    ans = m_ans.group(1).upper()

    lines = [ln.strip() for ln in raw_in.splitlines() if ln.strip()]
    q_lines: list[str] = []
    opts: dict[str, str] = {}
    for ln in lines:
        mo = re.match(r"^([ABCD])\s*[:\.\)]\s*(.+)$", ln)
        if mo:
            opts[mo.group(1).upper()] = mo.group(2).strip()
        elif not opts:
            q_lines.append(ln)
    if len(opts) != 4 or not q_lines:
        return None

    q_text = " ".join(q_lines)
    q_low = (q_text + " " + " ".join(opts.values())).lower()
    is_net_ot = any(
        k in q_low
        for k in (
            "scada", "ics", "plc", "modbus", "nist", "firewall", "vlan", "tcp", "udp",
            "dns", "dhcp", "arp", "ospf", "bgp", "switch", "router", "network", "protocol",
            "port", "packet", "ids", "ips", "dmz", "industrial", "control system", "siem",
        )
    )
    return {
        "id": f"CM-{idx:04d}",
        "category": "cybermetric_net_ot" if is_net_ot else "cybermetric_sec",
        "question": q_text,
        "options": opts,
        "answer": ans,
        "_priority": 1 if is_net_ot else 0,
    }


def fetch_cybermetric(out_jsonl: Path, limit: int = 100) -> int:
    rows = _fetch_hf_rows("khangmacon/cybermetric-10000", split="validation", max_rows=500)
    parsed = [p for i, r in enumerate(rows, start=1) if (p := _parse_cybermetric_row(i, r))]
    # Prioritize network/OT/industrial-relevant MCQs first
    parsed.sort(key=lambda x: x["_priority"], reverse=True)
    selected = parsed[:limit]
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for it in selected:
            it.pop("_priority", None)
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    return len(selected)


def fetch_ccna_kb(out_md: Path, max_entries: int = 400) -> int:
    rows = _fetch_hf_rows("Rzkoohi/CCNA_medium", split="train", max_rows=max_entries)
    blocks = ["# Cisco CCNA Networking Reference Corpus (Public Dataset)\n"]
    count = 0
    for idx, r in enumerate(rows, start=1):
        q = str(r.get("question", "")).strip()
        a = str(r.get("answer", "")).strip()
        if not q or not a:
            continue
        blocks.append(f"## CCNA-{idx:04d}: {q[:120]}\n**Question:** {q}\n\n**Technical Answer:** {a}\n")
        count += 1
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(blocks), encoding="utf-8")
    return count


def fetch_icsthreatqa_kb(out_md: Path) -> int:
    blocks = ["# ICSThreatQA — Industrial Control Systems (PLC/SCADA) Security Knowledge Base\n"]
    count = 0
    for fname in ("factual.csv", "contrastive.csv", "inferential.csv"):
        url = f"https://raw.githubusercontent.com/mahend72/ICSThreatQA-Dataset/main/qa_pairs_benchmark/{fname}"
        try:
            raw = _http_get(url, timeout=25).decode("utf-8-sig", errors="replace")
            reader = csv.DictReader(io.StringIO(raw))
            blocks.append(f"## ICSThreatQA — {fname.replace('.csv', '').title()}\n")
            for row in reader:
                vals = list(row.values())
                q = (row.get("Question") or row.get("question") or (vals[0] if vals else "") or "").strip()
                a = (row.get("Answer") or row.get("answer") or (vals[1] if len(vals) > 1 else "") or "").strip()
                if q and a:
                    blocks.append(f"### {q[:110]}\n{a}\n")
                    count += 1
        except Exception as exc:
            print(f"[WARN] ICSThreatQA {fname}: {exc}")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(blocks), encoding="utf-8")
    return count


def fetch_real_industrial_pdfs(kb_heavy_dir: Path) -> list[tuple[str, int]]:
    kb_heavy_dir.mkdir(parents=True, exist_ok=True)
    targets = [
        ("modbus_protocol_v1_1b3.pdf", "https://modbus.org/docs/Modbus_Application_Protocol_V1_1b3.pdf"),
        ("nist_sp_800_82r3_ot_security.pdf", "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-82r3.pdf"),
    ]
    fetched: list[tuple[str, int]] = []
    for fname, url in targets:
        dest = kb_heavy_dir / fname
        if dest.exists() and dest.stat().st_size > 50_000:
            fetched.append((fname, dest.stat().st_size))
            continue
        try:
            data = _http_get(url, timeout=45)
            if data[:4] == b"%PDF":
                dest.write_bytes(data)
                fetched.append((fname, len(data)))
            else:
                print(f"[WARN] {fname} response was not PDF ({len(data)} bytes)")
        except Exception as exc:
            print(f"[WARN] Failed downloading {fname}: {exc}")
    return fetched


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    bench_dir = root / "data" / "public_benchmarks"
    kb_heavy_dir = root / "data" / "kb_heavy"
    kb_sample_dir = root / "data" / "kb_sample"

    # Copy our 4 Vietnamese industrial manuals into kb_heavy so heavy index is a strict superset
    kb_heavy_dir.mkdir(parents=True, exist_ok=True)
    if kb_sample_dir.exists():
        for f in kb_sample_dir.iterdir():
            if f.is_file():
                shutil.copy2(f, kb_heavy_dir / f.name)

    n_vmlu = fetch_vmlu_vi_tech(bench_dir / "vmlu_vi_tech.jsonl")
    print(f"[OK] VMLU Vietnamese Tech MCQs: {n_vmlu} -> {bench_dir / 'vmlu_vi_tech.jsonl'}")

    n_cm = fetch_cybermetric(bench_dir / "cybermetric_100.jsonl", limit=100)
    print(f"[OK] CyberMetric Net/OT/Sec MCQs: {n_cm} -> {bench_dir / 'cybermetric_100.jsonl'}")

    n_ccna = fetch_ccna_kb(kb_heavy_dir / "05_ccna_networking_corpus.md", max_entries=400)
    print(f"[OK] CCNA Networking KB docs: {n_ccna} entries")

    n_ics = fetch_icsthreatqa_kb(kb_heavy_dir / "06_icsthreatqa_corpus.md")
    print(f"[OK] ICSThreatQA PLC/SCADA KB docs: {n_ics} entries")

    pdfs = fetch_real_industrial_pdfs(kb_heavy_dir)
    for name, sz in pdfs:
        print(f"[OK] Real Industrial PDF: {name} ({sz / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
