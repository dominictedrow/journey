#!/usr/bin/env python3
"""Compact parser for UFGS / SpecsIntact `.SEC` XML specification files.

Stdlib-only (`xml.etree.ElementTree`, 0 MB install footprint). Extracts section
number (`<SCN>`), title (`<STL>`), date (`<DTE>`), preparing activity (`<PRA>`),
superseding cues from `<HDR>`, part/subpart outline (`<PRT>`, `<SPT>`, `<TTL>`),
referenced standards (`<RID>`), submittals (`<SUB>`), and clean stripped text.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET
from typing import Any


SUPERSEDE_RE = re.compile(r"supersed\w*[^<\n]{0,120}", re.I)


def _clean_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _elem_text(elem: ET.Element | None) -> str:
    if elem is None:
        return ""
    return _clean_ws("".join(elem.itertext()))


def dump_sec(path: str | Path, *, max_body_chars: int = 8000) -> dict[str, Any]:
    """Parse a UFGS SpecsIntact `.SEC` file into a compact dictionary."""
    sec_path = Path(path)
    raw_bytes = sec_path.read_bytes()
    try:
        root = ET.fromstring(raw_bytes)
    except ET.ParseError:
        text = raw_bytes.decode("windows-1252", errors="replace")
        # Fallback: strip XML tags cleanly if malformed SGML
        stripped = _clean_ws(re.sub(r"<[^>]+>", " ", text))
        return {
            "file": sec_path.name,
            "size_bytes": len(raw_bytes),
            "parse_mode": "regex_fallback",
            "body_preview": stripped[:max_body_chars],
        }

    section_num = _elem_text(root.find(".//SCN"))
    title = _elem_text(root.find(".//STL"))
    date = _elem_text(root.find(".//DTE"))
    prep_activity = _elem_text(root.find(".//PRA"))

    hdr_text = _elem_text(root.find(".//HDR"))
    supersedes = [m.group(0).strip() for m in SUPERSEDE_RE.finditer(hdr_text)]

    outline: list[str] = []
    for tag in ("PRT", "SPT"):
        for node in root.findall(f".//{tag}"):
            ttl = _elem_text(node.find("TTL"))
            if ttl:
                prefix = "PART: " if tag == "PRT" else "  - "
                outline.append(f"{prefix}{ttl}")

    # Collect unique referenced standards (<RID>) and submittals (<SUB>)
    refs = sorted({_elem_text(r) for r in root.findall(".//RID") if _elem_text(r)})
    submittals = []
    seen_sub: set[str] = set()
    for s in root.findall(".//SUB"):
        st = _elem_text(s)
        if st and st not in seen_sub:
            seen_sub.add(st)
            submittals.append(st)

    notes = [_elem_text(n) for n in root.findall(".//NPR") if _elem_text(n)][:8]

    # Clean prose blocks (<TXT>, <TTL>)
    body_parts: list[str] = []
    for elem in root.iter():
        if elem.tag in ("TTL", "TXT"):
            t = _elem_text(elem)
            if t:
                body_parts.append(f"## {t}" if elem.tag == "TTL" else t)
    full_body = "\n".join(body_parts)
    truncated = len(full_body) > max_body_chars

    return {
        "file": sec_path.name,
        "size_bytes": len(raw_bytes),
        "parse_mode": "xml",
        "section": section_num,
        "title": title,
        "date": date,
        "preparing_activity": prep_activity,
        "supersedes": supersedes,
        "outline": outline[:80],
        "references": refs[:80],
        "submittals": submittals[:60],
        "designer_notes": notes,
        "body_chars": len(full_body),
        "body_truncated": truncated,
        "body": full_body[:max_body_chars],
    }


def format_compact(data: dict[str, Any]) -> str:
    lines = [
        f"# SEC: {data.get('section') or data['file']} — {data.get('title', '')}",
        f"- File: `{data['file']}` ({data['size_bytes']} bytes) | Date: `{data.get('date', '')}` | Activity: `{data.get('preparing_activity', '')}`",
    ]
    if data.get("supersedes"):
        lines.append(f"- Supersedes: {'; '.join(data['supersedes'])}")
    if data.get("outline"):
        lines.append("\n## Outline")
        lines.extend(data["outline"][:40])
    if data.get("references"):
        lines.append(f"\n## References ({len(data['references'])})")
        lines.append(", ".join(data["references"][:40]))
    if data.get("submittals"):
        lines.append(f"\n## Submittals ({len(data['submittals'])})")
        for s in data["submittals"][:25]:
            lines.append(f"- {s}")
    if data.get("body"):
        lines.append("\n## Spec Text" + (" (truncated)" if data.get("body_truncated") else ""))
        lines.append(data["body"])
    return "\n".join(lines).strip() + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sec_file", type=Path, help="Path to .SEC file")
    ap.add_argument("--json", action="store_true", help="Emit JSON instead of compact Markdown")
    ap.add_argument("--max-body-chars", type=int, default=8000, help="Max body characters to include")
    args = ap.parse_args(argv)

    data = dump_sec(args.sec_file, max_body_chars=args.max_body_chars)
    if args.json:
        sys.stdout.write(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    else:
        sys.stdout.write(format_compact(data))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
