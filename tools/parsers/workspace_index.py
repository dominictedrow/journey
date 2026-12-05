#!/usr/bin/env python3
"""Unified workspace indexer & parser router for PLE engineering tasks.

Scans a task workspace directory, routes each engineering file (`.dxf`, `.ifc`,
`.pdf`, `.xlsx`/`.xlsm`, `.docx`, `.eml`, `.mbox`, plus plain text/code) to its
family parser, flags revision/superseded filename cues, and emits a cached
`workspace_index.json` + compact Markdown overview for the Constraint Ledger
phase (`IDEA-001`, `IDEA-002`, `IDEA-003`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys


THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

REV_CUE_RE = re.compile(
    r"(rev[-_.\s]*[a-z0-9]+|_r\d+\b|\bv\d+(?:\.\d+)?\b|addendum|superseded|obsolete|draft|final|issued|ifc|asi[-_\s]*\d+|rfi[-_\s]*\d+)",
    re.I,
)
SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules"}


def sha256_head(path: Path, limit_bytes: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        h.update(f.read(limit_bytes))
    return h.hexdigest()[:16]


def dispatch_parse(path: Path, *, pdf_toc_threshold: int = 15, ifc_max_elements: int = 150) -> dict:
    ext = path.suffix.lower()
    try:
        if ext == ".dxf":
            import dxf_dump
            return {"parser": "dxf_dump", "summary": dxf_dump.dump_dxf(path)}
        if ext == ".ifc":
            import ifc_dump
            return {"parser": "ifc_dump", "summary": ifc_dump.dump_ifc(path, max_elements=ifc_max_elements)}
        if ext == ".pdf":
            import pymupdf
            import pdf_dump
            doc = pymupdf.open(path)
            n_pages = len(doc)
            doc.close()
            if n_pages > pdf_toc_threshold:
                return {"parser": "pdf_index_toc", "summary": pdf_dump.index_pdf(path)}
            return {"parser": "pdf_dump", "summary": pdf_dump.dump_pdf(path)}
        if ext in (".xlsx", ".xlsm"):
            import xlsx_dump
            return {"parser": "xlsx_dump", "summary": xlsx_dump.dump_xlsx(path)}
        if ext in (".docx", ".eml", ".mbox"):
            import doc_email_dump
            return {"parser": "doc_email_dump", "summary": doc_email_dump.dump_document(path)}
        if ext == ".sec":
            import sec_dump
            return {"parser": "sec_dump", "summary": sec_dump.dump_sec(path)}
        if ext in (".md", ".txt", ".csv", ".json", ".yaml", ".yml", ".py", ".xml", ".toml"):
            text = path.read_text(encoding="utf-8", errors="replace")
            lines = text.splitlines()
            return {
                "parser": "text_head",
                "line_count": len(lines),
                "preview": "\n".join(lines[:40]),
            }
        return {"parser": "metadata_only"}
    except Exception as exc:
        return {"parser": "error", "error": f"{type(exc).__name__}: {exc}"}


def index_workspace(root: Path, parse_contents: bool = True) -> dict:
    files_out = []
    for p in sorted(root.rglob("*")):
        if any(part in SKIP_DIRS for part in p.parts) or p.is_dir():
            continue
        if p.name.startswith("._") or p.name == ".DS_Store":
            continue
        rel = str(p.relative_to(root))
        rev_hits = REV_CUE_RE.findall(rel)
        entry = {
            "path": rel,
            "ext": p.suffix.lower() or "<none>",
            "size_bytes": p.stat().st_size,
            "sha256_16": sha256_head(p),
            "revision_cues": rev_hits,
            "ledger_coverage": "pending",
        }
        if parse_contents:
            entry["parsed"] = dispatch_parse(p)
        files_out.append(entry)

    return {
        "workspace_root": str(root),
        "total_files": len(files_out),
        "total_bytes": sum(f["size_bytes"] for f in files_out),
        "files_with_revision_cues": [f["path"] for f in files_out if f["revision_cues"]],
        "files": files_out,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("workspace", type=Path, help="Workspace directory to index")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    ap.add_argument("--metadata-only", action="store_true", help="Skip deep file parsing")
    args = ap.parse_args()

    idx = index_workspace(args.workspace, parse_contents=not args.metadata_only)
    payload = json.dumps(idx, indent=2, default=str)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8")
        print(f"Indexed {idx['total_files']} files -> {args.out}")
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
