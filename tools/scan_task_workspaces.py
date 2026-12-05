#!/usr/bin/env python3
"""Scans downloaded PLE dev task workspaces (strictly skipping tests/graders)
and writes structured per-task inventory markdown files into `recon/tasks/<id>.md`.

Usage:
    python tools/scan_task_workspaces.py --tasks-root /Volumes/DOMS_DRIVE/projects/vibe/Kaggle/google/.ple_tasks_safe
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import re
import tomllib
import yaml


FORBIDDEN_PARTS = {"tests", "test", "verifier", "solution", "reference"}
FORBIDDEN_SUBSTR = ("grader", "verifier", "paper_score")
REV_RE = re.compile(r"(rev[-_.\s]*\d+|_r\d+\b|\bv\d+\b|addendum|superseded|markup|asi[-_\s]*\d+|rfi[-_\s]*\d+)", re.I)


def is_forbidden(rel_parts: tuple[str, ...]) -> bool:
    lowered = [p.lower() for p in rel_parts]
    if any(p in FORBIDDEN_PARTS for p in lowered):
        return True
    return any(sub in p for p in lowered for sub in FORBIDDEN_SUBSTR)


def scan_one_task(task_meta: dict, task_dir: Path, out_dir: Path) -> dict:
    tid = task_meta["id"]
    ext_counts: Counter[str] = Counter()
    total_bytes = 0
    rev_candidates: list[str] = []
    prompt_preview = ""
    mcp_info = "Unknown (check task.toml / container)"

    if task_dir.exists():
        for p in sorted(task_dir.rglob("*")):
            rel = p.relative_to(task_dir)
            if is_forbidden(rel.parts) or p.is_dir():
                continue
            if p.name.startswith("._") or p.name == ".DS_Store":
                continue
            size = p.stat().st_size
            total_bytes += size
            ext = p.suffix.lower() or "<no_ext>"
            ext_counts[ext] += 1
            if REV_RE.search(str(rel)):
                rev_candidates.append(str(rel))
            if p.name in ("instruction.md", "prompt.md", "task.toml") and p.name == "task.toml":
                try:
                    tdata = tomllib.loads(p.read_text(encoding="utf-8", errors="replace"))
                    if "instruction" in tdata and not prompt_preview:
                        prompt_preview = str(tdata["instruction"]).strip()[:600]
                    if "mcp_servers" in str(tdata):
                        mcp_info = "Present in task.toml"
                except Exception:
                    pass
            elif p.name in ("instruction.md", "prompt.md") and not prompt_preview:
                prompt_preview = p.read_text(encoding="utf-8", errors="replace").strip()[:600]

    lines = [
        f"# Task Census: `{tid}`",
        "",
        f"- **Title:** {task_meta.get('title', '')}",
        f"- **Discipline:** {task_meta.get('domain', '')}",
        f"- **Grading Type:** `{task_meta.get('grading', '')}` (`final_message`: `{task_meta.get('final_message', False)}`)",
        f"- **Time Limit:** {task_meta.get('time_limit_min', 360)} min",
        f"- **Deliverable(s):** `{', '.join(task_meta.get('deliverables', []))}`",
        f"- **Workspace Present Locally:** `{'Yes' if task_dir.exists() else 'No (awaiting HF_TOKEN download)'}`",
        f"- **Total Allowed Files:** {sum(ext_counts.values())} ({total_bytes / (1024 * 1024):.2f} MiB)",
        f"- **Files by Extension:** {dict(ext_counts.most_common())}",
        f"- **Revision / Markup Filename Hits ({len(rev_candidates)}):** {rev_candidates[:15]}",
        f"- **MCP Info:** {mcp_info}",
        "",
        "## Prompt Excerpt",
        "```text",
        prompt_preview or "(Populate after running download_dev_tasks_safe.py with HF_TOKEN)",
        "```",
        "",
        "## Subagent Deep-Read Notes (To Fill in Track A)",
        "- **Where constraints live:** *TBD*",
        "- **Units systems seen:** *TBD*",
        "- **Hardest part for an agent:** *TBD*",
        "",
    ]
    out_file = out_dir / f"{tid}.md"
    out_file.write_text("\n".join(lines), encoding="utf-8")
    return {
        "id": tid,
        "files": sum(ext_counts.values()),
        "mib": round(total_bytes / (1024 * 1024), 2),
        "revs": len(rev_candidates),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--dev-set",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "ple" / "eval" / "dev_set.yaml",
    )
    ap.add_argument(
        "--tasks-root",
        type=Path,
        default=Path(__file__).resolve().parents[2] / ".ple_tasks_safe" / "tasks",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "recon" / "tasks",
    )
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    spec = yaml.safe_load(args.dev_set.read_text(encoding="utf-8"))
    rows = [scan_one_task(t, args.tasks_root / t["id"], args.out_dir) for t in spec["tasks"]]
    print(f"Wrote {len(rows)} task files to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
