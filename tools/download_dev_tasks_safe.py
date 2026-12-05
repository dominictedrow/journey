#!/usr/bin/env python3
"""Fair-play safe downloader for PLE public dev task workspaces (Track A/B recon).

Downloads ONLY prompt, metadata (`task.toml`), and workspace input files from the
gated Hugging Face dataset `google/physical-engineerings-last-exam`, while
STRICTLY EXCLUDING grader/verifier/test directories (`tests/`, `verifier/`,
`*grader*`, `*paper_score*`, `*solution*`, `*reference*`) at download time so no
agent or subagent can ever accidentally inspect grading code.

Usage:
    export HF_TOKEN=hf_...
    python tools/download_dev_tasks_safe.py --out /Volumes/DOMS_DRIVE/projects/vibe/Kaggle/google/.ple_tasks_safe
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import yaml


FORBIDDEN_PATTERNS = [
    "**/tests/**",
    "tests/**",
    "**/test/**",
    "**/verifier/**",
    "verifier/**",
    "**/*grader*",
    "**/*verifier*",
    "**/*paper_score*",
    "**/solution/**",
    "**/reference/**",
    "**/environment/tools/**",
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dev-set",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "ple" / "eval" / "dev_set.yaml",
        help="Path to upstream ple/eval/dev_set.yaml",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[2] / ".ple_tasks_safe",
        help="Destination directory (defaults to external drive sibling folder to save `/` disk space)",
    )
    parser.add_argument(
        "--tasks",
        type=str,
        default="",
        help="Optional comma-separated subset of task IDs (defaults to all 29 dev tasks)",
    )
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN") or None
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("ERROR: huggingface_hub is not installed. Run: pip install huggingface_hub", file=sys.stderr)
        return 1

    spec = yaml.safe_load(args.dev_set.read_text(encoding="utf-8"))
    repo_id: str = spec["tasks_repo"]
    revision: str = spec["tasks_revision"]
    all_ids = [t["id"] for t in spec["tasks"]]
    selected = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else all_ids

    unknown = set(selected) - set(all_ids)
    if unknown:
        print(f"ERROR: Unknown task IDs: {sorted(unknown)}", file=sys.stderr)
        return 1

    allow_patterns = [f"tasks/{tid}/**" for tid in selected]
    args.out.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {len(selected)} task workspace(s) from {repo_id}@{revision[:10]}...")
    print(f"Destination: {args.out}")
    print(f"Fair-play ignore patterns enforced: {FORBIDDEN_PATTERNS}")

    local_dir = snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        revision=revision,
        local_dir=str(args.out),
        allow_patterns=allow_patterns,
        ignore_patterns=FORBIDDEN_PATTERNS,
        token=token,
    )
    print(f"Done. Safe workspace files saved under: {local_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
