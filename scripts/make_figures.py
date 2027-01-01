"""Regenerate the figures and their sidecar JSON from the committed results.

    conda run --no-capture-output -n ceo_stim python scripts/make_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

from chokepoint import figures

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    sidecar = figures.write_panama_vs_suez(ROOT)
    print(f"wrote {sidecar.relative_to(ROOT)} and its PNG")
    sidecar = figures.write_all_series(ROOT)
    print(f"wrote {sidecar.relative_to(ROOT)} and its PNG")
    return 0


if __name__ == "__main__":
    sys.exit(main())
