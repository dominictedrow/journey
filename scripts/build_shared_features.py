"""Build the shared covariate families into their own snapshot, beside the pinned one.

    conda run --no-capture-output -n ceo_stim python -u scripts/build_shared_features.py
    ... build_shared_features.py --offline   # re-transform today's raw snapshots, no network

``build_features.py`` writes ``features.parquet`` under today's date. Run on 2027-01-01 with
``--only``, it would replace the pinned 2027-01-01 snapshot that S05 and S07 are scored on
with a frame holding none of ACP, Gatun or SCA. This script reuses its ``build`` step for
the sources that snapshot lacks and writes them as ``features_shared`` instead, with its own
manifest row. A run on these families later assembles both frames
(``features.assemble`` refuses any name claimed twice).

Sources: ``openmeteo``, ``enso``, ``calendar_features``, ``economic``. CDS seasonal is left out
(no account yet). Within ``economic`` the EIA series fail without ``EIA_API_KEY`` and are
skipped with a warning; GPR, TPU, GSCPI and CLI still build.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_features import DEFAULT_START, build

from chokepoint import features, sources
from chokepoint.fetch import load_snapshot, write_snapshot

SOURCES = ["openmeteo", "enso", "calendar_features", "economic"]
SNAPSHOT_SOURCE = "features_shared"


def rebuild_offline() -> tuple[pd.DataFrame, dict[str, str]]:
    """Each source's ``to_features`` on its raw snapshot already on disk. No request made."""
    loaded = sources.load_all()
    parts, notes = [], {}
    for name in SOURCES:
        try:
            raw = load_snapshot(name)
            frame = features.validate_features(loaded[name].to_features(raw), source=name)
        except (features.FeatureError, OSError, ValueError, KeyError) as exc:
            notes[name] = f"FAILED: {type(exc).__name__}: {exc}"
            continue
        parts.append(frame)
        notes[name] = (f"{len(frame)} rows, {frame['feature'].nunique()} features "
                       "(offline, from the raw snapshot)")
    frame = features.assemble(*parts, name="shared features") if parts else pd.DataFrame()
    return frame, notes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args(argv)
    end = datetime.now().date()
    print(f"Building {SOURCES} {DEFAULT_START} to {end}", flush=True)
    if args.offline:
        frame, notes = rebuild_offline()
    else:
        frame, notes = build(start=DEFAULT_START, end=end, only=SOURCES)
    for name, note in sorted(notes.items()):
        print(f"  {name}: {note}")
    if frame.empty:
        print("Every source failed; nothing written.")
        return 1
    entry = write_snapshot(
        frame,
        source=SNAPSHOT_SOURCE,
        sort_by=["feature", "week_start"],
        url="assembled from chokepoint.sources (shared families); see per-source rows",
        date_col="week_start",
        note="; ".join(f"{name}: {note}" for name, note in sorted(notes.items())),
    )
    per_source = frame["feature"].astype(str).str.split(".").str[0].value_counts()
    print(f"\n{len(frame)} rows, {frame['feature'].nunique()} features")
    print(per_source.to_string())
    print(f"snapshot {entry.path}\nsha256   {entry.sha256}")
    failed = [name for name, note in notes.items() if str(note).startswith("FAILED")]
    if failed:
        print(f"FAILED and not in the snapshot: {failed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
