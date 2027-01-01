"""Fetch every available covariate source and write one dated feature snapshot.

    conda run --no-capture-output -n ceo_stim python scripts/build_features.py --dry-run
    conda run --no-capture-output -n ceo_stim python scripts/heavy.py \
        python scripts/build_features.py --start 2018-06-01

This is the one command that turns six source modules into the single frame
``backtest.run_backtest`` takes, so it is also where the project finds out whether the six
agree. Three things happen here and nowhere else:

1.  **Each source is fetched, transformed and validated on its own**, and a source that
    fails is reported and skipped rather than taking the run down with it. Five working
    covariates are worth having while the sixth is being fixed.
2.  **The parts are assembled**, which refuses a feature name claimed by two sources
    (:func:`chokepoint.features.assemble`). That collision cannot be seen from inside
    either module.
3.  **The result is snapshotted and hashed** through ``fetch.write_snapshot``, so every
    number scored against it later can cite the manifest row it came from (D-004, D-020).

The fetch step is deliberately serial, with a pause between sources. These are other
people's services and the project's licence reads turn on being a modest client; six
parallel fetchers would also be six parallel memory peaks on an 8 GB Mac.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import date, datetime

import pandas as pd

from chokepoint import features, sources
from chokepoint.fetch import FetchError, load_snapshot, write_snapshot

#: Earlier than any target week the project scores, so a covariate needing a long trailing
#: window is not truncated by the fetch window itself.
DEFAULT_START = date(2018, 1, 1)

#: A courtesy pause between sources. Not a rate limit — a statement of intent.
PAUSE_SECONDS = 2.0

SNAPSHOT_SOURCE = "features"

#: The target panel's snapshot, read only to find the last week a backtest can score.
PORTWATCH_SOURCE = "portwatch_daily_chokepoints"


def build(
    *,
    start: date,
    end: date,
    only: list[str] | None = None,
    snapshot_date: date | None = None,
    pause: float = PAUSE_SECONDS,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Fetch and transform each available source. Returns the frame and a per-source note."""
    loaded = sources.load_all()
    wanted = [name for name in sorted(loaded) if only is None or name in only]
    if only:
        unknown = sorted(set(only) - set(loaded))
        for name in unknown:
            print(f"  ! {name}: not available (unwritten, or it failed to import)")

    parts: list[pd.DataFrame] = []
    notes: dict[str, str] = {}
    for index, name in enumerate(wanted):
        if index:
            time.sleep(pause)
        source = loaded[name]
        print(f"  - {name}: fetching {start} to {end}")
        try:
            raw = source.fetch(start=start, end=end, snapshot_date=snapshot_date)
            frame = features.validate_features(source.to_features(raw), source=name)
        except (FetchError, features.FeatureError, OSError, ValueError, KeyError) as exc:
            notes[name] = f"FAILED: {type(exc).__name__}: {exc}"
            print(f"    ! {notes[name]}")
            continue
        parts.append(frame)
        span = (
            f"{frame['week_start'].min().date()} to {frame['week_start'].max().date()}"
            if len(frame)
            else "empty"
        )
        notes[name] = (
            f"{len(frame)} rows, {frame['feature'].nunique()} features, {span}"
        )
        print(f"    ok: {notes[name]}")

    return features.assemble(*parts), notes


def _last_target_week() -> pd.Timestamp | None:
    """The last week the target panel covers, if a PortWatch snapshot is on disk."""
    try:
        daily = load_snapshot(PORTWATCH_SOURCE)
    except (FileNotFoundError, OSError):
        return None
    return pd.to_datetime(daily["date"]).max().normalize()


def _report_availability(frame: pd.DataFrame) -> None:
    """Print which features no forecast origin could have seen, and why that is expected.

    Printed rather than raised, and printed **here** rather than discovered when
    ``run_backtest`` aborts: ``backtest.assert_features_usable`` refuses a feature that is
    out of reach at every origin, which is the correct behaviour and a confusing place to
    first learn that a source serves only its current vintage (D-032).
    """
    cutoff = _last_target_week()
    if cutoff is None:
        print(
            "\nNo PortWatch snapshot on disk, so nothing was checked against the target "
            "panel's last week. Run the loader first to see which features a backtest "
            "could actually use."
        )
        return
    _, dropped = features.drop_unusable(frame, last_cutoff=cutoff)
    if dropped.empty:
        print(f"\nEvery feature is reachable at some origin on or before {cutoff.date()}.")
        return
    print(
        f"\n{len(dropped)} feature(s) are published after the target panel ends "
        f"({cutoff.date()}), so no forecast origin in a backtest on this snapshot can use "
        "them. run_backtest will refuse the frame until they are split off with "
        "features.drop_unusable:"
    )
    for _, row in dropped.iterrows():
        print(
            f"  - {row['feature']}: {row['rows']} rows, first available "
            f"{row['first_available'].date()}"
        )
    print(
        "  This is the expected shape of a single-vintage forecast product (the ACP "
        "water-level projection, EIA STEO). Each fetch archives its vintage, so these "
        "become usable as snapshots accumulate (D-004, D-032)."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, default=DEFAULT_START)
    parser.add_argument("--end", type=date.fromisoformat, default=None)
    parser.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="source names to build; default is every available source",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="report which sources are available and fetch nothing",
    )
    args = parser.parse_args(argv)
    end = args.end or datetime.now().date()

    state = sources.available()
    print("Planned sources:")
    for name, ready in state.items():
        print(f"  [{'x' if ready else ' '}] {name}: {sources.SOURCE_MODULES[name]}")
    if args.dry_run:
        return 0
    if not any(state.values()):
        print("No source module is importable yet; nothing to build.")
        return 1

    print(f"\nBuilding features {args.start} to {end}:")
    frame, notes = build(start=args.start, end=end, only=args.only)
    if frame.empty:
        print("\nEvery source failed or returned nothing. Not writing a snapshot.")
        return 1

    entry = write_snapshot(
        frame,
        source=SNAPSHOT_SOURCE,
        sort_by=["feature", "week_start"],
        url="assembled from chokepoint.sources; see data/MANIFEST.json rows per source",
        date_col="week_start",
        note="; ".join(f"{name}: {note}" for name, note in sorted(notes.items())),
    )
    print(
        f"\n{len(frame)} rows, {frame['feature'].nunique()} features "
        f"({frame['week_start'].min().date()} to {frame['week_start'].max().date()})"
    )
    _report_availability(frame)
    print(f"snapshot {entry.path}\nsha256   {entry.sha256}")
    failed = [name for name, note in notes.items() if note.startswith("FAILED")]
    if failed:
        print(f"\nSources that failed and are NOT in this snapshot: {failed}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
