"""S07: a series other than Panama on the S05 protocol, per PREREGISTRATION's S07 section.

    conda run --no-capture-output -n ceo_stim python scripts/heavy.py \
        python scripts/run_s07.py --series chokepoint1 main
    ... run_s07.py --series chokepoint1 oracle | ablation | placebo
    ... run_s07.py --series chokepoint1 report   # -> results/s07_<series>.json

Stages write ``results/runs/s07_<series>_<stage>.parquet`` (gitignored), so the report
rebuilds without refitting. ``run_s07_bar.py`` must have fixed the series' benchmark first
(D-040).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from chokepoint import panel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_s05 import FEATURE_SNAPSHOT, _entropies

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
STAGES = ("main", "oracle", "ablation", "placebo")
SLUG = {"chokepoint1": "suez", "chokepoint2": "panama"}


def _path(series: str, stage: str) -> Path:
    return RUNS / f"s07_{SLUG.get(series, series)}_{stage}.parquet"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--series", required=True, choices=sorted(panel.SERIES_FAMILIES))
    parser.add_argument("stages", nargs="+", choices=[*STAGES, "report"])
    args = parser.parse_args(argv)
    series = args.series
    weekly = panel.weekly_series(series)
    features, dropped = panel.series_features(pd.read_parquet(FEATURE_SNAPSHOT), weekly, series)
    if len(dropped):
        print("dropped as unreachable at every origin (D-032):")
        print(dropped.to_string(index=False))
    print(f"{series}: {features['feature'].nunique()} features kept")
    RUNS.mkdir(parents=True, exist_ok=True)
    for stage in args.stages:
        print(f"== {stage}", flush=True)
        if stage == "report":
            runs = {s: pd.read_parquet(_path(series, s)) for s in STAGES
                    if _path(series, s).is_file()}
            entropy = _entropies(weekly["n_total"].to_numpy(dtype="float64"))
            out = panel.report(series, weekly, features, runs, forecastability=entropy)
            dest = ROOT / "results" / f"s07_{SLUG.get(series, series)}.json"
            dest.write_text(json.dumps(out, indent=2, default=str) + "\n", encoding="utf-8")
            print(f"wrote {dest.relative_to(ROOT)}")
            continue
        frame = panel.run_stage(stage, weekly, features, series, tag=f"s07_{SLUG[series]}")
        frame.to_parquet(_path(series, stage), index=False)
        print(f"wrote {len(frame)} rows to {_path(series, stage).relative_to(ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
