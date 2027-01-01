"""S07 step 0: which naive baseline is the bar on each series' scored window (D-040).

    conda run --no-capture-output -n ceo_stim python scripts/heavy.py \
        python scripts/run_s07_bar.py

Runs the baseline suite only, with the same rolling-origin protocol as S05, on every S07
series, and writes ``results/s07_bar.{json,md}``. **No covariate model is run here.** The
point is to fix each series' benchmark before any covariate result on it exists, as D-040
requires. Hormuz is scored twice: on headline rows (before 2026-03-01, D-007) and on all
rows, for its separate table.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from chokepoint import backtest as bt
from chokepoint import baselines as bl
from chokepoint import calendar as cal
from chokepoint import portwatch as pw
from chokepoint import results as rs

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_s05 import HORIZONS, PORTWATCH_SNAPSHOT

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
#: Panama (already benchmarked in S05, re-checked here) plus the PLAN's S07 list.
SERIES = ("chokepoint1", "chokepoint2", "chokepoint3", "chokepoint4", "chokepoint5",
          "chokepoint6", "chokepoint7", "chokepoint8")


def main() -> int:
    daily = pw.load_daily(snapshot_date=PORTWATCH_SNAPSHOT)
    weekly = cal.weekly_index(daily, value_columns=["n_total"])
    weekly = weekly.loc[weekly["portid"].isin(SERIES)].reset_index(drop=True)
    started = time.time()
    forecasts = bt.run_backtest(
        weekly, bl.default_pool(), chokepoints=list(SERIES), horizons=list(HORIZONS),
        snapshot_date=str(PORTWATCH_SNAPSHOT), source=pw.SOURCE,
        extra_config={"stage": "s07_bar"},
    )
    print(f"baselines done in {time.time() - started:.0f}s")
    RUNS.mkdir(parents=True, exist_ok=True)
    forecasts.to_parquet(RUNS / "s07_bar.parquet", index=False)

    tables = {}
    for label, headline in (("headline", True), ("all_rows", False)):
        scored = rs.score_forecasts(forecasts, metric_names=("wape",), headline_only=headline)
        scored = scored.loc[scored["regime"].eq("all")]
        tables[label] = scored
    head = tables["headline"]
    wide = head.pivot_table(index=["chokepoint", "horizon"], columns="model", values="metric_value")
    best = wide.idxmin(axis=1)
    report = {
        "protocol": "baselines only, S05 rolling origins, WAPE %, headline rows (D-007)",
        "provenance": rs.provenance(source=pw.SOURCE),
        "strongest": {f"{cp}/h{h}": name for (cp, h), name in best.items()},
        "wape": {f"{cp}/h{h}": row.round(4).to_dict() for (cp, h), row in wide.iterrows()},
        "origins": {
            f"{cp}/h{h}": int(n) for (cp, h), n in
            rs.headline_rows(forecasts).groupby(["chokepoint", "horizon"])["target_week"]
            .nunique().items()
        },
    }
    hz = tables["all_rows"]
    hz = hz.loc[hz["chokepoint"].eq(rs.HORMUZ)]
    report["hormuz_all_rows"] = {
        f"h{h}": grp.set_index("model")["metric_value"].round(4).to_dict()
        for h, grp in hz.groupby("horizon")
    }
    out = ROOT / "results" / "s07_bar.json"
    out.write_text(json.dumps(report, indent=2, default=str) + "\n")

    lines = ["| series | h | " + " | ".join(wide.columns) + " | strongest |",
             "|---" * (len(wide.columns) + 3) + "|"]
    for (cp, h), row in wide.iterrows():
        cells = " | ".join(f"{v:.2f}" for v in row)
        lines.append(f"| {pw.CHOKEPOINTS[cp]} | {h} | {cells} | **{best[(cp, h)]}** |")
    (ROOT / "results" / "s07_bar.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
