"""EXP-001: the momentum baseline through the rules engine (experiments/EXP-001_momentum_baseline).

    python scripts/exp001.py                    # full pre-registered run
    python scripts/exp001.py --smoke 20         # first 20 sessions only, 1x vwap run, for timing

Writes experiments/EXP-001_momentum_baseline/<run_id>/: results.json, nav.csv, fills.csv.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import nullcontext
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd

from qt.common import config
from qt.common import logging as qtlog
from qt.common.paths import repo_path
from qt.common.runs import git_sha, new_run_id, run_context
from qt.db import conn as dbconn
from qt.rules import backtest, baseline
from qt.rules.inputs import InputBuilder
from qt.validation import metrics


def excess_returns(conn) -> pd.DataFrame:
    rows = conn.execute(
        "SELECT decision_at, asset_id, excess_ret FROM labels WHERE label_name = 'triple_barrier' "
        "AND version = (SELECT max(version) FROM labels WHERE label_name = 'triple_barrier')"
    ).fetchall()
    df = pd.DataFrame(rows, columns=["asof", "asset_id", "excess_ret"])
    df["asof"] = pd.to_datetime(df["asof"], utc=True)
    return df


def ic_by_class(panel: pd.DataFrame, xr: pd.DataFrame, cfg, lo, hi) -> dict:
    p = panel.merge(xr, on=["asof", "asset_id"], how="inner")
    p = p[(p["asof"] >= lo) & (p["asof"] <= hi)]
    out = {}
    for cls, g in p.groupby("asset_class"):
        ic = metrics.daily_rank_ic(g["asof"], g["s"], g["excess_ret"].astype(float))
        summ = metrics.ic_summary(ic["ic"], cfg.validation.nw_lag[cls], cfg.validation.keep_bar)
        out[cls] = {"mean_ic": summ.mean_ic, "nw_t": summ.nw_t, "n_days": summ.n_days}
    return out


def buy_hold(builder: InputBuilder, ticker: str, sessions) -> float:
    aid = int(builder.assets.index[builder.assets["ticker"] == ticker][0])
    px = builder.px[aid].reindex(pd.to_datetime(sessions)).ffill()
    return metrics.sharpe(px.pct_change().dropna(), 252)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", type=int, default=0, help="run only the first N sessions")
    a = ap.parse_args(argv)
    settings = config.load()
    cfg = settings.config
    bt = cfg.rules.backtest
    start, end = date.fromisoformat(str(bt.start)), date.fromisoformat(str(bt.end))
    connect = lambda: dbconn.connect(settings)  # noqa: E731
    if not a.smoke:
        qtlog.setup(settings, connect=connect)
    clock = {}
    # smoke runs stay out of `runs` and never push a failure alert
    ctx = (nullcontext(SimpleNamespace(run_id=new_run_id("exp001smoke"))) if a.smoke
           else run_context("exp001", settings, connect))  # fmt: skip
    with ctx as run, connect() as conn:
        t0 = time.perf_counter()
        panel = baseline.load_panel(conn, cfg.rules)
        panel["asof"] = pd.to_datetime(panel["asof"], utc=True)
        panel = panel.reset_index(drop=True)
        panel["c"] = baseline.fit_oof_c(panel, cfg.validation, cfg.rules.baseline.min_train_rows)
        scorer = baseline.MomentumBaseline(panel[["asof", "asset_id", "s", "c"]])
        clock["baseline_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        builder = InputBuilder(conn, cfg, start, end)
        clock["builder_s"] = time.perf_counter() - t0
        xr = excess_returns(conn)

    sessions = [d for d in builder.sessions if start <= d <= end]
    if a.smoke:
        sessions = sessions[: a.smoke]
    fills = builder.fills(sessions)

    def build_input(t, book, state, bought):
        return builder.build(t, book, state, bought, scorer.scores(builder._t(t)))

    variants = {"vwap_1x": ("vwap", 1.0)} if a.smoke else {
        "vwap_1x": ("vwap", 1.0), "vwap_2x": ("vwap", 2.0), "vwap_3x": ("vwap", 3.0),
        "open_1x": ("open", 1.0)}  # fmt: skip
    runs, summary = {}, {}
    for name, (col, stress) in variants.items():
        t0 = time.perf_counter()
        runs[name] = backtest.run_backtest(sessions, build_input, fills, cfg, col, stress)
        clock[f"{name}_s"] = time.perf_counter() - t0
        summary[name] = backtest.summarize(runs[name])
        print(f"{name}: sharpe {summary[name]['sharpe']:+.3f}  mdd {summary[name]['mdd']:+.3f}  "
              f"({clock[f'{name}_s']:.0f}s)", flush=True)  # fmt: skip

    base = runs["vwap_1x"]
    # sanity 1: replay; the first 20 sessions twice, bit-identical nav and fills
    k = sessions[: min(20, len(sessions))]
    r1, r2 = (backtest.run_backtest(k, build_input, fills, cfg) for _ in range(2))
    replay_ok = r1.nav.equals(r2.nav) and r1.fills.equals(r2.fills)
    # sanity 3: calibration of the out-of-fold c over the window
    lo, hi = builder._t(sessions[0]), builder._t(sessions[-1])
    w = panel[(panel["asof"] >= lo) & (panel["asof"] <= hi)].dropna(subset=["c"])
    w = w[w["label"] != 0]  # D-059: c is P(up | a barrier was hit), so calibrate on those rows
    cal = metrics.calibration_table(w["label"].to_numpy(), w["c"].to_numpy(),
                                    cfg.validation.calibration_bins)  # fmt: skip
    floors = base.cash.iloc[:-1]
    result = {
        "run_id": run.run_id, "git_sha": git_sha(), "config_hash": settings.config_hash,
        "window": [str(sessions[0]), str(sessions[-1])], "n_sessions": len(sessions),
        "smoke": a.smoke, "clock_s": clock, "summary": summary,
        "ic": ic_by_class(panel, xr, cfg, lo, hi),
        "ece": metrics.ece(cal), "calibration": cal.to_dict("records"),
        "context_sharpe": {t: buy_hold(builder, t, sessions) for t in ("SPY", "BTC/USD")},
        "sanity": {
            "replay_bit_identical": bool(replay_ok),
            "holdout_untouched": bool(sessions[-1] < cfg.validation.holdout.start),
            "ece_le_0.05": bool(metrics.ece(cal) <= 0.05),
            "min_cash_frac": float(floors.min()) if len(floors) else None,
            "cash_floor_breaches": int((floors < cfg.rules.modes.opportunity.cash_floor - 1e-6)
                                       .sum()),  # fmt: skip
            "nav_finite_positive": bool(np.isfinite(base.nav).all() and (base.nav > 0).all()),
        },
    }  # fmt: skip
    out = repo_path("experiments/EXP-001_momentum_baseline") / run.run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(result, indent=2, default=str))
    pd.DataFrame({n: r.nav for n, r in runs.items()}).to_csv(out / "nav.csv")
    base.fills.to_csv(out / "fills.csv", index=False)
    print(out)
    print(json.dumps({k: result[k] for k in ("ic", "ece", "sanity", "context_sharpe")},
                     indent=2, default=str))  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
