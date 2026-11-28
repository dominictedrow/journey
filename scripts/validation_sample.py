"""Phase 4 exit gate 6: a walk-forward run on real labels with a trivial momentum score.

    python scripts/validation_sample.py [--feature mom_12_1]

Writes reports/validation/<run_id>/. The "model" is FeatureModel: P(up) - P(down) monotone in one
feature. The signal backtest trades the out-of-fold scores, with next-period returns from ret_1d.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from qt.common import config
from qt.common import logging as qtlog
from qt.common.paths import repo_path
from qt.common.runs import run_context
from qt.db import conn as dbconn
from qt.validation import backtest, harness


class FeatureModel:
    """P(up) - P(down) = tanh(x / 3 std) / 1.5, std fitted on the training rows."""

    def __init__(self, col: str = "x") -> None:
        self.col = col

    def fit(self, train: pd.DataFrame) -> None:
        self.scale = float(train[self.col].std()) or 1.0

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        z = np.tanh(test[self.col].fillna(0.0).to_numpy() / (3 * self.scale))
        up, dn = (1 + z) / 3, (1 - z) / 3
        return np.column_stack([dn, 1 - up - dn, up])


def feature_long(conn, name: str) -> pd.DataFrame:
    cur = conn.execute(
        "SELECT asof, asset_id, value FROM features WHERE feature_name = %s "
        "AND feature_version = 1 AND asset_id IS NOT NULL", (name,))  # fmt: skip
    return pd.DataFrame(cur.fetchall(), columns=["asof", "asset_id", name])


def load_panel(conn, feature: str) -> pd.DataFrame:
    cur = conn.execute(
        "SELECT l.decision_at, l.known_at, l.asset_id, a.asset_class, a.ticker, l.label, "
        "l.excess_ret FROM labels l JOIN assets a USING (asset_id) "
        "WHERE l.label_name = 'triple_barrier' ORDER BY l.decision_at, l.asset_id")  # fmt: skip
    lab = pd.DataFrame(cur.fetchall(), columns=["asof", "known_at", "asset_id", "asset_class",
                                                 "ticker", "label", "excess_ret"])  # fmt: skip
    x = feature_long(conn, feature).rename(columns={feature: "x"})
    p = lab.merge(x, on=["asof", "asset_id"], how="inner").dropna(subset=["x"])
    return p.assign(
        decision=pd.to_datetime(p["asof"], utc=True).dt.tz_convert(None).to_numpy()
        .astype("datetime64[D]"),
        known=pd.to_datetime(p["known_at"], utc=True).dt.tz_convert(None).to_numpy()
        .astype("datetime64[D]"),
        asset=p["asset_id"],
        excess_ret=p["excess_ret"].astype(float),
        x=p["x"].astype(float),
    )  # fmt: skip


def backtests(panel, res, conn, cfg) -> pd.DataFrame:
    tested = ~np.isnan(res.oof).any(axis=1)
    p = panel.reset_index(drop=True)[tested].assign(score=harness.score_of(res.oof[tested]))
    r1 = feature_long(conn, "ret_1d")
    r1["asof"] = pd.to_datetime(r1["asof"], utc=True)
    rows = []
    for cls, g in p.groupby("asset_class"):
        scores = g.pivot_table(index="asof", columns="asset_id", values="score")
        scores.index = pd.to_datetime(scores.index, utc=True)
        rets = r1[r1["asset_id"].isin(scores.columns)].pivot_table(
            index="asof", columns="asset_id", values="ret_1d")  # fmt: skip
        nxt = np.expm1(rets.shift(-1)).reindex(index=scores.index, columns=scores.columns)
        h = config.load().config.labels.horizon[cls]
        for b in backtest.run_stress(scores, nxt, cls, h, cfg):
            rows.append({"class": cls, "cost_x": b.stress,
                         **b.stats(cfg.backtest.periods_per_year[cls])})  # fmt: skip
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature", default="mom_12_1")
    a = ap.parse_args(argv)
    settings = config.load()
    connect = lambda: dbconn.connect(settings)  # noqa: E731
    qtlog.setup(settings, connect=connect)
    cfg = settings.config.validation
    with run_context("validation", settings, connect) as run, connect() as conn:
        panel = load_panel(conn, a.feature)
        res = harness.run_walk_forward(panel, FeatureModel, cfg)
        bt = backtests(panel, res, conn, cfg)
        out = harness.write_report(res, repo_path("reports/validation") / run.run_id, run.run_id,
                                   cfg, settings.config_hash, bt)  # fmt: skip
        run.note = f"stand-in model: FeatureModel({a.feature})"
    print(out)
    for k, v in res.summary.items():
        print(f"{k:8s} IC {v['mean_ic']:+.4f}  NW t {v['nw_t']:+.2f}  n {int(v['n']):,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
