"""MomentumBaseline: s construction, out-of-fold isotonic c, no-lookahead (component doc §8)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from qt.common import config
from qt.rules.baseline import MomentumBaseline, fit_oof_c, scores_s

SETTINGS = config.load().config
V = SETTINGS.validation
MIN = SETTINGS.rules.baseline.min_train_rows


def make_panel(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2019-01-01", "2026-01-30")
    rows = []
    for cls, ids in (("equity", range(10)), ("crypto", range(100, 108))):
        for a in ids:
            s = rng.random(len(days))
            y = rng.random(len(days)) < 0.3 + 0.4 * s  # weak monotone signal
            lab = np.where(rng.random(len(days)) < 0.5, 0, np.where(y, 1, -1))  # half undecided
            rows.append(pd.DataFrame({"decision": days, "asset_id": a, "asset_class": cls,
                                      "s": s, "label": lab}))  # fmt: skip
    p = pd.concat(rows, ignore_index=True)
    p["decision"] = p["decision"].to_numpy().astype("datetime64[D]")
    p["known"] = p["decision"] + np.timedelta64(7, "D")
    return p


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return make_panel()


@pytest.fixture(scope="module")
def c(panel) -> pd.Series:
    return fit_oof_c(panel, V, MIN)


def test_planted_future_label_no_lookahead(panel, c):
    d = panel["decision"]
    q = (d >= np.datetime64("2021-07-01")) & (d <= np.datetime64("2021-09-30"))
    plant = panel.copy()
    plant.loc[q, "label"] = np.where(plant.loc[q, "s"] > 0.5, -1, 1)  # inverted, all decisive
    c2 = fit_oof_c(plant, V, MIN)
    upto = d <= np.datetime64("2021-09-30")  # the planted quarter itself is out-of-fold too
    assert upto.sum() > 0 and c[upto].notna().any()
    pd.testing.assert_series_equal(c[upto], c2[upto], check_exact=True)
    after = d > np.datetime64("2021-09-30")
    assert not c[after].equals(c2[after])  # not vacuous: later folds train on the plant


def test_c_is_p_up_given_barrier_and_predicted_on_label_zero_rows(panel, c):
    d = panel["decision"]
    scored = c.notna()
    assert scored[panel["label"] == 0].any()  # label-0 rows get a c too
    # c reflects P(up | decisive) ~ 0.3 + 0.4 s, not the ~0.5*(that) base rate of label == 1
    hi = scored & (panel["s"] > 0.9) & (d > np.datetime64("2022-01-01"))
    assert c[hi].mean() > 0.55


def test_min_train_rows_counts_decisive_rows_only(panel):
    p = panel[panel.asset_class == "equity"].reset_index(drop=True)
    p = p.assign(label=0)  # nothing decisive: no fit, no c, however many rows
    assert fit_oof_c(p, V, MIN).isna().all()


def test_c_monotone_in_s_within_fold_and_class(panel, c):
    blk = panel["decision"].between(np.datetime64("2022-01-01"), np.datetime64("2022-03-31"))
    for _, g in panel[blk].assign(c=c[blk]).groupby("asset_class"):
        g = g.sort_values("s")
        assert g["c"].notna().all()
        assert (np.diff(g["c"].to_numpy()) >= -1e-12).all()
        assert g["c"].between(0, 1).all()


def test_nan_before_first_block_and_holdout_unscored(panel, c):
    d = panel["decision"]
    assert c[d <= np.datetime64("2020-12-31")].isna().all()
    assert c[(d > np.datetime64("2021-01-01")) & (d <= np.datetime64("2025-11-30"))].notna().all()
    assert c[d >= np.datetime64("2025-12-01")].isna().all()


def test_class_with_too_few_training_rows_is_nan(panel):
    p = panel[(panel.asset_class == "equity") | (panel.decision >= np.datetime64("2021-01-01"))]
    out = fit_oof_c(p.reset_index(drop=True), V, MIN)
    p = p.reset_index(drop=True)
    q1 = p["decision"].between(
        np.datetime64("2021-01-01"), np.datetime64("2021-03-31")
    )  # crypto has no pre-2021 training rows
    assert out[q1 & (p["asset_class"] == "crypto")].isna().all()
    assert out[q1 & (p["asset_class"] == "equity")].notna().all()


def test_scores_s_equity_passthrough_and_crypto_percentile():
    asof = pd.to_datetime(["2022-01-03"] * 4 + ["2022-01-04"] * 3)
    f = pd.DataFrame({
        "asof": asof,
        "asset_id": [1, 2, 10, 11, 1, 10, 11],
        "asset_class": ["equity", "etf", "crypto", "crypto", "equity", "crypto", "crypto"],
        "comp_momentum": [0.7, 0.2, np.nan, np.nan, 0.9, np.nan, np.nan],
        "ret_63d": [0.1, 0.5, 0.3, -0.2, 0.0, -0.1, 0.4],
    })  # fmt: skip
    s = scores_s(f)
    assert s[(asof[0], 1)] == 0.7 and s[(asof[4], 1)] == 0.9
    assert s[(asof[0], 2)] == 0.2
    assert s[(asof[0], 10)] == 1.0 and s[(asof[0], 11)] == 0.5  # ranks within the day, in (0, 1]
    assert s[(asof[4], 10)] == 0.5 and s[(asof[4], 11)] == 1.0  # equities don't enter the rank


def test_scores_key_is_robust_to_tz_aware_utc_asof():
    # load_panel-shaped: tz-aware UTC asof
    a = pd.Timestamp("2022-01-03 22:00", tz="UTC")  # 17:00 EST, Jan 3
    b = pd.Timestamp("2022-07-05 21:00", tz="UTC")  # 17:00 EDT, Jul 5
    fr = pd.DataFrame({"asof": [a, b], "asset_id": [1, 1], "s": [0.1, 0.3], "c": [0.4, 0.6]})
    mb = MomentumBaseline(fr)
    for q in (a, pd.Timestamp("2022-01-03"), pd.Timestamp("2022-01-03").date(),
              pd.Timestamp("2022-01-03 23:00", tz="UTC")):
        assert mb.scores(q).loc[1, "c"] == 0.4
    assert mb.scores(pd.Timestamp("2022-07-05")).loc[1, "c"] == 0.6
    assert mb.scores(pd.Timestamp("2022-01-04")).empty


def test_scores_returns_only_that_asof_and_drops_nan_c():
    a, b = pd.Timestamp("2022-01-03"), pd.Timestamp("2022-01-04")
    fr = pd.DataFrame({"asof": [a, a, b], "asset_id": [1, 2, 1], "s": [0.1, 0.2, 0.3],
                       "c": [0.4, np.nan, 0.6]})  # fmt: skip
    mb = MomentumBaseline(fr)
    out = mb.scores(a)
    assert list(out.index) == [1] and out.loc[1, "c"] == 0.4
    assert list(mb.scores(b).index) == [1] and mb.scores(b).loc[1, "s"] == 0.3
    assert mb.scores(pd.Timestamp("2030-01-01")).empty


def test_load_panel_never_reads_the_holdout():
    from datetime import UTC, datetime

    from qt.rules.baseline import load_panel

    seen = []

    class Conn:
        def execute(self, sql, params=()):
            seen.append((sql, params))
            return type("R", (), {"fetchall": lambda self: []})()

    try:
        load_panel(Conn(), SETTINGS.rules)
    except Exception:  # empty frames may fail downstream; only the queries matter
        pass
    hs = SETTINGS.validation.holdout.start
    cap = datetime(hs.year, hs.month, hs.day, tzinfo=UTC)
    assert len(seen) == 2
    assert "decision_at <" in seen[0][0] and seen[0][1] == (cap,)
    assert "asof <" in seen[1][0] and seen[1][1] == (cap,)
