"""stats.tests: HAC interval, DM agreement, SPA, MCS, BH. Synthetic, fast."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from chokepoint.stats import tests as st


def _forecasts(n=250, improve=0.0, seed=0, extra=()):
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2022-01-02", periods=n, freq="7D")
    truth = 30 + rng.normal(0, 2, n)
    bench = truth + rng.normal(0, 2, n)
    model = truth + (bench - truth) * (1 - improve) + rng.normal(0, 0.3, n)
    rows = []
    for name, pred in [("mean52", bench), ("m", model), *extra]:
        rows.append(pd.DataFrame({
            "chokepoint": "chokepoint2", "horizon": 4, "target_week": weeks,
            "model": name, "y_true": truth, "y_pred": pred,
        }))
    return pd.concat(rows, ignore_index=True)


def test_hac_se_reduces_to_iid_with_zero_lags():
    d = np.random.default_rng(1).normal(size=400)
    assert st.hac_se(d, 0) == pytest.approx(d.std(ddof=0) / np.sqrt(len(d)))


def test_dm_statistic_agrees_with_our_hac_interval():
    f = _forecasts(improve=0.3)
    c = st.compare(f, "m", "mean52", "chokepoint2", 4)
    frame = st.aligned_errors(f, "m", "mean52", "chokepoint2", 4)
    d = (frame.y_true - frame.bench).abs() - (frame.y_true - frame.model).abs()
    raw = d.mean() / st.hac_se(d.to_numpy(), c.nw_lags)
    n, h = len(d), 4
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    assert c.dm_stat == pytest.approx(raw * hln, rel=1e-6)
    assert c.rel_improvement > 0.15 and c.dm_pvalue < 0.01
    assert c.nw_lags == max(3, int(np.ceil(250 ** (1 / 3))))


def test_no_difference_gives_equivalence_when_precise_and_the_sentence():
    f = _forecasts(n=250, improve=0.0, seed=3)
    c = st.compare(f, "m", "mean52", "chokepoint2", 4)
    assert abs(c.rel_improvement) < 0.05
    assert c.mde80 == pytest.approx(2.8 * c.se_rel)
    assert c.tost_equivalent == (c.ci90_low > -0.1 and c.ci90_high < 0.1)
    assert "rule out" in c.sentence or "worse" in c.sentence


def test_table_bh_and_pool_tests_run():
    f = _forecasts(improve=0.2, extra=[("noise", None)])
    f.loc[f.model == "noise", "y_pred"] = f.loc[f.model == "noise", "y_true"] + 3
    table = st.comparison_table(f, ["m"], lambda cp, h: "mean52",
                                chokepoints=["chokepoint2"], horizons=[4])
    assert (table.dm_pvalue_bh >= table.dm_pvalue - 1e-12).all()
    s = st.spa(f, "mean52", ["m", "noise"], "chokepoint2", 4, reps=300)
    assert s["p_consistent"] < 0.05
    m = st.mcs(f, ["mean52", "m", "noise"], "chokepoint2", 4, reps=300)
    assert "m" in m["included"] and m["mcs_size"] == len(m["included"])


def test_bh_matches_hand_computation():
    assert st.bh_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.04, 0.04])
