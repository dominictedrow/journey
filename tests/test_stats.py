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


def test_hormuz_after_the_cutoff_is_out_of_every_comparison_unless_asked():
    """D-007 (audit b4): the stats path applies the same exclusion as score_forecasts."""
    from chokepoint import results

    f = _forecasts(n=120, improve=0.2).assign(chokepoint=results.HORMUZ)
    f["target_week"] = np.tile(pd.date_range("2024-06-02", periods=120, freq="7D"), 2)
    late = f["target_week"] >= results.HORMUZ_HEADLINE_CUTOFF
    assert late.any() and (~late).any()
    kept = st.aligned_errors(f, "m", "mean52", results.HORMUZ, 4)
    assert kept.index.max() < results.HORMUZ_HEADLINE_CUTOFF
    assert len(kept) == (~late).sum() // 2
    everything = st.aligned_errors(f, "m", "mean52", results.HORMUZ, 4, headline=False)
    assert len(everything) == 120
    losses = st._loss_matrix(f, ["mean52", "m"], results.HORMUZ, 4)
    assert len(losses) == len(kept)
    c = st.compare(f, "m", "mean52", results.HORMUZ, 4)
    assert c.n_origins == len(kept)


@pytest.mark.parametrize(
    ("low", "high", "needle"),
    [(-0.30, -0.02, "worse"), (-0.05, 0.08, "cannot rule out improvements smaller than 8.0%"),
     (0.03, 0.12, "better")],
)
def test_the_power_sentence_has_three_cases(low, high, needle):
    """Audit b5: an interval wholly above zero no longer reads as a bare upper bound."""
    sentence = st.power_sentence(low, high)
    assert needle in sentence
    if low > 0:
        assert "[3.0%, 12.0%]" in sentence and "cannot" not in sentence
