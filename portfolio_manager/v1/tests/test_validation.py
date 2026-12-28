"""Validation harness: splits, holdout, metrics, costs, backtest, toy + leak gate tests (§10)."""

import math
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from qt.common.config import load
from qt.validation import backtest, harness, metrics, splits
from qt.validation.costs import cost_rate, trade_costs
from qt.validation.holdout import HoldoutError, check_scoring, check_training

CFG = load().config.validation
UNLOCKED = CFG.model_copy(update={"holdout": CFG.holdout.model_copy(update={"unlock": True})})


def _rows(start="2016-01-04", end="2026-11-20", lag_days=7):
    d = pd.bdate_range(start, end).to_numpy().astype("datetime64[D]")
    return d, d + np.timedelta64(lag_days, "D")


# ---------------------------------------------------------------- walk-forward
def test_walk_forward_schedule():
    dec, kn = _rows()
    folds = list(splits.walk_forward(dec, kn, CFG))
    # quarterly blocks 2021-Q1 .. 2025-Q4; the last one is cut at the holdout (2025-12-01)
    assert len(folds) == 20
    assert folds[0].test_blocks[0] == (np.datetime64("2021-01-01"), np.datetime64("2021-03-31"))
    assert folds[-1].test_blocks[0] == (np.datetime64("2025-10-01"), np.datetime64("2025-11-30"))
    assert all(f.scheme == "walk_forward" for f in folds)


def test_walk_forward_purge_and_no_overlap():
    dec, kn = _rows()
    for f in splits.walk_forward(dec, kn, CFG):
        s, e = f.test_blocks[0]
        assert np.intersect1d(f.train_idx, f.test_idx).size == 0
        assert (kn[f.train_idx] < s).all()  # every training label known before the test block
        assert (dec[f.test_idx] >= s).all() and (dec[f.test_idx] <= e).all()
        # rows decided just before s whose labels run into the block are purged
        purged = (dec < s) & (kn >= s)
        assert purged.any() and not np.isin(np.flatnonzero(purged), f.train_idx).any()


def test_walk_forward_is_deterministic():
    dec, kn = _rows()
    a = [(f.train_idx.tolist(), f.test_idx.tolist()) for f in splits.walk_forward(dec, kn, CFG)]
    b = [(f.train_idx.tolist(), f.test_idx.tolist()) for f in splits.walk_forward(dec, kn, CFG)]
    assert a == b


def test_planted_purge_bug_trips_the_assert(monkeypatch):
    """Exit gate: with the purge disabled, the independent known<=cutoff assert must fire."""
    dec, kn = _rows()
    monkeypatch.setattr(splits, "_purge_mask", lambda d, *a, **k: np.ones(len(d), dtype=bool))
    with pytest.raises(AssertionError, match="purge leak"):
        list(splits.walk_forward(dec, kn, CFG))


# ---------------------------------------------------------------- holdout
def test_holdout_never_tested_or_trained():
    dec, kn = _rows()
    hs = np.datetime64(CFG.holdout.start)
    for f in splits.walk_forward(dec, kn, CFG):
        assert (dec[f.test_idx] < hs).all() and (dec[f.train_idx] < hs).all()


def test_holdout_guard():
    inside = np.array(["2026-01-15"], dtype="datetime64[D]")
    with pytest.raises(HoldoutError):
        check_scoring(inside, CFG.holdout)
    check_scoring(inside, UNLOCKED.holdout)  # go-live unlock allows one look
    with pytest.raises(HoldoutError):
        check_training(inside, UNLOCKED.holdout)  # training never, even unlocked
    check_scoring(np.array(["2025-11-28"], dtype="datetime64[D]"), CFG.holdout)


# ---------------------------------------------------------------- CPCV
def test_cpcv_splits_paths_and_purge():
    dec, kn = _rows()
    folds = splits.cpcv(dec, kn, CFG)
    assert len(folds) == math.comb(6, 2) == 15
    for f in folds:
        assert f.scheme == "cpcv"
        for s, e in f.test_blocks:
            tr_d, tr_k = dec[f.train_idx], kn[f.train_idx]
            assert not ((tr_d <= e) & (tr_k >= s)).any()  # purge
            after = np.unique(dec[dec > e])[: CFG.embargo_rows]
            assert not np.isin(tr_d, after).any()  # embargo
    paths = splits.cpcv_paths(CFG)
    assert len(paths) == 5
    for p in paths:
        assert [b for b, _ in p] == list(range(6))
        for b, fid in p:
            assert b in next(c for i, c in enumerate(combinations(range(6), 2)) if i == fid)


def test_cpcv_predictions_never_reach_the_oof_set():
    dec, kn = _rows()
    folds = splits.cpcv(dec, kn, CFG)
    with pytest.raises(ValueError, match="CPCV"):
        splits.build_oof(folds[:1], [np.zeros((len(folds[0].test_idx), 3))], len(dec), dec, CFG)


# ---------------------------------------------------------------- metrics
def test_newey_west_hand_calc():
    x = np.array([0.1, 0.3, 0.2, 0.5, 0.4])
    u = x - x.mean()
    n = 5
    g0 = (u @ u) / n
    g1 = (u[1:] @ u[:-1]) / n
    s = g0 + 2 * 0.5 * g1  # lag 1, Bartlett weight 1 - 1/2
    assert metrics.newey_west_t(x, 1) == pytest.approx(x.mean() / math.sqrt(s / n))
    plain = x.mean() / (x.std(ddof=0) / math.sqrt(n))
    assert metrics.newey_west_t(x, 0) == pytest.approx(plain)


def test_newey_west_is_stricter_on_overlapping_ics():
    rng = np.random.default_rng(3)
    shocks = rng.normal(0.01, 0.05, 2000)
    overlap = np.convolve(shocks, np.ones(5) / 5, mode="valid")  # like 5-day overlapping labels
    assert metrics.newey_west_t(overlap, 4) < 0.6 * metrics.newey_west_t(overlap, 0)


def test_log_loss_and_brier():
    y = np.array([1, -1, 0])
    p = np.array([[0.1, 0.2, 0.7], [0.6, 0.3, 0.1], [0.2, 0.5, 0.3]])
    assert metrics.log_loss(y, p) == pytest.approx(
        -(math.log(0.7) + math.log(0.6) + math.log(0.5)) / 3
    )
    want = ((0.01 + 0.04 + 0.09) + (0.16 + 0.09 + 0.01) + (0.04 + 0.25 + 0.09)) / 3
    assert metrics.brier(y, p) == pytest.approx(want)


def test_max_drawdown():
    assert metrics.max_drawdown([0.10, -0.50, 0.20]) == pytest.approx(0.5)
    assert metrics.max_drawdown([0.01, 0.01]) == 0.0


def test_pbo_flags_pure_noise_variants():
    rng = np.random.default_rng(11)
    noise = rng.normal(0, 0.01, (1200, 20))
    # pure noise: CSCV halves are complements, so the in-sample winner tends to lag out of sample
    assert metrics.pbo(noise, 6) > 0.5
    real = noise.copy()
    real[:, 0] += 0.004  # one variant has genuine edge
    assert metrics.pbo(real, 6) < 0.1


def test_deflated_sharpe_penalizes_many_trials():
    rng = np.random.default_rng(5)
    r = rng.normal(0.0008, 0.01, 1000)
    sr = r.mean() / r.std(ddof=1)
    few = metrics.deflated_sharpe(r, [sr, sr * 0.9])
    many = metrics.deflated_sharpe(r, np.concatenate([[sr], rng.normal(0, 0.03, 199)]))
    assert many < few


# ---------------------------------------------------------------- costs + backtest
def test_costs():
    assert cost_rate("equity", CFG) == pytest.approx(0.0010)
    assert cost_rate("crypto", CFG) == pytest.approx(0.0040)  # 40 bps, not the spec's 30 (Q5)
    assert trade_costs([1000, -500], "crypto", CFG, stress=3).tolist() == pytest.approx([12.0, 6.0])
    assert CFG.cost_stress == [1, 2, 3]


def test_signal_backtest_hand_case():
    idx = pd.date_range("2024-01-01", periods=4)
    scores = pd.DataFrame({"A": [2.0] * 4, "B": [1.0] * 4}, index=idx)
    nxt = pd.DataFrame({"A": [0.01, 0.02, -0.01, 0.0], "B": [0.5, 0.5, 0.5, 0.5]}, index=idx)
    cfg = CFG.model_copy(update={"backtest": CFG.backtest.model_copy(update={"top_fraction": 0.5})})
    r1, r2, _ = backtest.run_stress(scores, nxt, "equity", 1, cfg)
    assert r1.gross.tolist() == pytest.approx([0.01, 0.02, -0.01, 0.0])  # always long A only
    assert r1.turnover.tolist() == pytest.approx([1.0, 0.0, 0.0, 0.0])
    assert r1.net.iloc[0] == pytest.approx(0.01 - 0.0010)
    assert r2.net.iloc[0] == pytest.approx(0.01 - 0.0020)


def test_staggered_tranches_build_up_over_the_horizon():
    idx = pd.date_range("2024-01-01", periods=6)
    scores = pd.DataFrame({"A": [1.0] * 6}, index=idx)
    res = backtest.run(scores, scores * 0.0, "equity", 3, CFG)
    assert res.turnover.tolist()[:4] == pytest.approx([1 / 3, 1 / 3, 1 / 3, 0.0])


# ---------------------------------------------------------------- toy + leak (exit gate)
class FeatureModel:
    """Stand-in model: P(up) - P(down) is monotone in one feature column."""

    def __init__(self, col: str) -> None:
        self.col = col

    def fit(self, train):
        self.scale = float(train[self.col].std()) or 1.0

    def predict(self, test):
        z = np.tanh(test[self.col].to_numpy() / (3 * self.scale))
        up = (1 + z) / 3
        dn = (1 - z) / 3
        return np.column_stack([dn, 1 - up - dn, up])


def _panel(rho: float, n_assets=80, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2016-01-04", "2025-11-28").to_numpy().astype("datetime64[D]")
    n = len(dates) * n_assets
    sig = rng.normal(size=n)
    ret = rho * sig + math.sqrt(1 - rho**2) * rng.normal(size=n)
    dec = np.repeat(dates, n_assets)
    return pd.DataFrame(
        {
            "decision": dec,
            "known": dec + np.timedelta64(7, "D"),
            "asset": np.tile(np.arange(n_assets), len(dates)),
            "asset_class": "equity",
            "label": np.where(ret > 0.5, 1, np.where(ret < -0.5, -1, 0)),
            "excess_ret": ret,
            "signal": sig,
            "leak": ret + 0.01 * rng.normal(size=n),  # tomorrow's answer, planted
        }
    )


def test_toy_reproduction_recovers_known_ic():
    """Exit gate: IC ~0.05 by construction is recovered with NW t > 2; pure noise is not."""
    toy = harness.run_walk_forward(_panel(0.05), lambda: FeatureModel("signal"), CFG)
    s = toy.summary["equity"]
    assert 0.035 < s["mean_ic"] < 0.065 and s["nw_t"] > 2 and s["keep"] == 1.0
    noise = harness.run_walk_forward(_panel(0.0, seed=1), lambda: FeatureModel("signal"), CFG)
    assert abs(noise.summary["equity"]["mean_ic"]) < 0.01 and noise.summary["equity"]["keep"] == 0.0


def test_injected_leak_is_flagged():
    """Exit gate: a feature carrying the future scores an impossible IC and is flagged."""
    p = _panel(0.05)
    leaky = harness.run_walk_forward(p, lambda: FeatureModel("leak"), CFG)
    honest = harness.run_walk_forward(p, lambda: FeatureModel("signal"), CFG)
    ics = {
        "leak": leaky.summary["equity"]["mean_ic"],
        "signal": honest.summary["equity"]["mean_ic"],
    }
    assert harness.leak_flags(ics, CFG) == ["leak"]


def test_oof_rows_scored_once_and_report_written(tmp_path):
    res = harness.run_walk_forward(_panel(0.05, n_assets=20), lambda: FeatureModel("signal"), CFG)
    tested = ~np.isnan(res.oof).any(axis=1)
    assert tested.sum() == res.folds["n_test"].sum()  # every OOF row came from exactly one fold
    out = harness.write_report(res, tmp_path / "run", "TEST", CFG, "abc123")
    text = out.read_text(encoding="utf-8")
    assert "## Verdict" in text and "equity: **KEEP**" in text
    assert (tmp_path / "run" / "folds.csv").exists() and (
        tmp_path / "run" / "daily_ic.csv"
    ).exists()


def test_harness_refuses_holdout_rows_in_oof():
    """Rows inside the holdout are never tested, so the OOF set can't touch them."""
    p = _panel(0.05, n_assets=10)
    extra = p.tail(10).assign(
        decision=np.datetime64("2026-01-05"), known=np.datetime64("2026-01-12")
    )
    res = harness.run_walk_forward(
        pd.concat([p, extra], ignore_index=True), lambda: FeatureModel("signal"), CFG
    )
    assert np.isnan(res.oof[-10:]).all()
