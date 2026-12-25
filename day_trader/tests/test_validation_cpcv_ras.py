"""Tests for Panel CPCV(6, 2), PBO, Autocorrelated DSR, Paleologo RAS, and PIT Audit."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import numpy as np
import pytest

from dt.common.calendar import ET
from dt.common.config import load_settings
from dt.validation import (
    PanelCpcv,
    assert_pit_invariant,
    audit_future_perturbation,
    autocorrelated_dsr,
    compute_pbo,
    rademacher_anti_serum,
)


def _build_session_timestamps(n_sessions: int = 12, bars_per_session: int = 30) -> list[datetime]:
    """Generate consecutive weekday XNYS-like UTC timestamps spanning ``n_sessions``."""
    out: list[datetime] = []
    cur_date = date(2026, 1, 5)  # Monday
    created = 0
    while created < n_sessions:
        if cur_date.weekday() < 5:
            start_et = datetime(cur_date.year, cur_date.month, cur_date.day, 9, 31, tzinfo=ET)
            for m in range(bars_per_session):
                out.append((start_et + timedelta(minutes=m)).astimezone(UTC))
            created += 1
        cur_date += timedelta(days=1)
    return out


def test_panel_cpcv_6_2_combinations_paths_purge_embargo_and_pbo() -> None:
    settings = load_settings()
    cpcv = PanelCpcv.from_config(settings.risk_exec.validation)
    assert cpcv.n_groups == 6
    assert cpcv.n_test_groups == 2
    assert cpcv.num_splits == 15
    assert cpcv.num_paths == 5

    # 12 sessions with dense intra-day bars (so purge/embargo within adjacent boundary triggers)
    # Build 6 contiguous blocks where sessions are close enough to test explicit purge/embargo too
    ts = _build_session_timestamps(n_sessions=12, bars_per_session=20)
    # Also construct an explicit tight-horizon case with 30-min purge & 60-min embargo crossing days
    splits = cpcv.split(ts)
    assert len(splits) == 15

    # Verify ZERO train-test overlap and ZERO whole-session splitting across all 15 splits
    session_dates = np.asarray([t.astimezone(ET).date() for t in ts])
    for sp in splits:
        assert len(set(sp.train_indices.tolist()) & set(sp.test_indices.tolist())) == 0
        train_dates = set(session_dates[sp.train_indices].tolist())
        test_dates = set(session_dates[sp.test_indices].tolist())
        assert len(train_dates & test_dates) == 0

    # Verify explicit purge + embargo exclusion when timestamps sit within purge/embargo windows
    cpcv_wide = PanelCpcv(n_groups=6, n_test_groups=2, purge_minutes=1440, embargo_minutes=1440)
    ts_sec = np.asarray([t.timestamp() for t in ts])
    splits_wide = cpcv_wide.split(ts)
    for sp in splits_wide:
        assert len(sp.purged_indices) + len(sp.embargoed_indices) > 0
        # No train index may fall inside [test_start - purge, test_end + embargo] for any test block
        assert len(set(sp.train_indices.tolist()) & set(sp.purged_indices.tolist())) == 0
        assert len(set(sp.train_indices.tolist()) & set(sp.embargoed_indices.tolist())) == 0
        # Verify exact gap around every contiguous test block
        test_t = ts_sec[sp.test_indices]
        train_t = ts_sec[sp.train_indices]
        if train_t.size > 0:
            min_dist = float(np.min(np.abs(train_t[:, None] - test_t[None, :])))
            assert min_dist >= 1440.0 * 60.0 - 1e-6

    # Reconstruct all 5 complete OOS backtest paths spanning 100% of samples once
    paths = cpcv.reconstruct_paths(ts, splits=splits)
    assert len(paths) == 5
    for p in paths:
        assert len(p.group_to_split) == 6
        assert len(p.test_indices) == len(ts)
        assert len(np.unique(p.test_indices)) == len(ts)

    # PBO sanity check: overfit trials yield high PBO, genuinely superior trial yields PBO == 0
    rng = np.random.default_rng(7)
    is_good = rng.normal(0.0, 1.0, size=(15, 10))
    oos_good = rng.normal(0.0, 1.0, size=(15, 10))
    is_good[:, 0] += 5.0
    oos_good[:, 0] += 5.0
    pbo_good = compute_pbo(is_good, oos_good)
    assert pbo_good.pbo == 0.0

    is_overfit = is_good.copy()
    oos_overfit = oos_good.copy()
    oos_overfit[:, 0] -= 10.0  # best IS strategy crashes OOS
    pbo_bad = compute_pbo(is_overfit, oos_overfit)
    assert pbo_bad.pbo == 1.0


def test_autocorrelated_dsr_and_paleologo_ras() -> None:
    rng = np.random.default_rng(123)
    n = 1500

    # 1. Positive lag-1 autocorrelation inflates Sharpe standard error and lowers DSR
    eps = rng.normal(loc=0.0, scale=1.0, size=n)
    iid_rets = 0.08 + eps
    ar1_rets = np.zeros(n)
    rho = 0.65
    ar1_rets[0] = eps[0]
    for t in range(1, n):
        ar1_rets[t] = rho * ar1_rets[t - 1] + np.sqrt(1.0 - rho**2) * eps[t]
    ar1_rets = 0.08 + ar1_rets

    dsr_iid = autocorrelated_dsr(iid_rets, n_trials=1, confidence=0.95)
    dsr_ar1 = autocorrelated_dsr(ar1_rets, n_trials=1, confidence=0.95)
    assert dsr_ar1.lag1_autocorr > 0.50
    assert dsr_ar1.autocorr_inflation > dsr_iid.autocorr_inflation
    assert dsr_ar1.sharpe_std > dsr_iid.sharpe_std
    assert dsr_ar1.dsr < dsr_iid.dsr

    # 2. Multiple testing (M=50 trials) raises SR0 benchmark and deflates DSR vs M=1
    dsr_m1 = autocorrelated_dsr(iid_rets, n_trials=1)
    dsr_m50 = autocorrelated_dsr(iid_rets, n_trials=50)
    assert dsr_m50.benchmark_sharpe_sr0 > dsr_m1.benchmark_sharpe_sr0
    assert dsr_m50.dsr < dsr_m1.dsr

    # 3. Paleologo's Rademacher Anti-Serum (RAS): noise strategies fail, genuine edge survives
    t_len, m_trials = 2000, 25
    panel = rng.normal(loc=0.0, scale=1.0, size=(t_len, m_trials))
    panel[:, 0] += 0.35  # strong genuine alpha on strategy 0
    ras = rademacher_anti_serum(panel, delta=0.05, n_draws=1000, seed=42)
    assert ras.empirical_rademacher > 0.0
    assert ras.haircut > 2.0 * ras.empirical_rademacher
    assert bool(ras.passing_mask[0]) is True
    # Pure zero-mean noise strategies should be suppressed by the RAS haircut
    assert float(np.mean(ras.passing_mask[1:])) == 0.0


def test_pit_audit_detects_lookahead_and_passes_causal_pipeline() -> None:
    rng = np.random.default_rng(99)
    x = rng.normal(size=(64, 4))

    # Strictly causal cumulative mean passes PIT audit
    def causal_transform(arr: np.ndarray) -> np.ndarray:
        csum = np.cumsum(arr, axis=0)
        denom = np.arange(1, arr.shape[0] + 1, dtype=np.float64)[:, None]
        return csum / denom

    res_ok = assert_pit_invariant(
        causal_transform, x, cutoff_index=31, time_axis=0, output_time_axis=0
    )
    assert res_ok.passed is True
    assert res_ok.max_abs_diff == 0.0

    # Non-causal centered rolling mean (uses future bar t+1) MUST fail PIT audit
    def leaky_transform(arr: np.ndarray) -> np.ndarray:
        out = arr.copy()
        out[:-1] = 0.5 * (arr[:-1] + arr[1:])
        return out

    res_bad = audit_future_perturbation(
        leaky_transform, x, cutoff_index=31, time_axis=0, output_time_axis=0
    )
    assert res_bad.passed is False
    assert res_bad.max_abs_diff > 1.0

    with pytest.raises(AssertionError, match="LOOKAHEAD"):
        assert_pit_invariant(leaky_transform, x, cutoff_index=31, time_axis=0, output_time_axis=0)
