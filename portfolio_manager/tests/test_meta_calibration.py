"""Unit tests for MetaLearner per-market Platt & isotonic calibration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from qt.models.meta.calibrate import (
    CRYPTO_CLASS_ID,
    Isotonic1D,
    MetaCalibrator,
    Platt1D,
    compute_calibration_ece,
)
from qt.models.meta.data import ASSET_CLASS_TO_ID
from qt.models.meta.job import IsotonicCalibrator

EQUITY_ID = ASSET_CLASS_TO_ID["equity"]
ETF_ID = ASSET_CLASS_TO_ID["etf"]


def test_platt1d_monotone_bounded_and_handles_negative_corr():
    rng = np.random.default_rng(42)
    s = rng.normal(0.0, 1.0, size=1000)
    p_true = 1.0 / (1.0 + np.exp(-(1.2 * s - 0.1)))
    y_up = (rng.random(1000) < p_true).astype(np.float64)

    cal = Platt1D.fit(s, y_up, eps=0.02, l2=0.01)
    assert cal.slope > 0.5
    grid = np.linspace(-10.0, 10.0, 201)
    c = cal.predict(grid)
    assert np.all(np.isfinite(c))
    assert np.all((c >= 0.02 - 1e-12) & (c <= 0.98 + 1e-12))
    assert np.all(np.diff(c) >= -1e-12)

    # Anti-correlated scores must clamp slope to 0.0 (never inverted)
    cal_neg = Platt1D.fit(s, 1.0 - y_up, eps=0.02, l2=0.01)
    assert cal_neg.slope == pytest.approx(0.0, abs=1e-12)
    c_neg = cal_neg.predict(grid)
    assert np.all(np.diff(c_neg) >= -1e-12)

    # NaN input propagates NaN without breaking finite entries
    out = cal.predict(np.array([-1.0, np.nan, 1.0]))
    assert np.isfinite(out[0]) and np.isnan(out[1]) and np.isfinite(out[2])


def test_meta_calibrator_separates_equity_and_crypto(tmp_path: Path):
    rng = np.random.default_rng(7)
    # Equities: s ~ N(0, 0.2), base rate ~0.55, strong positive slope
    s_eq = rng.normal(0.0, 0.2, size=800)
    p_eq = 1.0 / (1.0 + np.exp(-(4.0 * s_eq + 0.2)))
    y_eq = np.where(rng.random(800) < p_eq, 1, -1)

    # Crypto: s ~ N(1.0, 1.0), base rate ~0.40, gentler slope
    s_cr = rng.normal(1.0, 1.0, size=400)
    p_cr = 1.0 / (1.0 + np.exp(-(0.5 * (s_cr - 1.0) - 0.4)))
    y_cr = np.where(rng.random(400) < p_cr, 1, -1)

    s = np.concatenate([s_eq, s_cr])
    y = np.concatenate([y_eq, y_cr])
    # Mix in flat (0) labels which must be ignored
    y[:50] = 0
    ac = np.concatenate(
        [np.full(800, EQUITY_ID, dtype=np.int64), np.full(400, CRYPTO_CLASS_ID, dtype=np.int64)]
    )

    for method in ("platt", "isotonic"):
        cal = MetaCalibrator.fit(
            s, y, asset_class=ac, method=method, per_market=True, eps=0.02, platt_l2=0.01
        )
        assert cal.per_market is True
        assert cal.equity_cal is not None and cal.crypto_cal is not None

        # Same raw score s=0.0 maps to higher conviction for equity (~0.55) than crypto (<0.40)
        c_eq = cal.predict(np.array([0.0, 0.2]), asset_class=np.array([EQUITY_ID, ETF_ID]))
        c_cr = cal.predict(
            np.array([0.0, 0.2]),
            asset_class=np.array([CRYPTO_CLASS_ID, CRYPTO_CLASS_ID]),
        )
        assert c_eq[0] > c_cr[0] + 0.05
        assert c_eq[1] >= c_eq[0] - 1e-12
        assert c_cr[1] >= c_cr[0] - 1e-12

        # Save / load roundtrip
        p = tmp_path / f"cal_{method}.npz"
        cal.save(p)
        loaded = MetaCalibrator.load(p)
        assert loaded.method == method
        assert loaded.per_market is True
        np.testing.assert_allclose(
            loaded.predict(s, asset_class=ac), cal.predict(s, asset_class=ac)
        )

        # Calling without asset_class uses global fallback cleanly
        c_global = loaded.predict(s)
        assert c_global.shape == s.shape
        assert np.all(np.isfinite(c_global))
        assert np.all((c_global >= 0.02 - 1e-12) & (c_global <= 0.98 + 1e-12))


def test_meta_calibrator_backward_compatible_with_legacy_v1_isotonic(tmp_path: Path):
    rng = np.random.default_rng(123)
    s = rng.normal(0.0, 1.0, size=300)
    y = np.where(rng.random(300) < (1.0 / (1.0 + np.exp(-s))), 1, -1)
    legacy = IsotonicCalibrator.fit(s, y, eps=0.03)
    p = tmp_path / "isotonic.npz"
    legacy.save(p)

    loaded = MetaCalibrator.load(p)
    assert loaded.method == "isotonic"
    assert loaded.per_market is False
    assert loaded.eps == pytest.approx(0.03)

    grid = np.linspace(-3.0, 3.0, 61)
    ac = np.full(len(grid), EQUITY_ID, dtype=np.int64)
    np.testing.assert_array_equal(loaded.predict(grid), legacy.predict(grid))
    np.testing.assert_array_equal(loaded.predict(grid, asset_class=ac), legacy.predict(grid))


def test_meta_calibrator_small_market_fallback_and_ece():
    rng = np.random.default_rng(9)
    s = rng.normal(0.0, 1.0, size=100)
    y = np.where(s > 0.0, 1, -1)
    # Only 3 crypto tokens (< min_market_samples=20) -> crypto falls back to global
    ac = np.full(100, EQUITY_ID, dtype=np.int64)
    ac[:3] = CRYPTO_CLASS_ID

    cal = MetaCalibrator.fit(s, y, asset_class=ac, method="platt", per_market=True)
    assert cal.crypto_cal == cal.global_cal

    c = cal.predict(s, asset_class=ac)
    ece = compute_calibration_ece(c, y)
    assert np.isfinite(ece) and 0.0 <= ece <= 1.0

    # All-zero labels -> NaN ECE, flat 0.5 calibrator
    assert np.isnan(compute_calibration_ece(c, np.zeros_like(y)))
    cal_empty = MetaCalibrator.fit(s, np.zeros_like(y), asset_class=ac, method="platt")
    np.testing.assert_allclose(cal_empty.predict(np.array([-1.0, 1.0])), [0.5, 0.5])
    iso_empty = Isotonic1D.fit(np.zeros(0), np.zeros(0))
    np.testing.assert_allclose(iso_empty.predict(np.array([-1.0, 1.0])), [0.5, 0.5])
