"""Unit tests for Phase 9c Tier 1 data transforms (``qt.features.transform_tier1``)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from qt.features import transforms
from qt.features.transform_tier1 import (
    MacroAnchorScaleTransform,
    OhlcChartImageTransform,
    PeriodicEncodingTransform,
    QuantileRankGaussTransform,
    SoftRegimeNormTransform,
)

# ---------------------------------------------------------------------------
# Fixtures & helpers
# ---------------------------------------------------------------------------


def _make_long_rows(n_days: int = 40, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_days, freq="B")
    records: list[dict[str, object]] = []
    for asset in ("AAPL", "MSFT"):
        base = rng.normal(10.0, 3.0, size=n_days)
        skewed = np.exp(rng.normal(0.0, 0.8, size=n_days))
        for i, dt in enumerate(dates):
            anchor = 100.0 + 0.5 * i
            p0 = 0.8 if i % 2 == 0 else 0.2
            p1 = 1.0 - p0
            records.append(
                {
                    "asof": dt,
                    "asset_id": asset,
                    "feature_name": "f_norm",
                    "feature_version": 1,
                    "value": float(base[i]),
                    "macro_anchor": anchor,
                    "regime_prob_0": p0,
                    "regime_prob_1": p1,
                }
            )
            records.append(
                {
                    "asof": dt,
                    "asset_id": asset,
                    "feature_name": "f_skew",
                    "feature_version": 1,
                    "value": float(skewed[i]),
                    "macro_anchor": anchor,
                    "regime_prob_0": p0,
                    "regime_prob_1": p1,
                }
            )
    return pd.DataFrame(records)


def _make_wide_ohlcv(n_days: int = 35, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_days, freq="B")
    rows: list[dict[str, object]] = []
    for asset, start_price in (("AAPL", 150.0), ("MSFT", 300.0)):
        price = start_price
        for dt in dates:
            ret = rng.normal(0.001, 0.02)
            o = price
            c = max(1.0, o * (1.0 + ret))
            hi = max(o, c) * (1.0 + abs(rng.normal(0.0, 0.005)))
            lo = min(o, c) * (1.0 - abs(rng.normal(0.0, 0.005)))
            vol = float(rng.uniform(1e5, 5e6))
            rows.append(
                {
                    "asof": dt,
                    "asset_id": asset,
                    "open": o,
                    "high": hi,
                    "low": lo,
                    "close": c,
                    "volume": vol,
                }
            )
            price = c
    return pd.DataFrame(rows)


def _wide_to_long_ohlcv(wide: pd.DataFrame) -> pd.DataFrame:
    melted = wide.melt(
        id_vars=["asof", "asset_id"],
        value_vars=["open", "high", "low", "close", "volume"],
        var_name="feature_name",
        value_name="value",
    )
    melted["feature_version"] = 1
    return melted[["asof", "asset_id", "feature_name", "feature_version", "value"]]


def _all_tier1_transforms() -> list[transforms.Transform]:
    return [
        QuantileRankGaussTransform(),
        PeriodicEncodingTransform(n_freqs=3),
        MacroAnchorScaleTransform(anchor_col="macro_anchor"),
        SoftRegimeNormTransform(),
        OhlcChartImageTransform(window=10, height=16),
    ]


def _assert_params_identical(p1: object, p2: object) -> None:
    """Assert two fitted param dataclasses are bit-for-bit identical."""
    assert type(p1) is type(p2)
    for field_name in p1.__dataclass_fields__:  # type: ignore[attr-defined]
        v1 = getattr(p1, field_name)
        v2 = getattr(p2, field_name)
        if isinstance(v1, dict):
            assert v1.keys() == v2.keys()
            for k in v1:
                if isinstance(v1[k], np.ndarray):
                    np.testing.assert_array_equal(v1[k], v2[k])
                else:
                    assert v1[k] == v2[k]
        elif isinstance(v1, np.ndarray):
            np.testing.assert_array_equal(v1, v2)
        else:
            assert v1 == v2


# ---------------------------------------------------------------------------
# 1. Protocol & transforms.run integration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "transform",
    _all_tier1_transforms(),
    ids=lambda t: t.name,
)
def test_transforms_run_contract_and_immutability(transform: transforms.Transform) -> None:
    rows = _make_long_rows(n_days=30)
    snapshot = rows.copy(deep=True)
    cutoff = pd.Timestamp("2024-01-25")
    train_mask = rows["asof"] <= cutoff

    out = transforms.run(transform, rows, train_mask, version=2)

    # Raw input DataFrame must never be mutated.
    pd.testing.assert_frame_equal(rows, snapshot)
    assert len(out) == len(rows)
    assert (out["feature_version"] == 2).all()
    assert np.all(np.isfinite(out["value"].to_numpy(dtype=float)))

    # Duplicate version must raise ValueError.
    with pytest.raises(ValueError, match="already exists"):
        transforms.run(transform, rows, train_mask, version=1)


# ---------------------------------------------------------------------------
# 2. No-lookahead tests (every transform)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "transform",
    _all_tier1_transforms(),
    ids=lambda t: t.name,
)
def test_no_lookahead_fit_ignores_non_train_rows(transform: transforms.Transform) -> None:
    rows = _make_long_rows(n_days=30)
    cutoff = pd.Timestamp("2024-01-22")
    train_mask = rows["asof"] <= cutoff

    mutated = rows.copy(deep=True)
    test_mask = ~train_mask
    mutated.loc[test_mask, "value"] = np.where(
        np.arange(test_mask.sum()) % 2 == 0, 1e6, -1e6
    )
    mutated.loc[test_mask, "macro_anchor"] = 1e6
    mutated.loc[test_mask, "regime_prob_0"] = 1.0
    mutated.loc[test_mask, "regime_prob_1"] = 0.0

    p_clean = transform.fit(rows[train_mask])
    p_mut = transform.fit(mutated[train_mask])
    _assert_params_identical(p_clean, p_mut)


def test_no_lookahead_causal_macro_anchor_all_modes() -> None:
    rows = _make_long_rows(n_days=30)
    t0 = pd.Timestamp("2024-01-22")
    train_mask = rows["asof"] <= t0
    past_mask = rows["asof"] <= t0
    future_mask = rows["asof"] > t0

    # Mode A: anchor_col
    t_col = MacroAnchorScaleTransform(anchor_col="macro_anchor")
    mut = rows.copy(deep=True)
    mut.loc[future_mask, "value"] = 1e6
    mut.loc[future_mask, "macro_anchor"] = 1e6
    out_clean = transforms.run(t_col, rows, train_mask, version=2)
    out_mut = transforms.run(t_col, mut, train_mask, version=2)
    np.testing.assert_array_equal(
        out_clean.loc[past_mask, "value"].to_numpy(),
        out_mut.loc[past_mask, "value"].to_numpy(),
    )

    # Mode B: external anchor_series
    dates = sorted(rows["asof"].unique())
    s_clean = pd.Series(np.linspace(100.0, 200.0, len(dates)), index=pd.Index(dates))
    s_mut = s_clean.copy()
    s_mut.loc[s_mut.index > t0] = 1e6
    out_clean_s = transforms.run(
        MacroAnchorScaleTransform(anchor_series=s_clean), rows, train_mask, version=2
    )
    out_mut_s = transforms.run(
        MacroAnchorScaleTransform(anchor_series=s_mut), mut, train_mask, version=2
    )
    np.testing.assert_array_equal(
        out_clean_s.loc[past_mask, "value"].to_numpy(),
        out_mut_s.loc[past_mask, "value"].to_numpy(),
    )

    # Mode C: anchor_feature_name in rows
    t_feat = MacroAnchorScaleTransform(anchor_feature_name="f_skew")
    out_clean_f = transforms.run(t_feat, rows, train_mask, version=2)
    out_mut_f = transforms.run(t_feat, mut, train_mask, version=2)
    np.testing.assert_array_equal(
        out_clean_f.loc[past_mask, "value"].to_numpy(),
        out_mut_f.loc[past_mask, "value"].to_numpy(),
    )


def test_no_lookahead_causal_soft_regime_norm() -> None:
    rows = _make_long_rows(n_days=30)
    dates = sorted(rows["asof"].unique())
    t0 = pd.Timestamp("2024-01-22")
    train_mask = rows["asof"] <= t0
    past_mask = rows["asof"] <= t0
    future_mask = rows["asof"] > t0

    probs_clean = pd.DataFrame(
        {
            "r0": np.linspace(0.9, 0.1, len(dates)),
            "r1": np.linspace(0.1, 0.9, len(dates)),
        },
        index=pd.Index(dates),
    )
    probs_mut = probs_clean.copy()
    probs_mut.loc[probs_mut.index > t0, "r0"] = 0.0
    probs_mut.loc[probs_mut.index > t0, "r1"] = 1.0

    mut_rows = rows.copy(deep=True)
    mut_rows.loc[future_mask, "value"] = -1e6

    out_clean = transforms.run(
        SoftRegimeNormTransform(regime_probs=probs_clean), rows, train_mask, version=2
    )
    out_mut = transforms.run(
        SoftRegimeNormTransform(regime_probs=probs_mut), mut_rows, train_mask, version=2
    )
    np.testing.assert_array_equal(
        out_clean.loc[past_mask, "value"].to_numpy(),
        out_mut.loc[past_mask, "value"].to_numpy(),
    )


def test_no_lookahead_causal_ohlc_chart_image() -> None:
    wide = _make_wide_ohlcv(n_days=30)
    t0 = pd.Timestamp("2024-01-22")
    train_wide = wide[wide["asof"] <= t0]

    mut_wide = wide.copy(deep=True)
    fut = mut_wide["asof"] > t0
    mut_wide.loc[fut, ["open", "high", "low", "close"]] = 1e6
    mut_wide.loc[fut, "volume"] = 1e9

    enc = OhlcChartImageTransform(window=10, height=16)
    p_clean = enc.fit_ohlcv(train_wide)
    p_mut = enc.fit_ohlcv(mut_wide[mut_wide["asof"] <= t0])
    _assert_params_identical(p_clean, p_mut)

    ten_clean = enc.build_tensor(wide, p_clean)
    ten_mut = enc.build_tensor(mut_wide, p_mut)
    past_idx = (wide["asof"] <= t0).to_numpy()
    np.testing.assert_array_equal(ten_clean[past_idx], ten_mut[past_idx])

    # Also verify long-form OHLCV apply is causal.
    long_clean = _wide_to_long_ohlcv(wide)
    long_mut = _wide_to_long_ohlcv(mut_wide)
    train_mask = long_clean["asof"] <= t0
    past_long = long_clean["asof"] <= t0
    out_clean = transforms.run(enc, long_clean, train_mask, version=2)
    out_mut = transforms.run(enc, long_mut, train_mask, version=2)
    np.testing.assert_array_equal(
        out_clean.loc[past_long, "value"].to_numpy(),
        out_mut.loc[past_long, "value"].to_numpy(),
    )


# ---------------------------------------------------------------------------
# 3. Domain-specific correctness checks
# ---------------------------------------------------------------------------


def test_quantile_rank_gauss_approximately_standard_normal_and_no_inf() -> None:
    rng = np.random.default_rng(123)
    n = 1000
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    df = pd.DataFrame(
        {
            "asof": dates,
            "asset_id": "SPY",
            "feature_name": "exp_feat",
            "feature_version": 1,
            "value": rng.exponential(scale=5.0, size=n),
        }
    )
    train_mask = pd.Series(True, index=df.index)
    t = QuantileRankGaussTransform(eps=1e-6)
    out = transforms.run(t, df, train_mask, version=2)
    vals = out["value"].to_numpy(dtype=float)

    assert np.all(np.isfinite(vals))
    assert abs(float(np.mean(vals))) < 0.05
    assert abs(float(np.std(vals)) - 1.0) < 0.05

    # Extreme out-of-range test values must remain finite (never Inf).
    params = t.fit(df)
    extreme = df.iloc[:2].copy()
    extreme["value"] = [-1e12, 1e12]
    ext_out = t.apply(extreme, params).to_numpy(dtype=float)
    assert np.all(np.isfinite(ext_out))
    assert ext_out[0] < -4.0
    assert ext_out[1] > 4.0


@pytest.mark.parametrize("mode", ["quantile", "minmax"])
def test_periodic_encoding_half_circle_distinct_extremes_and_frame_expansion(
    mode: str,
) -> None:
    dates = pd.date_range("2024-01-01", periods=5, freq="B")
    df = pd.DataFrame(
        {
            "asof": dates,
            "asset_id": "AAPL",
            "feature_name": "mom",
            "feature_version": 1,
            "value": [10.0, 20.0, 30.0, 40.0, 50.0],
        }
    )
    t = PeriodicEncodingTransform(
        n_freqs=3,
        mode=mode,  # type: ignore[arg-type]
        primary_k=1,
        primary_fn="cos",
    )
    params = t.fit(df)

    # Primary cos(pi * u): u=0 -> +1.0, u=1 -> -1.0 (distinct, no wrap-around!).
    cos_vals = t.apply(df, params).to_numpy(dtype=float)
    assert np.isclose(cos_vals[0], 1.0, atol=1e-12)
    assert np.isclose(cos_vals[-1], -1.0, atol=1e-12)

    # encode_array shape and half-circle extremes.
    enc = t.encode_array(np.array([0.0, 0.5, 1.0]))
    assert enc.shape == (3, 6)
    assert np.isclose(enc[0, 1], 1.0, atol=1e-12)  # cos(pi * 0)
    assert np.isclose(enc[2, 1], -1.0, atol=1e-12)  # cos(pi * 1)
    assert not np.allclose(enc[0], enc[2])

    # Out-of-range test values clamp to [0, 1] rather than wrapping.
    oob = df.iloc[:2].copy()
    oob["value"] = [-999.0, 999.0]
    oob_cos = t.apply(oob, params).to_numpy(dtype=float)
    assert np.isclose(oob_cos[0], 1.0, atol=1e-12)
    assert np.isclose(oob_cos[1], -1.0, atol=1e-12)

    # transform_frame produces 2 * K features per input feature.
    expanded = t.transform_frame(df, params, version=2)
    assert len(expanded) == len(df) * 2 * t.n_freqs
    assert (expanded["feature_version"] == 2).all()
    expected_names = {
        f"mom__{fn}_k{k}" for k in range(1, t.n_freqs + 1) for fn in ("sin", "cos")
    }
    assert set(expanded["feature_name"].unique()) == expected_names

    with pytest.raises(ValueError, match="already exists"):
        t.transform_frame(df, params, version=1)


def test_macro_anchor_scale_known_values_and_zero_guard() -> None:
    dates = pd.date_range("2024-01-01", periods=5, freq="B")
    # Ratios will be [1.0, 2.0, 3.0, 4.0, 5.0] -> median=3.0, q25=2.0, q75=4.0, iqr=2.0.
    anchors = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    values = anchors * np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    df = pd.DataFrame(
        {
            "asof": dates,
            "asset_id": "AAPL",
            "feature_name": "price",
            "feature_version": 1,
            "value": values,
            "macro_anchor": anchors,
        }
    )
    t = MacroAnchorScaleTransform(anchor_col="macro_anchor")
    out = transforms.run(t, df, pd.Series(True, index=df.index), version=2)
    expected = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    np.testing.assert_allclose(out["value"].to_numpy(dtype=float), expected, atol=1e-12)

    # Zero anchor guard: must emit NaN, never Inf.
    zero_df = df.iloc[:2].copy()
    zero_df["macro_anchor"] = [0.0, 1e-12]
    res = t.apply(zero_df, t.fit(df)).to_numpy(dtype=float)
    assert np.all(np.isnan(res))


def test_soft_regime_norm_two_regimes_centered_unit_var() -> None:
    rng = np.random.default_rng(99)
    n_per_regime = 400
    x0 = rng.normal(loc=0.0, scale=1.0, size=n_per_regime)
    x1 = rng.normal(loc=100.0, scale=10.0, size=n_per_regime)
    dates = pd.date_range("2020-01-01", periods=2 * n_per_regime, freq="B")
    df = pd.DataFrame(
        {
            "asof": dates,
            "asset_id": "SPY",
            "feature_name": "vol",
            "feature_version": 1,
            "value": np.concatenate([x0, x1]),
            "regime_prob_0": np.concatenate([np.ones(n_per_regime), np.zeros(n_per_regime)]),
            "regime_prob_1": np.concatenate([np.zeros(n_per_regime), np.ones(n_per_regime)]),
        }
    )
    t = SoftRegimeNormTransform()
    out = transforms.run(t, df, pd.Series(True, index=df.index), version=2)
    z = out["value"].to_numpy(dtype=float)
    z0, z1 = z[:n_per_regime], z[n_per_regime:]

    assert abs(float(np.mean(z0))) < 1e-12
    assert abs(float(np.std(z0)) - 1.0) < 1e-12
    assert abs(float(np.mean(z1))) < 1e-12
    assert abs(float(np.std(z1)) - 1.0) < 1e-12

    # Negative / zero probabilities fall back cleanly to uniform weights.
    bad_w = df.iloc[:2].copy()
    bad_w["regime_prob_0"] = [0.0, -5.0]
    bad_w["regime_prob_1"] = [0.0, np.nan]
    bad_out = t.apply(bad_w, t.fit(df)).to_numpy(dtype=float)
    assert np.all(np.isfinite(bad_out))


def test_ohlc_chart_image_shape_bounds_and_bull_vs_bear() -> None:
    dates = pd.date_range("2024-01-01", periods=25, freq="B")
    bull = pd.DataFrame(
        {
            "asof": dates,
            "asset_id": "BULL",
            "open": np.linspace(100.0, 120.0, 25),
            "high": np.linspace(103.0, 123.0, 25),
            "low": np.linspace(99.0, 119.0, 25),
            "close": np.linspace(102.0, 122.0, 25),
            "volume": np.full(25, 1e6),
        }
    )
    bear = pd.DataFrame(
        {
            "asof": dates,
            "asset_id": "BEAR",
            "open": np.linspace(122.0, 102.0, 25),
            "high": np.linspace(123.0, 103.0, 25),
            "low": np.linspace(119.0, 99.0, 25),
            "close": np.linspace(120.0, 100.0, 25),
            "volume": np.full(25, 1e6),
        }
    )
    wide = pd.concat([bull, bear], ignore_index=True)
    enc = OhlcChartImageTransform(window=10, height=16)
    params = enc.fit_ohlcv(wide)
    tensor = enc.build_tensor(wide, params)

    assert tensor.shape == (len(wide), 3, 16, 10)
    assert tensor.dtype == np.float32
    assert np.all(np.isfinite(tensor))
    assert float(tensor[:, 0].min()) >= 0.0 and float(tensor[:, 0].max()) <= 1.0
    assert float(tensor[:, 1].min()) >= -1.0 and float(tensor[:, 1].max()) <= 1.0
    assert float(tensor[:, 2].min()) >= 0.0 and float(tensor[:, 2].max()) <= 1.0

    bull_img = tensor[24]
    bear_img = tensor[49]
    assert float(bull_img[1].mean()) > 0.0
    assert float(bear_img[1].mean()) < 0.0
    assert not np.array_equal(bull_img[1], bear_img[1])


# ---------------------------------------------------------------------------
# 4. Edge cases for every transform
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "transform",
    _all_tier1_transforms(),
    ids=lambda t: t.name,
)
def test_edge_cases_all_transforms(transform: transforms.Transform) -> None:
    dates = pd.date_range("2024-01-01", periods=5, freq="B")
    base_cols = {
        "asof": dates,
        "asset_id": "AAPL",
        "feature_version": 1,
        "macro_anchor": [100.0, 100.0, 100.0, 100.0, 100.0],
        "regime_prob_0": [0.6, 0.6, 0.6, 0.6, 0.6],
        "regime_prob_1": [0.4, 0.4, 0.4, 0.4, 0.4],
    }

    # 1. Constant column (also short series len=5 < window=10)
    const_df = pd.DataFrame({**base_cols, "feature_name": "const", "value": [5.0] * 5})
    p_const = transform.fit(const_df)
    out_const = transform.apply(const_df, p_const).to_numpy(dtype=float)
    assert np.all(np.isfinite(out_const))
    if not isinstance(transform, PeriodicEncodingTransform):
        np.testing.assert_array_equal(out_const, np.zeros(5))

    # 2. All-NaN column
    nan_df = pd.DataFrame({**base_cols, "feature_name": "all_nan", "value": [np.nan] * 5})
    p_nan = transform.fit(nan_df)
    out_nan = transform.apply(nan_df, p_nan).to_numpy(dtype=float)
    assert np.all(np.isnan(out_nan))
    assert not np.any(np.isinf(out_nan))

    # 3. Partial NaNs
    part_df = pd.DataFrame(
        {**base_cols, "feature_name": "part", "value": [1.0, np.nan, 3.0, np.nan, 5.0]}
    )
    p_part = transform.fit(part_df)
    out_part = transform.apply(part_df, p_part).to_numpy(dtype=float)
    assert np.isnan(out_part[1]) and np.isnan(out_part[3])
    assert np.all(np.isfinite(out_part[[0, 2, 4]]))

    # 4. Unseen feature at apply time
    unseen_df = pd.DataFrame(
        {**base_cols, "feature_name": "unseen_feat", "value": [1.0, 2.0, 3.0, 4.0, 5.0]}
    )
    out_unseen = transform.apply(unseen_df, p_part).to_numpy(dtype=float)
    assert np.all(np.isfinite(out_unseen))

    # 5. Empty DataFrame
    empty_df = const_df.iloc[0:0].copy()
    p_empty = transform.fit(empty_df)
    out_empty = transform.apply(empty_df, p_empty)
    assert len(out_empty) == 0


def test_ohlc_empty_and_short_series_tensor() -> None:
    enc = OhlcChartImageTransform(window=20, height=16)
    empty = pd.DataFrame(
        columns=["asof", "asset_id", "open", "high", "low", "close", "volume"]
    )
    p_empty = enc.fit_ohlcv(empty)
    ten_empty = enc.build_tensor(empty, p_empty)
    assert ten_empty.shape == (0, 3, 16, 20)

    short = _make_wide_ohlcv(n_days=3)
    p_short = enc.fit_ohlcv(short)
    ten_short = enc.build_tensor(short, p_short)
    assert ten_short.shape == (len(short), 3, 16, 20)
    assert np.all(np.isfinite(ten_short))
    # Left-padded columns (0..16 for 3-bar series) must be zero.
    assert np.all(ten_short[:, :, :, :17] == 0.0)


# ---------------------------------------------------------------------------
# 5. Regression tests (code-reviewer findings)
# ---------------------------------------------------------------------------


def test_ohlc_apply_mixed_equity_crypto_no_cartesian_nan_corruption() -> None:
    """Equity (weekdays only) in a combined equity+crypto (24/7) long-form panel must match
    standalone equity outputs bit-for-bit without synthetic weekend NaN bars."""
    rng = np.random.default_rng(2024)
    spy_dates = pd.date_range("2024-01-01", "2024-02-09", freq="B")
    btc_dates = pd.date_range("2024-01-01", "2024-02-09", freq="D")

    def _bars(dates: pd.DatetimeIndex, asset: str, start: float) -> pd.DataFrame:
        o = start + np.cumsum(rng.normal(0.1, 1.0, size=len(dates)))
        c = o + rng.normal(0.0, 1.5, size=len(dates))
        hi = np.maximum(o, c) + 0.5
        lo = np.minimum(o, c) - 0.5
        vol = rng.uniform(1e5, 2e6, size=len(dates))
        return pd.DataFrame(
            {
                "asof": dates,
                "asset_id": asset,
                "open": o,
                "high": hi,
                "low": lo,
                "close": c,
                "volume": vol,
            }
        )

    spy_long = _wide_to_long_ohlcv(_bars(spy_dates, "SPY", 450.0))
    btc_long = _wide_to_long_ohlcv(_bars(btc_dates, "BTC", 42000.0))
    combined = pd.concat([spy_long, btc_long], ignore_index=True)

    enc = OhlcChartImageTransform(window=10, height=16)
    cutoff = pd.Timestamp("2024-01-25")

    spy_only_out = transforms.run(enc, spy_long, spy_long["asof"] <= cutoff, version=2)
    combined_out = transforms.run(enc, combined, combined["asof"] <= cutoff, version=2)
    spy_from_combined = combined_out[combined_out["asset_id"] == "SPY"].reset_index(drop=True)

    np.testing.assert_array_equal(
        spy_only_out["value"].to_numpy(dtype=float),
        spy_from_combined["value"].to_numpy(dtype=float),
    )


def test_tz_aware_utc_asof_with_tz_naive_and_utc_external_series() -> None:
    """UTC tz-aware ``rows['asof']`` must align cleanly against both tz-naive and UTC
    external ``anchor_series`` and ``regime_probs`` without TypeError."""
    rows = _make_long_rows(n_days=20)
    rows["asof"] = pd.DatetimeIndex(rows["asof"]).tz_localize("UTC")
    cutoff = pd.Timestamp("2024-01-15", tz="UTC")
    train_mask = rows["asof"] <= cutoff

    naive_dates = pd.date_range("2024-01-01", periods=20, freq="B")
    utc_dates = naive_dates.tz_localize("UTC")

    anchor_naive = pd.Series(np.linspace(100.0, 150.0, 20), index=naive_dates)
    anchor_utc = pd.Series(np.linspace(100.0, 150.0, 20), index=utc_dates)

    out_anchor_naive = transforms.run(
        MacroAnchorScaleTransform(anchor_series=anchor_naive), rows, train_mask, version=2
    )
    out_anchor_utc = transforms.run(
        MacroAnchorScaleTransform(anchor_series=anchor_utc), rows, train_mask, version=2
    )
    assert np.all(np.isfinite(out_anchor_naive["value"].to_numpy(dtype=float)))
    np.testing.assert_array_equal(
        out_anchor_naive["value"].to_numpy(dtype=float),
        out_anchor_utc["value"].to_numpy(dtype=float),
    )

    probs_naive = pd.DataFrame(
        {"r0": np.linspace(0.8, 0.2, 20), "r1": np.linspace(0.2, 0.8, 20)},
        index=naive_dates,
    )
    probs_utc = probs_naive.set_index(utc_dates)

    out_reg_naive = transforms.run(
        SoftRegimeNormTransform(regime_probs=probs_naive), rows, train_mask, version=2
    )
    out_reg_utc = transforms.run(
        SoftRegimeNormTransform(regime_probs=probs_utc), rows, train_mask, version=2
    )
    assert np.all(np.isfinite(out_reg_naive["value"].to_numpy(dtype=float)))
    np.testing.assert_array_equal(
        out_reg_naive["value"].to_numpy(dtype=float),
        out_reg_utc["value"].to_numpy(dtype=float),
    )


def test_ohlc_build_tensor_duplicate_asof_asset_no_overwrite() -> None:
    """Duplicate ``(asof, asset_id)`` rows in ``build_tensor`` must scatter positionally
    rather than overwriting the first row with the second via dict-key collision."""
    dt = pd.Timestamp("2024-01-02")
    dup_wide = pd.DataFrame(
        [
            {
                "asof": dt,
                "asset_id": "AAPL",
                "open": 100.0,
                "high": 110.0,
                "low": 99.0,
                "close": 109.0,  # bullish
                "volume": 1e6,
            },
            {
                "asof": dt,
                "asset_id": "AAPL",
                "open": 109.0,
                "high": 110.0,
                "low": 95.0,
                "close": 96.0,  # bearish
                "volume": 1e6,
            },
        ]
    )
    enc = OhlcChartImageTransform(window=5, height=16)
    params = enc.fit_ohlcv(dup_wide)
    tensor = enc.build_tensor(dup_wide, params)

    assert tensor.shape == (2, 3, 16, 5)
    assert float(tensor[0, 1].mean()) > 0.0  # first row stays purely bullish
    assert not np.array_equal(tensor[0], tensor[1])

