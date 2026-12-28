"""Unit tests for Phase 9c Tier 2 transforms (GAF, MTF, Recurrence Plot, Spectrogram)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from qt.features import transforms
from qt.features.transform_tier2 import (
    GafTransform,
    MtfTransform,
    RecurrencePlotTransform,
    SpectrogramTransform,
)


def _make_panel(
    n_days: int = 50,
    assets: tuple[int, ...] = (1, 2),
    features: tuple[str, ...] = ("ret_1d", "vol_20d"),
    seed: int = 42,
    version: int = 1,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D", tz="UTC")
    records: list[dict[str, Any]] = []
    for asset_id in assets:
        for feat in features:
            t = np.arange(n_days, dtype=np.float64)
            wave = np.sin(0.25 * t + asset_id) + 0.3 * np.cos(0.7 * t)
            vals = wave + rng.normal(0.0, 0.15, size=n_days)
            for dt, val in zip(dates, vals, strict=True):
                records.append(
                    {
                        "asof": dt,
                        "asset_id": asset_id,
                        "feature_name": feat,
                        "feature_version": version,
                        "value": float(val),
                    }
                )
    return pd.DataFrame(records)


def _all_tier2_transforms() -> list[Any]:
    return [
        GafTransform(window=8, method="summation"),
        GafTransform(window=8, method="difference"),
        GafTransform(window=8, method="both"),
        MtfTransform(window=8, n_bins=6),
        RecurrencePlotTransform(window=8, threshold_quantile=0.25, soft=False),
        RecurrencePlotTransform(window=8, threshold_quantile=0.25, soft=True),
        SpectrogramTransform(window=16, nperseg=8, noverlap=4, mode="stft"),
        SpectrogramTransform(window=16, nperseg=8, noverlap=4, mode="morlet"),
    ]


# ---------------------------------------------------------------------------
# Contract: transforms.run, immutability, duplicate version, row alignment
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("transform", _all_tier2_transforms(), ids=lambda t: f"{t.name}_{id(t)}")
def test_transforms_run_contract_and_immutability(transform: Any) -> None:
    rows = _make_panel(n_days=40)
    # Shuffle row order and use a non-default index to verify strict alignment.
    rows = rows.sample(frac=1.0, random_state=7)
    rows.index = pd.Index(np.arange(100, 100 + len(rows)))
    original = rows.copy(deep=True)

    cutoff = pd.Timestamp("2024-01-25", tz="UTC")
    train_mask = rows["asof"] <= cutoff

    out = transforms.run(transform, rows, train_mask, version=3)

    # Input DataFrame must never be mutated.
    pd.testing.assert_frame_equal(rows, original)

    # Output metadata and values must be valid and aligned.
    assert list(out.columns) == list(rows.columns)
    assert out.index.equals(rows.index)
    assert (out["feature_version"] == 3).all()
    assert np.all(np.isfinite(out["value"].to_numpy()))

    # Duplicate version must raise ValueError.
    with pytest.raises(ValueError, match="already exists"):
        transforms.run(transform, rows, train_mask, version=1)


# ---------------------------------------------------------------------------
# No-lookahead tests for EVERY Tier 2 transform
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("transform", _all_tier2_transforms(), ids=lambda t: f"{t.name}_{id(t)}")
def test_no_lookahead_fit_and_transform(transform: Any) -> None:
    rows = _make_panel(n_days=50)
    cutoff_fit = pd.Timestamp("2024-01-25", tz="UTC")
    cutoff_eval = pd.Timestamp("2024-02-05", tz="UTC")
    train_mask = rows["asof"] <= cutoff_fit

    # 1) Mutating all rows outside train_mask must not change fit() parameters at all.
    mutated_outside_train = rows.copy(deep=True)
    outside = ~train_mask
    extreme = np.where(np.arange(int(outside.sum())) % 2 == 0, 1e6, -1e6)
    mutated_outside_train.loc[outside, "value"] = extreme

    params_clean = transform.fit(rows[train_mask])
    params_mutated = transform.fit(mutated_outside_train[train_mask])
    assert params_clean == params_mutated

    # 2) Mutating future rows (asof > t0) must leave apply() and transform_panel()
    #    for all rows with asof <= t0 bit-for-bit identical.
    future_mask = rows["asof"] > cutoff_eval
    past_mask = (rows["asof"] <= cutoff_eval).to_numpy()

    rows_future_mutated = rows.copy(deep=True)
    fut_vals = np.where(np.arange(int(future_mask.sum())) % 2 == 0, 1e6, -1e6)
    rows_future_mutated.loc[future_mask, "value"] = fut_vals

    series_clean = transform.apply(rows, params_clean)
    series_mut = transform.apply(rows_future_mutated, params_clean)
    assert np.array_equal(
        series_clean.to_numpy()[past_mask],
        series_mut.to_numpy()[past_mask],
    )

    panel_clean = transform.transform_panel(rows, params_clean)
    panel_mut = transform.transform_panel(rows_future_mutated, params_clean)
    assert np.array_equal(panel_clean[past_mask], panel_mut[past_mask])


# ---------------------------------------------------------------------------
# Domain-specific correctness checks
# ---------------------------------------------------------------------------


def test_gaf_symmetry_bounds_and_modes() -> None:
    rows = _make_panel(n_days=30, assets=(1,), features=("x",))
    train_mask = rows["asof"] <= pd.Timestamp("2024-01-20", tz="UTC")

    # Inject out-of-range extreme values in test period to verify [-1, 1] clamping before arccos.
    rows.loc[~train_mask, "value"] = np.linspace(-500.0, 500.0, int((~train_mask).sum()))

    gaf_sum = GafTransform(window=8, method="summation")
    gaf_diff = GafTransform(window=8, method="difference")
    gaf_both = GafTransform(window=8, method="both")

    p_sum = gaf_sum.fit(rows[train_mask])
    p_diff = gaf_diff.fit(rows[train_mask])
    p_both = gaf_both.fit(rows[train_mask])

    t_sum = gaf_sum.transform_panel(rows, p_sum)
    t_diff = gaf_diff.transform_panel(rows, p_diff)
    t_both = gaf_both.transform_panel(rows, p_both)

    assert t_sum.dtype == np.float32
    assert t_sum.shape == (len(rows), 1, 8, 8)
    assert t_diff.shape == (len(rows), 1, 8, 8)
    assert t_both.shape == (len(rows), 2, 8, 8)

    assert np.all(np.isfinite(t_sum))
    assert np.all(np.isfinite(t_diff))
    assert np.all(np.isfinite(t_both))
    assert np.all((t_sum >= -1.0) & (t_sum <= 1.0))
    assert np.all((t_diff >= -1.0) & (t_diff <= 1.0))

    # Channel 0 == GASF, Channel 1 == GADF.
    assert np.array_equal(t_both[:, 0], t_sum[:, 0])
    assert np.array_equal(t_both[:, 1], t_diff[:, 0])

    # Check symmetry of GASF and skew-symmetry of GADF on every valid window.
    for idx in range(7, len(rows)):
        mat_s = t_sum[idx, 0]
        mat_d = t_diff[idx, 0]
        assert np.array_equal(mat_s, mat_s.T)
        assert np.allclose(mat_d, -mat_d.T, atol=1e-7)

    # Check transform_window shapes directly.
    w = np.linspace(-2.0, 2.0, 8)
    assert gaf_sum.transform_window(w, -1.0, 1.0).shape == (8, 8)
    assert gaf_diff.transform_window(w, -1.0, 1.0).shape == (8, 8)
    assert gaf_both.transform_window(w, -1.0, 1.0).shape == (2, 8, 8)


def test_mtf_transition_matrix_and_range() -> None:
    rows = _make_panel(n_days=40, assets=(1, 2), features=("x",))
    train_mask = rows["asof"] <= pd.Timestamp("2024-01-30", tz="UTC")

    mtf = MtfTransform(window=10, n_bins=8)
    params = mtf.fit(rows[train_mask])

    feat_p = params.features["x"]
    assert feat_p.transition.shape == (8, 8)
    row_sums = feat_p.transition.sum(axis=1)
    for rsum in row_sums:
        assert np.isclose(rsum, 1.0) or np.isclose(rsum, 0.0)
    assert np.all((feat_p.transition >= 0.0) & (feat_p.transition <= 1.0))

    panel = mtf.transform_panel(rows, params)
    assert panel.dtype == np.float32
    assert panel.shape == (len(rows), 10, 10)
    assert np.all(np.isfinite(panel))
    assert np.all((panel >= 0.0) & (panel <= 1.0))


def test_recurrence_plot_hard_and_soft_properties() -> None:
    rows = _make_panel(n_days=35, assets=(1,), features=("x",))
    train_mask = rows["asof"] <= pd.Timestamp("2024-01-25", tz="UTC")
    # Include an extreme outlier in test to verify soft mode stays strictly in (0, 1].
    rows.loc[rows.index[-1], "value"] = 1e6

    rp_hard = RecurrencePlotTransform(window=8, threshold_quantile=0.3, soft=False)
    rp_soft = RecurrencePlotTransform(window=8, threshold_quantile=0.3, soft=True)

    p_hard = rp_hard.fit(rows[train_mask])
    p_soft = rp_soft.fit(rows[train_mask])

    mat_hard = rp_hard.transform_panel(rows, p_hard)
    mat_soft = rp_soft.transform_panel(rows, p_soft)

    assert mat_hard.dtype == np.float32
    assert mat_soft.dtype == np.float32
    assert mat_hard.shape == (len(rows), 8, 8)
    assert mat_soft.shape == (len(rows), 8, 8)

    # Warmup rows (0..6) are zero; finite full windows (7..N-1) have diagonal 1.0 and symmetry.
    assert np.all(mat_hard[:7] == 0.0)
    assert np.all(mat_soft[:7] == 0.0)

    for idx in range(7, len(rows)):
        rh = mat_hard[idx]
        rs = mat_soft[idx]
        assert np.array_equal(rh, rh.T)
        assert np.array_equal(rs, rs.T)
        assert np.all(np.diag(rh) == 1.0)
        assert np.all(np.diag(rs) == 1.0)
        assert set(np.unique(rh)).issubset({0.0, 1.0})
        assert np.all((rs > 0.0) & (rs <= 1.0))


def test_spectrogram_stft_and_morlet_shapes_and_standardization() -> None:
    rows = _make_panel(n_days=60, assets=(1, 2), features=("ret",))
    train_mask = rows["asof"] <= pd.Timestamp("2024-02-10", tz="UTC")

    for mode, expected_t in (("stft", 7), ("morlet", 32)):
        spec = SpectrogramTransform(window=32, nperseg=8, noverlap=4, mode=mode)
        assert spec.output_shape == (5, expected_t)

        params = spec.fit(rows[train_mask])
        mean, std = params.stats["ret"]
        assert np.isfinite(mean) and std > 0.0

        panel = spec.transform_panel(rows, params)
        assert panel.dtype == np.float32
        assert panel.shape == (len(rows), 5, expected_t)
        assert np.all(np.isfinite(panel))

        # Verify standardized training windows have mean ~ 0 and std ~ 1.
        train_panel = spec.transform_panel(rows[train_mask], params)
        # Keep only post-warmup rows per asset.
        non_warmup = np.any(train_panel != 0.0, axis=(1, 2))
        assert np.any(non_warmup)
        assert np.isclose(np.mean(train_panel[non_warmup]), 0.0, atol=1e-4)
        assert np.isclose(np.std(train_panel[non_warmup]), 1.0, atol=1e-3)


@pytest.mark.parametrize("mode", ["stft", "morlet"])
def test_spectrogram_streaming_fit_matches_naive_concat(mode: str) -> None:
    rows = _make_panel(n_days=55, assets=(1, 2, 3, 4), features=("ret", "vol"), seed=123)
    # Give each asset a distinct scale and drop a few rows / inject a NaN for uneven group sizes.
    for asset_id, scale in ((1, 0.2), (2, 3.5), (3, 12.0), (4, 0.05)):
        rows.loc[rows["asset_id"] == asset_id, "value"] *= scale
    rows = rows.drop(index=rows.index[(rows["asset_id"] == 3) & (rows["asof"] > "2024-02-15")])
    nan_idx = rows.index[(rows["asset_id"] == 2) & (rows["feature_name"] == "ret")][10]
    rows.loc[nan_idx, "value"] = np.nan

    spec = SpectrogramTransform(window=16, nperseg=8, noverlap=4, mode=mode)  # type: ignore[arg-type]
    params = spec.fit(rows)

    # Naive reference: concatenate all valid raw log-magnitude arrays per feature.
    for feat in ("ret", "vol"):
        chunks: list[np.ndarray] = []
        sub = rows[rows["feature_name"] == feat]
        for _, grp in sub.groupby("asset_id", sort=False):
            vals = grp.sort_values("asof", kind="mergesort")["value"].to_numpy(dtype=np.float64)
            if vals.size < spec.window:
                continue
            wins = np.lib.stride_tricks.sliding_window_view(vals, spec.window)
            valid = np.all(np.isfinite(wins), axis=1)
            if np.any(valid):
                chunks.append(spec._raw_log_mag(wins[valid]).ravel())
        all_vals = np.concatenate(chunks)
        expected_mean = float(np.mean(all_vals))
        expected_std = float(np.std(all_vals))

        got_mean, got_std = params.stats[feat]
        assert np.isclose(got_mean, expected_mean, rtol=0.0, atol=1e-12)
        assert np.isclose(got_std, expected_std, rtol=0.0, atol=1e-12)


# ---------------------------------------------------------------------------
# Edge cases for EVERY Tier 2 transform
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("transform", _all_tier2_transforms(), ids=lambda t: f"{t.name}_{id(t)}")
def test_edge_cases_constant_short_nans_unseen_empty(transform: Any) -> None:
    # 1) Constant column
    const_rows = _make_panel(n_days=30, assets=(1,), features=("const",))
    const_rows["value"] = 5.0
    p_const = transform.fit(const_rows)
    s_const = transform.apply(const_rows, p_const)
    t_const = transform.transform_panel(const_rows, p_const)
    assert np.all(np.isfinite(s_const.to_numpy()))
    assert np.all(np.isfinite(t_const))
    if isinstance(transform, GafTransform):
        assert np.all(s_const.to_numpy() == 0.0)

    # 2) Short series (len < window)
    short_rows = _make_panel(n_days=4, assets=(1,), features=("short",))
    p_short = transform.fit(short_rows)
    s_short = transform.apply(short_rows, p_short)
    t_short = transform.transform_panel(short_rows, p_short)
    assert np.all(s_short.to_numpy() == 0.0)
    assert np.all(t_short == 0.0)

    # 3) All-NaN column
    nan_rows = _make_panel(n_days=25, assets=(1,), features=("all_nan",))
    nan_rows["value"] = np.nan
    p_nan = transform.fit(nan_rows)
    s_nan = transform.apply(nan_rows, p_nan)
    t_nan = transform.transform_panel(nan_rows, p_nan)
    assert np.all(s_nan.to_numpy() == 0.0)
    assert np.all(t_nan == 0.0)

    # 4) Partial NaNs: NaN at index 5 only affects windows covering index 5; tail recovers.
    part_rows = _make_panel(n_days=40, assets=(1,), features=("partial",))
    part_rows.loc[5, "value"] = np.nan
    p_part = transform.fit(part_rows)
    s_part = transform.apply(part_rows, p_part)
    t_part = transform.transform_panel(part_rows, p_part)
    assert np.all(np.isfinite(s_part.to_numpy()))
    assert np.all(np.isfinite(t_part))
    # Window ending at index 5+window-1 includes index 5 -> must be zero.
    poisoned_idx = 5 + transform.window - 1
    assert np.all(t_part[poisoned_idx] == 0.0)
    # Window ending at index 5+window excludes index 5 -> finite and non-trivial (for valid data).
    recovered_idx = 5 + transform.window
    assert np.any(t_part[recovered_idx] != 0.0)

    # 5) Unseen feature at apply time
    unseen_rows = _make_panel(n_days=25, assets=(1,), features=("never_seen",))
    s_unseen = transform.apply(unseen_rows, p_part)
    t_unseen = transform.transform_panel(unseen_rows, p_part)
    assert np.all(s_unseen.to_numpy() == 0.0)
    assert np.all(t_unseen == 0.0)

    # 6) Empty DataFrame
    empty_rows = part_rows.iloc[0:0].copy()
    p_empty = transform.fit(empty_rows)
    s_empty = transform.apply(empty_rows, p_empty)
    t_empty = transform.transform_panel(empty_rows, p_empty)
    assert len(s_empty) == 0
    assert t_empty.shape[0] == 0
    assert t_empty.dtype == np.float32


def test_constructor_validation() -> None:
    with pytest.raises(ValueError):
        GafTransform(window=0)
    with pytest.raises(ValueError):
        GafTransform(method="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        MtfTransform(window=0)
    with pytest.raises(ValueError):
        MtfTransform(n_bins=1)
    with pytest.raises(ValueError):
        RecurrencePlotTransform(window=0)
    with pytest.raises(ValueError):
        RecurrencePlotTransform(threshold_quantile=1.5)
    with pytest.raises(ValueError):
        SpectrogramTransform(window=1)
    with pytest.raises(ValueError):
        SpectrogramTransform(window=8, nperseg=16)
    with pytest.raises(ValueError):
        SpectrogramTransform(window=16, nperseg=8, noverlap=8)
    with pytest.raises(ValueError):
        SpectrogramTransform(mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SpectrogramTransform(eps=0.0)
