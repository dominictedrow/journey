"""Unit tests for Phase 9c Tier 3 falsification transforms (Fibonacci vs. Placebo)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from qt.features import transforms
from qt.features.transform_tier3 import (
    FIBONACCI_RATIOS,
    PLACEBO_RATIOS,
    FibonacciLevelTransform,
    PlaceboLevelTransform,
)

BOTH_TRANSFORMS = [
    pytest.param(FibonacciLevelTransform, id="fibonacci"),
    pytest.param(PlaceboLevelTransform, id="placebo"),
]


def _make_panel(
    n_days: int = 40,
    assets: tuple[str, ...] = ("AAPL", "MSFT"),
    features: tuple[str, ...] = ("close", "rsi_14"),
    version: int = 1,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-02", periods=n_days, freq="B")
    records: list[dict[str, object]] = []
    for asset in assets:
        for feat in features:
            base = 100.0 + np.cumsum(rng.normal(0.0, 1.5, size=n_days))
            for dt, val in zip(dates, base, strict=True):
                records.append(
                    {
                        "asof": dt,
                        "asset_id": asset,
                        "feature_name": feat,
                        "feature_version": version,
                        "value": float(val),
                    }
                )
    return pd.DataFrame(records)


@pytest.mark.parametrize("cls", BOTH_TRANSFORMS)
def test_transforms_run_contract_and_immutability(
    cls: type[FibonacciLevelTransform] | type[PlaceboLevelTransform],
) -> None:
    rows = _make_panel(n_days=30, version=1)
    original = rows.copy(deep=True)
    cutoff = pd.Timestamp("2024-01-25")
    train_mask = rows["asof"] <= cutoff

    t = cls(window=10)
    out = transforms.run(t, rows, train_mask, version=4)

    # Input DataFrame is never mutated.
    pd.testing.assert_frame_equal(rows, original)

    # Output conforms to contract.
    assert list(out.columns) == list(rows.columns)
    assert len(out) == len(rows)
    assert (out["feature_version"] == 4).all()
    assert np.isfinite(out["value"].to_numpy()).all()

    # Duplicate version raises ValueError in both run() and transform_frame().
    with pytest.raises(ValueError, match="already exists"):
        transforms.run(t, rows, train_mask, version=1)

    params = t.fit(rows[train_mask])
    with pytest.raises(ValueError, match="already exists"):
        t.transform_frame(rows, params, version=1)


@pytest.mark.parametrize("cls", BOTH_TRANSFORMS)
def test_no_lookahead_fit_ignores_rows_outside_train_mask(
    cls: type[FibonacciLevelTransform] | type[PlaceboLevelTransform],
) -> None:
    rows = _make_panel(n_days=35, version=1, seed=7)
    cutoff = pd.Timestamp("2024-01-29")
    train_mask = rows["asof"] <= cutoff

    mutated = rows.copy(deep=True)
    mutated.loc[~train_mask, "value"] = np.where(
        np.arange((~train_mask).sum()) % 2 == 0,
        1e6,
        -1e6,
    )

    t = cls(window=10)
    params_clean = t.fit(rows[train_mask])
    params_mutated = t.fit(mutated[train_mask])

    assert params_clean == params_mutated


@pytest.mark.parametrize("cls", BOTH_TRANSFORMS)
def test_no_lookahead_causal_apply_matrix_and_frame(
    cls: type[FibonacciLevelTransform] | type[PlaceboLevelTransform],
) -> None:
    # Shuffle rows intentionally to verify sorting + re-alignment does not leak future values.
    rows = _make_panel(n_days=40, version=1, seed=123).sample(frac=1.0, random_state=99)
    dates = sorted(rows["asof"].unique())
    train_cutoff = dates[19]
    t0 = dates[29]

    train_mask = rows["asof"] <= train_cutoff
    t = cls(window=12)
    params = t.fit(rows[train_mask])

    mutated = rows.copy(deep=True)
    future_mask = mutated["asof"] > t0
    mutated.loc[future_mask, "value"] = np.where(
        np.arange(future_mask.sum()) % 2 == 0,
        1e6,
        -1e6,
    )

    past_mask = rows["asof"] <= t0
    past_pos = np.flatnonzero(past_mask.to_numpy())

    # 1. apply() bit-for-bit identical for asof <= t0
    s_clean = t.apply(rows, params)
    s_mut = t.apply(mutated, params)
    np.testing.assert_array_equal(
        s_clean.to_numpy()[past_pos],
        s_mut.to_numpy()[past_pos],
    )

    # 2. transform_matrix() bit-for-bit identical for asof <= t0
    m_clean = t.transform_matrix(rows, params)
    m_mut = t.transform_matrix(mutated, params)
    np.testing.assert_array_equal(m_clean[past_pos], m_mut[past_pos])

    # 3. transform_frame() bit-for-bit identical for asof <= t0
    f_clean = t.transform_frame(rows, params, version=4)
    f_mut = t.transform_frame(mutated, params, version=4)
    f_clean_past = f_clean[f_clean["asof"] <= t0].reset_index(drop=True)
    f_mut_past = f_mut[f_mut["asof"] <= t0].reset_index(drop=True)
    pd.testing.assert_frame_equal(f_clean_past, f_mut_past, check_exact=True)


def test_exact_retracement_levels_on_synthetic_ramp_and_sawtooth() -> None:
    # Synthetic series: [10, 20, 30, 20, 15, 25] with window=3
    # t=0: [10]         -> H=10, L=10, R=0  -> raw=0.0 for all ratios
    # t=1: [10, 20]     -> H=20, L=10, R=10 -> x=20: (20 - (20 - r*10))/10 = r
    # t=2: [10, 20, 30] -> H=30, L=10, R=20 -> x=30: (30 - (30 - r*20))/20 = r
    # t=3: [20, 30, 20] -> H=30, L=20, R=10 -> x=20: (20 - 30)/10 + r = -1.0 + r
    # t=4: [30, 20, 15] -> H=30, L=15, R=15 -> x=15: (15 - 30)/15 + r = -1.0 + r
    # t=5: [20, 15, 25] -> H=25, L=15, R=10 -> x=25: (25 - 25)/10 + r = 0.0 + r
    values = [10.0, 20.0, 30.0, 20.0, 15.0, 25.0]
    dates = pd.date_range("2024-02-01", periods=len(values), freq="B")
    rows = pd.DataFrame(
        {
            "asof": dates,
            "asset_id": "SYN",
            "feature_name": "price",
            "feature_version": 1,
            "value": values,
        }
    )

    ratios = (0.236, 0.382, 0.5, 0.618, 0.786)
    fib = FibonacciLevelTransform(window=3, ratios=ratios)
    raw = fib.compute_raw_distances(rows)

    expected = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.236, 0.382, 0.5, 0.618, 0.786],
            [0.236, 0.382, 0.5, 0.618, 0.786],
            [-0.764, -0.618, -0.5, -0.382, -0.214],
            [-0.764, -0.618, -0.5, -0.382, -0.214],
            [0.236, 0.382, 0.5, 0.618, 0.786],
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(raw, expected, atol=1e-12)

    # Also verify exact pullback onto 50% retracement level gives raw_dist == 0.0 for r=0.5.
    pullback = pd.DataFrame(
        {
            "asof": pd.date_range("2024-03-01", periods=3, freq="B"),
            "asset_id": "SYN",
            "feature_name": "price",
            "feature_version": 1,
            "value": [10.0, 30.0, 20.0],
        }
    )
    raw_pb = fib.compute_raw_distances(pullback)
    # At t=2: H=30, L=10, R=20, level_0.5=20, x=20 -> raw_dist[2, 2] == 0.0
    assert raw_pb[2, 2] == pytest.approx(0.0, abs=1e-12)
    assert raw_pb[2, 3] == pytest.approx(0.118, abs=1e-12)
    assert raw_pb[2, 1] == pytest.approx(-0.118, abs=1e-12)


def test_primary_ratio_vs_nearest_level_apply() -> None:
    rows = _make_panel(n_days=25, assets=("AAPL",), features=("close",), version=1, seed=5)
    train_mask = rows["asof"] <= rows["asof"].iloc[14]

    t_primary = FibonacciLevelTransform(window=5, primary_ratio=0.618)
    params = t_primary.fit(rows[train_mask])
    mat = t_primary.transform_matrix(rows, params)
    s_primary = t_primary.apply(rows, params)
    idx_618 = FIBONACCI_RATIOS.index(0.618)
    np.testing.assert_array_equal(s_primary.to_numpy(), mat[:, idx_618])

    t_nearest = FibonacciLevelTransform(window=5, primary_ratio=None)
    params_n = t_nearest.fit(rows[train_mask])
    raw = t_nearest.compute_raw_distances(rows)
    mat_n = t_nearest.transform_matrix(rows, params_n)
    nearest_idx = np.argmin(np.abs(raw), axis=1)
    expected_nearest = mat_n[np.arange(len(rows)), nearest_idx]
    np.testing.assert_array_equal(t_nearest.apply(rows, params_n).to_numpy(), expected_nearest)


def test_matched_basis_falsification_parity() -> None:
    """When Placebo uses identical ratios to Fibonacci, outputs must be bit-for-bit identical."""
    rows = _make_panel(n_days=30, version=1, seed=11)
    train_mask = rows["asof"] <= pd.Timestamp("2024-01-25")

    fib = FibonacciLevelTransform(window=10, ratios=FIBONACCI_RATIOS)
    placebo_matched = PlaceboLevelTransform(window=10, ratios=FIBONACCI_RATIOS)

    p_fib = fib.fit(rows[train_mask])
    p_pla = placebo_matched.fit(rows[train_mask])
    assert p_fib == p_pla

    np.testing.assert_array_equal(
        fib.transform_matrix(rows, p_fib),
        placebo_matched.transform_matrix(rows, p_pla),
    )
    np.testing.assert_array_equal(
        fib.apply(rows, p_fib).to_numpy(),
        placebo_matched.apply(rows, p_pla).to_numpy(),
    )

    f_fib = fib.transform_frame(rows, p_fib, version=4)
    f_pla = placebo_matched.transform_frame(rows, p_pla, version=4)
    np.testing.assert_array_equal(f_fib["value"].to_numpy(), f_pla["value"].to_numpy())
    assert f_fib["feature_name"].str.contains("__fib_").all()
    assert f_pla["feature_name"].str.contains("__placebo_").all()


def test_default_ratio_counts_and_feature_names() -> None:
    rows = _make_panel(n_days=25, assets=("AAPL",), features=("close",), version=1)
    train_mask = rows["asof"] <= rows["asof"].iloc[15]

    fib = FibonacciLevelTransform()
    p_fib = fib.fit(rows[train_mask])
    m_fib = fib.transform_matrix(rows, p_fib)
    f_fib = fib.transform_frame(rows, p_fib, version=2)
    assert m_fib.shape == (len(rows), 5)
    assert m_fib.dtype == np.float32
    assert len(f_fib) == len(rows) * 5
    expected_fib_names = {f"close__fib_{r:.3f}" for r in FIBONACCI_RATIOS}
    assert set(f_fib["feature_name"].unique()) == expected_fib_names

    pla = PlaceboLevelTransform()
    p_pla = pla.fit(rows[train_mask])
    m_pla = pla.transform_matrix(rows, p_pla)
    f_pla = pla.transform_frame(rows, p_pla, version=3)
    assert m_pla.shape == (len(rows), 4)
    assert m_pla.dtype == np.float32
    assert len(f_pla) == len(rows) * 4
    expected_pla_names = {f"close__placebo_{r:.3f}" for r in PLACEBO_RATIOS}
    assert set(f_pla["feature_name"].unique()) == expected_pla_names

    # Configurable 5-level placebo ratios.
    pla5 = PlaceboLevelTransform(ratios=(0.2, 0.35, 0.5, 0.65, 0.8))
    p_pla5 = pla5.fit(rows[train_mask])
    assert pla5.transform_matrix(rows, p_pla5).shape == (len(rows), 5)


@pytest.mark.parametrize("cls", BOTH_TRANSFORMS)
def test_edge_case_constant_series(
    cls: type[FibonacciLevelTransform] | type[PlaceboLevelTransform],
) -> None:
    dates = pd.date_range("2024-01-02", periods=15, freq="B")
    rows = pd.DataFrame(
        {
            "asof": dates,
            "asset_id": "CONST",
            "feature_name": "flat",
            "feature_version": 1,
            "value": [42.0] * 15,
        }
    )
    t = cls(window=5)
    params = t.fit(rows.iloc[:10])
    mat = t.transform_matrix(rows, params)
    ser = t.apply(rows, params)

    assert np.all(mat == 0.0)
    assert np.all(ser.to_numpy() == 0.0)


@pytest.mark.parametrize("cls", BOTH_TRANSFORMS)
def test_edge_case_short_series_shorter_than_window(
    cls: type[FibonacciLevelTransform] | type[PlaceboLevelTransform],
) -> None:
    dates = pd.date_range("2024-01-02", periods=4, freq="B")
    rows = pd.DataFrame(
        {
            "asof": dates,
            "asset_id": "SHORT",
            "feature_name": "close",
            "feature_version": 1,
            "value": [10.0, 12.0, 11.0, 14.0],
        }
    )
    t = cls(window=20)
    params = t.fit(rows)
    mat = t.transform_matrix(rows, params)
    ser = t.apply(rows, params)
    frame = t.transform_frame(rows, params, version=2)

    assert mat.shape == (4, len(t.ratios))
    assert np.isfinite(mat).all()
    assert np.isfinite(ser.to_numpy()).all()
    assert len(frame) == 4 * len(t.ratios)


@pytest.mark.parametrize("cls", BOTH_TRANSFORMS)
def test_edge_case_all_nan_column(
    cls: type[FibonacciLevelTransform] | type[PlaceboLevelTransform],
) -> None:
    dates = pd.date_range("2024-01-02", periods=10, freq="B")
    rows = pd.DataFrame(
        {
            "asof": dates,
            "asset_id": "NAN",
            "feature_name": "broken",
            "feature_version": 1,
            "value": [np.nan] * 10,
        }
    )
    t = cls(window=5)
    params = t.fit(rows.iloc[:6])
    mat = t.transform_matrix(rows, params)
    ser = t.apply(rows, params)

    assert np.isnan(mat).all()
    assert np.isnan(ser.to_numpy()).all()


@pytest.mark.parametrize("cls", BOTH_TRANSFORMS)
def test_edge_case_partial_nans(
    cls: type[FibonacciLevelTransform] | type[PlaceboLevelTransform],
) -> None:
    dates = pd.date_range("2024-01-02", periods=8, freq="B")
    vals = [10.0, np.nan, 20.0, 15.0, np.nan, 25.0, 18.0, 22.0]
    rows = pd.DataFrame(
        {
            "asof": dates,
            "asset_id": "PART",
            "feature_name": "close",
            "feature_version": 1,
            "value": vals,
        }
    )
    t = cls(window=4)
    params = t.fit(rows.iloc[:5])
    mat = t.transform_matrix(rows, params)
    ser = t.apply(rows, params)

    nan_mask = np.isnan(vals)
    assert np.isnan(mat[nan_mask]).all()
    assert np.isfinite(mat[~nan_mask]).all()
    assert np.isnan(ser.to_numpy()[nan_mask]).all()
    assert np.isfinite(ser.to_numpy()[~nan_mask]).all()


@pytest.mark.parametrize("cls", BOTH_TRANSFORMS)
def test_edge_case_unseen_feature_at_apply_time(
    cls: type[FibonacciLevelTransform] | type[PlaceboLevelTransform],
) -> None:
    train = _make_panel(n_days=15, assets=("AAPL",), features=("close",), version=1)
    test = _make_panel(n_days=15, assets=("AAPL",), features=("close", "unseen_feat"), version=1)

    t = cls(window=5)
    params = t.fit(train)
    assert "unseen_feat" not in params.stats

    mat = t.transform_matrix(test, params)
    ser = t.apply(test, params)
    frame = t.transform_frame(test, params, version=2)

    assert mat.shape == (len(test), len(t.ratios))
    assert np.isfinite(mat).all()
    assert np.isfinite(ser.to_numpy()).all()
    assert len(frame) == len(test) * len(t.ratios)


@pytest.mark.parametrize("cls", BOTH_TRANSFORMS)
def test_edge_case_empty_dataframe(
    cls: type[FibonacciLevelTransform] | type[PlaceboLevelTransform],
) -> None:
    empty = pd.DataFrame(
        columns=["asof", "asset_id", "feature_name", "feature_version", "value"]
    )
    t = cls(window=5)
    params = t.fit(empty)
    mat = t.transform_matrix(empty, params)
    ser = t.apply(empty, params)
    frame = t.transform_frame(empty, params, version=2)

    assert mat.shape == (0, len(t.ratios))
    assert mat.dtype == np.float32
    assert len(ser) == 0
    assert len(frame) == 0
    assert list(frame.columns) == list(empty.columns)


def test_invalid_constructor_args() -> None:
    with pytest.raises(ValueError, match="window"):
        FibonacciLevelTransform(window=0)
    with pytest.raises(ValueError, match="ratios"):
        PlaceboLevelTransform(ratios=())
    with pytest.raises(ValueError, match="eps"):
        FibonacciLevelTransform(eps=0.0)
    with pytest.raises(ValueError, match="primary_ratio"):
        FibonacciLevelTransform(primary_ratio=0.999)
