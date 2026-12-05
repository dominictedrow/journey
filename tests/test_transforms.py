"""Integration and registry tests for :mod:`qt.features.transforms`."""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from typing import Any

import numpy as np
import pandas as pd
import pytest

from qt.features import transforms
from qt.features.transforms import (
    TRANSFORMS,
    FibonacciLevelTransform,
    GafTransform,
    Identity,
    MacroAnchorScaleTransform,
    MtfTransform,
    OhlcChartImageTransform,
    PeriodicEncodingTransform,
    PlaceboLevelTransform,
    QuantileRankGaussTransform,
    RecurrencePlotTransform,
    SoftRegimeNormTransform,
    SpectrogramTransform,
    Transform,
    run,
)

EXPECTED_REGISTRY: dict[str, type[Transform]] = {
    "identity": Identity,
    "quantile_rank_gauss": QuantileRankGaussTransform,
    "periodic_encoding": PeriodicEncodingTransform,
    "macro_anchor_scale": MacroAnchorScaleTransform,
    "soft_regime_norm": SoftRegimeNormTransform,
    "ohlc_chart_image": OhlcChartImageTransform,
    "gaf": GafTransform,
    "mtf": MtfTransform,
    "recurrence_plot": RecurrencePlotTransform,
    "spectrogram": SpectrogramTransform,
    "fibonacci_levels": FibonacciLevelTransform,
    "placebo_levels": PlaceboLevelTransform,
}


def _assert_params_equal(left: Any, right: Any) -> None:
    """Recursively assert bit-for-bit equality across dataclasses, dicts, tuples, and ndarrays."""
    assert type(left) is type(right), f"type mismatch: {type(left)} vs {type(right)}"
    if left is None:
        return
    if isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
        return
    if is_dataclass(left):
        for f in fields(left):
            _assert_params_equal(getattr(left, f.name), getattr(right, f.name))
        return
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for k in left:
            _assert_params_equal(left[k], right[k])
        return
    if isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            _assert_params_equal(a, b)
        return
    assert left == right


def _make_realistic_panel(n_days: int = 50, version: int = 1, seed: int = 2026) -> pd.DataFrame:
    """Build a realistic long-form panel with optional macro_anchor and regime_prob columns."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-02", periods=n_days, freq="B")
    macro_by_date = {
        dt: float(100.0 + 0.5 * i + rng.normal(0.0, 0.2)) for i, dt in enumerate(dates)
    }
    p0_by_date = {
        dt: float(np.clip(0.3 + 0.4 * np.sin(i / 6.0), 0.05, 0.95)) for i, dt in enumerate(dates)
    }

    records: list[dict[str, object]] = []
    for asset in ("AAPL", "MSFT"):
        for feat in ("close", "ret_1d"):
            series = 100.0 + np.cumsum(rng.normal(0.05, 1.2, size=n_days))
            for dt, val in zip(dates, series, strict=True):
                p0 = p0_by_date[dt]
                records.append(
                    {
                        "asof": dt,
                        "asset_id": asset,
                        "feature_name": feat,
                        "feature_version": version,
                        "value": float(val),
                        "macro_anchor": macro_by_date[dt],
                        "regime_prob_0": p0,
                        "regime_prob_1": 1.0 - p0,
                    }
                )
    return pd.DataFrame(records)


def test_identity_and_run_backward_compatibility() -> None:
    rows = _make_realistic_panel(n_days=15, version=1)
    original = rows.copy(deep=True)
    train_mask = rows["asof"] <= pd.Timestamp("2024-01-12")

    out = run(Identity(), rows, train_mask, version=2)

    pd.testing.assert_frame_equal(rows, original)
    assert list(out.columns) == list(rows.columns)
    assert (out["feature_version"] == 2).all()
    np.testing.assert_array_equal(out["value"].to_numpy(), rows["value"].to_numpy())

    with pytest.raises(ValueError, match="already exists"):
        run(Identity(), rows, train_mask, version=1)


def test_registry_completeness_and_names() -> None:
    assert set(TRANSFORMS.keys()) == set(EXPECTED_REGISTRY.keys())
    assert len(TRANSFORMS) == 12

    for key, expected_cls in EXPECTED_REGISTRY.items():
        cls = TRANSFORMS[key]
        assert cls is expected_cls
        assert cls.name == key
        assert cls().name == key
        assert cls.__name__ in transforms.__all__


@pytest.mark.parametrize(
    ("name", "cls"),
    list(TRANSFORMS.items()),
    ids=list(TRANSFORMS.keys()),
)
def test_all_registered_transforms_smoke_and_no_lookahead(
    name: str,
    cls: type[Transform],
) -> None:
    rows = _make_realistic_panel(n_days=50, version=1)
    original = rows.copy(deep=True)
    dates = sorted(rows["asof"].unique())
    train_mask = rows["asof"] <= dates[39]  # 40 training days >= Spectrogram window (32)

    t = cls()
    assert t.name == name

    # Smoke test via transforms.run(...)
    out = run(t, rows, train_mask, version=99)

    # Input DataFrame is never mutated.
    pd.testing.assert_frame_equal(rows, original)
    assert list(out.columns) == list(rows.columns)
    assert len(out) == len(rows)
    assert (out["feature_version"] == 99).all()
    assert np.isfinite(out["value"].to_numpy()).all()

    # No-lookahead fit check: mutating test-fold rows must leave fit() params bit-for-bit identical.
    mutated = rows.copy(deep=True)
    test_mask = ~train_mask
    n_test = int(test_mask.sum())
    mutated.loc[test_mask, "value"] = np.where(np.arange(n_test) % 2 == 0, 1e6, -1e6)
    mutated.loc[test_mask, "macro_anchor"] = 1e6
    mutated.loc[test_mask, "regime_prob_0"] = 0.0
    mutated.loc[test_mask, "regime_prob_1"] = 1.0

    params_clean = t.fit(rows[train_mask])
    params_mutated = t.fit(mutated[train_mask])
    _assert_params_equal(params_clean, params_mutated)
