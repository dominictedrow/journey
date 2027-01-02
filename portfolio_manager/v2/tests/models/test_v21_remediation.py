"""Unit tests for Portfolio Manager v2.1 remediation (3A F1 calibration, 1B F2 inv-vol sizing, 2B O4 vol floor)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.baselines.benchmarks import EqualSizeBaseline
from src.models.f1.model import calibrate_rank_scores
from src.models.o4.dataset import load_o4_config
from src.models.o4.model import O4Model


def test_f1_per_asset_class_zscore_centers_each_class_and_preserves_ranks() -> None:
    """Option 3A: Equities and crypto are centered independently around 0.0 while preserving exact ranks."""
    assets = ["AAPL", "MSFT", "NVDA", "META", "AMZN", "BTC/USD", "ETH/USD", "SOL/USD"]
    # Simulate shift-invariant LambdaRank raw scores all drifted negative for equities and positive for crypto
    raw = np.array([-0.90, -0.75, -0.55, -0.40, -0.20, 0.30, 0.50, 0.85], dtype=np.float64)
    missing = np.zeros(len(assets), dtype=np.int8)

    cal = calibrate_rank_scores(
        assets,
        raw,
        missing,
        calibration_cfg={"mode": "per_asset_class_zscore", "robust": True, "clip_abs": 5.0, "eps": 1e-6},
    )
    eq_cal = cal[:5]
    cr_cal = cal[5:]

    # Both classes centered at 0.0 median (so equities aren't starved by negative LambdaRank offset)
    assert np.median(eq_cal) == pytest.approx(0.0, abs=1e-6)
    assert np.median(cr_cal) == pytest.approx(0.0, abs=1e-6)
    assert (eq_cal > 0.0).sum() == 2
    assert (cr_cal > 0.0).sum() == 1

    # Exact within-class ordering preserved 100%
    assert list(np.argsort(eq_cal)) == list(np.argsort(raw[:5]))
    assert list(np.argsort(cr_cal)) == list(np.argsort(raw[5:]))


def test_f2_inverse_vol_diversified_basket_sizing() -> None:
    """Option 1B: 10-slot diversified basket, 8% single-name cap, 10% cash buffer, inverse-vol weights."""
    sizer = EqualSizeBaseline()
    assert sizer.top_k_long == 10
    assert sizer.max_single_long_nav_frac == pytest.approx(0.08)
    assert sizer.cash_buffer_frac == pytest.approx(0.10)
    assert sizer.weighting_mode == "inverse_vol"

    # 12 positive-ranked equities with varying realized volatilities
    ranks = {f"STK{i:02d}": 2.0 - 0.1 * i for i in range(12)}
    vols = {
        "STK00": 0.01,  # low vol -> hits 8% cap ($80)
        "STK01": 0.02,
        "STK02": 0.03,
        "STK03": 0.04,
        "STK04": 0.05,  # high vol -> smaller dollar slot
        "STK05": 0.02,
        "STK06": 0.02,
        "STK07": 0.02,
        "STK08": 0.02,
        "STK09": 0.02,
        "STK10": 0.02,
        "STK11": 0.02,
    }
    sizes = sizer.compute_equal_sizes(ranks, nav_usd=1000.0, available_cash_usd=1000.0, asset_vols=vols)
    active = {k: v for k, v in sizes.items() if v > 0.0}

    assert len(active) == 10
    assert all(v <= 80.0 + 1e-6 for v in active.values())
    assert sum(active.values()) <= 900.0 + 1e-6  # respects 10% cash buffer
    # Lower-vol name strictly larger than higher-vol name
    assert active["STK00"] > active["STK04"]


def test_o4_v21_swing_prior_and_hard_sl_vol_floor() -> None:
    """Option 2B: O4 initializes near 3.2x TP / 1.8x SL and never drops SL below 1.5x daily vol."""
    cfg = load_o4_config(tiny=True)
    assert cfg["geometry"]["take_profit_daily_vol_mult"] == pytest.approx(3.2)
    assert cfg["geometry"]["stop_loss_daily_vol_mult"] == pytest.approx(1.8)
    assert cfg["geometry"]["min_sl_daily_vol_mult"] == pytest.approx(1.5)

    model = O4Model(config=cfg)
    # Force extreme negative bias on SL head to test hard floor
    with torch.no_grad():
        model.net.sl_head[-1].bias.fill_(-50.0)
        model.net.tp_head[-1].bias.fill_(-50.0)

    sc = {
        "O1": {"prob_bullish": 0.6, "prob_bearish": 0.2, "prob_neutral": 0.2},
        "O2": {"fill_prob_best": 0.85, "optimal_limit_price": 100.0},
        "O3": {"path_p10": -0.05, "path_p50": 0.02, "path_p90": 0.08, "path_vol": 0.02 * np.sqrt(10.0)},
    }
    lv_long = model.predict_levels(score_inputs=sc, raw_inputs={}, asset_id="SPY", direction="long")
    lv_short = model.predict_levels(score_inputs=sc, raw_inputs={}, asset_id="SPY", direction="short")

    assert lv_long["sl_distance_vol"][0] >= 1.5 - 1e-6
    assert lv_long["tp_distance_vol"][0] >= 1.5 - 1e-6
    assert lv_short["sl_distance_vol"][0] >= 1.5 - 1e-6
    assert lv_long["stop_loss_price"][0] < lv_long["entry_price"][0] < lv_long["take_profit_price"][0]
    assert lv_short["take_profit_price"][0] < lv_short["entry_price"][0] < lv_short["stop_loss_price"][0]
