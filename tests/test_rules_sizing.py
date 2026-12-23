"""Phase 5 sizing: core weights, conviction/vol weights with the 1.5x cap, vol target k."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from qt.common.config import load
from qt.rules.sizing import active_weights, core_weights, vol_target_k

CFG = load().config.rules


def test_core_weights_with_missing_crypto_core_ticker():
    # anchors 0.113/2 = 0.0565 each; supports 0.173/3 each; BTC 0.045, ETH 0.020; no SOL
    w = core_weights(
        (1, 2),
        {"bond": 3, "commodity": 4, "broad": 5},
        {"BTC/USD": 10, "ETH/USD": 11},
        CFG,
    )
    assert w[1] == w[2] == pytest.approx(0.0565)
    assert w[3] == w[4] == w[5] == pytest.approx(0.173 / 3)
    assert w[10] == pytest.approx(0.045)
    assert w[11] == pytest.approx(0.020)
    assert len(w) == 7  # no SOL


def test_core_weights_empty_slots_stay_cash():
    # one anchor only: 0.0565, the second slot is simply absent
    w = core_weights((1,), {}, {}, CFG)
    assert list(w.index) == [1] and w[1] == pytest.approx(0.0565)


def test_active_weights_formula_three_names_by_hand():
    # leaders: budget 0.200, min_c 0.490 -> baseline 0.485; scale 0.5 -> B = 0.100
    # cap = 1.5 * 0.200/4 = 0.075 (inactive here)
    # e = [0.30, 0.20, 0.10]; sigma = [0.3, 0.2, 0.4]; e/sigma = [1.0, 1.0, 0.25]; sum 2.25
    c = pd.Series([0.785, 0.685, 0.585], index=[1, 2, 3])
    sigma = pd.Series([0.3, 0.2, 0.4], index=[1, 2, 3])
    w = active_weights("leaders", c, sigma, CFG, budget_scale=0.5)
    expected = [0.100 * 1.0 / 2.25, 0.100 * 1.0 / 2.25, 0.100 * 0.25 / 2.25]
    assert w.tolist() == pytest.approx(expected)
    assert w.sum() == pytest.approx(0.100)


def test_active_weights_cap_excess_goes_to_cash():
    # scale 1: raw = 0.200 * [1/2.25, 1/2.25, 0.25/2.25] = [0.088889, 0.088889, 0.022222]
    # cap = 0.075 -> [0.075, 0.075, 0.022222]; sum 0.172222 < budget 0.200 (excess is cash)
    c = pd.Series([0.785, 0.685, 0.585], index=[1, 2, 3])
    sigma = pd.Series([0.3, 0.2, 0.4], index=[1, 2, 3])
    w = active_weights("leaders", c, sigma, CFG)
    assert w.tolist() == pytest.approx([0.075, 0.075, 0.200 * 0.25 / 2.25])
    assert w.sum() < 0.200


def test_active_weights_zero_edge_and_bad_sigma_get_zero():
    # standards min_c=0.486 -> baseline=0.481: c=0.481 -> e=0; c=0.4 -> e=0; sigma 0/NaN -> 0;
    # only id 5 is live and gets all of B = 0.165 capped at 1.5 * 0.165/5 = 0.0495
    c = pd.Series([0.481, 0.4, 0.9, 0.9, 0.9], index=[1, 2, 3, 4, 5])
    sigma = pd.Series([0.2, 0.2, 0.0, np.nan, 0.25], index=[1, 2, 3, 4, 5])
    w = active_weights("standards", c, sigma, CFG)
    assert w[[1, 2, 3, 4]].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert w[5] == pytest.approx(0.0495)


def test_active_weights_all_zero():
    c = pd.Series([0.481, 0.3], index=[1, 2])
    sigma = pd.Series([0.2, 0.2], index=[1, 2])
    assert active_weights("standards", c, sigma, CFG).tolist() == [0.0, 0.0]


def test_active_weights_sub_half_min_c_eliminates_dead_zone():
    # satellites min_c=0.483 -> baseline=0.478; 0.483 <= c <= 0.50 gets positive weight
    c = pd.Series([0.485, 0.492, 0.478], index=[1, 2, 3])
    sigma = pd.Series([0.20, 0.20, 0.20], index=[1, 2, 3])
    w = active_weights("satellites", c, sigma, CFG)
    # e = [0.007, 0.014, 0.0] -> 1:2 on B=0.084 -> raw [0.028, 0.056, 0.0], cap=0.042
    assert w[1] == pytest.approx(0.028)
    assert w[2] == pytest.approx(0.042)
    assert w[3] == 0.0
    # crypto_risk min_c=0.448 -> baseline=0.443
    wc = active_weights(
        "crypto_risk", pd.Series([0.448], index=[10]), pd.Series([0.5], index=[10]), CFG
    )
    assert wc[10] == pytest.approx(1.5 * CFG.tiers["crypto_risk"].slot_weight)


def test_active_weights_legacy_min_c_above_0505_matches_2c_minus_1():
    # when min_c >= 0.505, baseline == 0.5, identical to normalized (2c - 1)
    elig = CFG.eligibility.model_copy(
        update={"leaders": CFG.eligibility.leaders.model_copy(update={"min_c": 0.51})}
    )
    legacy_cfg = CFG.model_copy(update={"eligibility": elig})
    c = pd.Series([0.8, 0.7, 0.6], index=[1, 2, 3])
    sigma = pd.Series([0.3, 0.2, 0.4], index=[1, 2, 3])
    w = active_weights("leaders", c, sigma, legacy_cfg, budget_scale=0.5)
    b = 0.5 * legacy_cfg.tiers["leaders"].budget
    assert w.tolist() == pytest.approx([b * 2 / 4.5, b * 2 / 4.5, b * 0.5 / 4.5])


def _alt_returns(amp: float, n: int = 100) -> pd.DataFrame:
    # +amp/-amp alternating; the last 63 rows hold 32 of one sign, so var = amp^2 - (amp/63)^2
    vals = amp * np.array([(-1) ** i for i in range(n)])
    return pd.DataFrame({1: vals})


def _expected_sigma(amp: float) -> float:
    return float(np.sqrt((amp**2 - (amp / 63) ** 2) * 252))


def test_vol_target_above_max_scales_k():
    # amp 0.0105: sigma_p ~ 0.0105*sqrt(252) = 0.1667 > 0.16 -> k = 0.14 / 0.1667 = 0.84
    k, sp = vol_target_k(pd.Series({1: 1.0}), _alt_returns(0.0105), CFG)
    assert sp == pytest.approx(_expected_sigma(0.0105), rel=1e-6)
    assert k == pytest.approx(0.14 / sp)


def test_vol_target_below_max_is_one():
    # amp 0.005 -> sigma_p ~ 0.0794 <= 0.16 -> k = 1
    k, sp = vol_target_k(pd.Series({1: 1.0}), _alt_returns(0.005), CFG)
    assert k == 1.0 and sp == pytest.approx(_expected_sigma(0.005), rel=1e-6)


def test_vol_target_floor():
    # amp 0.02 -> sigma_p ~ 0.317 -> 0.14/0.317 = 0.44 < 0.5 -> floor 0.5
    k, _ = vol_target_k(pd.Series({1: 1.0}), _alt_returns(0.02), CFG)
    assert k == 0.5


def test_vol_target_weights_scale_and_missing_asset_is_zero_variance():
    # asset 2 has no returns -> contributes 0; half weight on asset 1 halves sigma_p
    _, full = vol_target_k(pd.Series({1: 1.0}), _alt_returns(0.0105), CFG)
    _, half = vol_target_k(pd.Series({1: 0.5, 2: 0.5}), _alt_returns(0.0105), CFG)
    assert half == pytest.approx(full / 2)


def test_vol_target_empty_weights():
    assert vol_target_k(pd.Series(dtype=float), _alt_returns(0.01), CFG) == (1.0, 0.0)
