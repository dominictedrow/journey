"""Position sizing and the portfolio vol target (spec "Position sizing"). Worker W2."""

from __future__ import annotations

import pandas as pd

from qt.common.config import RulesCfg


def core_weights(
    anchors: tuple[int, ...], supports: dict[str, int], crypto_core: dict[str, int], cfg: RulesCfg
) -> pd.Series:
    """asset_id -> weight. Anchors and supports: tiers[...].slot_weight each (empty slots stay
    cash).
    Crypto core: crypto_core_weights by ticker (crypto_core maps ticker -> asset_id; a missing
    ticker
    leaves its weight in cash). supports maps slot -> asset_id."""
    raise NotImplementedError


def active_weights(
    tier: str, c: pd.Series, sigma: pd.Series, cfg: RulesCfg, budget_scale: float = 1.0
) -> pd.Series:
    """w_i = B * (e_i / sigma_i) / sum_j(e_j / sigma_j), e = max(0, 2c - 1), B = tiers[tier].budget
    *
    budget_scale. Cap each at sizing.max_slot_multiple * slot_weight; the excess goes to cash (not
    redistributed). Names with e = 0 or sigma <= 0/NaN get 0. All-zero edge -> all zeros."""
    raise NotImplementedError


def vol_target_k(
    weights: pd.Series, returns: pd.DataFrame, cfg: RulesCfg, periods_per_year: int = 252
) -> tuple[float, float]:
    """(k, sigma_p). sigma_p = annualized ex-ante vol of `weights` from the last
    vol_target.window_days
    rows of `returns` (columns asset_id), covariance via sklearn.covariance.LedoitWolf. k =
    target_vol /
    sigma_p if sigma_p > max_vol else 1.0, never below min_k. Assets without return history count as
    0
    variance (logged by the caller). The caller applies k to active tiers and crypto risk only."""
    raise NotImplementedError
