"""Position sizing and the portfolio vol target (spec "Position sizing"). Worker W2."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from qt.common.config import RulesCfg


def core_weights(
    anchors: tuple[int, ...], supports: dict[str, int], crypto_core: dict[str, int], cfg: RulesCfg
) -> pd.Series:
    """asset_id -> weight. Anchors and supports: tiers[...].slot_weight each (empty slots stay
    cash).
    Crypto core: crypto_core_weights by ticker (crypto_core maps ticker -> asset_id; a missing
    ticker
    leaves its weight in cash). supports maps slot -> asset_id."""
    w: dict[int, float] = {}
    for a in anchors:
        w[a] = cfg.tiers["anchors"].slot_weight
    for a in supports.values():
        w[a] = cfg.tiers["supports"].slot_weight
    for ticker, weight in cfg.crypto_core_weights.items():
        if ticker in crypto_core:
            w[crypto_core[ticker]] = weight
    return pd.Series(w, dtype=float)


def active_weights(
    tier: str, c: pd.Series, sigma: pd.Series, cfg: RulesCfg, budget_scale: float = 1.0
) -> pd.Series:
    """w_i = B * (e_i / sigma_i) / sum_j(e_j / sigma_j), where e = max(0, c - baseline) with
    baseline = min(0.5, tier_min_c - 0.005) (falling back to tier_min_c = 0.5 if absent), and
    B = tiers[tier].budget * budget_scale. Cap each at sizing.max_slot_multiple * slot_weight;
    the excess goes to cash (not redistributed). Names with e = 0 or sigma <= 0/NaN get 0.
    All-zero edge -> all zeros."""
    t = cfg.tiers[tier]
    elig = getattr(cfg.eligibility, tier, None)
    tier_min_c = getattr(elig, "min_c", 0.5)
    baseline = min(0.5, float(tier_min_c) - 0.005)
    sig = sigma.reindex(c.index).astype(float)
    e = (c.astype(float) - baseline).clip(lower=0.0).fillna(0.0)
    inv = (e / sig).where(sig > 0, 0.0).fillna(0.0)
    total = inv.sum()
    if total <= 0:
        return pd.Series(0.0, index=c.index)
    w = t.budget * budget_scale * inv / total
    return w.clip(upper=cfg.sizing.max_slot_multiple * t.slot_weight)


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
    v = cfg.vol_target
    w = weights[weights != 0]
    cols = [a for a in w.index if a in returns.columns]
    rets = returns[cols].tail(v.window_days).fillna(0.0)
    if not cols or len(rets) < 2:
        return 1.0, 0.0
    cov = LedoitWolf().fit(rets.to_numpy()).covariance_ * periods_per_year
    wv = w.loc[cols].to_numpy(dtype=float)
    sigma_p = float(np.sqrt(max(wv @ cov @ wv, 0.0)))
    k = max(v.min_k, v.target_vol / sigma_p) if sigma_p > v.max_vol else 1.0
    return k, sigma_p
