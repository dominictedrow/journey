"""Trading costs (component doc §7.1, Q5): bps per side per class, with 1x/2x/3x stress."""

from __future__ import annotations

import numpy as np

from qt.common.config import ValidationCfg


def cost_rate(asset_class: str, cfg: ValidationCfg, stress: float = 1.0) -> float:
    """Cost as a fraction of traded notional, per side."""
    if asset_class not in cfg.costs_bps_per_side:
        raise ValueError(f"no cost for asset_class={asset_class!r}")
    return cfg.costs_bps_per_side[asset_class] * stress / 1e4


def trade_costs(
    traded_notional, asset_class: str, cfg: ValidationCfg, stress: float = 1.0
) -> np.ndarray:
    """Cost of each trade (every buy and every sell is one side)."""
    return np.abs(np.asarray(traded_notional, dtype=float)) * cost_rate(asset_class, cfg, stress)
