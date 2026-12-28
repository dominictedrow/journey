"""Stand-in signal backtest (component doc §7.2, default 7). Phase 5 builds the real one.

Per class: every decision date, a new tranche goes long the top fraction of assets by score, equal
weight, and is held for h periods. The book is the average of the last h tranches (1/h of NAV each),
the standard way to trade overlapping horizons without full daily turnover. Long only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from qt.common.config import ValidationCfg
from qt.validation import metrics
from qt.validation.costs import cost_rate


@dataclass(frozen=True)
class BacktestResult:
    stress: float
    gross: pd.Series  # per-period return before costs
    net: pd.Series  # after costs
    excess_net: pd.Series | None  # net minus benchmark return (None without a benchmark)
    turnover: pd.Series  # sum |w_t - w_{t-1}| per period

    def stats(self, periods_per_year: int) -> dict[str, float]:
        return {
            "sharpe": metrics.sharpe(self.net, periods_per_year),
            "sortino": metrics.sortino(self.net, periods_per_year),
            "max_drawdown": metrics.max_drawdown(self.net),
            "turnover": float(self.turnover.mean()),
        }


def tranche_weights(scores: pd.DataFrame, top_fraction: float) -> pd.DataFrame:
    """Equal weights on the top ``top_fraction`` of assets per date (rows dates, cols assets)."""
    rank = scores.rank(axis=1, ascending=False, method="first")
    n = scores.notna().sum(axis=1)
    k = np.maximum(1, np.floor(n * top_fraction)).where(n > 0, 0)
    pick = rank.le(k, axis=0) & scores.notna()
    return pick.div(pick.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)


def run(
    scores: pd.DataFrame,
    next_ret: pd.DataFrame,
    asset_class: str,
    horizon: int,
    cfg: ValidationCfg,
    bench_next_ret: pd.Series | None = None,
    stress: float = 1.0,
) -> BacktestResult:
    """``scores`` and ``next_ret`` are aligned (dates x assets); ``next_ret`` at t is the simple
    return from t's close to the next row's close."""
    if not scores.index.equals(next_ret.index) or not scores.columns.equals(next_ret.columns):
        raise ValueError("scores and next_ret must share index and columns")
    tw = tranche_weights(scores, cfg.backtest.top_fraction)
    # ponytail: the book ignores intra-hold price drift; turnover is |dW| of the target book.
    book = tw.rolling(horizon, min_periods=1).sum() / horizon
    gross = (book * next_ret.fillna(0.0)).sum(axis=1)
    turnover = book.diff().abs().sum(axis=1)
    turnover.iloc[0] = book.iloc[0].abs().sum()
    net = gross - turnover * cost_rate(asset_class, cfg, stress)
    excess = None
    if bench_next_ret is not None:
        invested = book.sum(axis=1)
        excess = net - invested * bench_next_ret.reindex(net.index).fillna(0.0)
    return BacktestResult(stress, gross, net, excess, turnover)


def run_stress(
    scores, next_ret, asset_class, horizon, cfg, bench_next_ret=None
) -> list[BacktestResult]:
    """The backtest at every configured cost multiplier (1x/2x/3x)."""
    return [
        run(scores, next_ret, asset_class, horizon, cfg, bench_next_ret, s) for s in cfg.cost_stress
    ]
