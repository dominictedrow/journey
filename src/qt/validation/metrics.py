"""Validation metrics (component doc §6, D-050).

Classes are ordered (-1, 0, +1) everywhere: probability arrays are (n, 3) in that column order.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

from qt.common.config import KeepBarCfg

CLASSES = np.array([-1, 0, 1])
EPS = 1e-15


def _onehot(y) -> np.ndarray:
    y = np.asarray(y)
    if not np.isin(y, CLASSES).all():
        raise ValueError("labels must be -1, 0 or +1")
    return (y[:, None] == CLASSES[None, :]).astype(float)


def log_loss(y, proba) -> float:
    p = np.clip(np.asarray(proba, dtype=float), EPS, 1.0)
    return float(-np.mean(np.sum(_onehot(y) * np.log(p), axis=1)))


def brier(y, proba) -> float:
    """Multiclass Brier: mean over rows of the summed squared error across the 3 classes."""
    return float(np.mean(np.sum((np.asarray(proba, dtype=float) - _onehot(y)) ** 2, axis=1)))


def calibration_table(y, p_up, bins: int) -> pd.DataFrame:
    """Reliability of P(up): per equal-width bin, mean forecast vs realized frequency of +1."""
    p = np.asarray(p_up, dtype=float)
    hit = (np.asarray(y) == 1).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    rows = []
    for b in range(bins):
        m = idx == b
        rows.append(
            {
                "bin_lo": edges[b],
                "bin_hi": edges[b + 1],
                "n": int(m.sum()),
                "mean_p": float(p[m].mean()) if m.any() else np.nan,
                "freq_up": float(hit[m].mean()) if m.any() else np.nan,
            }
        )
    return pd.DataFrame(rows)


def ece(table: pd.DataFrame) -> float:
    """Expected calibration error from a ``calibration_table``."""
    t = table[table["n"] > 0]
    return float((t["n"] * (t["mean_p"] - t["freq_up"]).abs()).sum() / t["n"].sum())


def daily_rank_ic(dates, scores, rets, min_assets: int = 5) -> pd.DataFrame:
    """Spearman of score vs realized return across assets, per date. Dates with fewer than
    ``min_assets`` usable rows are skipped."""
    df = pd.DataFrame({"date": dates, "s": scores, "r": rets}).dropna()
    rows = []
    for d, g in df.groupby("date", sort=True):
        if len(g) < min_assets:
            continue
        ic = g["s"].rank().corr(g["r"].rank())
        rows.append({"date": d, "ic": ic, "n_assets": len(g)})
    return pd.DataFrame(rows, columns=["date", "ic", "n_assets"])


def newey_west_t(x, lag: int) -> float:
    """t-stat of the mean of ``x`` with a Newey-West (Bartlett) HAC standard error.

    Overlapping h-day labels make daily ICs autocorrelated; lag = h - 1 (Q6).
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return float("nan")
    u = x - x.mean()
    s = np.dot(u, u) / n
    for j in range(1, min(lag, n - 1) + 1):
        w = 1.0 - j / (lag + 1.0)
        s += 2.0 * w * np.dot(u[j:], u[:-j]) / n
    if s <= 0:
        return float("nan")
    return float(x.mean() / math.sqrt(s / n))


@dataclass(frozen=True)
class IcSummary:
    mean_ic: float
    nw_t: float
    n_days: int
    keep: bool


def ic_summary(ic: pd.Series, lag: int, bar: KeepBarCfg) -> IcSummary:
    vals = ic.dropna().to_numpy()
    mean = float(vals.mean()) if len(vals) else float("nan")
    t = newey_west_t(vals, lag)
    keep = bool(np.isfinite(t) and mean > bar.min_mean_ic and t > bar.min_nw_t)
    return IcSummary(mean, t, len(vals), keep)


# ---------------------------------------------------------------- portfolio stats
def sharpe(returns, periods_per_year: int) -> float:
    r = np.asarray(returns, dtype=float)
    sd = r.std(ddof=1)
    return float(r.mean() / sd * math.sqrt(periods_per_year)) if sd > 0 else float("nan")


def sortino(returns, periods_per_year: int) -> float:
    r = np.asarray(returns, dtype=float)
    downside = np.sqrt(np.mean(np.minimum(r, 0.0) ** 2))
    return (
        float(r.mean() / downside * math.sqrt(periods_per_year)) if downside > 0 else float("nan")
    )


def max_drawdown(returns) -> float:
    """Largest peak-to-trough fall of the compounded equity curve, as a positive fraction."""
    eq = np.cumprod(1.0 + np.asarray(returns, dtype=float))
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    return float(np.max(1.0 - eq / peak)) if len(eq) else 0.0


# ---------------------------------------------------------------- overfitting diagnostics (CPCV)
def pbo(perf: np.ndarray, n_blocks: int) -> float:
    """Probability of backtest overfitting (Bailey et al., CSCV).

    ``perf`` is (T, M): per-period returns of M strategy variants. Split T into ``n_blocks`` (even)
    contiguous blocks; for each half/half combination pick the best in-sample variant and find its
    out-of-sample relative rank. PBO = share of combinations where it ranks at/below the median.
    """
    from itertools import combinations

    perf = np.asarray(perf, dtype=float)
    if n_blocks % 2 or perf.shape[1] < 2:
        raise ValueError("pbo needs an even n_blocks and at least 2 variants")
    blocks = np.array_split(np.arange(perf.shape[0]), n_blocks)
    m = perf.shape[1]
    lam = []
    for is_b in combinations(range(n_blocks), n_blocks // 2):
        is_idx = np.concatenate([blocks[b] for b in is_b])
        oos_idx = np.concatenate([blocks[b] for b in range(n_blocks) if b not in is_b])
        best = int(np.argmax(_sr(perf[is_idx])))
        oos = _sr(perf[oos_idx])
        rank = (np.argsort(np.argsort(oos))[best] + 1) / (m + 1)  # in (0, 1)
        lam.append(math.log(rank / (1 - rank)))
    return float(np.mean(np.asarray(lam) <= 0))


def _sr(x: np.ndarray) -> np.ndarray:
    sd = x.std(axis=0, ddof=1)
    return np.where(sd > 0, x.mean(axis=0) / np.where(sd > 0, sd, 1.0), -np.inf)


def deflated_sharpe(returns, trial_sharpes) -> float:
    """Deflated Sharpe ratio (Bailey & Lopez de Prado 2014): P(true SR > 0) after N trials.

    ``returns``: per-period returns of the chosen strategy. ``trial_sharpes``: per-period (not
    annualized) Sharpe of every variant tried, including the chosen one.
    """
    r = np.asarray(returns, dtype=float)
    t = len(r)
    sd = r.std(ddof=1)
    if t < 3 or sd <= 0:
        return float("nan")
    sr = r.mean() / sd
    z = (r - r.mean()) / sd
    skew, kurt = float(np.mean(z**3)), float(np.mean(z**4))
    trials = np.asarray(trial_sharpes, dtype=float)
    n = len(trials)
    gamma = 0.5772156649
    v = trials.var(ddof=1) if n > 1 else 0.0
    sr0 = (
        math.sqrt(v) * ((1 - gamma) * norm.ppf(1 - 1 / n) + gamma * norm.ppf(1 - 1 / (n * math.e)))
        if n > 1
        else 0.0
    )
    denom = math.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr**2, 1e-12))
    return float(norm.cdf((sr - sr0) * math.sqrt(t - 1) / denom))
