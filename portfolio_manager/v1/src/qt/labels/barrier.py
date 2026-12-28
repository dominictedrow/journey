"""Triple-barrier labels, meta target and realized excess return (component doc §4, D-050).

Pure functions on one asset's aligned daily series. Row i is decision time T (that day's close).
The label looks at rows i+1 .. i+h. ``h`` is in rows of the series itself: XNYS sessions for
equity/etf, calendar days for crypto (the caller passes the matching series).

Excess return is in log terms: r_t = log(asset_t / asset_{t-1}) - log(bench_t / bench_{t-1}), with a
zero benchmark return for cash. sigma is the EWMA std of r known at T (rows <= i), so the barrier
never uses the future. Barriers are checked on daily closes, so a single close can't touch both: a
gap through both barriers lands on one side, and that side decides.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from qt.common.config import LabelsCfg


@dataclass(frozen=True)
class LabelFrame:
    """Per-row outputs, aligned to the input index. NaN rows have no label (yet)."""

    label: np.ndarray  # +1 / -1 / 0, NaN where no label
    meta_target: np.ndarray  # realized h-step excess log return / (sigma * sqrt(h))
    excess_ret: np.ndarray  # realized h-step excess log return (IC target)
    sigma: np.ndarray  # daily excess vol known at T
    known_idx: np.ndarray  # row index whose close makes the label known (-1 where no label)

    def to_frame(self, index: pd.Index) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "label": self.label,
                "meta_target": self.meta_target,
                "excess_ret": self.excess_ret,
                "sigma": self.sigma,
                "known_idx": self.known_idx,
            },
            index=index,
        )


def benchmark_for(asset_class: str, symbol: str, cfg: LabelsCfg) -> str | None:
    """Benchmark symbol for an asset, or None for cash (Q2)."""
    if asset_class == "crypto":
        base = symbol.upper().split("/")[0].removesuffix("USD").removesuffix("-")
        return None if base in {m.upper() for m in cfg.crypto_majors} else cfg.crypto_alt_benchmark
    if asset_class in cfg.benchmark:
        return cfg.benchmark[asset_class]
    raise ValueError(f"no benchmark rule for asset_class={asset_class!r}")


def excess_log_returns(close: np.ndarray, bench_close: np.ndarray | None) -> np.ndarray:
    """Daily excess log returns; r[0] is NaN. ``bench_close=None`` means cash."""
    c = np.asarray(close, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.diff(np.log(c), prepend=np.nan)
        if bench_close is not None:
            b = np.asarray(bench_close, dtype=float)
            if b.shape != c.shape:
                raise ValueError("close and bench_close must be aligned (same length)")
            r = r - np.diff(np.log(b), prepend=np.nan)
    return np.where(np.isfinite(r), r, np.nan)


def ewma_sigma(r: np.ndarray, span: int, min_periods: int) -> np.ndarray:
    """EWMA std of r using rows <= t only (known at T)."""
    arr = np.asarray(r, dtype=float)
    clean_r = np.where(np.isfinite(arr), arr, np.nan)
    return pd.Series(clean_r).ewm(span=span, min_periods=min_periods).std().to_numpy()


def triple_barrier(
    close: np.ndarray,
    bench_close: np.ndarray | None,
    horizon: int,
    mult: float,
    span: int,
    min_periods: int,
    delisted: bool = False,
) -> LabelFrame:
    """Label every row whose horizon has elapsed.

    ``delisted=True``: the series ends at the last trade (the caller appends any delisting return
    as the final close). Rows with fewer than ``horizon`` rows left then use the truncated path,
    known at the last row. Otherwise those rows have no label yet.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    r = excess_log_returns(close, bench_close)
    n = len(r)
    sigma = ewma_sigma(r, span, min_periods)
    label = np.full(n, np.nan)
    meta = np.full(n, np.nan)
    excess = np.full(n, np.nan)
    known = np.full(n, -1, dtype=np.int64)

    # forward returns r[i+1 .. i+h], NaN-padded past the end
    pad = np.concatenate([r[1:], np.full(horizon, np.nan)])
    fwd = sliding_window_view(pad, horizon)[:n]  # fwd[i, k] = r[i+1+k]
    steps = np.minimum(horizon, n - 1 - np.arange(n))  # rows actually available after i
    full = steps >= horizon
    usable = full | (delisted & (steps >= 1))

    path = np.cumsum(np.where(np.isfinite(fwd), fwd, 0.0), axis=1)
    in_path = np.arange(horizon)[None, :] < steps[:, None]
    # any non-finite return or path inside the used part of the window -> no label
    clean = (
        ~np.any(~np.isfinite(fwd) & in_path, axis=1)
        & ~np.any(~np.isfinite(path) & in_path, axis=1)
    )

    barrier = mult * sigma * np.sqrt(horizon)
    up = (path >= barrier[:, None]) & in_path
    dn = (path <= -barrier[:, None]) & in_path
    first_up = np.where(up.any(axis=1), up.argmax(axis=1), horizon)
    first_dn = np.where(dn.any(axis=1), dn.argmax(axis=1), horizon)
    lab = np.where(first_up < first_dn, 1.0, np.where(first_dn < first_up, -1.0, 0.0))

    last = np.clip(steps - 1, 0, horizon - 1)
    realized = path[np.arange(n), last]
    denom = sigma * np.sqrt(horizon)
    with np.errstate(divide="ignore", invalid="ignore"):
        meta_cand = realized / denom
    ok = (
        usable
        & clean
        & np.isfinite(sigma)
        & (sigma > 0)
        & np.isfinite(realized)
        & np.isfinite(meta_cand)
    )
    label[ok] = lab[ok]
    excess[ok] = realized[ok]
    meta[ok] = meta_cand[ok]
    known[ok] = (np.arange(n) + steps)[ok]
    return LabelFrame(label, meta, excess, sigma, known)


def label_asset(
    close: np.ndarray,
    bench_close: np.ndarray | None,
    asset_class: str,
    cfg: LabelsCfg,
    delisted: bool = False,
) -> LabelFrame:
    """``triple_barrier`` with the class's horizon and multiplier from config."""
    return triple_barrier(
        close,
        bench_close,
        horizon=cfg.horizon[asset_class],
        mult=cfg.barrier_mult[asset_class],
        span=cfg.sigma_span,
        min_periods=cfg.sigma_min_periods,
        delisted=delisted,
    )
