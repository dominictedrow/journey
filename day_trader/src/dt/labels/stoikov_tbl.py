"""Stoikov micro-price, causal EWMA 1m vol, 15:55 ET-capped Triple-Barrier & AFML uniqueness."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd

from dt.common.calendar import ET, IntradaySessionCalendar
from dt.common.config import load_settings
from dt.features.book_adapter import stoikov_micro_price

_EPS = 1e-12


def compute_stoikov_microprice_series(
    bid_px: np.ndarray,
    bid_sz: np.ndarray,
    ask_px: np.ndarray,
    ask_sz: np.ndarray,
    *,
    levels: int | None = None,
) -> np.ndarray:
    """Compute multi-level Stoikov volume-weighted micro-price across a time series.

    Accepts 1D ``(T,)`` (L1) or 2D ``(T, L)`` (multi-level LOB) arrays.
    """
    cfg = load_settings().features.labels
    n_lvl = cfg.stoikov_levels if levels is None else levels

    bp = np.asarray(bid_px, dtype=np.float64)
    bs = np.asarray(bid_sz, dtype=np.float64)
    ap = np.asarray(ask_px, dtype=np.float64)
    az = np.asarray(ask_sz, dtype=np.float64)

    if bp.ndim == 1:
        bp = bp[:, None]
        bs = bs[:, None]
        ap = ap[:, None]
        az = az[:, None]

    T = bp.shape[0]
    out = np.zeros(T, dtype=np.float64)
    for t in range(T):
        out[t] = stoikov_micro_price(bp[t], bs[t], ap[t], az[t], levels=n_lvl)
    return out


def ewma_volatility_1m(
    prices: np.ndarray,
    *,
    span_min: int | None = None,
) -> np.ndarray:
    """Strictly causal EWMA 1-minute log-return volatility estimator."""
    cfg = load_settings().features.labels
    span = cfg.vol_ewma_span_min if span_min is None else span_min
    px = np.maximum(np.asarray(prices, dtype=np.float64), _EPS)
    n = len(px)
    vol = np.zeros(n, dtype=np.float64)
    if n < 2:
        return vol

    alpha = 2.0 / (float(span) + 1.0)
    rets = np.zeros(n, dtype=np.float64)
    rets[1:] = np.diff(np.log(px))

    ewma_var = rets[1] ** 2
    vol[0] = 0.0
    vol[1] = math.sqrt(max(ewma_var, 0.0))
    for t in range(2, n):
        ewma_var = (1.0 - alpha) * ewma_var + alpha * (rets[t] ** 2)
        vol[t] = math.sqrt(max(ewma_var, 0.0))
    return vol


def compute_concurrency_uniqueness(
    t0_indices: np.ndarray,
    t1_indices: np.ndarray,
    n_bars: int,
) -> np.ndarray:
    """López de Prado (AFML Ch. 4) inverse-concurrency sample uniqueness weights in ``(0, 1]``."""
    t0 = np.asarray(t0_indices, dtype=np.int64)
    t1 = np.asarray(t1_indices, dtype=np.int64)
    n_samples = len(t0)
    if n_samples == 0 or n_bars <= 0:
        return np.zeros(n_samples, dtype=np.float64)

    # Difference array for O(N + T) exact concurrency counts per bar
    diff = np.zeros(n_bars + 1, dtype=np.int64)
    for a, b in zip(t0, t1, strict=True):
        lo = max(0, min(int(a), n_bars - 1))
        hi = max(lo, min(int(b), n_bars - 1))
        diff[lo] += 1
        diff[hi + 1] -= 1
    concurrency = np.cumsum(diff[:n_bars])
    inv_conc = np.where(concurrency > 0, 1.0 / np.maximum(concurrency, 1), 0.0)
    prefix_inv = np.concatenate([[0.0], np.cumsum(inv_conc)])

    weights = np.zeros(n_samples, dtype=np.float64)
    for i, (a, b) in enumerate(zip(t0, t1, strict=True)):
        lo = max(0, min(int(a), n_bars - 1))
        hi = max(lo, min(int(b), n_bars - 1))
        span = float(hi - lo + 1)
        weights[i] = (prefix_inv[hi + 1] - prefix_inv[lo]) / span
    return weights


def compute_triple_barrier_labels(
    prices: np.ndarray,
    timestamps_utc: Sequence[datetime],
    *,
    horizon_min: int | None = None,
    pt_vol_mult: float | None = None,
    sl_vol_mult: float | None = None,
    min_barrier_ticks: int | None = None,
    tick_size: float | None = None,
    vol_ewma_span_min: int | None = None,
    calendar: IntradaySessionCalendar | None = None,
) -> pd.DataFrame:
    """Compute 15:55 ET-capped (12:55 ET early-close) Volatility-Floored Triple-Barrier Labels.

    Returns a DataFrame with columns:
    ``t0_utc, t1_utc, t0_idx, t1_idx, label (-1/0/+1), realized_ret, pt_ret, sl_ret,
    barrier_hit ('pt'|'sl'|'vertical'|'flat_cutoff'), uniqueness_weight``.
    """
    settings = load_settings()
    lcfg = settings.features.labels
    h_min = lcfg.horizon_min if horizon_min is None else horizon_min
    pt_mult = lcfg.pt_vol_mult if pt_vol_mult is None else pt_vol_mult
    sl_mult = lcfg.sl_vol_mult if sl_vol_mult is None else sl_vol_mult
    min_ticks = lcfg.min_barrier_ticks if min_barrier_ticks is None else min_barrier_ticks
    t_sz = settings.features.book_adapter.tick_size_es if tick_size is None else tick_size
    span = lcfg.vol_ewma_span_min if vol_ewma_span_min is None else vol_ewma_span_min

    cal = calendar or IntradaySessionCalendar(
        exchange=settings.data.calendar.exchange,
        flat_by_et=settings.data.calendar.flat_by_et,
        early_flat_by_et=settings.data.calendar.early_flat_by_et,
        moc_cutoff_et=settings.data.calendar.moc_cutoff_et,
    )

    px = np.asarray(prices, dtype=np.float64)
    n = len(px)
    if len(timestamps_utc) != n:
        raise ValueError("prices and timestamps_utc must have identical length")
    if n == 0:
        return pd.DataFrame(
            columns=[
                "t0_utc",
                "t1_utc",
                "t0_idx",
                "t1_idx",
                "label",
                "realized_ret",
                "pt_ret",
                "sl_ret",
                "barrier_hit",
                "uniqueness_weight",
            ]
        )

    ts_list: list[datetime] = []
    for i, ts in enumerate(timestamps_utc):
        if ts.tzinfo is None:
            raise ValueError(f"timestamps_utc[{i}] must be timezone-aware UTC")
        ts_list.append(ts.astimezone(UTC))

    vol_1m = ewma_volatility_1m(px, span_min=span)
    h_scale = math.sqrt(float(h_min))
    h_delta = timedelta(minutes=h_min)

    # Cache flat_by_utc per session date for speed
    flat_cache: dict[object, datetime] = {}

    def _flat_deadline(t_utc: datetime) -> datetime:
        d_et = t_utc.astimezone(ET).date()
        if d_et not in flat_cache:
            if cal.is_session(d_et):
                flat_cache[d_et] = cal.flat_by_utc(d_et)
            else:
                # Non-session fallback: 15:55 ET on that date
                flat_cache[d_et] = datetime.combine(d_et, cal.flat_by_time, tzinfo=ET).astimezone(
                    UTC
                )
        return flat_cache[d_et]

    t0_idx_arr = np.arange(n, dtype=np.int64)
    t1_idx_arr = np.arange(n, dtype=np.int64)
    t1_utc_list: list[datetime] = []
    labels = np.zeros(n, dtype=np.int64)
    realized = np.zeros(n, dtype=np.float64)
    pt_arr = np.zeros(n, dtype=np.float64)
    sl_arr = np.zeros(n, dtype=np.float64)
    hits: list[str] = []

    for i in range(n):
        t0 = ts_list[i]
        p0 = max(float(px[i]), _EPS)
        flat_utc = _flat_deadline(t0)

        floor_ret = (float(min_ticks) * float(t_sz)) / p0
        base_vol = float(vol_1m[i]) * h_scale
        pt_ret = max(pt_mult * base_vol, floor_ret)
        sl_ret = max(sl_mult * base_vol, floor_ret)
        pt_arr[i] = pt_ret
        sl_arr[i] = sl_ret

        if t0 >= flat_utc:
            t1_idx_arr[i] = i
            t1_utc_list.append(t0)
            labels[i] = 0
            realized[i] = 0.0
            hits.append("flat_cutoff")
            continue

        t_vert = min(t0 + h_delta, flat_utc)
        hit_label = 0
        hit_type = "vertical"
        last_valid_j = i

        for j in range(i + 1, n):
            tj = ts_list[j]
            if tj > t_vert:
                break
            last_valid_j = j
            r_j = (float(px[j]) - p0) / p0
            if r_j >= pt_ret:
                hit_label = 1
                hit_type = "pt"
                break
            if r_j <= -sl_ret:
                hit_label = -1
                hit_type = "sl"
                break

        t1_idx_arr[i] = last_valid_j
        t1_utc_list.append(ts_list[last_valid_j])
        labels[i] = hit_label
        realized[i] = (float(px[last_valid_j]) - p0) / p0
        hits.append(hit_type)

    uniq = compute_concurrency_uniqueness(t0_idx_arr, t1_idx_arr, n)

    return pd.DataFrame(
        {
            "t0_utc": pd.to_datetime(ts_list, utc=True),
            "t1_utc": pd.to_datetime(t1_utc_list, utc=True),
            "t0_idx": t0_idx_arr,
            "t1_idx": t1_idx_arr,
            "label": labels,
            "realized_ret": realized,
            "pt_ret": pt_arr,
            "sl_ret": sl_arr,
            "barrier_hit": hits,
            "uniqueness_weight": uniq,
        }
    )


def compute_spread_clearing_labels(
    mid_prices: np.ndarray,
    spreads: np.ndarray,
    *,
    smooth_window: int = 5,
    horizon_bars: int = 10,
) -> np.ndarray:
    """Compute 3-class spread-clearing labels for TLOB.

    Classes:
    - ``0``: ``Down_Clear`` (forward smoothed mid drops below trailing smoothed mid by > spread)
    - ``1``: ``Trapped_In_Spread`` (move does not clear the empirical spread)
    - ``2``: ``Up_Clear`` (forward smoothed mid rises above trailing smoothed mid by > spread)
    """
    mids = np.asarray(mid_prices, dtype=np.float64)
    spr = np.maximum(np.asarray(spreads, dtype=np.float64), 0.0)
    n = len(mids)
    if len(spr) != n:
        raise ValueError("mid_prices and spreads must have identical length")

    labels = np.ones(n, dtype=np.int64)
    for t in range(n):
        past_start = max(0, t - smooth_window + 1)
        m_past = float(np.mean(mids[past_start : t + 1]))
        fwd_end = min(n, t + horizon_bars + 1)
        if t + 1 >= fwd_end:
            labels[t] = 1
            continue
        m_fwd = float(np.mean(mids[t + 1 : fwd_end]))
        diff = m_fwd - m_past
        if diff > spr[t]:
            labels[t] = 2
        elif diff < -spr[t]:
            labels[t] = 0
        else:
            labels[t] = 1
    return labels
