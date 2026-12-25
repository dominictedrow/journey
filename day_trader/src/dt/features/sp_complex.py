"""S&P 500 intraday complex features: ES-SPY basis, VIX1D freeze guard, FCIX, LETF, EDGE, clocks.

Every indicator is strictly causal: bar ``t`` depends ONLY on information available at ``<= t``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import UTC, datetime, time

import numpy as np

from dt.common.calendar import ET, IntradaySessionCalendar
from dt.common.config import load_settings

_EPS = 1e-12


def compute_es_spy_basis_zscore(
    es_close: np.ndarray,
    spy_close: np.ndarray,
    *,
    basis_ratio: float | None = None,
    ema_halflife_min: float | None = None,
) -> dict[str, np.ndarray]:
    """Causal scarce-balance-sheet ``ES - 10*SPY`` basis and EWMA z-score."""
    settings = load_settings()
    ratio = (
        settings.data.tier_c_free.yahoo.basis_ratio_spy_to_es
        if basis_ratio is None
        else basis_ratio
    )
    hl = (
        settings.features.sp_complex.basis_ema_halflife_min
        if ema_halflife_min is None
        else ema_halflife_min
    )
    es = np.asarray(es_close, dtype=np.float64)
    spy = np.asarray(spy_close, dtype=np.float64)
    if len(es) != len(spy):
        raise ValueError("es_close and spy_close must have identical length")

    n = len(es)
    basis = es - ratio * spy
    ema = np.zeros(n, dtype=np.float64)
    zscore = np.zeros(n, dtype=np.float64)
    if n == 0:
        return {"basis_raw": basis, "basis_ema": ema, "basis_zscore": zscore}

    alpha = 1.0 - math.exp(-math.log(2.0) / max(hl, 1e-3))
    mean_t = float(basis[0])
    var_t = 0.0
    ema[0] = mean_t
    zscore[0] = 0.0

    for t in range(1, n):
        b = float(basis[t])
        diff = b - mean_t
        mean_t = mean_t + alpha * diff
        var_t = (1.0 - alpha) * (var_t + alpha * diff * diff)
        ema[t] = mean_t
        std_t = math.sqrt(max(var_t, 1e-8))
        zscore[t] = float(np.clip((b - mean_t) / std_t, -10.0, 10.0))

    return {
        "basis_raw": basis,
        "basis_ema": ema,
        "basis_zscore": zscore,
    }


def compute_vix1d_term_structure(
    vix1d: np.ndarray,
    vix: np.ndarray,
    vix9d: np.ndarray,
    timestamps_utc: Sequence[datetime],
    *,
    freeze_hour_et: int | None = None,
    stale_identical_bars: int | None = None,
) -> dict[str, np.ndarray]:
    """Compute VIX1D/VIX and VIX9D/VIX term structure with explicit ``vix1d_frozen_flag``.

    ``vix1d_frozen_flag`` is ``1.0`` whenever:
    1. Timestamp in ``America/New_York`` is at/after ``freeze_hour_et`` (default ``15:00 ET``), OR
    2. ``vix1d`` has been identical for ``>= stale_identical_bars`` (default ``3``) consecutive
       causal bars up to and including bar ``t``.
    """
    cfg = load_settings().features.sp_complex
    f_hour = cfg.vix1d_freeze_hour_et if freeze_hour_et is None else freeze_hour_et
    stale_k = (
        cfg.vix1d_stale_identical_bars
        if stale_identical_bars is None
        else stale_identical_bars
    )

    v1 = np.asarray(vix1d, dtype=np.float64)
    v30 = np.asarray(vix, dtype=np.float64)
    v9 = np.asarray(vix9d, dtype=np.float64)
    n = len(v1)
    if not (len(v30) == n and len(v9) == n and len(timestamps_utc) == n):
        raise ValueError("vix1d, vix, vix9d, and timestamps_utc must have identical length")

    v1_ratio = np.divide(v1, np.maximum(v30, 1e-6))
    v9_ratio = np.divide(v9, np.maximum(v30, 1e-6))
    frozen_flag = np.zeros(n, dtype=np.float32)
    unfrozen_ratio = v1_ratio.copy()

    identical_run = 1
    for t in range(n):
        ts = timestamps_utc[t]
        if ts.tzinfo is None:
            raise ValueError(f"timestamps_utc[{t}] must be timezone-aware UTC")
        ts_et = ts.astimezone(ET)

        if t > 0 and abs(v1[t] - v1[t - 1]) <= 1e-9:
            identical_run += 1
        else:
            identical_run = 1

        is_frozen = (ts_et.hour >= f_hour) or (identical_run >= stale_k)
        if is_frozen:
            frozen_flag[t] = 1.0
            # Mask frozen VIX1D ratio back to neutral 1.0 so downstream models rely on flag + VIX9D
            unfrozen_ratio[t] = 1.0

    return {
        "vix1d_vix_ratio": v1_ratio,
        "vix1d_unfrozen_ratio": unfrozen_ratio,
        "vix9d_vix_ratio": v9_ratio,
        "vix1d_frozen_flag": frozen_flag,
    }


def compute_fcix_dispersion(
    stock_returns: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    window_min: int | None = None,
) -> dict[str, np.ndarray]:
    """Causal FCIX 500-stock realized correlation and cross-sectional dispersion gauge."""
    cfg = load_settings().features.sp_complex
    win = cfg.fcix_window_min if window_min is None else window_min

    r = np.asarray(stock_returns, dtype=np.float64)
    if r.ndim != 2:
        raise ValueError(f"stock_returns must have shape (T, N); got {r.shape}")
    T, N = r.shape
    if weights is None:
        w = np.full(N, 1.0 / max(N, 1), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = np.maximum(w, 0.0)
        w = w / max(float(np.sum(w)), _EPS)

    idx_ret = r @ w
    fcix_corr = np.zeros(T, dtype=np.float64)
    fcix_disp = np.zeros(T, dtype=np.float64)

    for t in range(T):
        start = max(0, t - win + 1)
        seg_r = r[start : t + 1]
        seg_idx = idx_ret[start : t + 1]
        if len(seg_idx) < 2:
            continue
        idx_var = float(np.var(seg_idx, ddof=0))
        stock_vars = np.var(seg_r, axis=0, ddof=0)
        avg_stock_var = float(np.dot(w, stock_vars))
        if avg_stock_var > _EPS:
            fcix_corr[t] = float(np.clip(idx_var / avg_stock_var, 0.0, 1.0))
        fcix_disp[t] = math.sqrt(max(avg_stock_var - idx_var, 0.0))

    return {
        "fcix_corr": fcix_corr,
        "fcix_dispersion": fcix_disp,
    }


def compute_letf_rebalance_flow(
    index_cum_ret_from_open: np.ndarray,
    minutes_to_1550_moc: np.ndarray,
    *,
    leverage_pairs: Sequence[tuple[float, float]] | None = None,
) -> np.ndarray:
    """Leveraged ETF (LETF) end-of-day rebalancing flow predictor: ``sum A * L*(L-1) * r_t``.

    Scaled smoothly by causal proximity to the ``15:50 ET`` MOC cutoff so the rebalancing
    impulse intensifies entering the closing hour and zeroes out after the MOC window.
    """
    cfg = load_settings().features.sp_complex
    pairs = list(cfg.letf_leverage_pairs if leverage_pairs is None else leverage_pairs)

    cum_r = np.asarray(index_cum_ret_from_open, dtype=np.float64)
    mins_moc = np.asarray(minutes_to_1550_moc, dtype=np.float64)
    if len(cum_r) != len(mins_moc):
        raise ValueError("index_cum_ret_from_open and minutes_to_1550_moc must match in length")

    # Aggregate Cheng-Madhavan convexity coefficient: sum A * L * (L - 1)
    # Note: both L=+3 (+6) and L=-3 (+12) have positive L*(L-1), reinforcing the day's trend.
    coeff = sum(float(aum) * float(lev) * (float(lev) - 1.0) for lev, aum in pairs)

    proximity = np.where(
        mins_moc >= 0.0,
        np.exp(-mins_moc / 30.0),
        np.exp(mins_moc / 5.0),
    )
    return (coeff * cum_r * proximity).astype(np.float64)


def compute_abdi_ranaldo_edge_spread(
    open_px: np.ndarray,
    high_px: np.ndarray,
    low_px: np.ndarray,
    close_px: np.ndarray,
    *,
    window: int = 20,
) -> np.ndarray:
    """Strictly causal Abdi-Ranaldo (2017) EDGE close-high-low effective spread estimator.

    Uses strictly causal lag pairs ``(k, k + 1)`` with ``k + 1 <= t``:
    ``s_t^2 = 4 * mean_{k in [t-window..t-1]} ((c_k - eta_k) * (c_k - eta_{k+1}))``
    where ``eta_k = 0.5 * (log H_k + log L_k)`` and ``c_k = log C_k``.
    """
    _ = open_px  # kept in signature for OHLC compatibility
    h = np.maximum(np.asarray(high_px, dtype=np.float64), _EPS)
    low = np.maximum(np.asarray(low_px, dtype=np.float64), _EPS)
    c = np.maximum(np.asarray(close_px, dtype=np.float64), _EPS)
    n = len(c)
    out = np.zeros(n, dtype=np.float64)
    if n < 2:
        return out

    log_c = np.log(c)
    eta = 0.5 * (np.log(h) + np.log(low))
    # Causal pair product aligned at index t = k + 1 (uses bar t-1 close/midrange & bar t midrange)
    pair_prod = np.zeros(n, dtype=np.float64)
    pair_prod[1:] = 4.0 * (log_c[:-1] - eta[:-1]) * (log_c[:-1] - eta[1:])

    for t in range(1, n):
        start = max(1, t - window + 1)
        mean_sq = float(np.mean(pair_prod[start : t + 1]))
        out[t] = math.sqrt(max(mean_sq, 0.0))
    return out


def compute_countdown_clocks(
    timestamps_utc: Sequence[datetime],
    *,
    calendar: IntradaySessionCalendar | None = None,
    macro_release_times_et: Sequence[str] | None = None,
) -> dict[str, np.ndarray]:
    """Deterministic session countdown clocks in minutes: macro, 15:50 MOC, and 15:55 flat."""
    cfg = load_settings().features.sp_complex
    cal = calendar or IntradaySessionCalendar()
    macro_strs = (
        list(cfg.macro_release_times_et)
        if macro_release_times_et is None
        else list(macro_release_times_et)
    )
    macro_times: list[time] = []
    for s in macro_strs:
        hh, mm = [int(x) for x in s.split(":")[:2]]
        macro_times.append(time(hh, mm))

    n = len(timestamps_utc)
    to_macro = np.zeros(n, dtype=np.float64)
    to_moc = np.zeros(n, dtype=np.float64)
    to_flat = np.zeros(n, dtype=np.float64)

    for i, ts in enumerate(timestamps_utc):
        if ts.tzinfo is None:
            raise ValueError(f"timestamps_utc[{i}] must be timezone-aware UTC")
        t_utc = ts.astimezone(UTC)
        t_et = t_utc.astimezone(ET)
        d = t_et.date()

        # Next upcoming scheduled macro release on date d
        upcoming: list[float] = []
        for mt in macro_times:
            rel_utc = datetime.combine(d, mt, tzinfo=ET).astimezone(UTC)
            diff_m = (rel_utc - t_utc).total_seconds() / 60.0
            if diff_m >= 0.0:
                upcoming.append(diff_m)
        to_macro[i] = min(upcoming) if upcoming else 0.0

        if cal.is_session(d):
            moc_utc = cal.moc_cutoff_utc(d)
            flat_utc = cal.flat_by_utc(d)
            to_moc[i] = (moc_utc - t_utc).total_seconds() / 60.0
            to_flat[i] = max(0.0, (flat_utc - t_utc).total_seconds() / 60.0)
        else:
            to_moc[i] = 0.0
            to_flat[i] = 0.0

    return {
        "minutes_to_macro": to_macro,
        "minutes_to_1550_moc": to_moc,
        "minutes_to_1555_flat": to_flat,
    }
