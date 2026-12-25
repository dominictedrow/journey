"""Strictly causal geometry & entropy features: FDispEn, rSig Lévy Area, HY, Bures-Wasserstein."""

from __future__ import annotations

import math

import numpy as np
from scipy.special import ndtr

from dt.common.config import load_settings

_EPS = 1e-12


def causal_fdispen(
    series: np.ndarray,
    *,
    window: int | None = None,
    classes: int | None = None,
    emb_dim: int | None = None,
) -> np.ndarray:
    """Strictly causal Fluctuation Dispersion Entropy (FDispEn) normalized to ``[0, 1]``.

    At bar ``t``, uses ONLY ``series[max(0, t - window + 1) : t + 1]``.
    """
    cfg = load_settings().features.geometry_entropy
    win = cfg.fdispen_window if window is None else window
    c = cfg.fdispen_classes if classes is None else classes
    m = cfg.fdispen_emb_dim if emb_dim is None else emb_dim

    x = np.asarray(series, dtype=np.float64)
    n = len(x)
    out = np.zeros(n, dtype=np.float64)
    if n == 0:
        return out

    if m < 2:
        max_patterns = c
    else:
        max_patterns = (2 * c - 1) ** (m - 1)
    denom = math.log(max(max_patterns, 2))

    for t in range(n):
        start = max(0, t - win + 1)
        seg = x[start : t + 1]
        if len(seg) < max(m + 1, 3):
            out[t] = 0.0
            continue

        mu = float(np.mean(seg))
        sd = float(np.std(seg))
        if sd < _EPS:
            out[t] = 0.0
            continue

        # Map to discrete classes 1..c via normal CDF
        u = ndtr((seg - mu) / sd)
        z = np.clip(np.floor(c * u + 0.5).astype(np.int64), 1, c)

        if m == 1:
            _, counts = np.unique(z, return_counts=True)
        else:
            # Build (len(seg) - m + 1, m - 1) fluctuation patterns
            n_pat = len(z) - m + 1
            diffs = np.diff(z)  # range -(c-1)..+(c-1)
            shifted = diffs + (c - 1)  # range 0..(2c-2)
            base = 2 * c - 1
            codes = np.zeros(n_pat, dtype=np.int64)
            for k in range(m - 1):
                codes = codes * base + shifted[k : k + n_pat]
            _, counts = np.unique(codes, return_counts=True)

        probs = counts.astype(np.float64) / float(np.sum(counts))
        ent = -float(np.sum(probs * np.log(np.maximum(probs, _EPS))))
        out[t] = float(np.clip(ent / denom, 0.0, 1.0))

    return out


def causal_levy_area_rsig(
    increments: np.ndarray,
    *,
    window: int | None = None,
) -> np.ndarray:
    """Strictly causal Depth-2 Log-Signature Lévy Area tensor across ``C`` channels.

    Input ``increments`` has shape ``(T, C)`` (e.g., ``C = 4`` for ``ES, SPY, ZN, VIX1D``).
    For each bar ``t`` and every pair ``i < j``, computes the antisymmetric Lévy area over
    the trailing causal window ``[max(0, t - window + 1) : t + 1]``:

        ``A_ij(t) = 0.5 * sum_s ((X_i(s-1) - X_i(t0)) * dX_j(s) - (X_j(s-1) - X_j(t0)) * dX_i(s))``

    Returns array of shape ``(T, C * (C - 1) // 2)``.
    """
    cfg = load_settings().features.geometry_entropy
    win = cfg.rsig_window if window is None else window

    dx = np.asarray(increments, dtype=np.float64)
    if dx.ndim != 2:
        raise ValueError(f"increments must have shape (T, C); got {dx.shape}")
    T, C = dx.shape
    n_pairs = C * (C - 1) // 2
    out = np.zeros((T, n_pairs), dtype=np.float64)
    if T == 0 or n_pairs == 0:
        return out

    pairs = [(i, j) for i in range(C) for j in range(i + 1, C)]

    for t in range(T):
        start = max(0, t - win + 1)
        seg = dx[start : t + 1]  # (W, C)
        w_len = len(seg)
        if w_len < 2:
            continue
        # Cumulative path starting at 0 before the window's first increment
        path_prev = np.vstack([np.zeros((1, C), dtype=np.float64), np.cumsum(seg[:-1], axis=0)])
        # S_{ij} = sum_s X_i(s-1) * dX_j(s) = path_prev.T @ seg
        iter_int = path_prev.T @ seg
        levy = 0.5 * (iter_int - iter_int.T)
        for p_idx, (i, j) in enumerate(pairs):
            out[t, p_idx] = levy[i, j]

    return out


def hayashi_yoshida_cov(
    ts_a: np.ndarray,
    val_a: np.ndarray,
    ts_b: np.ndarray,
    val_b: np.ndarray,
    *,
    as_of_sec: float | None = None,
    window_sec: float | None = None,
) -> tuple[float, float]:
    """O(N + M) causal Hayashi-Yoshida asynchronous covariance and correlation estimator.

    Filters both series strictly to timestamps ``<= as_of_sec`` (and ``>= as_of_sec - window_sec``
    when provided) before summing overlapping increment products:
    ``sum_{i, j} dX_i * dY_j * 1((t_{i-1}, t_i] cap (s_{j-1}, s_j] != empty)``.
    """
    ta = np.asarray(ts_a, dtype=np.float64)
    xa = np.asarray(val_a, dtype=np.float64)
    tb = np.asarray(ts_b, dtype=np.float64)
    xb = np.asarray(val_b, dtype=np.float64)

    if as_of_sec is not None:
        ma = ta <= as_of_sec
        mb = tb <= as_of_sec
        if window_sec is not None:
            lo = as_of_sec - window_sec
            ma = ma & (ta >= lo)
            mb = mb & (tb >= lo)
        ta, xa = ta[ma], xa[ma]
        tb, xb = tb[mb], xb[mb]

    if len(ta) < 2 or len(tb) < 2:
        return 0.0, 0.0

    # Ensure ascending order
    ia = np.argsort(ta, kind="mergesort")
    ib = np.argsort(tb, kind="mergesort")
    ta, xa = ta[ia], xa[ia]
    tb, xb = tb[ib], xb[ib]

    da = np.diff(xa)
    db = np.diff(xb)
    a_start, a_end = ta[:-1], ta[1:]
    b_start, b_end = tb[:-1], tb[1:]

    # Two-pointer exact interval overlap sweep: (a_start[i], a_end[i]] overlaps
    # (b_start[j], b_end[j]] iff max(a_start[i], b_start[j]) < min(a_end[i], b_end[j])
    cov = 0.0
    j_lo = 0
    m_b = len(db)
    for i in range(len(da)):
        s_a = a_start[i]
        e_a = a_end[i]
        if e_a <= s_a:
            continue
        while j_lo < m_b and b_end[j_lo] <= s_a:
            j_lo += 1
        j = j_lo
        while j < m_b and b_start[j] < e_a:
            if b_end[j] > s_a and b_end[j] > b_start[j]:
                cov += da[i] * db[j]
            j += 1

    var_a = float(np.dot(da, da))
    var_b = float(np.dot(db, db))
    denom = math.sqrt(max(var_a * var_b, _EPS))
    corr = float(np.clip(cov / denom, -1.0, 1.0)) if denom > 1e-11 else 0.0
    return float(cov), corr


def causal_hayashi_yoshida_series(
    eval_ts_sec: np.ndarray,
    ts_a: np.ndarray,
    val_a: np.ndarray,
    ts_b: np.ndarray,
    val_b: np.ndarray,
    *,
    window_sec: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate causal HY covariance and correlation at each timestamp in ``eval_ts_sec``."""
    cfg = load_settings().features.geometry_entropy
    win_s = float(cfg.hy_window * 60.0) if window_sec is None else float(window_sec)
    grid = np.asarray(eval_ts_sec, dtype=np.float64)
    covs = np.zeros(len(grid), dtype=np.float64)
    corrs = np.zeros(len(grid), dtype=np.float64)
    for idx, t_s in enumerate(grid):
        c, r = hayashi_yoshida_cov(
            ts_a, val_a, ts_b, val_b, as_of_sec=float(t_s), window_sec=win_s
        )
        covs[idx] = c
        corrs[idx] = r
    return covs, corrs


def _spd_sqrt(mat: np.ndarray, ridge: float) -> np.ndarray:
    sym = 0.5 * (mat + mat.T) + ridge * np.eye(mat.shape[0], dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, ridge)
    return (eigvecs * np.sqrt(eigvals)) @ eigvecs.T


def bures_wasserstein_distance(
    mat_a: np.ndarray,
    mat_b: np.ndarray,
    *,
    ridge: float | None = None,
) -> float:
    """Regularized Bures-Wasserstein distance between two SPD covariance/correlation matrices."""
    r = load_settings().features.geometry_entropy.bures_ridge if ridge is None else ridge
    n = mat_a.shape[0]
    a = 0.5 * (mat_a + mat_a.T) + r * np.eye(n, dtype=np.float64)
    b = 0.5 * (mat_b + mat_b.T) + r * np.eye(n, dtype=np.float64)

    a_sqrt = _spd_sqrt(a, 0.0)
    mid = a_sqrt @ b @ a_sqrt
    mid = 0.5 * (mid + mid.T)
    eig_mid = np.maximum(np.linalg.eigvalsh(mid), 0.0)
    dist_sq = float(np.trace(a) + np.trace(b) - 2.0 * np.sum(np.sqrt(eig_mid)))
    return math.sqrt(max(dist_sq, 0.0))


def absorption_ratio(
    mat: np.ndarray,
    *,
    top_k: int = 2,
    ridge: float | None = None,
) -> float:
    """Kritzman Absorption Ratio: variance share explained by top-``k`` eigenmodes."""
    r = load_settings().features.geometry_entropy.bures_ridge if ridge is None else ridge
    n = mat.shape[0]
    sym = 0.5 * (mat + mat.T) + r * np.eye(n, dtype=np.float64)
    eigvals = np.sort(np.maximum(np.linalg.eigvalsh(sym), 0.0))[::-1]
    total = float(np.sum(eigvals))
    if total <= _EPS:
        return 0.0
    k = min(top_k, n)
    return float(np.sum(eigvals[:k]) / total)


def _causal_corr_matrix(seg: np.ndarray, ridge: float) -> np.ndarray:
    """Compute ridge-regularized correlation matrix from trailing return slice ``(W, S)``."""
    n_sec = seg.shape[1]
    if len(seg) < 3:
        return np.eye(n_sec, dtype=np.float64)
    centered = seg - np.mean(seg, axis=0, keepdims=True)
    stds = np.std(centered, axis=0, keepdims=True)
    safe_stds = np.where(stds > 1e-10, stds, 1.0)
    z = centered / safe_stds
    corr = (z.T @ z) / float(len(seg))
    # Force constant columns to zero off-diagonal, 1 on diagonal
    const_mask = (stds.ravel() <= 1e-10)
    if np.any(const_mask):
        corr[const_mask, :] = 0.0
        corr[:, const_mask] = 0.0
        np.fill_diagonal(corr, 1.0)
    corr = 0.5 * (corr + corr.T)
    corr = (1.0 - ridge) * corr + ridge * np.eye(n_sec, dtype=np.float64)
    return corr


def causal_bures_manifold_features(
    sector_returns: np.ndarray,
    *,
    window: int | None = None,
    ridge: float | None = None,
    top_k: int = 2,
) -> dict[str, np.ndarray]:
    """Compute strictly causal 11-sector Bures-Wasserstein manifold velocity & Absorption Ratio."""
    cfg = load_settings().features.geometry_entropy
    win = cfg.bures_window if window is None else window
    r = cfg.bures_ridge if ridge is None else ridge

    x = np.asarray(sector_returns, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"sector_returns must have shape (T, S); got {x.shape}")
    T, _ = x.shape

    vel = np.zeros(T, dtype=np.float64)
    ar = np.zeros(T, dtype=np.float64)
    top1 = np.zeros(T, dtype=np.float64)

    prev_corr: np.ndarray | None = None
    for t in range(T):
        start = max(0, t - win + 1)
        corr_t = _causal_corr_matrix(x[start : t + 1], ridge=r)
        ar[t] = absorption_ratio(corr_t, top_k=top_k, ridge=0.0)
        top1[t] = absorption_ratio(corr_t, top_k=1, ridge=0.0)
        if prev_corr is not None:
            vel[t] = bures_wasserstein_distance(prev_corr, corr_t, ridge=r)
        prev_corr = corr_t

    return {
        "bures_velocity": vel,
        "absorption_ratio": ar,
        "top_eig_share": top1,
    }
