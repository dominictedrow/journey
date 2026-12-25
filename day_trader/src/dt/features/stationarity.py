"""Strictly causal stationarity transforms: T-FFD, Bipower Diurnal U-Shape, and db4 MODWT.

Zero lookahead guarantee: every output at index ``t`` (or session ``s``) depends exclusively
on inputs at indices ``<= t`` (and strictly prior sessions ``< s`` for diurnal profiles).
Pure NumPy/SciPy/PyTorch implementation (no external ``pywt`` dependency required).
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from dt.common.config import load_settings

# Exact Daubechies-4 (db4) orthonormal scaling filter h[0..7] (sum=sqrt(2), L2=1)
DB4_SCALING_FILTER: np.ndarray = np.array(
    [
        0.23037781330885523,
        0.7148465705525415,
        0.6308807679295904,
        -0.02798376941698385,
        -0.18703481171888114,
        0.030841381835986965,
        0.032883011666982945,
        -0.010597401784997278,
    ],
    dtype=np.float64,
)

# Exact Daubechies-4 QMF wavelet filter g[l] = (-1)^l * h[7 - l] (sum=0, L2=1)
DB4_WAVELET_FILTER: np.ndarray = np.array(
    [((-1.0) ** i) * DB4_SCALING_FILTER[7 - i] for i in range(8)],
    dtype=np.float64,
)

_EPS = 1e-12


def tffd_weights(
    d: float,
    *,
    thresh: float | None = None,
    max_lags: int | None = None,
) -> np.ndarray:
    """Compute truncated fixed-width fractional differentiation weights ``w[0..K-1]``."""
    cfg = load_settings().features.stationarity
    w_thresh = cfg.tffd_weight_thresh if thresh is None else thresh
    w_max = cfg.tffd_max_lags if max_lags is None else max_lags

    weights = [1.0]
    for k in range(1, w_max):
        w_next = -weights[-1] * (d - k + 1.0) / float(k)
        if abs(w_next) < w_thresh:
            break
        weights.append(w_next)
    return np.asarray(weights, dtype=np.float64)


def apply_tffd_causal(
    series: np.ndarray,
    d: float,
    *,
    thresh: float | None = None,
    max_lags: int | None = None,
) -> np.ndarray:
    """Apply strictly causal Truncated Fixed-Width Fractional Differentiation (T-FFD).

    At every index ``t``, ``out[t] = sum_{k=0}^{min(t, K-1)} w[k] * series[t - k]``
    using only ``series[0..t]``.
    """
    x = np.asarray(series, dtype=np.float64)
    n = len(x)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    w = tffd_weights(d, thresh=thresh, max_lags=max_lags)
    # Full discrete causal convolution, truncated to length n (left-aligned)
    conv = np.convolve(x, w, mode="full")[:n]
    return conv.astype(np.float64)


def adf_test_stat_and_pval(series: np.ndarray, max_lag: int = 1) -> tuple[float, float]:
    """Pure NumPy Augmented Dickey-Fuller test (constant drift) returning ``(t_stat, p_val)``."""
    y = np.asarray(series, dtype=np.float64)
    y = y[np.isfinite(y)]
    n = len(y)
    if n < max_lag + 8:
        return 0.0, 1.0

    dy = np.diff(y)
    y_lag = y[:-1]
    start = max_lag
    dep = dy[start:]
    m = len(dep)
    if m < 5:
        return 0.0, 1.0

    cols = [np.ones(m, dtype=np.float64), y_lag[start:]]
    for lag in range(1, max_lag + 1):
        cols.append(dy[start - lag : len(dy) - lag])
    X = np.column_stack(cols)

    xtx = X.T @ X + 1e-12 * np.eye(X.shape[1])
    beta = np.linalg.solve(xtx, X.T @ dep)
    resid = dep - X @ beta
    dof = max(m - X.shape[1], 1)
    s2 = float(np.dot(resid, resid)) / float(dof)
    cov = s2 * np.linalg.inv(xtx)
    se_gamma = math.sqrt(max(float(cov[1, 1]), _EPS))
    t_stat = float(beta[1]) / se_gamma

    # Piecewise smooth MacKinnon (1994) p-value interpolation for constant-only ADF
    # Critical points: (t_stat, p_val)
    knots_t = np.array([-4.5, -3.43, -2.86, -2.57, -1.94, -1.25, 0.0, 2.0], dtype=np.float64)
    knots_p = np.array([0.0005, 0.01, 0.05, 0.10, 0.30, 0.65, 0.95, 0.999], dtype=np.float64)
    pval = float(np.interp(t_stat, knots_t, knots_p))
    return t_stat, pval


def select_min_d_expanding(
    series: np.ndarray,
    *,
    d_grid: list[float] | None = None,
    adf_pval: float | None = None,
    thresh: float | None = None,
    max_lags: int | None = None,
    min_samples: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Expanding-only causal minimum-``d`` T-FFD selection.

    At each bar ``t``, selects the smallest ``d`` in ``d_grid`` passing the ADF p-value
    threshold on the strictly causal prefix ``series[:t+1]``. Pre-computes each candidate
    causal T-FFD series once (each entry ``cand[i, t]`` only depends on ``series[:t+1]``),
    then chooses ``d_t`` strictly from prefix ``cand[i, :t+1]``.
    """
    cfg = load_settings().features.stationarity
    grid = list(cfg.tffd_d_grid if d_grid is None else d_grid)
    p_thresh = cfg.tffd_adf_pval if adf_pval is None else adf_pval

    x = np.asarray(series, dtype=np.float64)
    n = len(x)
    if n == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    cands = [apply_tffd_causal(x, d, thresh=thresh, max_lags=max_lags) for d in grid]
    out_val = np.zeros(n, dtype=np.float64)
    chosen_d = np.full(n, grid[-1], dtype=np.float64)

    for t in range(n):
        if t + 1 < min_samples:
            chosen_idx = len(grid) - 1
        else:
            chosen_idx = len(grid) - 1
            for i in range(len(grid)):
                _, pval = adf_test_stat_and_pval(cands[i][: t + 1], max_lag=1)
                if pval <= p_thresh:
                    chosen_idx = i
                    break
        chosen_d[t] = grid[chosen_idx]
        out_val[t] = cands[chosen_idx][t]

    return out_val, chosen_d


def diurnal_bipower_normalize(
    returns_2d: np.ndarray,
    *,
    sessions_window: int | None = None,
    clip_sigma: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Jump-truncated Bipower Variation diurnal U-shape normalizer over ``(S, slots)``.

    Strict causality:
    - For session ``s`` and minute slot ``m``, the diurnal scale ``scale[s, m]`` is
      computed ONLY from trailing prior sessions ``[max(0, s - sessions_window) : s]``
      (NEVER from same-day session ``s`` and NEVER from future sessions ``> s``).
    - For session ``0`` (cold start), falls back to strictly causal intra-session
      trailing volatility from slots ``< m`` (or ``1.0`` at slot 0).
    """
    cfg = load_settings().features.stationarity
    win = cfg.diurnal_sessions if sessions_window is None else sessions_window
    c_sig = cfg.diurnal_bipower_clip_sigma if clip_sigma is None else clip_sigma

    r = np.asarray(returns_2d, dtype=np.float64)
    if r.ndim != 2:
        raise ValueError(f"returns_2d must have shape (n_sessions, n_slots); got {r.shape}")
    n_sess, n_slots = r.shape
    scale = np.ones((n_sess, n_slots), dtype=np.float64)
    normed = np.zeros((n_sess, n_slots), dtype=np.float64)

    # Precompute strictly per-session causal bipower local vol proxy:
    # bv[s, m] = sqrt((pi/2) * |r[s, m]| * |r[s, m-1]|) using only slots <= m within session s
    bv_raw = np.zeros((n_sess, n_slots), dtype=np.float64)
    half_pi = math.pi / 2.0
    for s in range(n_sess):
        abs_r = np.abs(r[s])
        bv_raw[s, 0] = max(abs_r[0], 1e-6)
        if n_slots > 1:
            bv_raw[s, 1:] = np.sqrt(np.maximum(half_pi * abs_r[1:] * abs_r[:-1], 1e-12))

    for s in range(n_sess):
        if s == 0:
            # Cold-start causal fallback using slots strictly before m on day 0
            for m in range(n_slots):
                if m == 0:
                    sc = 1.0
                else:
                    sc = float(np.sqrt(np.mean(r[0, :m] ** 2)))
                    sc = sc if sc > 1e-6 else 1.0
                scale[0, m] = sc
                normed[0, m] = r[0, m] / sc
        else:
            start_s = max(0, s - win)
            hist_bv = bv_raw[start_s:s]  # strictly prior sessions < s
            # Robust median-based jump truncation strictly inside hist_bv
            med = np.median(hist_bv, axis=0)
            mad = np.median(np.abs(hist_bv - med[None, :]), axis=0) * 1.4826
            upper = med + c_sig * np.maximum(mad, med * 0.25 + 1e-6)
            clipped_bv = np.minimum(hist_bv, upper[None, :])
            sc_vec = np.mean(clipped_bv, axis=0)
            sc_vec = np.where(sc_vec > 1e-6, sc_vec, 1.0)
            scale[s] = sc_vec
            normed[s] = r[s] / sc_vec

    return normed, scale


def causal_modwt_db4(
    series: np.ndarray,
    *,
    levels: int | None = None,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Strictly causal left-padded one-sided Daubechies-4 (db4) MODWT decomposition.

    Uses exact db4 scaling/wavelet filter taps divided by ``sqrt(2)`` and à trous dilation
    ``2^(j-1)`` with edge-replicate LEFT padding only (zero right-padding, zero circular
    wraparound from future bars).

    Returns ``(details, approx)`` where ``details`` is a list of ``levels`` arrays of shape
    ``(T,)`` and ``approx`` has shape ``(T,)``.
    """
    cfg = load_settings().features.stationarity
    n_levels = cfg.modwt_levels if levels is None else levels
    x = np.asarray(series, dtype=np.float64)
    n = len(x)
    if n == 0:
        empty_d = [np.zeros(0, dtype=np.float64) for _ in range(n_levels)]
        return empty_d, np.zeros(0, dtype=np.float64)

    h_tilde = DB4_SCALING_FILTER / math.sqrt(2.0)
    g_tilde = DB4_WAVELET_FILTER / math.sqrt(2.0)
    L = len(h_tilde)

    v_curr = x.copy()
    details: list[np.ndarray] = []

    for j in range(1, n_levels + 1):
        step = 1 << (j - 1)
        pad_left = (L - 1) * step
        # Edge-replicate strictly on the LEFT so index t only sees indices <= t
        padded = np.pad(v_curr, (pad_left, 0), mode="edge")
        w_next = np.zeros(n, dtype=np.float64)
        v_next = np.zeros(n, dtype=np.float64)
        for k in range(L):
            start = pad_left - k * step
            shifted = padded[start : start + n]
            w_next += g_tilde[k] * shifted
            v_next += h_tilde[k] * shifted
        details.append(w_next)
        v_curr = v_next

    return details, v_curr


def causal_modwt_db4_torch(
    x: torch.Tensor,
    *,
    levels: int | None = None,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Device-agnostic PyTorch left-padded causal ``db4`` MODWT using ``conv1d``.

    Accepts ``x`` of shape ``(B, C, T)`` or ``(B, T)`` and returns ``(details, approx)``
    matching ``x``'s shape, device, and dtype.
    """
    cfg = load_settings().features.stationarity
    n_levels = cfg.modwt_levels if levels is None else levels

    squeeze_c = False
    if x.ndim == 2:
        x_in = x.unsqueeze(1)
        squeeze_c = True
    elif x.ndim == 3:
        x_in = x
    else:
        raise ValueError(f"Expected 2D (B, T) or 3D (B, C, T) tensor; got {tuple(x.shape)}")

    _, c_dim, _ = x_in.shape
    # Reverse taps for cross-correlation conv1d so tap k multiplies x[t - k * dilation]
    h_rev = torch.tensor(
        (DB4_SCALING_FILTER / math.sqrt(2.0))[::-1].copy(),
        dtype=x_in.dtype,
        device=x_in.device,
    ).view(1, 1, -1).expand(c_dim, 1, -1).contiguous()
    g_rev = torch.tensor(
        (DB4_WAVELET_FILTER / math.sqrt(2.0))[::-1].copy(),
        dtype=x_in.dtype,
        device=x_in.device,
    ).view(1, 1, -1).expand(c_dim, 1, -1).contiguous()
    L = h_rev.shape[-1]

    v_curr = x_in
    details: list[torch.Tensor] = []
    for j in range(1, n_levels + 1):
        dilation = 1 << (j - 1)
        pad_left = (L - 1) * dilation
        padded = F.pad(v_curr, (pad_left, 0), mode="replicate")
        w_next = F.conv1d(padded, g_rev, dilation=dilation, groups=c_dim)
        v_next = F.conv1d(padded, h_rev, dilation=dilation, groups=c_dim)
        details.append(w_next.squeeze(1) if squeeze_c else w_next)
        v_curr = v_next

    approx = v_curr.squeeze(1) if squeeze_c else v_curr
    return details, approx
