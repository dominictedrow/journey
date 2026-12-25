"""Autocorrelated Deflated Sharpe Ratio (DSR) & Paleologo's Rademacher Anti-Serum (RAS)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats

EULER_MASCHERONI: float = 0.5772156649015329


@dataclass(frozen=True)
class DsrResult:
    """Autocorrelated, non-normal, multiple-testing-adjusted Deflated Sharpe Ratio result."""

    sharpe: float  # Per-bar Sharpe ratio
    annualized_sharpe: float
    benchmark_sharpe_sr0: float  # Expected max Sharpe under null across n_trials
    sharpe_std: float  # Autocorrelation + skew/kurtosis adjusted standard error of SR
    lag1_autocorr: float
    autocorr_inflation: float
    skewness: float
    excess_kurtosis: float
    dsr: float  # Probability in [0, 1]
    passes_confidence: bool


@dataclass(frozen=True)
class RasResult:
    """Paleologo's Rademacher Anti-Serum (RAS) multiple-testing haircut result."""

    empirical_rademacher: float
    haircut: float
    raw_sharpes: np.ndarray  # (M,) per-bar Sharpe ratios
    adjusted_sharpes: np.ndarray  # (M,) RAS-haircut Sharpe ratios
    passing_mask: np.ndarray  # (M,) bool where adjusted_sharpes > 0
    delta: float


def _sample_autocorr(x: np.ndarray, lag: int) -> float:
    n = x.size
    if lag <= 0 or lag >= n:
        return 0.0
    xc = x - x.mean()
    denom = float(np.dot(xc, xc))
    if denom <= 1e-18:
        return 0.0
    num = float(np.dot(xc[:-lag], xc[lag:]))
    return float(np.clip(num / denom, -0.95, 0.95))


def _expected_max_sharpe_null(n_trials: int, trials_sharpe_var: float) -> float:
    """Expected maximum Sharpe under the null across ``n_trials`` independent tests."""
    if n_trials <= 1 or trials_sharpe_var <= 0.0:
        return 0.0
    z1 = float(stats.norm.ppf(1.0 - 1.0 / float(n_trials)))
    z2 = float(stats.norm.ppf(1.0 - 1.0 / (float(n_trials) * math.e)))
    return math.sqrt(trials_sharpe_var) * ((1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2)


def autocorrelated_dsr(
    returns: np.ndarray,
    n_trials: int = 1,
    trials_sharpe_var: float | None = None,
    confidence: float = 0.95,
    max_ac_lags: int = 1,
    periods_per_year: float = 252.0 * 390.0,
) -> DsrResult:
    """Compute Deflated Sharpe Ratio accounting for skewness, excess kurtosis, lag-k autocorr & M.

    Positive lag-1 autocorrelation inflates the variance of the sample Sharpe ratio via the
    Lo (2002) / Bartlett autocorrelation multiplier ``(1 + rho_1) / (1 - rho_1)`` (or multi-lag
    Bartlett kernel when ``max_ac_lags > 1``), preventing over-optimistic significance on 1m bars.
    """
    r = np.asarray(returns, dtype=np.float64).reshape(-1)
    r = r[np.isfinite(r)]
    n = r.size
    if n < 5:
        raise ValueError(f"autocorrelated_dsr requires at least 5 finite observations, got {n}")

    mu = float(np.mean(r))
    sigma = float(np.std(r, ddof=1))
    if sigma <= 1e-15:
        return DsrResult(
            sharpe=0.0,
            annualized_sharpe=0.0,
            benchmark_sharpe_sr0=0.0,
            sharpe_std=float("inf"),
            lag1_autocorr=0.0,
            autocorr_inflation=1.0,
            skewness=0.0,
            excess_kurtosis=0.0,
            dsr=0.0,
            passes_confidence=False,
        )

    sr = mu / sigma
    ann_sr = sr * math.sqrt(periods_per_year)
    skew = float(stats.skew(r, bias=False))
    ex_kurt = float(stats.kurtosis(r, fisher=True, bias=False))

    rho1 = _sample_autocorr(r, 1)
    if max_ac_lags <= 1:
        # Exact AR(1) Lo (2002) long-run variance inflation factor
        ac_inflation = max(0.25, (1.0 + rho1) / max(1.0 - rho1, 0.05))
    else:
        bartlett = 1.0
        for k in range(1, min(max_ac_lags, n - 2) + 1):
            w = 1.0 - k / float(max_ac_lags + 1)
            bartlett += 2.0 * w * _sample_autocorr(r, k)
        ac_inflation = max(0.25, bartlett)

    # Bailey & Lopez de Prado (2014) non-normal Sharpe variance scaled by autocorrelation factor
    # Note: kurtosis_non_fisher - 1 = (excess_kurtosis + 3) - 1 = excess_kurtosis + 2
    non_normal_term = max(
        1e-6,
        1.0 - skew * sr + 0.25 * (ex_kurt + 2.0) * (sr**2),
    )
    sr_var = (ac_inflation / float(n - 1)) * non_normal_term
    sr_std = math.sqrt(max(sr_var, 1e-18))

    # Default null cross-trial variance under independent null trials is 1 / (n - 1) * ac_inflation
    v_trials = trials_sharpe_var if trials_sharpe_var is not None else (ac_inflation / float(n - 1))
    sr0 = _expected_max_sharpe_null(n_trials=n_trials, trials_sharpe_var=v_trials)

    z_stat = (sr - sr0) / sr_std
    dsr_val = float(stats.norm.cdf(z_stat))

    return DsrResult(
        sharpe=float(sr),
        annualized_sharpe=float(ann_sr),
        benchmark_sharpe_sr0=float(sr0),
        sharpe_std=float(sr_std),
        lag1_autocorr=float(rho1),
        autocorr_inflation=float(ac_inflation),
        skewness=float(skew),
        excess_kurtosis=float(ex_kurt),
        dsr=dsr_val,
        passes_confidence=(dsr_val >= confidence),
    )


def rademacher_anti_serum(
    returns_panel: np.ndarray,
    delta: float = 0.05,
    n_draws: int = 2000,
    seed: int = 42,
    clip_sigma: float = 5.0,
) -> RasResult:
    """Paleologo's Rademacher Anti-Serum (RAS) empirical complexity haircut for ``(T, M)`` panels.

    Standardizes each of the ``M`` strategy return streams by its sample standard deviation
    (producing unit-variance Sharpe-contribution streams), estimates the empirical Rademacher
    complexity ``R_hat_T`` via seeded Rademacher draws ``sigma in {-1, +1}^T``, and subtracts
    the concentration haircut ``2 * R_hat_T + sqrt(2 * ln(2 / delta) / T)``.
    """
    x = np.asarray(returns_panel, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2:
        raise ValueError(f"Expected 2D returns_panel (T, M), got shape {x.shape}")
    t_len, n_strats = x.shape
    if t_len < 5 or n_strats < 1:
        raise ValueError(f"Need T >= 5 and M >= 1, got shape {x.shape}")
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {delta}")

    stds = np.std(x, axis=0, ddof=1)
    safe_stds = np.where(stds > 1e-12, stds, 1.0)
    z = np.where(stds > 1e-12, x / safe_stds, 0.0)
    raw_sharpes = np.mean(z, axis=0)

    # Clip extreme standardized observations to keep empirical Rademacher bound finite/stable
    z_bounded = np.clip(z, -clip_sigma, clip_sigma)

    rng = np.random.default_rng(seed)
    # Draw Rademacher signs in chunks for bounded memory
    chunk = min(500, n_draws)
    sup_vals: list[np.ndarray] = []
    remaining = n_draws
    while remaining > 0:
        cur = min(chunk, remaining)
        signs = rng.choice(np.asarray([-1.0, 1.0]), size=(cur, t_len))
        # (cur, T) @ (T, M) -> (cur, M)
        proj = (signs @ z_bounded) / float(t_len)
        sup_vals.append(np.max(proj, axis=1))
        remaining -= cur

    rademacher = float(np.mean(np.concatenate(sup_vals)))
    # Paleologo RAS concentration term for confidence 1 - delta
    conc_term = math.sqrt(2.0 * math.log(2.0 / delta) / float(t_len))
    haircut = max(0.0, 2.0 * rademacher + conc_term)
    adjusted = raw_sharpes - haircut

    return RasResult(
        empirical_rademacher=rademacher,
        haircut=haircut,
        raw_sharpes=raw_sharpes,
        adjusted_sharpes=adjusted,
        passing_mask=(adjusted > 0.0),
        delta=delta,
    )
