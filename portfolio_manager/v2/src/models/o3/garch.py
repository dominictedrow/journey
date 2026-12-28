"""Causal GARCH(1,1) + empirical overnight jump baseline and path metrics for Model O3.

Uses ``arch`` (arch 9.0.0, NCSA license) to fit a strictly causal GARCH(1,1) volatility model
with Student-t innovations (fallback to Normal/constant-vol on short or degenerate histories).
For equities, historical overnight gaps are resampled at every session boundary (k % 13 == 0).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from arch import arch_model
from scipy.stats import kurtosis, wasserstein_distance

from contracts.schemas import SCORES_COLUMNS, coerce_utc_timestamps
from contracts.validators import _to_utc_ts, validate_scores
from src.models.o3.dataset import (
    build_overnight_mask,
    horizon_steps_for_type,
    infer_asset_type,
    load_o3_config,
)


@dataclass(frozen=True)
class GARCHFitParams:
    """Serializable parameters from a causal GARCH(1,1) fit."""

    mu: float
    omega: float
    alpha: float
    beta: float
    nu: float | None
    last_variance: float
    dist: str
    used_arch_mle: bool
    n_obs: int
    n_jumps: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def fit_causal_garch11(
    step_returns: np.ndarray,
    *,
    p: int = 1,
    q: int = 1,
    dist: str = "t",
    return_scale: float = 100.0,
    min_obs: int = 30,
    max_persistence: float = 0.995,
    min_nu: float = 2.5,
    max_nu: float = 50.0,
    fallback_step_vol: float = 0.005,
    n_jumps: int = 0,
) -> GARCHFitParams:
    """Fit causal GARCH(1,1) in percentage units via arch 9.0.0 with safe numerical fallbacks."""
    raw = np.asarray(step_returns, dtype=np.float64)
    clean = raw[np.isfinite(raw)]
    n_obs = int(clean.size)

    if n_obs < max(min_obs, 10) or float(np.std(clean, ddof=0)) < 1e-8:
        emp_var = float(np.var(clean, ddof=0)) if n_obs >= 2 else float(fallback_step_vol ** 2)
        emp_var = max(emp_var, 1e-10)
        emp_mu = float(np.mean(clean)) if n_obs >= 1 else 0.0
        return GARCHFitParams(
            mu=emp_mu,
            omega=emp_var * 0.05,
            alpha=0.05,
            beta=0.90,
            nu=None,
            last_variance=emp_var,
            dist="normal",
            used_arch_mle=False,
            n_obs=n_obs,
            n_jumps=n_jumps,
        )

    scaled = clean * float(return_scale)
    try_dists = (dist, "normal") if str(dist).lower() != "normal" else ("normal",)
    for cur_dist in try_dists:
        try:
            am = arch_model(scaled, mean="Constant", vol="GARCH", p=p, q=q, dist=cur_dist, rescale=False)
            res = am.fit(disp="off", show_warning=False)
            params = res.params
            mu_s = float(params.get("mu", 0.0))
            omega_s = float(params.get("omega", np.var(scaled) * 0.05))
            alpha = float(params.get("alpha[1]", 0.05))
            beta = float(params.get("beta[1]", 0.90))
            nu_raw = params.get("nu")
            nu = float(np.clip(float(nu_raw), min_nu, max_nu)) if (nu_raw is not None and math.isfinite(float(nu_raw))) else None

            if not (math.isfinite(mu_s) and math.isfinite(omega_s) and math.isfinite(alpha) and math.isfinite(beta)):
                continue

            alpha = max(0.0, alpha)
            beta = max(0.0, beta)
            pers = alpha + beta
            if pers > max_persistence:
                scale_p = max_persistence / pers
                alpha *= scale_p
                beta *= scale_p
            inv_s = 1.0 / float(return_scale)
            inv_s2 = inv_s * inv_s
            omega = max(omega_s * inv_s2, 1e-12)
            mu = mu_s * inv_s

            cond_vol = np.asarray(res.conditional_volatility, dtype=np.float64)
            last_v = float((cond_vol[-1] * inv_s) ** 2) if (cond_vol.size > 0 and math.isfinite(cond_vol[-1])) else float(np.var(clean))
            last_v = max(last_v, 1e-10)
            return GARCHFitParams(
                mu=mu,
                omega=omega,
                alpha=alpha,
                beta=beta,
                nu=nu if cur_dist != "normal" else None,
                last_variance=last_v,
                dist=cur_dist,
                used_arch_mle=True,
                n_obs=n_obs,
                n_jumps=n_jumps,
            )
        except Exception:
            continue

    emp_var = max(float(np.var(clean, ddof=0)), 1e-10)
    return GARCHFitParams(
        mu=float(np.mean(clean)),
        omega=emp_var * 0.05,
        alpha=0.05,
        beta=0.90,
        nu=None,
        last_variance=emp_var,
        dist="normal",
        used_arch_mle=False,
        n_obs=n_obs,
        n_jumps=n_jumps,
    )


def simulate_garch_paths(
    params: GARCHFitParams,
    *,
    anchor_price: float,
    horizon_steps: int,
    n_paths: int = 100,
    asset_type: str = "equity",
    overnight_jumps: np.ndarray | None = None,
    bars_per_session: int = 13,
    min_jumps_for_resample: int = 5,
    max_abs_step_log_return: float = 0.35,
    seed: int = 42,
) -> np.ndarray:
    """Simulate [n_paths, horizon_steps] price paths using GARCH(1,1) recursion + overnight jumps."""
    if not math.isfinite(anchor_price) or anchor_price <= 0.0:
        anchor_price = 1.0
    rng = np.random.default_rng(int(seed))
    ov_mask = build_overnight_mask(horizon_steps, asset_type, bars_per_session=bars_per_session)

    # Draw standardized unit-variance innovations z [n_paths, horizon_steps]
    if params.dist != "normal" and params.nu is not None and params.nu > 2.05:
        nu = float(params.nu)
        z = rng.standard_t(df=nu, size=(n_paths, horizon_steps)) * math.sqrt((nu - 2.0) / nu)
    else:
        z = rng.standard_normal(size=(n_paths, horizon_steps))
    z = np.clip(z, -8.0, 8.0)

    # Clean empirical overnight jump pool for equities
    if overnight_jumps is not None:
        clean_jumps = np.asarray(overnight_jumps, dtype=np.float64)
        clean_jumps = clean_jumps[np.isfinite(clean_jumps)]
    else:
        clean_jumps = np.empty((0,), dtype=np.float64)

    # GARCH(1,1) conditional variance recursion across horizon_steps
    h_t = np.full((n_paths,), max(params.last_variance, 1e-10), dtype=np.float64)
    step_rets = np.zeros((n_paths, horizon_steps), dtype=np.float64)
    max_var = max((max_abs_step_log_return / 2.0) ** 2, 1e-4)

    for k in range(horizon_steps):
        if asset_type != "crypto" and ov_mask[k] > 0.5:
            # Explicit overnight jump at equity session boundary
            if clean_jumps.size >= min_jumps_for_resample:
                jump = rng.choice(clean_jumps, size=n_paths, replace=True)
            else:
                jump_std = math.sqrt(max(h_t.mean(), 1e-10)) * 2.5
                jump = rng.normal(0.0, jump_std, size=n_paths)
            r_k = np.clip(jump, -max_abs_step_log_return, max_abs_step_log_return)
            step_rets[:, k] = r_k
            # Keep variance state updated gently after jump (capped to prevent runaway explosions)
            eps_j = r_k - params.mu
            h_t = np.clip(params.omega + 0.5 * params.alpha * (eps_j ** 2) + params.beta * h_t, 1e-10, max_var)
        else:
            sigma_k = np.sqrt(np.clip(h_t, 1e-10, max_var))
            eps_k = sigma_k * z[:, k]
            r_k = np.clip(params.mu + eps_k, -max_abs_step_log_return, max_abs_step_log_return)
            step_rets[:, k] = r_k
            h_t = np.clip(params.omega + params.alpha * (eps_k ** 2) + params.beta * h_t, 1e-10, max_var)

    cum_log_ret = np.clip(np.cumsum(step_rets, axis=-1), -10.0, 10.0)
    paths = (float(anchor_price) * np.exp(cum_log_ret)).astype(np.float64)
    if not np.all(np.isfinite(paths)) or np.any(paths <= 0.0):
        raise RuntimeError("GARCH baseline produced non-finite or non-positive price paths.")
    return paths


class GARCHJumpBaseline:
    """Causal GARCH(1,1) + overnight jump baseline paired with Model O3."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config if config is not None else load_o3_config(tiny=False)
        self.g_cfg = self.config.get("garch_baseline", {})

    def fit_and_sample(
        self,
        *,
        step_returns: np.ndarray,
        anchor_price: float,
        asset_type: str,
        overnight_jumps: np.ndarray | None = None,
        n_paths: int = 100,
        fallback_daily_vol: float = 0.015,
        seed: int = 42,
    ) -> tuple[np.ndarray, GARCHFitParams]:
        """Fit GARCH(1,1) strictly on causal historical returns and draw [n_paths, horizon] paths."""
        resolved = infer_asset_type(None, asset_type)
        horizon_steps = horizon_steps_for_type(resolved, self.config)
        bpd = int(self.config["horizons"]["crypto_bars_per_day" if resolved == "crypto" else "equity_bars_per_session"])
        fb_step = float(fallback_daily_vol) / math.sqrt(max(bpd, 1))
        n_jumps = int(np.isfinite(overnight_jumps).sum()) if overnight_jumps is not None else 0

        params = fit_causal_garch11(
            step_returns,
            p=int(self.g_cfg.get("p", 1)),
            q=int(self.g_cfg.get("q", 1)),
            dist=str(self.g_cfg.get("dist", "t")),
            return_scale=float(self.g_cfg.get("return_scale", 100.0)),
            min_obs=int(self.g_cfg.get("min_obs", 30)),
            max_persistence=float(self.g_cfg.get("max_persistence", 0.995)),
            min_nu=float(self.g_cfg.get("min_nu", 2.5)),
            max_nu=float(self.g_cfg.get("max_nu", 50.0)),
            fallback_step_vol=fb_step,
            n_jumps=n_jumps,
        )
        paths = simulate_garch_paths(
            params,
            anchor_price=anchor_price,
            horizon_steps=horizon_steps,
            n_paths=n_paths,
            asset_type=resolved,
            overnight_jumps=overnight_jumps,
            bars_per_session=int(self.config["horizons"]["equity_bars_per_session"]),
            min_jumps_for_resample=int(self.g_cfg.get("min_jumps_for_resample", 5)),
            max_abs_step_log_return=float(self.g_cfg.get("max_abs_step_log_return", 0.35)),
            seed=seed,
        )
        return paths, params

    def sample_from_raw_inputs(
        self,
        raw_inputs: dict[str, Any],
        *,
        n_paths: int = 100,
        seed: int = 42,
    ) -> tuple[np.ndarray, GARCHFitParams]:
        """Convenience helper accepting O3's raw_inputs dict directly."""
        ac = raw_inputs["asset_candles"]
        if ac is None:
            return self.fit_and_sample(
                step_returns=np.empty((0,), dtype=np.float64),
                anchor_price=1.0,
                asset_type="equity",
                overnight_jumps=None,
                n_paths=n_paths,
                seed=seed,
            )
        asset_type = infer_asset_type(ac.get("asset_id"), ac.get("asset_type"))
        anchor = float(np.asarray(ac.get("anchor_price", [1.0])).reshape(-1)[0])
        daily_vol = float(np.asarray(ac.get("causal_daily_vol", [0.015])).reshape(-1)[0])
        step_rets = ac.get("causal_step_returns")
        if step_rets is None:
            # Fallback to extracting return column from intraday tensor [1, L, 3]
            intra = np.asarray(ac["intraday"], dtype=np.float64)
            if intra.ndim == 3:
                intra = intra[0]
            valid = intra[:, -1] < 0.5
            step_rets = intra[valid, 0]
        jumps = ac.get("causal_overnight_gaps")
        if jumps is None and asset_type != "crypto":
            daily = np.asarray(ac["daily"], dtype=np.float64)
            if daily.ndim == 3:
                daily = daily[0]
            valid_d = daily[:, -1] < 0.5
            jumps = daily[valid_d, 3]  # gap_open feature
        return self.fit_and_sample(
            step_returns=np.asarray(step_rets, dtype=np.float64),
            anchor_price=anchor,
            asset_type=asset_type,
            overnight_jumps=np.asarray(jumps, dtype=np.float64) if jumps is not None else None,
            n_paths=n_paths,
            fallback_daily_vol=daily_vol,
            seed=seed,
        )

    def scores_from_paths(
        self,
        paths: np.ndarray,
        *,
        anchor_price: float,
        asset_id: str,
        run_time: pd.Timestamp,
        trained_through: pd.Timestamp | None = None,
        fold_id: str = "garch_baseline",
        missing_flag: int = 0,
    ) -> pd.DataFrame:
        """Convert simulated baseline paths to SCORES_SCHEMA summary rows."""
        rt = _to_utc_ts(run_time)
        tt = _to_utc_ts(trained_through) if trained_through is not None else rt
        p0 = float(anchor_price) if (math.isfinite(anchor_price) and anchor_price > 0.0) else 1.0
        term = (paths[:, -1] / p0) - 1.0
        p10, p50, p90 = np.percentile(term, [10.0, 50.0, 90.0])
        pvol = float(np.std(term, ddof=0))
        df = pd.DataFrame(
            {
                "run_time": [rt] * 4,
                "model_id": ["O3"] * 4,
                "output_name": ["path_p10", "path_p50", "path_p90", "path_vol"],
                "asset_id": [asset_id] * 4,
                "value": np.asarray([float(p10), float(p50), float(p90), pvol], dtype=np.float64),
                "missing_flag": np.full((4,), np.int8(missing_flag), dtype=np.int8),
                "fold_id": [str(fold_id)] * 4,
                "trained_through": [tt] * 4,
            }
        )[list(SCORES_COLUMNS)]
        df = coerce_utc_timestamps(df, ("run_time", "trained_through"))
        validate_scores(df, enforce_oof_gap=(str(fold_id).lower() != "live"), allow_live=(str(fold_id).lower() == "live"))
        return df


def empirical_crps(ensemble: np.ndarray, realized: float) -> float:
    """Exact empirical CRPS(F_M, y) = E|X - y| - 0.5 * E|X - X'| computed in O(M log M)."""
    x = np.sort(np.asarray(ensemble, dtype=np.float64).reshape(-1))
    m = x.size
    if m == 0 or not math.isfinite(float(realized)):
        return float("nan")
    term1 = float(np.mean(np.abs(x - float(realized))))
    idx = np.arange(m, dtype=np.float64)
    # E|X - X'| = (2 / M^2) * sum_i x_(i) * (2*i - M + 1)
    pair_mean = (2.0 / float(m * m)) * float(np.sum(x * (2.0 * idx - float(m) + 1.0)))
    return max(0.0, term1 - 0.5 * pair_mean)


def evaluate_path_forecasts(
    paths_list: list[np.ndarray],
    realized_paths: list[np.ndarray],
    anchor_prices: list[float],
) -> dict[str, float]:
    """Compute CRPS (terminal + multi-horizon), Wasserstein-1, coverage calibration, and vol ratio."""
    if not (len(paths_list) == len(realized_paths) == len(anchor_prices)) or len(paths_list) == 0:
        raise ValueError("paths_list, realized_paths, and anchor_prices must be non-empty and equal length.")

    crps_term: list[float] = []
    crps_multi: list[float] = []
    cov80: list[float] = []
    cov50: list[float] = []
    sim_term_rets: list[float] = []
    real_term_rets: list[float] = []
    sim_step_rets: list[float] = []
    real_step_rets: list[float] = []

    for sim_p, real_p, p0 in zip(paths_list, realized_paths, anchor_prices):
        sp = np.asarray(sim_p, dtype=np.float64)
        rp = np.asarray(real_p, dtype=np.float64).reshape(-1)
        p0_f = float(p0)
        h = min(sp.shape[1], rp.size)
        if h == 0 or p0_f <= 0.0:
            continue

        s_ret = (sp[:, h - 1] / p0_f) - 1.0
        r_ret = float((rp[h - 1] / p0_f) - 1.0)
        crps_term.append(empirical_crps(s_ret, r_ret))

        checkpoints = sorted({max(0, int(round(frac * (h - 1)))) for frac in (0.25, 0.50, 0.75, 1.0)})
        ck_crps = [empirical_crps((sp[:, c] / p0_f) - 1.0, float((rp[c] / p0_f) - 1.0)) for c in checkpoints]
        crps_multi.append(float(np.mean(ck_crps)))

        p10, p25, p75, p90 = np.percentile(s_ret, [10.0, 25.0, 75.0, 90.0])
        cov80.append(1.0 if (p10 <= r_ret <= p90) else 0.0)
        cov50.append(1.0 if (p25 <= r_ret <= p75) else 0.0)

        sim_term_rets.extend(s_ret.tolist())
        real_term_rets.append(r_ret)

        sim_seq = np.concatenate([np.full((sp.shape[0], 1), p0_f), sp[:, :h]], axis=1)
        real_seq = np.concatenate([[p0_f], rp[:h]])
        sim_step_rets.extend(np.log(sim_seq[:, 1:] / sim_seq[:, :-1]).reshape(-1).tolist())
        real_step_rets.extend(np.log(real_seq[1:] / real_seq[:-1]).tolist())

    sim_t = np.asarray(sim_term_rets, dtype=np.float64)
    real_t = np.asarray(real_term_rets, dtype=np.float64)
    sim_s = np.asarray(sim_step_rets, dtype=np.float64)
    real_s = np.asarray(real_step_rets, dtype=np.float64)

    w1_term = float(wasserstein_distance(sim_t, real_t))
    w1_step = float(wasserstein_distance(sim_s, real_s))
    c80 = float(np.mean(cov80))
    c50 = float(np.mean(cov50))
    real_std = float(np.std(real_t, ddof=0))
    sim_std = float(np.std(sim_t, ddof=0))
    vol_ratio = sim_std / max(real_std, 1e-8)
    sim_kurt = float(kurtosis(sim_s, fisher=False)) if sim_s.size >= 4 else float("nan")
    real_kurt = float(kurtosis(real_s, fisher=False)) if real_s.size >= 4 else float("nan")

    return {
        "crps_terminal": float(np.mean(crps_term)),
        "crps_multi_horizon": float(np.mean(crps_multi)),
        "wasserstein_terminal": w1_term,
        "wasserstein_step": w1_step,
        "coverage_p10_p90": c80,
        "coverage_p10_p90_error": abs(c80 - 0.80),
        "coverage_p25_p75": c50,
        "coverage_p25_p75_error": abs(c50 - 0.50),
        "vol_ratio": vol_ratio,
        "sim_step_kurtosis": sim_kurt,
        "real_step_kurtosis": real_kurt,
    }


def compare_diffusion_vs_garch(
    *,
    diffusion_paths: list[np.ndarray],
    garch_paths: list[np.ndarray],
    realized_paths: list[np.ndarray],
    anchor_prices: list[float],
) -> dict[str, Any]:
    """Compare CoFinDiff Diffusion vs GARCH(1,1) Jump baseline on identical evaluation cases."""
    diff_m = evaluate_path_forecasts(diffusion_paths, realized_paths, anchor_prices)
    garch_m = evaluate_path_forecasts(garch_paths, realized_paths, anchor_prices)
    return {
        "diffusion": diff_m,
        "garch": garch_m,
        "diffusion_beats_garch_crps": bool(diff_m["crps_terminal"] < garch_m["crps_terminal"]),
        "diffusion_beats_garch_wasserstein": bool(
            diff_m["wasserstein_terminal"] < garch_m["wasserstein_terminal"]
        ),
        "crps_delta_diff_minus_garch": float(diff_m["crps_terminal"] - garch_m["crps_terminal"]),
        "wasserstein_delta_diff_minus_garch": float(
            diff_m["wasserstein_terminal"] - garch_m["wasserstein_terminal"]
        ),
        "coverage_err_delta_diff_minus_garch": float(
            diff_m["coverage_p10_p90_error"] - garch_m["coverage_p10_p90_error"]
        ),
    }
