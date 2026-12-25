"""Extreme Value Theory Generalized Pareto Distribution (EVT-GPD) left-tail CVaR estimator."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from scipy import stats


@dataclass(frozen=True)
class EvtGpdEstimate:
    """Semi-parametric Peaks-Over-Threshold GPD left-tail VaR & CVaR estimate in return space."""

    cvar_alpha: float  # Expected shortfall in return space (typically negative for losses)
    var_alpha: float  # VaR in return space (typically negative for losses)
    threshold_u: float  # Loss threshold u = quantile(losses, 1 - threshold_quantile)
    xi: float  # GPD shape parameter (clamped < 1 for finite mean)
    beta: float  # GPD scale parameter (> 0)
    n_exceedances: int
    used_gpd: bool


def estimate_evt_gpd_cvar(
    returns: np.ndarray | torch.Tensor,
    alpha: float = 0.05,
    threshold_quantile: float = 0.10,
    min_exceedances: int = 16,
) -> EvtGpdEstimate:
    """Estimate smooth left-tail ``CVaR_alpha`` via Peaks-Over-Threshold GPD on return losses.

    Falls back gracefully to the empirical sub-quantile mean when the number of exceedances
    is below ``min_exceedances`` or exceedances are degenerate.

    Args:
        returns: 1D array/tensor of returns (negative values represent losses).
        alpha: Left-tail probability level (e.g. ``0.05`` for 95% CVaR).
        threshold_quantile: Tail fraction defining the POT threshold ``u`` (must be ``>= alpha``
            for extrapolation; e.g. ``0.10``).
        min_exceedances: Minimum threshold exceedances required to fit GPD.

    Returns:
        ``EvtGpdEstimate`` with ``cvar_alpha <= var_alpha`` in return space.
    """
    if isinstance(returns, torch.Tensor):
        r = returns.detach().cpu().numpy().astype(np.float64).reshape(-1)
    else:
        r = np.asarray(returns, dtype=np.float64).reshape(-1)

    r = r[np.isfinite(r)]
    if r.size == 0:
        return EvtGpdEstimate(
            cvar_alpha=0.0,
            var_alpha=0.0,
            threshold_u=0.0,
            xi=0.0,
            beta=0.0,
            n_exceedances=0,
            used_gpd=False,
        )

    # Convert to positive loss domain L = -R
    losses = -r
    n = losses.size
    u = float(np.quantile(losses, 1.0 - threshold_quantile))
    exceedances = losses[losses > u] - u
    n_exc = int(exceedances.size)

    # Empirical fallback baseline
    emp_var_loss = float(np.quantile(losses, 1.0 - alpha))
    tail_losses = losses[losses >= emp_var_loss]
    emp_es_loss = float(tail_losses.mean()) if tail_losses.size > 0 else emp_var_loss

    if n_exc < min_exceedances or float(np.std(exceedances)) < 1e-12:
        return EvtGpdEstimate(
            cvar_alpha=-emp_es_loss,
            var_alpha=-emp_var_loss,
            threshold_u=u,
            xi=0.0,
            beta=float(np.mean(exceedances)) if n_exc > 0 else 0.0,
            n_exceedances=n_exc,
            used_gpd=False,
        )

    p_u = n_exc / float(n)
    if p_u <= 0.0 or alpha >= p_u:
        # Threshold is already deeper than alpha; empirical tail is exact
        return EvtGpdEstimate(
            cvar_alpha=-emp_es_loss,
            var_alpha=-emp_var_loss,
            threshold_u=u,
            xi=0.0,
            beta=float(np.mean(exceedances)),
            n_exceedances=n_exc,
            used_gpd=False,
        )

    try:
        xi_raw, _, beta_raw = stats.genpareto.fit(exceedances, floc=0.0)
        xi = float(np.clip(xi_raw, -0.45, 0.85))
        beta = float(max(beta_raw, 1e-8))
        ratio = p_u / float(alpha)

        if abs(xi) < 1e-6:
            var_loss = u + beta * math.log(ratio)
            es_loss = var_loss + beta
        else:
            var_loss = u + (beta / xi) * (ratio**xi - 1.0)
            es_loss = (var_loss + beta - xi * u) / (1.0 - xi)

        if not (math.isfinite(var_loss) and math.isfinite(es_loss)) or es_loss < var_loss:
            raise ValueError("Degenerate GPD fit")

        return EvtGpdEstimate(
            cvar_alpha=-float(es_loss),
            var_alpha=-float(var_loss),
            threshold_u=u,
            xi=xi,
            beta=beta,
            n_exceedances=n_exc,
            used_gpd=True,
        )
    except Exception:
        return EvtGpdEstimate(
            cvar_alpha=-emp_es_loss,
            var_alpha=-emp_var_loss,
            threshold_u=u,
            xi=0.0,
            beta=float(np.mean(exceedances)),
            n_exceedances=n_exc,
            used_gpd=False,
        )


def torch_cvar_from_quantiles(
    quantile_values: torch.Tensor,
    alpha: float = 0.05,
) -> torch.Tensor:
    """Differentiable lower-``alpha`` tail CVaR over IQN quantile tensor ``(..., K)``."""
    k = quantile_values.shape[-1]
    k_tail = max(1, int(math.ceil(alpha * k)))
    tail_vals = torch.topk(quantile_values, k=k_tail, dim=-1, largest=False).values
    return tail_vals.mean(dim=-1)
