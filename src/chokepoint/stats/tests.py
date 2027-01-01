"""Forecast comparison with power stated, as PREREGISTRATION fixes it (D-016). Lead-owned.

Everything here compares a model with a benchmark on **absolute error**, the loss pooled
WAPE is built from. Pooled WAPE is ``sum|e| / sum|a|``, and both forecasts share the
denominator, so the relative WAPE improvement is exactly

    rel = mean(d) / mean(|e_bench|),   d_t = |e_bench,t| - |e_model,t|

Positive ``rel`` means the model is better. The HAC standard error of ``mean(d)``, scaled
by the same denominator, gives the confidence interval, the TOST against the equivalence
margin and the minimum detectable effect
``mde = (1.96 + 0.84) * se_dhat / mean_baseline_loss`` that PREREGISTRATION names.

The Newey-West lag count is ``max(h - 1, ceil(n ** (1/3)))``. That is statsmodels' own
default for ``diebold_mariano_test`` when the horizon is passed, and one rule serves both
the DM statistic and the interval, so they cannot disagree. Overlapping h-step forecasts
make ``d`` an MA(h-1) at least, and the ``n ** (1/3)`` floor covers the autocorrelation the
drought leaves on top of that.

**Headline rows only, by default** (D-007, audit b4). Every function here drops Hormuz
target weeks from 2026-03-01 through :func:`chokepoint.results.headline_rows`, the same
filter ``score_forecasts`` applies. ``headline=False`` keeps them, for the separate Hormuz
table and nothing else.

**The power sentence** (D-044, audit b5). ``X`` is the upper end of the 90% interval for the
relative improvement: the largest improvement the data do not rule out. The MDE at 80% power
is reported beside it, in ``mde80``, and is not the ``X`` of the sentence. The sentence has
three cases: the interval below zero (the model is worse), straddling zero (the
pre-registered wording), and above zero (the model is better, and improvements beyond ``X``
are still ruled out).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from chokepoint.results import headline_rows

__all__ = [
    "DELTA",
    "Comparison",
    "aligned_errors",
    "bh_adjust",
    "compare",
    "comparison_table",
    "hac_se",
    "mcs",
    "nw_lags",
    "power_sentence",
    "spa",
]

#: The pre-registered equivalence margin: 10% relative WAPE (PREREGISTRATION).
DELTA = 0.10
_Z80 = 1.96 + 0.84
_Z90 = 1.6448536269514722


def nw_lags(n: int, horizon: int) -> int:
    return max(int(horizon) - 1, math.ceil(n ** (1 / 3)))


def hac_se(d: Sequence[float], lags: int) -> float:
    """Newey-West (Bartlett) standard error of the mean of ``d``."""
    values = np.asarray(d, dtype="float64")
    n = len(values)
    if n < 2:
        return float("nan")
    centred = values - values.mean()
    variance = centred @ centred / n
    for lag in range(1, min(lags, n - 1) + 1):
        weight = 1.0 - lag / (lags + 1.0)
        variance += 2.0 * weight * (centred[lag:] @ centred[:-lag]) / n
    return float(math.sqrt(max(variance, 0.0) / n))


def _scored(forecasts: pd.DataFrame, headline: bool) -> pd.DataFrame:
    return headline_rows(forecasts) if headline else forecasts


def aligned_errors(
    forecasts: pd.DataFrame,
    model: str,
    benchmark: str,
    chokepoint: str,
    horizon: int,
    *,
    headline: bool = True,
) -> pd.DataFrame:
    """``y_true``, model and benchmark predictions on the target weeks both forecast."""
    forecasts = _scored(forecasts, headline)
    block = forecasts.loc[
        (forecasts["chokepoint"] == chokepoint) & (forecasts["horizon"] == int(horizon))
    ]
    wide = block.pivot_table(
        index="target_week", columns="model", values="y_pred", aggfunc="first"
    )
    truth = block.groupby("target_week")["y_true"].first()
    for name in (model, benchmark):
        if name not in wide.columns:
            raise KeyError(f"{name!r} has no forecasts for {chokepoint} h={horizon}")
    frame = pd.DataFrame(
        {"y_true": truth, "model": wide[model], "bench": wide[benchmark]}
    ).dropna()
    return frame.sort_index()


@dataclass(frozen=True)
class Comparison:
    chokepoint: str
    horizon: int
    model: str
    benchmark: str
    n_origins: int
    n_eff: float
    nw_lags: int
    wape_model: float
    wape_bench: float
    rel_improvement: float
    se_rel: float
    ci90_low: float
    ci90_high: float
    mde80: float
    dm_stat: float
    dm_pvalue: float
    tost_equivalent: bool
    sentence: str


def compare(
    forecasts: pd.DataFrame,
    model: str,
    benchmark: str,
    chokepoint: str,
    horizon: int,
    *,
    delta: float = DELTA,
    headline: bool = True,
) -> Comparison:
    """One model against one benchmark, with the power sentence PREREGISTRATION requires."""
    from statsmodels.tsa.stattools import diebold_mariano_test

    frame = aligned_errors(forecasts, model, benchmark, chokepoint, horizon, headline=headline)
    n = len(frame)
    if n < 10:
        raise ValueError(f"{chokepoint} h={horizon}: only {n} aligned origins")
    e_model = (frame["y_true"] - frame["model"]).abs().to_numpy()
    e_bench = (frame["y_true"] - frame["bench"]).abs().to_numpy()
    d = e_bench - e_model
    lags = nw_lags(n, horizon)
    se_d = hac_se(d, lags)
    scale = e_bench.mean()
    rel = d.mean() / scale
    se_rel = se_d / scale
    iid_var = d.var(ddof=0) / n
    n_eff = float(n * iid_var / se_d**2) if se_d > 0 else float("nan")

    dm = diebold_mariano_test(
        frame["y_true"].to_numpy(), frame["bench"].to_numpy(), frame["model"].to_numpy(),
        criterion="mae", harvey_adj=True, horizon=int(horizon), lags=lags,
    )
    low, high = rel - _Z90 * se_rel, rel + _Z90 * se_rel
    equivalent = bool(low > -delta and high < delta)
    mde = _Z80 * se_rel
    sentence = power_sentence(low, high)
    total = frame["y_true"].abs().sum()
    return Comparison(
        chokepoint=chokepoint,
        horizon=int(horizon),
        model=model,
        benchmark=benchmark,
        n_origins=n,
        n_eff=n_eff,
        nw_lags=lags,
        wape_model=float(100 * e_model.sum() / total),
        wape_bench=float(100 * e_bench.sum() / total),
        rel_improvement=float(rel),
        se_rel=float(se_rel),
        ci90_low=float(low),
        ci90_high=float(high),
        mde80=float(mde),
        dm_stat=float(dm.statistic),
        dm_pvalue=float(dm.pvalue),
        tost_equivalent=equivalent,
        sentence=sentence,
    )


def power_sentence(low: float, high: float) -> str:
    """The sentence a 90% interval ``[low, high]`` for the relative improvement licenses."""
    if high <= 0:
        return (
            f"the model is worse: the 90% interval for the improvement tops out at "
            f"{100 * high:.1f}%"
        )
    if low > 0:
        return (
            f"the model is better: the 90% interval for the improvement is "
            f"[{100 * low:.1f}%, {100 * high:.1f}%]; we can rule out no improvement, and "
            f"improvements larger than {100 * high:.1f}%"
        )
    return (
        f"we can rule out improvements larger than {100 * high:.1f}%; "
        f"we cannot rule out improvements smaller than {100 * high:.1f}%"
    )


def bh_adjust(pvalues: Sequence[float]) -> np.ndarray:
    from statsmodels.stats.multitest import multipletests

    return multipletests(np.asarray(pvalues, dtype="float64"), method="fdr_bh")[1]


def comparison_table(
    forecasts: pd.DataFrame,
    models: Sequence[str],
    benchmark_for,
    *,
    chokepoints: Sequence[str],
    horizons: Sequence[int] = (2, 4),
    headline: bool = True,
) -> pd.DataFrame:
    """Every model against its series' bar, with BH across the series x horizon family.

    ``benchmark_for(chokepoint, horizon)`` names the bar, e.g. ``results.benchmark_for``.
    The BH family is fixed per model: one model's p-values across series and horizons.
    """
    rows = [
        asdict(compare(forecasts, model, benchmark_for(cp, h), cp, h, headline=headline))
        for model in models
        for cp in chokepoints
        for h in horizons
    ]
    table = pd.DataFrame(rows)
    table["dm_pvalue_bh"] = np.nan
    for index in table.groupby("model").groups.values():
        table.loc[index, "dm_pvalue_bh"] = bh_adjust(table.loc[index, "dm_pvalue"])
    return table


def _loss_matrix(
    forecasts: pd.DataFrame,
    models: Sequence[str],
    chokepoint: str,
    horizon: int,
    *,
    headline: bool = True,
) -> pd.DataFrame:
    forecasts = _scored(forecasts, headline)
    block = forecasts.loc[
        (forecasts["chokepoint"] == chokepoint) & (forecasts["horizon"] == int(horizon))
        & forecasts["model"].isin(list(models))
    ]
    losses = block.assign(loss=(block["y_true"] - block["y_pred"]).abs()).pivot_table(
        index="target_week", columns="model", values="loss", aggfunc="first"
    )
    return losses[list(models)].dropna().sort_index()


def _block_size(losses: pd.DataFrame) -> int:
    from arch.bootstrap import optimal_block_length

    lengths = optimal_block_length(losses.to_numpy())["stationary"]
    return max(1, int(np.ceil(float(np.nanmedian(lengths)))))


def spa(
    forecasts: pd.DataFrame,
    benchmark: str,
    models: Sequence[str],
    chokepoint: str,
    horizon: int,
    *,
    reps: int = 2000,
    seed: int = 0,
    headline: bool = True,
) -> dict:
    """Hansen's SPA: does any model in the pool beat ``benchmark``? Stationary bootstrap."""
    from arch.bootstrap import SPA

    losses = _loss_matrix(
        forecasts, [benchmark, *models], chokepoint, horizon, headline=headline
    )
    block = _block_size(losses)
    test = SPA(
        losses[benchmark].to_numpy(), losses[list(models)].to_numpy(), block_size=block,
        reps=reps, bootstrap="stationary", seed=seed,
    )
    test.compute()
    p = test.pvalues
    return {
        "chokepoint": chokepoint, "horizon": int(horizon), "benchmark": benchmark,
        "n_models": len(models), "n_origins": len(losses), "block_size": block,
        "p_lower": float(p["lower"]), "p_consistent": float(p["consistent"]),
        "p_upper": float(p["upper"]),
    }


def mcs(
    forecasts: pd.DataFrame,
    models: Sequence[str],
    chokepoint: str,
    horizon: int,
    *,
    size: float = 0.10,
    reps: int = 2000,
    seed: int = 0,
    headline: bool = True,
) -> dict:
    """The Model Confidence Set, with its **size** reported beside its membership."""
    from arch.bootstrap import MCS

    losses = _loss_matrix(forecasts, models, chokepoint, horizon, headline=headline)
    block = _block_size(losses)
    test = MCS(losses, size=size, reps=reps, block_size=block, bootstrap="stationary",
               seed=seed)
    test.compute()
    included = sorted(str(name) for name in test.included)
    return {
        "chokepoint": chokepoint, "horizon": int(horizon), "level": 1 - size,
        "n_models": len(models), "mcs_size": len(included), "included": included,
        "n_origins": len(losses), "block_size": block,
    }
