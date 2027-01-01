"""Per-chokepoint runs of the S05 protocol, for any series with a covariate set. Lead-owned.

``scripts/run_s05.py`` is Panama's pinned run and stays as it is (a slow test re-runs it).
This module is the same protocol with the chokepoint as a parameter, so Suez, and later the
other series, are scored exactly as Panama was: the same harness, models, exhibits and
statistics. PREREGISTRATION's per-session specification fixes which series and families
run. This module only routes them.

Which covariates a series gets
------------------------------
:data:`SERIES_FAMILIES` maps a chokepoint to the feature-name prefixes it is given. A feature
describes one place, and a model is given only the features of its own place: SCA circulars
describe Suez and never reach Panama, and ACP advisories never reach Suez. A series with
no entry has no covariate set yet, and :func:`series_features` refuses it rather than
running a covariate model on nothing.

Per series, not pooled
----------------------
PREREGISTRATION's pool names "pooled LightGBM"; every run here fits per series, as S05 did
(audit b8, D-045). S07b keeps that, so its protocol is Panama's and Suez's exactly; a pooled
model waits for its own specification (D-049).
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from chokepoint import backtest as bt
from chokepoint import baselines as bl
from chokepoint import calendar as cal
from chokepoint import features as ft
from chokepoint import portwatch as pw
from chokepoint import regimes as rg
from chokepoint import results as rs
from chokepoint.models import EXOG_ONLY, PLUS_LAGS, covariate_pool
from chokepoint.stats import tests as st

__all__ = [
    "BASELINE_NAMES",
    "HORIZONS",
    "PORTWATCH_SNAPSHOT",
    "S07B_SERIES",
    "SERIES_FAMILIES",
    "SHARED_FAMILIES",
    "PanelError",
    "common",
    "report",
    "run_stage",
    "series_features",
    "weekly_series",
]

PORTWATCH_SNAPSHOT = date(2026, 12, 31)
HORIZONS: tuple[int, ...] = (2, 4)
BASELINE_NAMES: tuple[str, ...] = ("last", "mean4", "mean52", "snaive", "ets", "sarima")

#: chokepoint -> feature-name prefixes its models are given. Fixed per session in
#: PREREGISTRATION before the series' first covariate run.
#: S07b (PREREGISTRATION): one rule for the other six series, its own Open-Meteo point plus
#: every family that describes no single place.
SHARED_FAMILIES: tuple[str, ...] = ("economic.", "enso.", "calendar_features.")
S07B_SERIES: tuple[str, ...] = (
    "chokepoint3", "chokepoint4", "chokepoint5", "chokepoint6", "chokepoint7", "chokepoint8",
)
SERIES_FAMILIES: dict[str, tuple[str, ...]] = {
    "chokepoint1": ("sca_circulars.suez.",),
    "chokepoint2": ("acp_advisories.panama.", "gatun."),
    **{cp: (f"openmeteo.{ft.CHOKEPOINT_GEOGRAPHY[cp]}.", *SHARED_FAMILIES)
       for cp in S07B_SERIES},
}


class PanelError(ValueError):
    """A series with no covariate set, or a frame that gives it nothing."""


def weekly_series(chokepoint: str, *, snapshot_date: date = PORTWATCH_SNAPSHOT) -> pd.DataFrame:
    """The weekly ``n_total`` panel for one chokepoint, from a dated PortWatch snapshot."""
    daily = pw.load_daily(snapshot_date=snapshot_date)
    weekly = cal.weekly_index(daily, value_columns=["n_total"])
    weekly = weekly.loc[weekly["portid"] == chokepoint].reset_index(drop=True)
    if weekly.empty:
        raise PanelError(f"{chokepoint}: no rows in the {snapshot_date} PortWatch snapshot")
    return weekly


def series_features(
    frame: pd.DataFrame, weekly: pd.DataFrame, chokepoint: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(kept, dropped)``: this series' features, less those no origin can reach (D-032)."""
    prefixes = SERIES_FAMILIES.get(chokepoint)
    if not prefixes:
        raise PanelError(
            f"{chokepoint} has no covariate set. Add one to SERIES_FAMILIES, fixed in "
            "PREREGISTRATION before its first covariate run."
        )
    names = frame["feature"].astype(str)
    own = frame.loc[names.str.startswith(prefixes)]
    if own.empty:
        raise PanelError(f"{chokepoint}: the feature frame holds nothing under {prefixes}")
    folds = bt.rolling_origins(weekly["week_start"], horizon=min(HORIZONS))
    return ft.drop_unusable(own, last_cutoff=folds[-1].cutoff, name=chokepoint)


def common(chokepoint: str) -> dict[str, Any]:
    return {
        "chokepoints": [chokepoint],
        "horizons": list(HORIZONS),
        "snapshot_date": str(PORTWATCH_SNAPSHOT),
        "source": pw.SOURCE,
    }


def run_stage(stage: str, weekly: pd.DataFrame, features: pd.DataFrame, chokepoint: str,
              *, tag: str) -> pd.DataFrame:
    """One of ``main``, ``oracle``, ``ablation``, ``placebo``: the forecasts or exhibit rows."""
    kwargs = common(chokepoint)
    if stage == "main":
        base = bt.run_backtest(weekly, bl.default_pool(), **kwargs)
        cov = bt.run_backtest(weekly, covariate_pool(), features=features, **kwargs,
                              extra_config={"stage": f"{tag}_main"})
        return pd.concat([base, cov], ignore_index=True)
    if stage == "oracle":
        from chokepoint.experiments import oracle

        return oracle.run_oracle(weekly, features, **kwargs)
    if stage == "ablation":
        from chokepoint.experiments import ablation

        return ablation.run_ablation(weekly, features, names=EXOG_ONLY, **kwargs)
    if stage == "placebo":
        from chokepoint.experiments import placebo

        return pd.concat([
            placebo.run_circular_placebo(weekly, features, n_shifts=200,
                                         names=("sarimax_exog",), seed=0, **kwargs),
            placebo.run_circular_placebo(weekly, features, n_shifts=20,
                                         names=("gbm_exog",), seed=1, **kwargs),
        ], ignore_index=True)
    raise ValueError(f"unknown stage {stage!r}")


def report(
    chokepoint: str,
    weekly: pd.DataFrame,
    features: pd.DataFrame,
    runs: dict[str, pd.DataFrame],
    *,
    forecastability: dict | None = None,
    horizons: Sequence[int] = HORIZONS,
) -> dict[str, Any]:
    """The S05 report's tables for one series. ``runs`` holds whichever stages exist."""
    main = runs["main"]
    horizons = list(horizons)
    models = [*EXOG_ONLY, *PLUS_LAGS]
    out: dict[str, Any] = {
        "protocol": {**common(chokepoint), "feature_snapshot": "2027-01-01",
                     "families": list(SERIES_FAMILIES[chokepoint]),
                     "features": sorted(features["feature"].astype(str).unique()),
                     "benchmark": {str(h): rs.benchmark_for(chokepoint, h) for h in horizons}},
        "provenance": rs.provenance(source=pw.SOURCE),
    }
    if forecastability is not None:
        out["forecastability"] = forecastability
    table = st.comparison_table(main, models, rs.benchmark_for, chokepoints=[chokepoint],
                                horizons=horizons)
    table["variant"] = np.where(table["model"].isin(EXOG_ONLY), "exog_only",
                                "plus_lags_breaks_premise")
    out["headline"] = table.to_dict(orient="records")

    regimes = rg.regime_frame(weekly)
    tails = bt.train_tails(weekly, chokepoints=[chokepoint], horizons=horizons)
    scored = rs.score_forecasts(main, train_tails=tails, regimes=regimes)
    for metric in ("wape", "mase", "rel_mae"):  # audit b3: all three, per regime
        block = scored.loc[scored["metric_name"] == metric]
        out[f"{metric}_by_regime"] = (
            block.pivot_table(index=["horizon", "regime", "n_origins"], columns="model",
                              values="metric_value", aggfunc="first")
            .round(4).reset_index().to_dict(orient="records")
        )
    pool = [*BASELINE_NAMES, *models]
    bar = {h: rs.benchmark_for(chokepoint, h) for h in horizons}
    out["spa"] = [st.spa(main, bar[h], [m for m in pool if m != bar[h]], chokepoint, h)
                  for h in horizons]
    out["mcs90"] = [st.mcs(main, pool, chokepoint, h) for h in horizons]

    if "oracle" in runs:
        from chokepoint.experiments import oracle

        orc = runs["oracle"]
        cov = main.loc[main["model"].isin(models)]
        out["oracle_gap"] = oracle.oracle_gap(cov, orc).round(4).to_dict("records")
        merged = pd.concat([main.loc[main["model"].isin(set(bar.values()))], orc])
        out["oracle_vs_bar"] = st.comparison_table(
            merged, sorted(orc["model"].unique()), rs.benchmark_for,
            chokepoints=[chokepoint], horizons=horizons,
        ).to_dict("records")
    if "ablation" in runs:
        from chokepoint.experiments import ablation

        out["ablation"] = ablation.ablation_table(runs["ablation"]).round(4).to_dict("records")
    if "placebo" in runs:
        from chokepoint.experiments import placebo

        out["circular_placebo"] = (
            placebo.placebo_summary(runs["placebo"]).round(4).to_dict("records")
        )
    return out
