"""S05: Panama covariate models against the pre-registered bar, plus the falsification exhibits.

    conda run --no-capture-output -n ceo_stim python scripts/heavy.py \
        python scripts/run_s05.py main        # baselines + four covariate models
    ... run_s05.py oracle | ablation | placebo
    ... run_s05.py report                     # tables -> results/s05_panama.{json,md}

Each stage writes its forecasts to ``results/runs/s05_<stage>.parquet`` (gitignored), so the
report can be rebuilt without refitting. The protocol is the one PREREGISTRATION's S05
section fixes. Changing anything here after results exist needs a decision row.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import date
from pathlib import Path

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

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
PORTWATCH_SNAPSHOT = date(2026, 12, 31)
FEATURE_SNAPSHOT = ROOT / "data" / "snapshots" / "2027-01-01" / "features.parquet"
PANAMA = rs.PANAMA
HORIZONS = (2, 4)
FAMILIES = ("acp_advisories.", "gatun.")
BASELINE_NAMES = ("last", "mean4", "mean52", "snaive", "ets", "sarima")


def weekly_panel() -> pd.DataFrame:
    daily = pw.load_daily(snapshot_date=PORTWATCH_SNAPSHOT)
    weekly = cal.weekly_index(daily, value_columns=["n_total"])
    return weekly.loc[weekly["portid"] == PANAMA].reset_index(drop=True)


def panama_features(weekly: pd.DataFrame) -> pd.DataFrame:
    frame = pd.read_parquet(FEATURE_SNAPSHOT)
    frame = frame.loc[frame["feature"].astype(str).str.startswith(FAMILIES)]
    folds = bt.rolling_origins(weekly["week_start"], horizon=min(HORIZONS))
    kept, dropped = ft.drop_unusable(frame, last_cutoff=folds[-1].cutoff, name="panama")
    if len(dropped):
        print("dropped as unreachable at every origin (D-032):")
        print(dropped.to_string(index=False))
    print(f"{kept['feature'].nunique()} Panama features kept")
    return kept


def _common() -> dict:
    return {
        "chokepoints": [PANAMA],
        "horizons": list(HORIZONS),
        "snapshot_date": str(PORTWATCH_SNAPSHOT),
        "source": pw.SOURCE,
    }


def _save(frame: pd.DataFrame, stage: str) -> Path:
    RUNS.mkdir(parents=True, exist_ok=True)
    path = RUNS / f"s05_{stage}.parquet"
    frame.to_parquet(path, index=False)
    print(f"wrote {len(frame)} rows to {path.relative_to(ROOT)}")
    return path


def stage_main(weekly, features) -> None:
    started = time.time()
    base = bt.run_backtest(weekly, bl.default_pool(), **_common())
    print(f"baselines done in {time.time() - started:.0f}s")
    cov = bt.run_backtest(
        weekly, covariate_pool(), features=features, **_common(),
        extra_config={"stage": "s05_main"},
    )
    print(f"covariate models done in {time.time() - started:.0f}s")
    _save(pd.concat([base, cov], ignore_index=True), "main")


def stage_oracle(weekly, features) -> None:
    from chokepoint.experiments import oracle

    _save(oracle.run_oracle(weekly, features, **_common()), "oracle")


def stage_ablation(weekly, features) -> None:
    from chokepoint.experiments import ablation

    _save(ablation.run_ablation(weekly, features, names=EXOG_ONLY, **_common()), "ablation")


def stage_placebo(weekly, features) -> None:
    from chokepoint.experiments import placebo

    parts = [
        placebo.run_circular_placebo(
            weekly, features, n_shifts=200, names=("sarimax_exog",), seed=0, **_common()
        ),
        placebo.run_circular_placebo(
            weekly, features, n_shifts=20, names=("gbm_exog",), seed=1, **_common()
        ),
    ]
    _save(pd.concat(parts, ignore_index=True), "placebo")


# --------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------


def _entropies(y: np.ndarray) -> dict:
    """Spectral and permutation entropy (order 3, delay 1), both normalised to [0, 1].

    Reported before results, as PREREGISTRATION asks, with its caveat: neither bounds the
    skill any model can reach.
    """
    x = y - y.mean()
    power = np.abs(np.fft.rfft(x))[1:] ** 2
    p = power / power.sum()
    spectral = float(-(p * np.log(p + 1e-300)).sum() / math.log(len(p)))
    order = 3
    patterns = np.array([np.argsort(y[i : i + order]) for i in range(len(y) - order + 1)])
    _, counts = np.unique(patterns, axis=0, return_counts=True)
    q = counts / counts.sum()
    permutation = float(-(q * np.log(q)).sum() / math.log(math.factorial(order)))
    return {"spectral_entropy": spectral, "permutation_entropy_o3": permutation}


def stage_report(weekly, features) -> None:
    main = pd.read_parquet(RUNS / "s05_main.parquet")
    report: dict = {
        "protocol": {**_common(), "feature_snapshot": "2027-01-01",
                     "features": sorted(features["feature"].unique()),
                     "benchmark": {str(h): rs.benchmark_for(PANAMA, h) for h in HORIZONS}},
        "provenance": rs.provenance(source=pw.SOURCE),
        "forecastability": _entropies(weekly["n_total"].to_numpy(dtype="float64")),
    }
    models = [*EXOG_ONLY, *PLUS_LAGS]
    table = st.comparison_table(main, models, rs.benchmark_for, chokepoints=[PANAMA],
                                horizons=HORIZONS)
    table["variant"] = np.where(table["model"].isin(EXOG_ONLY), "exog_only",
                                "plus_lags_breaks_premise")
    report["headline"] = table.to_dict(orient="records")
    # D-040: the headline is against the rule's bar (mean4 on this window). The 52-week mean,
    # D-023's superseded Panama bar, stays published under its own name.
    vs52 = st.comparison_table(main, models, lambda cp, h: "mean52", chokepoints=[PANAMA],
                               horizons=HORIZONS)
    report["vs_mean52_superseded_bar"] = vs52[
        ["model", "horizon", "wape_model", "wape_bench", "rel_improvement", "ci90_low",
         "ci90_high", "dm_pvalue_bh"]
    ].to_dict("records")

    regimes = rg.regime_frame(weekly)
    tails = bt.train_tails(weekly, chokepoints=[PANAMA], horizons=HORIZONS)
    scored = rs.score_forecasts(main, train_tails=tails, regimes=regimes)
    wape = scored.loc[scored["metric_name"] == "wape"]
    report["wape_by_regime"] = (
        wape.pivot_table(index=["horizon", "regime", "n_origins"], columns="model",
                         values="metric_value", aggfunc="first")
        .round(3).reset_index().to_dict(orient="records")
    )
    pool = [*BASELINE_NAMES, *models]
    report["spa"] = [st.spa(main, "mean4", [m for m in pool if m != "mean4"], PANAMA, h)
                     for h in HORIZONS]
    report["spa_vs_mean52_superseded_bar"] = [
        st.spa(main, "mean52", [m for m in pool if m != "mean52"], PANAMA, h) for h in HORIZONS
    ]
    report["mcs90"] = [st.mcs(main, pool, PANAMA, h) for h in HORIZONS]

    oracle_path = RUNS / "s05_oracle.parquet"
    if oracle_path.is_file():
        from chokepoint.experiments import oracle

        orc = pd.read_parquet(oracle_path)
        cov = main.loc[main["model"].isin(models)]
        report["oracle_gap"] = oracle.oracle_gap(cov, orc).round(4).to_dict("records")
        merged = pd.concat([main.loc[main["model"].isin(["mean52", "mean4"])], orc])
        report["oracle_vs_bar"] = st.comparison_table(
            merged, sorted(orc["model"].unique()), rs.benchmark_for, chokepoints=[PANAMA],
            horizons=HORIZONS,
        ).to_dict("records")
    ablation_path = RUNS / "s05_ablation.parquet"
    if ablation_path.is_file():
        from chokepoint.experiments import ablation

        report["ablation"] = (
            ablation.ablation_table(pd.read_parquet(ablation_path)).round(4).to_dict("records")
        )
    placebo_path = RUNS / "s05_placebo.parquet"
    if placebo_path.is_file():
        from chokepoint.experiments import placebo

        report["circular_placebo"] = (
            placebo.placebo_summary(pd.read_parquet(placebo_path)).round(4).to_dict("records")
        )
        y = weekly.set_index("week_start")["n_total"].astype("float64")
        indicator = placebo.restriction_indicator(features).reindex(y.index, fill_value=0)
        draws = placebo.random_date_placebo(y, indicator, n_draws=1000, seed=0)
        report["random_date_placebo"] = {
            "true_effect": float(draws["true_effect"]),
            "p_value": float(draws["p_value"]),
            "n_draws": int(draws["n_draws"]),
            "n_episodes": int(draws["n_episodes"]),
            "placebo_q05_q50_q95": [float(v) for v in
                                    np.quantile(draws["placebo_effects"], [0.05, 0.5, 0.95])],
        }

    out = ROOT / "results" / "s05_panama.json"
    out.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}")


STAGES = {"main": stage_main, "oracle": stage_oracle, "ablation": stage_ablation,
          "placebo": stage_placebo, "report": stage_report}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stages", nargs="+", choices=sorted(STAGES))
    args = parser.parse_args(argv)
    weekly = weekly_panel()
    features = panama_features(weekly)
    for stage in args.stages:
        print(f"== {stage}")
        STAGES[stage](weekly, features)
    return 0


if __name__ == "__main__":
    sys.exit(main())
