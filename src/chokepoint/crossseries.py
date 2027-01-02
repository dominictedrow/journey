"""The S07b reading across series, as PREREGISTRATION's S07b section fixes it.

Reads the per-series report JSONs that ``scripts/run_s07.py ... report`` writes and applies
the project's skill criterion cell by cell, with Benjamini-Hochberg across the **whole
headline family**: every headline series x horizon x exogenous-only model (20 cells for
the five S07b series). That is stricter than the per-model family ``comparison_table``
uses inside one report, and it is what the S07b section commits to.

A cell shows skill only if all four hold (PREREGISTRATION, "What would make this project
report skill"):

1. ``ci90_low > DELTA``: the whole 90% interval for improvement clears the 10% margin;
2. its DM p-value, BH-adjusted across the family, is below ``ALPHA`` **and the model is the
   one ahead** (``rel_improvement > 0``). The DM test is two-sided, so without the sign a
   model significantly *worse* than the bar would read as surviving (D-051);
3. SPA over the pool rejects at ``ALPHA`` for that series and horizon;
4. the circular-shift placebo puts the true alignment ahead at ``ALPHA``.

``ALPHA`` = 0.10 matches the 90% intervals used everywhere else. Nothing here refits.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from chokepoint.models import EXOG_ONLY
from chokepoint.stats.tests import DELTA, bh_adjust

__all__ = ["ALPHA", "HEADLINE_S07B", "cell_table", "summary"]

ALPHA = 0.10
#: The five headline series of S07b, by place. Hormuz runs but is not in the family (D-007).
HEADLINE_S07B: tuple[str, ...] = ("bosporus", "bab_el_mandeb", "malacca", "cape", "gibraltar")


def cell_table(blobs: Mapping[str, Mapping[str, Any]],
               models: Sequence[str] = EXOG_ONLY) -> pd.DataFrame:
    """One row per (series, horizon, exogenous-only model), with the four checks."""
    rows = []
    for place, blob in blobs.items():
        spa = {int(r["horizon"]): r["p_consistent"] for r in blob["spa"]}
        placebo = {(r["model"], int(r["horizon"])): r["p_value"]
                   for r in blob.get("circular_placebo", [])}
        for r in blob["headline"]:
            if r["model"] not in models:
                continue
            h = int(r["horizon"])
            rows.append({
                "series": place, "horizon": h, "model": r["model"],
                "benchmark": r["benchmark"], "n_origins": r["n_origins"],
                "wape_model": r["wape_model"], "wape_bench": r["wape_bench"],
                "rel_improvement": r["rel_improvement"],
                "ci90_low": r["ci90_low"], "ci90_high": r["ci90_high"],
                "mde80": r["mde80"], "dm_pvalue": r["dm_pvalue"],
                "spa_p": spa.get(h), "placebo_p": placebo.get((r["model"], h)),
            })
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    table["dm_pvalue_bh_family"] = bh_adjust(table["dm_pvalue"].to_numpy())
    table["clears_margin"] = table["ci90_low"] > DELTA
    table["survives_bh"] = ((table["dm_pvalue_bh_family"] < ALPHA)
                            & (table["rel_improvement"] > 0))
    table["survives_spa"] = table["spa_p"].astype("float64") < ALPHA
    table["beats_placebo"] = table["placebo_p"].astype("float64") < ALPHA
    table["skill"] = table[["clears_margin", "survives_bh", "survives_spa",
                            "beats_placebo"]].all(axis=1)
    return table.sort_values(["series", "horizon", "model"]).reset_index(drop=True)


def summary(blobs: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """The family table plus the pre-registered verdict and the oracle check behind it."""
    table = cell_table(blobs)
    oracle_loses = {}
    for place, blob in blobs.items():
        cells = [r for r in blob.get("oracle_vs_bar", [])
                 if str(r["model"]).split(":")[0] in EXOG_ONLY]
        oracle_loses[place] = bool(cells) and all(r["ci90_low"] <= DELTA for r in cells)
    skilled = sorted(set(table.loc[table["skill"], "series"])) if len(table) else []
    if skilled:
        verdict = f"skill at {', '.join(skilled)}; a null elsewhere"
    elif oracle_loses and all(oracle_loses.values()):
        verdict = ("a null at every series, and the oracle does not clear the margin at any "
                   "of them")
    else:
        verdict = "a null at every series; the oracle does not lose everywhere"
    return {
        "family": sorted(blobs),
        "n_cells": len(table),
        "delta": DELTA,
        "alpha": ALPHA,
        "verdict": verdict,
        "series_with_skill": skilled,
        "oracle_fails_margin_by_series": oracle_loses,
        "cells": table.to_dict(orient="records"),
    }
