"""Figures, each with a sidecar JSON of exactly the values it plots.

The sidecar is what tests compare (CLAUDE.md: pixel comparison breaks on a matplotlib
upgrade and says nothing about the science). Every plotted number is read from a committed
results JSON, never recomputed here, so the figure cannot disagree with the tables.
"""

from __future__ import annotations

import json
from pathlib import Path

# The rows the Panama-vs-Suez figure shows, top to bottom. The oracle row is the nested
# oracle (D-042) for the headline tree model; the *_lags rows break the premise (D-001).
PANAMA_VS_SUEZ_MODELS = (
    ("gbm_exog", "headline"),
    ("sarimax_exog", "headline"),
    ("gbm_exog:oracle", "oracle_vs_bar"),
    ("gbm_lags", "headline"),
    ("sarimax_lags", "headline"),
)
SERIES = (("Panama", "s05_panama.json"), ("Suez", "s07_suez.json"))
HORIZONS = (2, 4)


def panama_vs_suez_values(results_dir: Path) -> dict:
    """The sidecar: per series, horizon and model, the WAPE gap to the bar and its 90% CI."""
    rows = []
    for series, fname in SERIES:
        blob = json.loads((results_dir / fname).read_text(encoding="utf-8"))
        for model, section in PANAMA_VS_SUEZ_MODELS:
            for h in HORIZONS:
                (row,) = [r for r in blob[section]
                          if r["model"] == model and int(r["horizon"]) == h]
                rows.append({
                    "series": series,
                    "horizon": h,
                    "model": model,
                    "breaks_premise": model.startswith(("gbm_lags", "sarimax_lags")),
                    "benchmark": row["benchmark"],
                    "n_origins": int(row["n_origins"]),
                    "wape_model": row["wape_model"],
                    "wape_bench": row["wape_bench"],
                    "rel_improvement_pct": 100 * row["rel_improvement"],
                    "ci90_low_pct": 100 * row["ci90_low"],
                    "ci90_high_pct": 100 * row["ci90_high"],
                    "source": f"results/{fname}#{section}",
                })
    return {
        "figure": "docs/img/panama_vs_suez.png",
        "x": "improvement in WAPE over the trailing 4-week mean, % (negative = worse)",
        "rows": rows,
    }


def plot_panama_vs_suez(values: dict, dest: Path) -> None:
    """Forest plot: one panel per horizon, Panama and Suez side by side for each model."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = {"Panama": "#1f6f8b", "Suez": "#c0642f"}
    offsets = {"Panama": -0.17, "Suez": 0.17}
    models = [m for m, _ in PANAMA_VS_SUEZ_MODELS]
    labels = {
        "gbm_exog": "gbm_exog",
        "sarimax_exog": "sarimax_exog",
        "gbm_exog:oracle": "gbm_exog, nested oracle",
        "gbm_lags": "gbm_lags (breaks premise)",
        "sarimax_lags": "sarimax_lags (breaks premise)",
    }
    fig, axes = plt.subplots(1, len(HORIZONS), figsize=(10, 4.2), sharey=True)
    for ax, h in zip(axes, HORIZONS):
        for r in values["rows"]:
            if r["horizon"] != h:
                continue
            y = models.index(r["model"]) + offsets[r["series"]]
            ax.errorbar(
                r["rel_improvement_pct"], y,
                xerr=[[r["rel_improvement_pct"] - r["ci90_low_pct"]],
                      [r["ci90_high_pct"] - r["rel_improvement_pct"]]],
                fmt="o", color=colours[r["series"]], capsize=3, ms=5,
                mfc="white" if r["breaks_premise"] else colours[r["series"]],
            )
        ax.axvline(0, color="black", lw=0.8)
        ax.axhline(2.5, color="grey", lw=0.5, ls=":")
        ax.set_title(f"h = {h} weeks")
        ax.set_xlabel("WAPE improvement over trailing 4-week mean, %")
        ax.grid(axis="x", alpha=0.3)
    axes[0].set_yticks(range(len(models)), [labels[m] for m in models])
    axes[0].invert_yaxis()
    for series, c in colours.items():
        axes[-1].plot([], [], "o", color=c, label=series)
    axes[-1].legend(loc="lower left", frameon=False)
    fig.suptitle("No exogenous-only model beats the trailing 4-week mean at either canal\n"
                 "(point and 90% CI; right of 0 = better; hollow = breaks the premise)",
                 fontsize=10)
    fig.tight_layout()
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=150)
    plt.close(fig)


def write_panama_vs_suez(root: Path) -> Path:
    values = panama_vs_suez_values(root / "results")
    png = root / values["figure"]
    plot_panama_vs_suez(values, png)
    sidecar = png.with_suffix(".json")
    sidecar.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
    return sidecar
