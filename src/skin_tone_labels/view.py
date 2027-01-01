"""Pure helpers behind the Streamlit app: every number the app shows is computed here.

Kept out of ``app/streamlit_app.py`` so the app stays a thin layout over tested functions, and
so it can only ever *read* the saved audit (``data/fairness_*.parquet``,
``data/contrast_*.parquet``, ``data/verdict.parquet``) and never recompute a metric
differently from S04.
"""

from __future__ import annotations

import math

import pandas as pd

from .agreement import compare, spearman
from .fairness import MISSINGNESS_REASONS, THIN_STRATUM, TONE_LABELS

LABEL_NAMES = {
    "fst_self": "Self-reported Fitzpatrick",
    "fst_derm_modal": "Dermatologist Fitzpatrick",
    "monk_us": "Monk, US raters",
    "monk_india": "Monk, India raters",
}
METRIC_NAMES = {"balanced_accuracy": "Balanced accuracy", "macro_auc": "Macro AUC"}
BACKBONE_NAMES = {
    "clip-vit-b32": "CLIP ViT-B/32",
    "dinov2-small": "DINOv2-small",
    "resnet50": "ResNet-50 (noise-floor control, D-021)",
}
SAME_SCALE = {frozenset({"fst_self", "fst_derm_modal"}), frozenset({"monk_us", "monk_india"})}


def _columns(metric: str, space: str) -> tuple[str, str, str]:
    suffix = "_shared" if space == "shared" else ""
    return f"{metric}{suffix}", f"{metric}{suffix}_low", f"{metric}{suffix}_high"


def strata(fairness: pd.DataFrame, label: str, metric: str, sample: str) -> pd.DataFrame:
    """Per-stratum point and interval for one label (strata only; all-class space)."""
    rows = fairness[
        (fairness["label"] == label)
        & (fairness["sample"] == sample)
        & ~fairness["stratum"].astype(str).str.startswith("gap")
    ]
    return pd.DataFrame(
        {
            "stratum": rows["stratum"].astype(str).to_numpy(),
            "n": rows["n"].astype(int).to_numpy(),
            "value": rows[metric].to_numpy(),
            "low": rows[f"{metric}_low"].to_numpy(),
            "high": rows[f"{metric}_high"].to_numpy(),
            "thin": rows["n"].astype(int).to_numpy() < THIN_STRATUM,
        }
    )


def gaps(fairness: pd.DataFrame, metric: str, sample: str, space: str) -> pd.DataFrame:
    """The gap under each of the four labels: the strip where the verdict visibly moves."""
    value, low, high = _columns(metric, space)
    out = []
    for label in TONE_LABELS:
        rows = fairness[(fairness["label"] == label) & (fairness["sample"] == sample)]
        gap = rows[rows["stratum"].astype(str).str.startswith("gap")].iloc[0]
        dark = rows[~rows["stratum"].astype(str).str.startswith("gap")].iloc[-1]
        out.append(
            {
                "label": label,
                "name": LABEL_NAMES[label],
                "gap": float(gap[value]),
                "low": float(gap[low]),
                "high": float(gap[high]),
                "n_dark": int(dark["n"]),
                "verdict": read_gap(float(gap[value]), float(gap[low]), float(gap[high])),
            }
        )
    return pd.DataFrame(out)


def read_gap(point: float, low: float, high: float) -> str:
    """What an auditor using this label alone would write down. Gap = lightest - darkest."""
    if any(math.isnan(x) for x in (point, low, high)):
        return "undefined"
    if low > 0:
        return "disparity: model worse on darker skin"
    if high < 0:
        return "disparity: model worse on lighter skin"
    return "no clear disparity (interval includes zero)"


def distribution(split: pd.DataFrame, tidy: pd.DataFrame) -> pd.DataFrame:
    """Cases per bin for each label, then each missingness reason (D-013), one long frame."""
    rows = []
    status = tidy.loc[split.index]
    for label in TONE_LABELS:
        counts = split[f"{label}_bin"].value_counts(sort=False)
        for stratum, n in counts.items():
            rows.append({"label": LABEL_NAMES[label], "group": str(stratum), "n": int(n)})
        reasons = status[f"{label}_status"].astype(str).value_counts()
        for reason in MISSINGNESS_REASONS:
            rows.append(
                {"label": LABEL_NAMES[label], "group": reason, "n": int(reasons.get(reason, 0))}
            )
    return pd.DataFrame(rows)


def agreement_matrix(tidy: pd.DataFrame, *, draws: int = 200) -> pd.DataFrame:
    """Pairwise agreement, with the statistic D-014 allows for each pair.

    Same scale: quadratic-weighted kappa. Across Fitzpatrick and Monk: Spearman only, because
    there is no mapping between the scales and no kappa is ever computed across them.
    """
    rows = []
    for i, a in enumerate(TONE_LABELS):
        for b in TONE_LABELS[i + 1 :]:
            if frozenset({a, b}) in SAME_SCALE:
                result = compare(tidy, a, b, draws=draws)
                stat, value, n = "weighted kappa", result.kappa, result.n_pairs
            else:
                pair = tidy[[a, b]].dropna()
                stat = "Spearman (cross-scale)"
                value = spearman(pair[a].to_numpy(float), pair[b].to_numpy(float))
                n = len(pair)
            rows.append(
                {
                    "label_a": LABEL_NAMES[a],
                    "label_b": LABEL_NAMES[b],
                    "statistic": stat,
                    "value": float(value),
                    "n_pairs": int(n),
                }
            )
    return pd.DataFrame(rows)
