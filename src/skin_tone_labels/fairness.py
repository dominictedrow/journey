"""Stratified fairness metrics, with the stratification label as an argument.

This is the experiment. Everything before it existed to make this table trustworthy, and S03's
probe is deliberately ordinary (D-001) so that what moves between these columns is the
stratifying label, not the model.

Reads ``data/preds_<backbone>.parquet`` only -- never a model object -- joins the four
harmonised tone labels, and reports per-stratum performance with a bootstrap interval on
every number (D-004). Three things are worth looking at, in order: whether the gap's
*magnitude* changes with the stratifying label, whether its *ordering* changes, and whether
the set of cases called "darkest" changes enough to move which subgroup looks underserved.

Rules this module fixes once, so no table can quietly differ from another:

- **Stratified bootstrap with stratum sizes held fixed.** Cases are resampled with
  replacement *within* each stratum, never across the whole frame. Resampling the frame as a
  whole would let the darkest Monk-India stratum (27 cases) change size between resamples,
  mixing uncertainty about the metric together with uncertainty about who is in the stratum --
  and stratum membership is the quantity under study here, not noise to average over.
- **Undefined is NaN, never a filled value** (D-015). A stratum holding one condition has no
  AUC and no meaningful balanced accuracy, so it reports NaN and the number of classes that
  contributed, rather than handing a tiny stratum a perfect score.
- **Both denominators, side by side** (D-017): all 3,061 condition-labelled cases, and the
  1,412 four-way-complete cases as the secondary common-sample analysis. Never one silently.
- **Missingness is reported, not dropped** (D-013): every table carries the missing /
  declined / ungradable counts for its own stratifying label beside the strata.
- Gaps are **lightest minus darkest**, so a positive gap means the model does better on the
  lighter stratum. Fixed here so no table flips the sign.
- Raw accuracy is reported but is not a fairness metric here: ``Other`` is 52.5% of cases (D-028) and
  its prevalence differs by stratum, so a stratum can score well on accuracy by holding more
  easy negatives. Balanced accuracy and macro AUC are the metrics (D-018).
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .classify import load_predictions
from .harmonize import harmonize
from .load import data_dir
from .targets import load_split

TONE_LABELS: tuple[str, ...] = ("fst_self", "fst_derm_modal", "monk_us", "monk_india")
MISSINGNESS_REASONS: tuple[str, ...] = ("missing", "declined", "ungradable")
METRICS: tuple[str, ...] = ("accuracy", "balanced_accuracy", "macro_auc")

#: The Holm family (D-029): within one backbone, one sample and one label space, every label
#: pair on the two fairness metrics. Raw accuracy is not a fairness metric here (D-018), so it
#: gets a p-value but is kept out of the family rather than diluting it.
HOLM_METRICS: tuple[str, ...] = ("balanced_accuracy", "macro_auc")
ALPHA = 0.05

N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 20261231
CI_LEVEL = 0.95

#: Strata smaller than this are reported with the count shouted in every table that touches
#: them. It is not a cutoff: nothing is dropped for being small (D-017). It only marks where
#: an interval is wide because the stratum is thin rather than because the model is unstable.
THIN_STRATUM = 50


def fairness_path(backbone: str, *, root: Path | None = None) -> Path:
    return (data_dir() if root is None else root) / f"fairness_{backbone}.parquet"


def contrast_path(backbone: str, *, root: Path | None = None) -> Path:
    return (data_dir() if root is None else root) / f"contrast_{backbone}.parquet"


# --------------------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------------------


def ovr_auc(positive: np.ndarray, scores: np.ndarray) -> float:
    """One-vs-rest AUC for a single class, ties credited one half.

    The Mann-Whitney identity on ranks rather than ``sklearn.metrics.roc_auc_score``: the
    bootstrap evaluates this tens of thousands of times per table and the sklearn path
    dominates the runtime. ``tests/test_fairness.py`` asserts the two agree to 1e-12,
    including on ties.

    NaN when the class has no positive or no negative case in the subset, which inside a
    stratum is the normal case and not an edge case.
    """
    from scipy.stats import rankdata

    n_positive = int(positive.sum())
    n_negative = int(positive.size - n_positive)
    if n_positive == 0 or n_negative == 0:
        return float("nan")
    ranks = rankdata(scores)
    rank_sum = float(ranks[positive].sum())
    return (rank_sum - n_positive * (n_positive + 1) / 2) / (n_positive * n_negative)


def macro_auc(
    truth_index: np.ndarray, probabilities: np.ndarray, classes: np.ndarray | None = None
) -> tuple[float, int]:
    """Mean one-vs-rest AUC over the classes that have both a positive and a negative case.

    Returns the mean and the number of classes that contributed, because in a thin stratum
    that count is part of the result: a macro AUC over two classes is not comparable to one
    over eleven, and a table that hid the count would invite exactly that comparison.
    """
    indices = range(probabilities.shape[1]) if classes is None else classes
    per_class = [ovr_auc(truth_index == index, probabilities[:, index]) for index in indices]
    contributing = [value for value in per_class if not math.isnan(value)]
    if not contributing:
        return float("nan"), 0
    return float(np.mean(contributing)), len(contributing)


def macro_recall(
    truth_index: np.ndarray,
    predicted_index: np.ndarray,
    n_classes: int,
    classes: np.ndarray | None = None,
) -> tuple[float, int]:
    """Balanced accuracy over the classes present in the subset, and how many were present.

    This is also the macro true-positive rate: per-class TPR averaged with equal weight is
    the same statistic, so it is reported once under one name rather than twice under two,
    which would read as corroboration where there is only one number.
    """
    recalls = []
    for index in range(n_classes) if classes is None else classes:
        present = truth_index == index
        if not present.any():
            continue
        recalls.append(float((predicted_index[present] == index).mean()))
    if not recalls:
        return float("nan"), 0
    return float(np.mean(recalls)), len(recalls)


def metrics_for(
    truth_index: np.ndarray,
    predicted_index: np.ndarray,
    probabilities: np.ndarray,
    classes: np.ndarray | None = None,
) -> dict[str, float]:
    """Every reported metric for one subset of cases.

    With ``classes``, the metrics are computed on the **shared label space**: only cases whose
    true condition is in ``classes``, and macro averages over ``classes`` only. That is the
    sensitivity analysis for S05 finding 3. A macro metric over eleven classes in the light
    stratum minus one over two classes in a thin dark stratum is a difference between two
    different estimands, not a gap.
    """
    n_classes = probabilities.shape[1]
    if classes is not None:
        keep = np.isin(truth_index, classes)
        truth_index, predicted_index = truth_index[keep], predicted_index[keep]
        probabilities = probabilities[keep]
    if truth_index.size == 0:
        return {
            "accuracy": float("nan"),
            "balanced_accuracy": float("nan"),
            "macro_auc": float("nan"),
            "n_classes_present": 0,
            "n_auc_classes": 0,
        }
    balanced, n_present = macro_recall(truth_index, predicted_index, n_classes, classes)
    auc, n_auc = macro_auc(truth_index, probabilities, classes)
    return {
        "accuracy": float((truth_index == predicted_index).mean()),
        "balanced_accuracy": balanced,
        "macro_auc": auc,
        "n_classes_present": n_present,
        "n_auc_classes": n_auc,
    }


# --------------------------------------------------------------------------------------
# assembling the audit frame
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class AuditFrame:
    """Predictions joined to the tone labels, with the arrays the metrics need."""

    frame: pd.DataFrame
    truth_index: np.ndarray
    predicted_index: np.ndarray
    probabilities: np.ndarray
    class_names: list[str]
    backbone: str
    sample: str

    def subset(self, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.truth_index[mask], self.predicted_index[mask], self.probabilities[mask]


def audit_frame(
    backbone: str,
    *,
    sample: str = "all",
    root: Path | None = None,
    tidy: pd.DataFrame | None = None,
) -> AuditFrame:
    """Join ``preds_<backbone>.parquet`` to the four tone labels, bins and statuses.

    ``sample="all"`` is every condition-labelled case; ``sample="complete"`` restricts to the
    cases carrying all four tone labels. Both are reported (D-017); the restriction is a
    secondary analysis and shrinks the darkest Monk-India stratum from 27 cases to 9.
    """
    if sample not in {"all", "complete"}:
        raise ValueError(f"sample must be 'all' or 'complete', not {sample!r}")

    predictions = load_predictions(backbone, root=root)
    split = load_split(root=root)
    if tidy is None:
        tidy = harmonize()

    status_columns = [f"{label}_status" for label in TONE_LABELS]
    bin_columns = [f"{label}_bin" for label in TONE_LABELS]
    tone = split[list(TONE_LABELS) + bin_columns].join(tidy[status_columns], how="left")

    frame = predictions.join(tone, how="inner")
    if len(frame) != len(predictions) or len(frame) != len(split):
        raise ValueError(
            f"predictions cover {len(predictions)} cases, the split {len(split)}, and they "
            f"share {len(frame)}. Either the split moved after the probe ran, or the probe "
            "silently skipped cases without features; every number here would be stale"
        )

    if sample == "complete":
        frame = frame[frame[list(TONE_LABELS)].notna().all(axis=1)]

    names = [column.removeprefix("pred_") for column in frame.columns if column.startswith("pred_")]
    probabilities = frame[[f"pred_{name}" for name in names]].to_numpy()
    order = {name: index for index, name in enumerate(names)}
    truth_index = frame["condition"].astype(str).map(order).to_numpy()
    predicted_index = frame["predicted"].astype(str).map(order).to_numpy()
    if np.isnan(truth_index.astype(float)).any():
        raise ValueError("a condition label is outside the eleven-class vocabulary (D-018)")

    return AuditFrame(
        frame=frame,
        truth_index=truth_index.astype(int),
        predicted_index=predicted_index.astype(int),
        probabilities=probabilities,
        class_names=names,
        backbone=backbone,
        sample=sample,
    )


# --------------------------------------------------------------------------------------
# bootstrap
# --------------------------------------------------------------------------------------


def shared_classes(audit: AuditFrame, *masks: np.ndarray) -> np.ndarray:
    """The condition classes with at least one case in *every* given stratum."""
    present = [set(np.unique(audit.truth_index[mask])) for mask in masks]
    return np.array(sorted(set.intersection(*present)), dtype=int) if present else np.array([])


def bootstrap_p(values: list[float]) -> float:
    """Two-sided bootstrap p-value for "the difference is zero": twice the smaller tail.

    Consistent with the percentile interval: p < 0.05 exactly when the 95% interval excludes
    zero, up to resampling granularity. NaN resamples are dropped as in ``_percentiles``.
    """
    usable = np.array([value for value in values if not math.isnan(value)])
    if usable.size == 0:
        return float("nan")
    tail = min(float((usable <= 0).mean()), float((usable >= 0).mean()))
    return min(1.0, 2 * tail)


def usable_share(values: list[float]) -> float:
    """Fraction of resamples that produced a defined value (the rest were NaN and dropped)."""
    if not values:
        return float("nan")
    return float(np.mean([not math.isnan(value) for value in values]))


def holm(p_values: list[float]) -> list[float]:
    """Holm step-down adjusted p-values. NaN entries stay NaN and do not count toward m."""
    indexed = [(p, i) for i, p in enumerate(p_values) if not math.isnan(p)]
    m = len(indexed)
    adjusted = [float("nan")] * len(p_values)
    running = 0.0
    for rank, (p, i) in enumerate(sorted(indexed)):
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[i] = running
    return adjusted


def _percentiles(values: list[float], level: float = CI_LEVEL) -> tuple[float, float]:
    """Percentile interval over the resamples that produced a defined value.

    Resamples that return NaN are dropped rather than propagated. For the contrasts, where the
    claims live, the share of usable resamples is carried as ``<metric>_usable`` (S05 finding
    7), so an interval built on a fraction of the evidence is visible as such.
    """
    usable = np.array([value for value in values if not math.isnan(value)])
    if usable.size == 0:
        return float("nan"), float("nan")
    tail = (1 - level) / 2 * 100
    return float(np.percentile(usable, tail)), float(np.percentile(usable, 100 - tail))


def bootstrap_stratum(
    audit: AuditFrame,
    mask: np.ndarray,
    *,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, tuple[float, float]]:
    """Percentile intervals for one stratum, resampling cases inside it with replacement.

    The stratum's size is held fixed: a 27-case stratum is resampled to 27 cases every time.
    The interval therefore answers "how much would this number move if these 27 people were a
    different 27 people like them", which is the question the audit asks, and not "how much
    would it move if the stratum were a different size", which the stratifying label decides.
    """
    indices = np.flatnonzero(mask)
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {metric: [] for metric in METRICS}

    for _ in range(n_bootstrap):
        picked = rng.choice(indices, size=indices.size, replace=True)
        values = metrics_for(
            audit.truth_index[picked], audit.predicted_index[picked], audit.probabilities[picked]
        )
        for metric in METRICS:
            draws[metric].append(values[metric])

    return {metric: _percentiles(draws[metric]) for metric in METRICS}


def bootstrap_gap(
    audit: AuditFrame,
    light_mask: np.ndarray,
    dark_mask: np.ndarray,
    *,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
    classes: np.ndarray | None = None,
) -> dict[str, tuple[float, float]]:
    """Percentile intervals for the lightest-minus-darkest gap.

    The two strata are resampled independently and the difference taken within each
    resample, so the interval carries the uncertainty of both ends. Because they are disjoint
    sets of cases, independent resampling is the right dependence structure: no case can land
    in both.
    """
    light = np.flatnonzero(light_mask)
    dark = np.flatnonzero(dark_mask)
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {metric: [] for metric in METRICS}

    for _ in range(n_bootstrap):
        light_pick = rng.choice(light, size=light.size, replace=True)
        dark_pick = rng.choice(dark, size=dark.size, replace=True)
        light_values = metrics_for(
            audit.truth_index[light_pick],
            audit.predicted_index[light_pick],
            audit.probabilities[light_pick],
            classes,
        )
        dark_values = metrics_for(
            audit.truth_index[dark_pick],
            audit.predicted_index[dark_pick],
            audit.probabilities[dark_pick],
            classes,
        )
        for metric in METRICS:
            draws[metric].append(light_values[metric] - dark_values[metric])

    return {metric: _percentiles(draws[metric]) for metric in METRICS}


def ends(audit: AuditFrame, label: str) -> tuple[np.ndarray, np.ndarray]:
    """Masks for the lightest and darkest strata of ``label``. NA tone is in neither."""
    bins = audit.frame[f"{label}_bin"]
    order = list(bins.cat.categories)
    return (bins == order[0]).to_numpy(), (bins == order[-1]).to_numpy()


def gap_point(
    audit: AuditFrame, label: str, classes: np.ndarray | None = None
) -> dict[str, float]:
    """Lightest-minus-darkest gap for one label, no interval."""
    light, dark = ends(audit, label)
    light_values = metrics_for(*audit.subset(light), classes)
    dark_values = metrics_for(*audit.subset(dark), classes)
    return {metric: light_values[metric] - dark_values[metric] for metric in METRICS}


def bootstrap_gap_contrast(
    audit: AuditFrame,
    label_a: str,
    label_b: str,
    *,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
    classes: np.ndarray | None = None,
    return_p: bool = False,
):
    """Interval on the *difference between two labels' gaps*, paired on the same cases.

    This is the project's actual inferential claim and it needs its own interval. Reading two
    gap intervals side by side and noting that they do not overlap -- or worse, that they do
    -- says nothing reliable about whether they differ from each other. The quantity to test
    is ``gap(label_a) - gap(label_b)``, and an interval on it that excludes zero is what
    licenses the sentence "the fairness verdict moves with the stratifying label".

    **The resampling scheme here is deliberately different from** ``bootstrap_stratum``.
    There, stratum sizes are held fixed because membership is given by the label and is not
    the thing under study. Here membership *is* the thing under study: the same case can sit
    in the lightest stratum under one label and the darkest under another, which is the whole
    phenomenon. So one bootstrap sample of cases is drawn and *both* labels' gaps are
    recomputed on that same sample, letting the strata fall where the two labels put them.
    Pairing matters: the two gaps are computed on identical cases every resample, so the
    interval reflects how much the labels disagree rather than the sum of two independent
    sampling errors.

    Run this on ``sample="complete"``, where every case carries all four labels (D-017).
    On the full sample the two labels cover different cases and a difference between them
    confounds measurement with who was measured.
    """
    rng = np.random.default_rng(seed)
    n = len(audit.frame)
    indices = np.arange(n)

    point_a = gap_point(audit, label_a, classes)
    point_b = gap_point(audit, label_b, classes)
    light_a, dark_a = ends(audit, label_a)
    light_b, dark_b = ends(audit, label_b)

    draws: dict[str, list[float]] = {metric: [] for metric in METRICS}
    for _ in range(n_bootstrap):
        picked = rng.choice(indices, size=n, replace=True)
        values = {}
        for name, light, dark in (("a", light_a, dark_a), ("b", light_b, dark_b)):
            light_pick = picked[light[picked]]
            dark_pick = picked[dark[picked]]
            light_values = metrics_for(
                audit.truth_index[light_pick],
                audit.predicted_index[light_pick],
                audit.probabilities[light_pick],
                classes,
            )
            dark_values = metrics_for(
                audit.truth_index[dark_pick],
                audit.predicted_index[dark_pick],
                audit.probabilities[dark_pick],
                classes,
            )
            values[name] = {
                metric: light_values[metric] - dark_values[metric] for metric in METRICS
            }
        for metric in METRICS:
            draws[metric].append(values["a"][metric] - values["b"][metric])

    out: dict[str, tuple[float, float, float]] = {}
    for metric in METRICS:
        low, high = _percentiles(draws[metric])
        out[metric] = (point_a[metric] - point_b[metric], low, high)
    if return_p:
        details = {metric: bootstrap_p(draws[metric]) for metric in METRICS}
        usable = {metric: usable_share(draws[metric]) for metric in METRICS}
        return out, details, usable
    return out


def contrast_table(
    audit: AuditFrame,
    *,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """Every pair of stratification labels, with an interval on how much their gaps differ."""
    rows = []
    for index, label_a in enumerate(TONE_LABELS):
        for label_b in TONE_LABELS[index + 1 :]:
            light_a, dark_a = ends(audit, label_a)
            light_b, dark_b = ends(audit, label_b)
            shared = shared_classes(audit, light_a, dark_a, light_b, dark_b)
            row: dict[str, object] = {
                "backbone": audit.backbone,
                "sample": audit.sample,
                "label_a": label_a,
                "label_b": label_b,
                # Denominators beside every contrast (D-023): a contrast is only as solid as
                # the thinnest of its four strata.
                "n_light_a": int(light_a.sum()),
                "n_dark_a": int(dark_a.sum()),
                "n_light_b": int(light_b.sum()),
                "n_dark_b": int(dark_b.sum()),
                "dark_a_n_classes": int(np.unique(audit.truth_index[dark_a]).size),
                "dark_b_n_classes": int(np.unique(audit.truth_index[dark_b]).size),
                "n_shared_classes": int(shared.size),
                "thin": bool(min(dark_a.sum(), dark_b.sum()) < THIN_STRATUM),
            }
            for suffix, classes in (("", None), ("_shared", shared)):
                contrast, p_values, usable = bootstrap_gap_contrast(
                    audit,
                    label_a,
                    label_b,
                    n_bootstrap=n_bootstrap,
                    seed=seed,
                    classes=classes,
                    return_p=True,
                )
                for metric in METRICS:
                    row[f"{metric}{suffix}_p"] = p_values[metric]
                    row[f"{metric}{suffix}_usable"] = usable[metric]
                    point, low, high = contrast[metric]
                    row[f"{metric}{suffix}"] = point
                    row[f"{metric}{suffix}_low"] = low
                    row[f"{metric}{suffix}_high"] = high
                    row[f"{metric}{suffix}_moves"] = bool(
                        not math.isnan(low) and not math.isnan(high) and (low > 0 or high < 0)
                    )
            rows.append(row)
    table = pd.DataFrame(rows)

    # Holm within this backbone, sample and label space (D-029), fixed before any result.
    for suffix in ("", "_shared"):
        columns = [f"{metric}{suffix}_p" for metric in HOLM_METRICS]
        flat = table[columns].to_numpy().ravel().tolist()
        adjusted = np.array(holm(flat)).reshape(len(table), len(columns))
        for j, metric in enumerate(HOLM_METRICS):
            table[f"{metric}{suffix}_p_holm"] = adjusted[:, j]
            table[f"{metric}{suffix}_moves_holm"] = adjusted[:, j] < ALPHA
    return table


# --------------------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------------------


def missingness(audit: AuditFrame, label: str) -> dict[str, int]:
    """Counts of each missingness reason for one label, within this audit sample (D-013)."""
    column = f"{label}_status"
    statuses = audit.frame[column].astype("string").value_counts()
    return {reason: int(statuses.get(reason, 0)) for reason in MISSINGNESS_REASONS}


def stratum_table(
    audit: AuditFrame,
    label: str,
    *,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """One row per stratum of ``label``, plus a ``gap`` row, every metric with an interval."""
    bins = audit.frame[f"{label}_bin"]
    order = list(bins.cat.categories)
    reasons = missingness(audit, label)

    rows = []
    masks: dict[str, np.ndarray] = {}
    for stratum in order:
        mask = (bins == stratum).to_numpy()
        masks[stratum] = mask
        point = metrics_for(*audit.subset(mask))
        intervals = (
            bootstrap_stratum(audit, mask, n_bootstrap=n_bootstrap, seed=seed)
            if mask.sum() > 1
            else {metric: (float("nan"), float("nan")) for metric in METRICS}
        )
        row: dict[str, object] = {
            "backbone": audit.backbone,
            "sample": audit.sample,
            "label": label,
            "stratum": stratum,
            "n": int(mask.sum()),
            "thin": bool(mask.sum() < THIN_STRATUM),
            "n_classes_present": point["n_classes_present"],
            "n_auc_classes": point["n_auc_classes"],
        }
        for metric in METRICS:
            row[metric] = point[metric]
            row[f"{metric}_low"], row[f"{metric}_high"] = intervals[metric]
        rows.append(row | reasons)

    light, dark = order[0], order[-1]
    gap_point = {
        metric: metrics_for(*audit.subset(masks[light]))[metric]
        - metrics_for(*audit.subset(masks[dark]))[metric]
        for metric in METRICS
    }
    gap_intervals = bootstrap_gap(
        audit, masks[light], masks[dark], n_bootstrap=n_bootstrap, seed=seed
    )
    gap_row: dict[str, object] = {
        "backbone": audit.backbone,
        "sample": audit.sample,
        "label": label,
        "stratum": f"gap ({light} - {dark})",
        "n": int(masks[light].sum() + masks[dark].sum()),
        "thin": bool(masks[dark].sum() < THIN_STRATUM),
        # A gap has no single class count: carry both ends' counts and the shared space.
        "n_classes_present": float("nan"),
        "n_auc_classes": float("nan"),
        "light_n_classes": int(np.unique(audit.truth_index[masks[light]]).size),
        "dark_n_classes": int(np.unique(audit.truth_index[masks[dark]]).size),
    }
    for metric in METRICS:
        gap_row[metric] = gap_point[metric]
        gap_row[f"{metric}_low"], gap_row[f"{metric}_high"] = gap_intervals[metric]

    shared = shared_classes(audit, masks[light], masks[dark])
    gap_row["n_shared_classes"] = int(shared.size)
    light_shared = metrics_for(*audit.subset(masks[light]), shared)
    dark_shared = metrics_for(*audit.subset(masks[dark]), shared)
    shared_intervals = bootstrap_gap(
        audit, masks[light], masks[dark], n_bootstrap=n_bootstrap, seed=seed, classes=shared
    )
    for metric in METRICS:
        gap_row[f"{metric}_shared"] = light_shared[metric] - dark_shared[metric]
        gap_row[f"{metric}_shared_low"], gap_row[f"{metric}_shared_high"] = shared_intervals[
            metric
        ]
    rows.append(gap_row | reasons)

    return pd.DataFrame(rows)


def compare_labels(
    backbone: str,
    *,
    sample: str = "all",
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
    root: Path | None = None,
    tidy: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """The deliverable: one table per stratification label, stacked for side-by-side reading."""
    audit = audit_frame(backbone, sample=sample, root=root, tidy=tidy)
    return pd.concat(
        [
            stratum_table(audit, label, n_bootstrap=n_bootstrap, seed=seed)
            for label in TONE_LABELS
        ],
        ignore_index=True,
    )


def gaps_only(table: pd.DataFrame) -> pd.DataFrame:
    """Just the gap rows: the comparison the project exists to make."""
    return table[table["stratum"].str.startswith("gap")].reset_index(drop=True)


def format_interval(point: float, low: float, high: float) -> str:
    if math.isnan(point):
        return "undefined"
    if math.isnan(low):
        return f"{point:+.3f} [no interval]"
    return f"{point:+.3f} [{low:+.3f}, {high:+.3f}]"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--sample", default="all", choices=("all", "complete"))
    parser.add_argument("--bootstrap", type=int, default=N_BOOTSTRAP)
    args = parser.parse_args(argv)

    table = compare_labels(args.backbone, sample=args.sample, n_bootstrap=args.bootstrap)
    path = fairness_path(args.backbone)
    existing = pd.read_parquet(path) if path.exists() else None
    if existing is not None:
        existing = existing[existing["sample"] != args.sample]
        table = pd.concat([existing, table], ignore_index=True)
    table.to_parquet(path, index=False)

    print(f"wrote {path}  (sample={args.sample}, backbone={args.backbone})\n")
    for label in TONE_LABELS:
        rows = table[(table["label"] == label) & (table["sample"] == args.sample)]
        print(f"--- {label} ---")
        for _, row in rows.iterrows():
            flag = "  <- thin" if row["thin"] and not str(row["stratum"]).startswith("gap") else ""
            print(
                f"  {row['stratum']!s:22s} n={int(row['n']):5d}  "
                f"bal.acc {format_interval(row['balanced_accuracy'], row['balanced_accuracy_low'], row['balanced_accuracy_high'])}  "
                f"macroAUC {format_interval(row['macro_auc'], row['macro_auc_low'], row['macro_auc_high'])}{flag}"
            )
        first = rows.iloc[0]
        print(
            "  missingness: "
            + ", ".join(f"{reason}={int(first[reason])}" for reason in MISSINGNESS_REASONS)
            + "\n"
        )

    if args.sample == "complete":
        audit = audit_frame(args.backbone, sample="complete")
        contrasts = contrast_table(audit, n_bootstrap=args.bootstrap)
        contrasts.to_parquet(contrast_path(args.backbone), index=False)
        print("--- does the verdict move? gap(a) - gap(b), paired on the same 1,412 cases ---")
        for _, row in contrasts.iterrows():
            print(
                f"  {row['label_a']:15s} vs {row['label_b']:15s} dark n "
                f"{int(row['n_dark_a'])}/{int(row['n_dark_b'])}"
            )
            for metric in HOLM_METRICS:
                flags = [
                    name
                    for name, column in (
                        ("all", f"{metric}_moves"),
                        ("shared", f"{metric}_shared_moves"),
                        ("holm", f"{metric}_moves_holm"),
                        ("holm-shared", f"{metric}_shared_moves_holm"),
                    )
                    if row[column]
                ]
                survives = len(flags) == 4
                print(
                    f"    {metric:17s} {format_interval(row[metric], row[f'{metric}_low'], row[f'{metric}_high'])}"
                    f"  shared {format_interval(row[f'{metric}_shared'], row[f'{metric}_shared_low'], row[f'{metric}_shared_high'])}"
                    f"  clears: {','.join(flags) or '-'}{'  <- SURVIVES D-026+D-029' if survives else ''}"
                )
        print(f"\nwrote {contrast_path(args.backbone)}")
    else:
        print(
            "(the label contrast is only computed on --sample complete, where all four "
            "labels cover the same cases; see bootstrap_gap_contrast)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
