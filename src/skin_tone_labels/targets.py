"""The prediction target and the fixed evaluation split.

Written before any model so that S04 and the Streamlit app read exactly the same split and
the same label space. Everything here is pre-registered in ``DECISIONS.md`` (D-017 to D-019)
and seeded; nothing may be re-cut after model results are seen.

The classifier exists only to be audited (D-001). It does not need to be good. What it does
need is to be the kind of model people actually build: a fixed condition vocabulary, an
``Other`` bucket for everything outside it, and a soft target taken from the dermatologists'
weighted differential rather than a single forced diagnosis.
"""

from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .harmonize import TONE_LABELS

#: Number of named conditions, D-018. Chosen before any model ran, on class sizes alone:
#: K=10 leaves one named class under 50 cases, K=15 leaves six and drops the smallest to 13.
CONDITION_VOCAB_SIZE = 10

#: Everything outside the vocabulary. It takes whatever soft mass is left over, so no case is
#: dropped and no probability is renormalised away. It is the largest single class at ~45%,
#: which is why balanced accuracy and macro AUC are the metrics downstream, never raw accuracy.
OTHER_CLASS = "Other"

SPLIT_SEED = 20261231
N_FOLDS = 5


def parse_differential(value: str) -> dict[str, float]:
    """``"{'Eczema': 0.41, 'Psoriasis': 0.41}"`` -> a dict.

    ``ast.literal_eval`` only, never ``eval``: this is a string out of a downloaded CSV.
    """
    parsed = ast.literal_eval(value)
    if not isinstance(parsed, dict):
        raise TypeError(f"expected a dict literal, got {type(parsed).__name__}")
    return {str(k): float(v) for k, v in parsed.items()}


def differentials(tidy: pd.DataFrame) -> pd.Series:
    """Parsed weighted differential for every case that carries one, as an object Series.

    ``dtype=object`` is load-bearing. Letting pandas infer a dtype for a Series of dicts
    gives a pyarrow struct, which unions the key sets of every row -- all 370 condition names
    -- and fills each row's absent keys with ``None``. A two-condition differential comes
    back with 370 entries, 368 of them None. Construct the Series explicitly instead.
    """
    labelled = tidy.loc[tidy["has_condition_label"], "weighted_skin_condition_label"]
    parsed = [parse_differential(value) for value in labelled]
    series = pd.Series(parsed, index=labelled.index, dtype=object, name="differential")
    if series.size and len(series.iloc[0]) > 64:
        raise AssertionError(
            "a differential came back with more keys than any case has conditions; pandas "
            "inferred a struct dtype again. dtype=object is required here."
        )
    return series


def condition_vocabulary(
    tidy: pd.DataFrame, size: int = CONDITION_VOCAB_SIZE
) -> list[str]:
    """The ``size`` most frequent conditions by top-of-differential count.

    Ties are broken by frequency then by name, so the vocabulary is a pure function of the
    data and does not depend on dict ordering.
    """
    leading = Counter(
        max(d.items(), key=lambda item: (item[1], item[0]))[0] for d in differentials(tidy)
    )
    ranked = sorted(leading.items(), key=lambda item: (-item[1], item[0]))
    return [name for name, _ in ranked[:size]]


def soft_targets(tidy: pd.DataFrame, vocabulary: list[str] | None = None) -> pd.DataFrame:
    """Case-by-class soft target. Rows sum to 1 and every labelled case appears.

    The dermatologists' weights are used as given; mass on conditions outside the vocabulary
    accumulates in ``Other`` rather than being redistributed, so a case whose differential is
    mostly off-vocabulary is correctly represented as mostly ``Other``.
    """
    vocabulary = condition_vocabulary(tidy) if vocabulary is None else list(vocabulary)
    columns = [*vocabulary, OTHER_CLASS]
    parsed = differentials(tidy)

    matrix = np.zeros((len(parsed), len(columns)), dtype=float)
    for row, weights in enumerate(parsed):
        total = sum(weights.values())
        if total <= 0:
            raise ValueError(f"case {parsed.index[row]} has a differential summing to {total}")
        for column, condition in enumerate(vocabulary):
            matrix[row, column] = weights.get(condition, 0.0) / total
        matrix[row, -1] = max(0.0, 1.0 - matrix[row, :-1].sum())

    frame = pd.DataFrame(matrix, index=parsed.index, columns=columns)
    frame.index.name = "case_id"
    return frame


def hard_labels(soft: pd.DataFrame) -> pd.Series:
    """The single class each case is scored against: the top of its soft target.

    Metrics need one label per case, but the model is trained on the full soft target. The
    two are deliberately not the same thing, and the gap is part of what makes this model
    representative rather than good.

    Ties for the top are broken toward the class with the **most soft-target mass over the
    whole dataset** (D-028), i.e. the prevalence prior. Plain ``argmax`` broke them by column
    order, and ``Other`` is the last column, so all 270 ties involving ``Other`` went to a
    named condition and inflated the named classes in the evaluation truth (D-027). Mass is
    a property of the soft targets alone, so the rule cannot depend on any model output.
    """
    matrix = soft.to_numpy()
    top = matrix.max(axis=1, keepdims=True)
    tied = np.isclose(matrix, top, rtol=0.0, atol=1e-9)
    mass = matrix.sum(axis=0)
    labels = np.where(tied, mass, -np.inf).argmax(axis=1)
    return pd.Series(
        pd.Categorical([soft.columns[i] for i in labels], categories=list(soft.columns)),
        index=soft.index,
        name="condition",
    )


def make_split(
    labels: pd.Series, *, n_folds: int = N_FOLDS, seed: int = SPLIT_SEED
) -> pd.Series:
    """Assign each case a cross-validation fold, stratified by condition.

    **Stratified by condition, never by tone label** (D-019). Balancing folds on skin tone
    would equalise the thing the audit is supposed to measure, and the tone labels disagree
    with each other anyway, so there is no single tone variable to balance on.

    One case is one unit. A case holds up to three images and they never land in different
    folds; see ``features.py``, which pools to the case before this is applied.
    """
    from sklearn.model_selection import StratifiedKFold

    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = pd.Series(-1, index=labels.index, dtype=int, name="fold")
    placeholder = np.zeros(len(labels))
    for fold, (_, held_out) in enumerate(splitter.split(placeholder, labels.to_numpy())):
        folds.iloc[held_out] = fold
    if (folds < 0).any():
        raise AssertionError("some case was left out of every fold")
    return folds


def split_path(root: Path | None = None) -> Path:
    from .load import data_dir

    return (data_dir() if root is None else root) / "split.parquet"


def build_split_frame(tidy: pd.DataFrame, *, seed: int = SPLIT_SEED) -> pd.DataFrame:
    """The frame everything downstream reads: case, fold, condition, soft target, tone labels.

    Carrying the tone labels here means S04 never re-joins against ``harmonize()`` and so
    cannot quietly end up with a different denominator than the model was scored on.
    """
    soft = soft_targets(tidy)
    labels = hard_labels(soft)
    frame = pd.DataFrame(
        {
            "case_id": soft.index.astype("string"),
            "fold": make_split(labels, seed=seed).to_numpy(),
            "condition": labels.to_numpy(),
        },
        index=soft.index,
    )
    frame = frame.join(soft.add_prefix("p_"))
    tone = tidy.loc[soft.index, TONE_LABELS + [f"{label}_bin" for label in TONE_LABELS]]
    return frame.join(tone)


def save_split(tidy: pd.DataFrame, *, root: Path | None = None) -> Path:
    """Write the split once. Refuses to overwrite: a moved split invalidates every result."""
    path = split_path(root)
    if path.exists():
        raise FileExistsError(
            f"{path} already exists. The split is fixed (D-019); delete it deliberately and "
            "record why in DECISIONS.md if it genuinely has to change."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    build_split_frame(tidy).to_parquet(path)
    return path


def refresh_tone_labels(tidy: pd.DataFrame, *, root: Path | None = None) -> pd.DataFrame:
    """Rewrite only the tone columns of the saved split, proving nothing else moved.

    The split is fixed (D-019) and ``save_split`` refuses to overwrite it. A correction to how
    a tone label is *derived* (D-024 fixed the D-012 tie rule) still has to reach the split,
    because the split carries the tone labels so that S04 cannot re-join against a different
    denominator. Folds depend only on the condition labels, so a tone-only correction leaves
    them untouched. This rebuilds the frame, **asserts** that case ids, folds, conditions and
    soft targets are identical to the saved file, and only then replaces the tone columns.
    If anything but tone differs, it raises and writes nothing.

    Returns the rows whose tone values changed, for the decision record.
    """
    path = split_path(root)
    saved = load_split(root=root)
    rebuilt = build_split_frame(tidy)
    rebuilt = rebuilt.set_index(rebuilt["case_id"].astype("string"), drop=False)

    fixed = ["case_id", "fold", "condition"] + [c for c in saved.columns if c.startswith("p_")]
    if not saved.index.equals(rebuilt.index):
        raise AssertionError("the rebuilt split has different cases or a different order")
    for column in fixed:
        if not saved[column].equals(rebuilt[column]):
            raise AssertionError(f"{column} differs: this is not a tone-only change")

    tone = TONE_LABELS + [f"{label}_bin" for label in TONE_LABELS]
    changed = saved[TONE_LABELS].astype("Float64").compare(rebuilt[TONE_LABELS].astype("Float64"))
    refreshed = saved.copy()
    for column in tone:
        refreshed[column] = rebuilt[column]
    refreshed.reset_index(drop=True).to_parquet(path)
    return changed


def load_split(*, root: Path | None = None) -> pd.DataFrame:
    path = split_path(root)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run skin_tone_labels.targets.save_split first.")
    frame = pd.read_parquet(path)
    return frame.set_index(frame["case_id"].astype("string"), drop=False)
