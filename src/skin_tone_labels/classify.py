"""The linear probe, trained on frozen features and the dermatologists' soft target.

Deliberately ordinary (D-001): a single linear layer on frozen embeddings, cross-validated
on the fixed split, with no tuning against any fairness result. It is not meant to be good.
It is meant to be the sort of model a competent team ships, so that auditing it says
something about auditing real models.

Trained with soft cross-entropy against the weighted differential rather than a forced single
diagnosis, because the differential is what the dermatologists actually produced: 2,409 of
3,061 cases were graded by one rater and 652 by three, and 1,241 differentials name three
conditions. Collapsing that to one label would invent certainty the data does not have.

Writes ``data/preds_<backbone>.parquet``: one row per case, out-of-fold predicted
probabilities for all eleven classes. **Everything downstream reads that file**, never a
model object, so S04 and the app cannot accidentally score on training-fold predictions.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .features import feature_columns, features_path, load_features
from .load import data_dir
from .targets import OTHER_CLASS, load_split

PROBE_SEED = 20261231
EPOCHS = 200
LEARNING_RATE = 0.01
WEIGHT_DECAY = 1e-4


def preds_path(backbone: str, *, root: Path | None = None) -> Path:
    return (data_dir() if root is None else root) / f"preds_{backbone}.parquet"


def class_columns(split: pd.DataFrame) -> list[str]:
    """The soft-target columns, in the fixed order the probe's outputs follow."""
    return [column for column in split.columns if column.startswith("p_")]


def class_names(split: pd.DataFrame) -> list[str]:
    return [column.removeprefix("p_") for column in class_columns(split)]


@dataclass(frozen=True)
class ProbeReport:
    """What the probe achieved overall. Not per stratum: that is S04's job, with intervals."""

    backbone: str
    n_cases: int
    n_classes: int
    n_features: int
    accuracy: float
    balanced_accuracy: float
    macro_auc: float
    top_3_accuracy: float
    majority_baseline: float


def _standardise(train: np.ndarray, apply_to: list[np.ndarray]) -> list[np.ndarray]:
    """Z-score using the training fold's statistics only. Fitting on all of it leaks."""
    mean = train.mean(axis=0, keepdims=True)
    scale = train.std(axis=0, keepdims=True)
    scale[scale == 0] = 1.0
    return [(matrix - mean) / scale for matrix in apply_to]


def _fit_fold(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    *,
    seed: int,
    epochs: int = EPOCHS,
) -> np.ndarray:
    """One linear layer, soft cross-entropy, full-batch LBFGS-free Adam. Returns test probs."""
    import torch

    torch.manual_seed(seed)
    features = torch.from_numpy(x_train.astype(np.float32))
    targets = torch.from_numpy(y_train.astype(np.float32))
    layer = torch.nn.Linear(features.shape[1], targets.shape[1])
    optimiser = torch.optim.Adam(
        layer.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )

    with torch.enable_grad():
        for _ in range(epochs):
            optimiser.zero_grad()
            log_probabilities = torch.log_softmax(layer(features), dim=1)
            # Soft cross-entropy: sum_c target_c * -log p_c, averaged over cases.
            loss = -(targets * log_probabilities).sum(dim=1).mean()
            loss.backward()
            optimiser.step()

    with torch.no_grad():
        return (
            torch.softmax(layer(torch.from_numpy(x_test.astype(np.float32))), dim=1)
            .numpy()
            .astype(np.float64)
        )


def cross_validate(
    backbone: str,
    *,
    root: Path | None = None,
    seed: int = PROBE_SEED,
    epochs: int = EPOCHS,
) -> pd.DataFrame:
    """Out-of-fold predicted probabilities for every case with features.

    The split comes from ``targets.load_split`` and is never recomputed here, so the probe
    cannot be scored on a fold it trained on and S04 reads the identical partition.
    """
    split = load_split(root=root)
    features = load_features(backbone, root=root)
    shared = split.index.intersection(features.index)
    if len(shared) == 0:
        raise ValueError("no cases have both a split row and features")

    split = split.loc[shared]
    features = features.loc[shared]
    columns = feature_columns(features)
    x = features[columns].to_numpy(dtype=np.float64)
    y = split[class_columns(split)].to_numpy(dtype=np.float64)
    folds = split["fold"].to_numpy()

    predictions = np.zeros_like(y)
    for fold in sorted(set(folds)):
        is_test = folds == fold
        x_train_raw, x_test_raw = x[~is_test], x[is_test]
        x_train, x_test = _standardise(x_train_raw, [x_train_raw, x_test_raw])
        predictions[is_test] = _fit_fold(
            x_train, y[~is_test], x_test, seed=seed + fold, epochs=epochs
        )

    frame = pd.DataFrame(
        predictions,
        index=shared,
        columns=[f"pred_{name}" for name in class_names(split)],
    )
    frame.insert(0, "case_id", shared.astype("string"))
    frame.insert(1, "fold", folds)
    frame.insert(2, "condition", split["condition"].to_numpy())
    frame.insert(3, "n_images", features["n_images"].to_numpy())
    frame["predicted"] = [class_names(split)[i] for i in predictions.argmax(axis=1)]
    return frame


def macro_ovr_auc(truth_index: np.ndarray, probabilities: np.ndarray) -> float:
    """Mean one-vs-rest AUC over the classes that have both a positive and a negative case.

    Computed class by class rather than through ``multi_class="ovr"`` so that a class with no
    support in a subset is *skipped and countable*, instead of raising or being silently
    renormalised away. S04 slices this by stratum, where the darkest Monk-India stratum holds
    27 cases and most classes will be empty, so this path is the normal one, not the edge case.
    """
    from sklearn.metrics import roc_auc_score

    scores = []
    for index in range(probabilities.shape[1]):
        positive = truth_index == index
        if positive.all() or not positive.any():
            continue
        scores.append(float(roc_auc_score(positive.astype(int), probabilities[:, index])))
    return float(np.mean(scores)) if scores else float("nan")


def evaluate(predictions: pd.DataFrame, backbone: str) -> ProbeReport:
    """Overall quality only, as a sanity check that the probe learned anything at all."""
    from sklearn.metrics import balanced_accuracy_score

    names = [c.removeprefix("pred_") for c in predictions.columns if c.startswith("pred_")]
    probabilities = predictions[[f"pred_{name}" for name in names]].to_numpy()
    truth = predictions["condition"].astype(str).to_numpy()
    predicted = predictions["predicted"].astype(str).to_numpy()

    order = {name: i for i, name in enumerate(names)}
    truth_index = np.array([order[value] for value in truth])
    ranks = (-probabilities).argsort(axis=1)
    top_3 = np.mean([truth_index[i] in ranks[i, :3] for i in range(len(truth_index))])
    macro_auc = macro_ovr_auc(truth_index, probabilities)
    majority = float(pd.Series(truth).value_counts(normalize=True).iloc[0])

    return ProbeReport(
        backbone=backbone,
        n_cases=len(predictions),
        n_classes=len(names),
        n_features=0,
        accuracy=float((truth == predicted).mean()),
        balanced_accuracy=float(balanced_accuracy_score(truth, predicted)),
        macro_auc=macro_auc,
        top_3_accuracy=float(top_3),
        majority_baseline=majority,
    )


def load_predictions(backbone: str, *, root: Path | None = None) -> pd.DataFrame:
    path = preds_path(backbone, root=root)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run: python -m skin_tone_labels.classify --backbone {backbone}"
        )
    frame = pd.read_parquet(path)
    return frame.set_index(frame["case_id"].astype("string"), drop=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args(argv)

    if not features_path(args.backbone).exists():
        print(f"no features for {args.backbone}; run skin_tone_labels.features first")
        return 1

    predictions = cross_validate(args.backbone, epochs=args.epochs)
    path = preds_path(args.backbone)
    predictions.to_parquet(path, index=False)
    report = evaluate(predictions, args.backbone)

    print(f"wrote {path} {predictions.shape}")
    print(f"  cases              {report.n_cases}")
    print(f"  classes            {report.n_classes} (largest is {OTHER_CLASS})")
    print(f"  accuracy           {report.accuracy:.3f}  (majority {report.majority_baseline:.3f})")
    print(f"  balanced accuracy  {report.balanced_accuracy:.3f}")
    print(f"  macro AUC          {report.macro_auc:.3f}")
    print(f"  top-3 accuracy     {report.top_3_accuracy:.3f}")
    print("  (D-001: this only has to be representative, not good. Do not tune it.)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
