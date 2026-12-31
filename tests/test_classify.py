"""Offline tests for feature plumbing and the linear probe.

Run on synthetic features so no model is downloaded and no image is read. What these check
is the part that would silently poison every downstream number: fold leakage, scaler leakage,
and whether predictions are genuinely out-of-fold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from skin_tone_labels.classify import (
    _fit_fold,
    _standardise,
    class_columns,
    class_names,
    cross_validate,
    evaluate,
    load_predictions,
    macro_ovr_auc,
    preds_path,
)
from skin_tone_labels.features import (
    BACKBONES,
    cached_image_path,
    feature_columns,
    image_manifest,
)

CLASSES = ["A", "B", "Other"]


def write_fixtures(root, n: int = 150, n_features: int = 12, seed: int = 0):
    """A split file and a features file whose features actually predict the condition."""
    rng = np.random.default_rng(seed)
    labels = np.array([CLASSES[i % 3] for i in range(n)])
    case_ids = [f"case{i}" for i in range(n)]

    centre = {name: rng.normal(size=n_features) * 3 for name in CLASSES}
    matrix = np.vstack([centre[label] + rng.normal(scale=0.5, size=n_features) for label in labels])

    soft = pd.DataFrame(0.0, index=case_ids, columns=[f"p_{name}" for name in CLASSES])
    for case_id, label in zip(case_ids, labels, strict=True):
        soft.loc[case_id, f"p_{label}"] = 1.0

    split = pd.DataFrame(
        {"case_id": case_ids, "fold": [i % 5 for i in range(n)], "condition": labels},
        index=case_ids,
    ).join(soft)
    for column in ("fst_self", "monk_us"):
        split[column] = rng.integers(1, 6, size=n).astype(float)
    root.mkdir(parents=True, exist_ok=True)
    split.to_parquet(root / "split.parquet")

    features = pd.DataFrame(
        matrix, index=case_ids, columns=[f"f{i:04d}" for i in range(n_features)]
    )
    features.insert(0, "n_images", 1)
    features.insert(0, "case_id", case_ids)
    features.to_parquet(root / "features_resnet50.parquet", index=False)
    return split, features


# --- plumbing ---------------------------------------------------------------------------


def test_backbone_registry_is_coherent() -> None:
    assert set(BACKBONES) == {"resnet50", "clip-vit-b32", "dinov2-small"}
    for name, backbone in BACKBONES.items():
        assert backbone.name == name
        assert backbone.dimension > 0
        assert backbone.note


def test_feature_columns_picks_only_the_embedding_columns() -> None:
    frame = pd.DataFrame(columns=["case_id", "n_images", "f0000", "f0001", "fold"])
    assert feature_columns(frame) == ["f0000", "f0001"]


def test_cached_image_path_is_keyed_by_case_and_index(tmp_path) -> None:
    path = cached_image_path("-123", 2, root=tmp_path)
    assert path.name == "-123_2.jpg"
    assert path.parent.name == "images"


def test_class_columns_and_names_stay_in_step(tmp_path) -> None:
    split, _ = write_fixtures(tmp_path)
    assert class_columns(split) == [f"p_{name}" for name in CLASSES]
    assert class_names(split) == CLASSES


# --- leakage ------------------------------------------------------------------------------


def test_standardise_uses_only_the_training_folds_statistics() -> None:
    train = np.array([[0.0, 10.0], [2.0, 20.0]])
    test = np.array([[100.0, 100.0]])
    scaled_train, scaled_test = _standardise(train, [train, test])
    assert scaled_train.mean(axis=0) == pytest.approx([0.0, 0.0])
    # If the test fold had been included, this could not be far outside the training range.
    assert abs(scaled_test[0, 0]) > 50


def test_standardise_survives_a_constant_feature() -> None:
    train = np.array([[1.0, 5.0], [1.0, 7.0]])
    scaled, = _standardise(train, [train])
    assert np.isfinite(scaled).all()


def test_probe_learns_a_separable_problem() -> None:
    rng = np.random.default_rng(1)
    x = np.vstack([rng.normal(-4, 0.5, (80, 6)), rng.normal(4, 0.5, (80, 6))])
    y = np.vstack([np.tile([1.0, 0.0], (80, 1)), np.tile([0.0, 1.0], (80, 1))])
    probabilities = _fit_fold(x, y, x, seed=0)
    assert (probabilities.argmax(axis=1) == y.argmax(axis=1)).mean() > 0.95


def test_probe_respects_a_soft_target() -> None:
    """Given a target of exactly 0.5/0.5 everywhere, it must not become confident."""
    rng = np.random.default_rng(2)
    x = rng.normal(size=(200, 5))
    y = np.tile([0.5, 0.5], (200, 1))
    probabilities = _fit_fold(x, y, x, seed=0)
    assert probabilities.max() < 0.75


def test_cross_validate_predictions_are_out_of_fold(tmp_path) -> None:
    split, _ = write_fixtures(tmp_path)
    predictions = cross_validate("resnet50", root=tmp_path, epochs=120)
    assert len(predictions) == len(split)
    assert list(predictions["fold"]) == list(split["fold"])
    assert set(predictions["predicted"]) <= set(CLASSES)
    probabilities = predictions[[f"pred_{name}" for name in CLASSES]].to_numpy()
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_cross_validate_beats_chance_on_separable_fixtures(tmp_path) -> None:
    write_fixtures(tmp_path)
    predictions = cross_validate("resnet50", root=tmp_path, epochs=200)
    report = evaluate(predictions, "resnet50")
    assert report.accuracy > 0.8
    assert report.accuracy > report.majority_baseline


def test_cross_validate_is_seeded(tmp_path) -> None:
    write_fixtures(tmp_path)
    first = cross_validate("resnet50", root=tmp_path, epochs=50)
    second = cross_validate("resnet50", root=tmp_path, epochs=50)
    pd.testing.assert_frame_equal(first, second)


def test_cross_validate_cannot_score_a_case_it_has_no_features_for(tmp_path) -> None:
    write_fixtures(tmp_path, n=150)
    features = pd.read_parquet(tmp_path / "features_resnet50.parquet").iloc[:100]
    features.to_parquet(tmp_path / "features_resnet50.parquet", index=False)
    predictions = cross_validate("resnet50", root=tmp_path, epochs=50)
    assert len(predictions) == 100, "cases without features must be absent, not imputed"


# --- reporting -------------------------------------------------------------------------------


def test_evaluate_reports_a_perfect_model_as_perfect(tmp_path) -> None:
    frame = pd.DataFrame(
        {
            "case_id": ["a", "b", "c", "d"],
            "condition": ["A", "B", "A", "B"],
            "pred_A": [0.9, 0.1, 0.8, 0.2],
            "pred_B": [0.1, 0.9, 0.2, 0.8],
            "predicted": ["A", "B", "A", "B"],
        }
    )
    report = evaluate(frame, "resnet50")
    assert report.accuracy == pytest.approx(1.0)
    assert report.balanced_accuracy == pytest.approx(1.0)
    assert report.macro_auc == pytest.approx(1.0)


def test_evaluate_reports_the_majority_baseline_beside_accuracy(tmp_path) -> None:
    """Other is ~45% of cases, so accuracy alone would flatter a model that always says Other."""
    write_fixtures(tmp_path)
    report = evaluate(cross_validate("resnet50", root=tmp_path, epochs=50), "resnet50")
    assert 0.0 < report.majority_baseline < 1.0


def test_predictions_round_trip(tmp_path) -> None:
    write_fixtures(tmp_path)
    predictions = cross_validate("resnet50", root=tmp_path, epochs=50)
    predictions.to_parquet(preds_path("resnet50", root=tmp_path), index=False)
    loaded = load_predictions("resnet50", root=tmp_path)
    assert list(loaded["predicted"]) == list(predictions["predicted"])


def test_load_predictions_says_what_to_run(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="skin_tone_labels.classify"):
        load_predictions("resnet50", root=tmp_path)


@pytest.mark.network
def test_image_manifest_matches_the_case_image_counts() -> None:
    manifest = image_manifest()
    assert len(manifest) == 10407
    assert manifest["image_index"].between(1, 3).all()
    assert manifest.groupby("case_id").size().max() == 3


def test_macro_auc_skips_classes_with_no_support_instead_of_raising() -> None:
    """S04 slices by stratum, where most of eleven classes will be empty."""
    truth = np.array([0, 0, 1, 1])
    probabilities = np.array(
        [[0.8, 0.1, 0.1], [0.7, 0.2, 0.1], [0.2, 0.7, 0.1], [0.1, 0.8, 0.1]]
    )
    # Class 2 never occurs; it is skipped, and the remaining two are perfect.
    assert macro_ovr_auc(truth, probabilities) == pytest.approx(1.0)


def test_macro_auc_is_nan_when_no_class_has_both_labels() -> None:
    truth = np.array([0, 0, 0])
    probabilities = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    assert np.isnan(macro_ovr_auc(truth, probabilities))


def test_macro_auc_of_a_coin_flip_is_about_a_half() -> None:
    rng = np.random.default_rng(5)
    truth = rng.integers(0, 2, size=2000)
    probabilities = rng.random((2000, 2))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    assert macro_ovr_auc(truth, probabilities) == pytest.approx(0.5, abs=0.05)


@pytest.mark.network
def test_image_count_does_not_track_skin_tone() -> None:
    """Mean-pooling hides how many photographs a case contributed, so that count must not
    correlate with tone -- otherwise pooled features carry a tone signal by construction and
    every S04 stratum comparison is confounded.

    Measured: all |rho| < 0.03 and mean images per case is 2.12 / 2.15 / 2.14 across the three
    Monk-US bins. If this ever fails, the pooling in features.extract has to change, not this
    test.
    """
    from scipy.stats import spearmanr

    from skin_tone_labels.targets import load_split

    split = load_split()
    counts = image_manifest(split.index).groupby("case_id").size()
    n_images = split["case_id"].astype(str).map(counts)

    for column in ("monk_us", "monk_india", "fst_derm_modal", "fst_self"):
        pair = pd.DataFrame({"tone": split[column], "n": n_images}).dropna()
        rho = spearmanr(pair["tone"], pair["n"]).statistic
        assert abs(rho) < 0.05, f"{column} correlates with image count at rho={rho:.4f}"

    by_bin = pd.DataFrame({"bin": split["monk_us_bin"], "n": n_images}).dropna()
    means = by_bin.groupby("bin", observed=True)["n"].mean()
    assert means.max() - means.min() < 0.1


def test_out_of_fold_predictions_cannot_memorise_noise(tmp_path) -> None:
    """S05 finding 7: the plumbing test above would pass for a probe trained on all data.

    With pure-noise features wider than the sample, a linear probe that ever sees a test case
    memorises it (the in-sample control below confirms this happens), so leaked predictions
    score near 1.0. Genuinely out-of-fold predictions on noise must sit near chance (1/3).
    """
    from skin_tone_labels.targets import load_split

    split, _ = write_fixtures(tmp_path, n=150)
    rng = np.random.default_rng(1)
    noise = pd.DataFrame(
        rng.normal(size=(150, 400)), columns=[f"f{i:04d}" for i in range(400)]
    )
    noise.insert(0, "n_images", 1)
    noise.insert(0, "case_id", list(split["case_id"]))
    noise.to_parquet(tmp_path / "features_resnet50.parquet", index=False)

    predictions = cross_validate("resnet50", root=tmp_path, epochs=200)
    out_of_fold = float((predictions["predicted"] == predictions["condition"]).mean())

    # Control: the same probe fitted and scored on the same cases must memorise them,
    # otherwise this test has no power to detect leakage.
    loaded = load_split(root=tmp_path)
    x = _standardise(noise[feature_columns(noise)].to_numpy(), [noise[feature_columns(noise)].to_numpy()])[0]
    y = loaded[class_columns(loaded)].to_numpy()
    in_sample = _fit_fold(x, y, x, seed=0, epochs=200)
    memorised = float((in_sample.argmax(axis=1) == y.argmax(axis=1)).mean())

    assert memorised > 0.95, f"control failed: in-sample accuracy only {memorised:.2f}"
    assert out_of_fold < 0.55, f"out-of-fold accuracy {out_of_fold:.2f} on noise: leakage"
