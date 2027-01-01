"""Offline tests for the stratified fairness metrics.

All synthetic: no model, no image, no network. The point of these is that a *known* gap is
recovered with an interval that excludes zero, and a known *absence* of a gap gives an
interval that contains it. A fairness table that cannot tell those two cases apart would
produce a confident answer to this project's question either way.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from skin_tone_labels.fairness import (
    METRICS,
    MISSINGNESS_REASONS,
    THIN_STRATUM,
    TONE_LABELS,
    AuditFrame,
    bootstrap_gap,
    bootstrap_gap_contrast,
    bootstrap_stratum,
    compare_labels,
    contrast_table,
    format_interval,
    gap_point,
    gaps_only,
    macro_auc,
    macro_recall,
    metrics_for,
    missingness,
    ovr_auc,
    shared_classes,
    stratum_table,
)

LABEL = "monk_us"
BINS = ["1-3", "4-6", "7-10"]
CLASSES = ["Eczema", "Psoriasis", "Other"]


def _probabilities(truth_index: np.ndarray, signal: float, rng: np.random.Generator):
    """Probabilities that point at the truth with strength ``signal``.

    Calibrated on three classes and 2,000 cases: 0.0 gives chance (balanced accuracy 0.335,
    macro AUC 0.515), 0.3 gives 0.642 / 0.819, and 0.5 gives 0.797 / 0.933. Anything at or
    above 1.5 saturates every metric at exactly 1.000, which silently turns the gap tests
    into assertions about 0 - 0.
    """
    base = rng.random((truth_index.size, len(CLASSES)))
    base[np.arange(truth_index.size), truth_index] += signal
    return base / base.sum(axis=1, keepdims=True)


def _synthetic_audit(
    *,
    sizes: tuple[int, int, int] = (600, 300, 120),
    signals: tuple[float, float, float] = (0.3, 0.3, 0.3),
    seed: int = 7,
    statuses: dict[str, int] | None = None,
) -> AuditFrame:
    """An audit frame with a per-stratum signal strength we control.

    A higher signal means the probe is better on that stratum, so setting the darkest
    stratum's signal below the lightest injects a gap of known sign.
    """
    rng = np.random.default_rng(seed)
    truth_parts, prob_parts, bin_parts = [], [], []
    for size, signal, name in zip(sizes, signals, BINS, strict=True):
        truth = rng.integers(0, len(CLASSES), size=size)
        truth_parts.append(truth)
        prob_parts.append(_probabilities(truth, signal, rng))
        bin_parts.extend([name] * size)

    truth_index = np.concatenate(truth_parts)
    probabilities = np.vstack(prob_parts)
    predicted_index = probabilities.argmax(axis=1)

    status = pd.Series("ok", index=range(truth_index.size), dtype="object")
    position = 0
    for reason, count in (statuses or {}).items():
        status.iloc[position : position + count] = reason
        position += count

    frame = pd.DataFrame(
        {
            "case_id": [str(i) for i in range(truth_index.size)],
            "condition": [CLASSES[i] for i in truth_index],
            "predicted": [CLASSES[i] for i in predicted_index],
            f"{LABEL}_bin": pd.Categorical(bin_parts, categories=BINS, ordered=True),
            f"{LABEL}_status": status,
        }
    )
    for index, name in enumerate(CLASSES):
        frame[f"pred_{name}"] = probabilities[:, index]

    return AuditFrame(
        frame=frame,
        truth_index=truth_index,
        predicted_index=predicted_index,
        probabilities=probabilities,
        class_names=CLASSES,
        backbone="synthetic",
        sample="all",
    )


# --- the metrics agree with the reference implementations ------------------------------


def test_ovr_auc_matches_sklearn_including_ties() -> None:
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    for _ in range(20):
        positive = rng.random(200) < 0.3
        if positive.all() or not positive.any():
            continue
        scores = rng.integers(0, 5, size=200).astype(float)  # heavy ties on purpose
        assert ovr_auc(positive, scores) == pytest.approx(
            roc_auc_score(positive.astype(int), scores), abs=1e-12
        )


def test_macro_recall_matches_balanced_accuracy_when_every_class_is_present() -> None:
    from sklearn.metrics import balanced_accuracy_score

    rng = np.random.default_rng(1)
    truth = rng.integers(0, 3, size=500)
    predicted = rng.integers(0, 3, size=500)
    value, n_present = macro_recall(truth, predicted, 3)
    assert n_present == 3
    assert value == pytest.approx(balanced_accuracy_score(truth, predicted))


# --- undefined stays undefined (D-015) --------------------------------------------------


def test_a_single_class_stratum_has_no_auc_rather_than_a_perfect_one() -> None:
    truth = np.zeros(20, dtype=int)
    probabilities = np.full((20, 3), 1 / 3)
    value, n_classes = macro_auc(truth, probabilities)
    assert math.isnan(value)
    assert n_classes == 0

    reported = metrics_for(truth, truth, probabilities)
    assert math.isnan(reported["macro_auc"])
    assert reported["n_auc_classes"] == 0
    assert reported["balanced_accuracy"] == pytest.approx(1.0)
    assert reported["n_classes_present"] == 1, "one class present must be visible in the table"


def test_an_empty_subset_reports_nan_not_zero() -> None:
    reported = metrics_for(np.array([], dtype=int), np.array([], dtype=int), np.empty((0, 3)))
    assert all(math.isnan(reported[metric]) for metric in METRICS)


# --- a known injected gap is recovered ---------------------------------------------------


def test_an_injected_gap_is_recovered_with_an_interval_excluding_zero() -> None:
    """The darkest stratum is given a weaker signal, so the gap must come out positive."""
    audit = _synthetic_audit(signals=(0.5, 0.3, 0.05), sizes=(600, 300, 300))
    table = stratum_table(audit, LABEL, n_bootstrap=400)

    light = table[table["stratum"] == "1-3"].iloc[0]
    dark = table[table["stratum"] == "7-10"].iloc[0]
    assert light["balanced_accuracy"] > dark["balanced_accuracy"]
    assert light["macro_auc"] > dark["macro_auc"]

    gap = gaps_only(table).iloc[0]
    assert gap["stratum"] == "gap (1-3 - 7-10)"
    assert gap["balanced_accuracy"] > 0
    assert gap["balanced_accuracy_low"] > 0, "a real gap must have an interval clear of zero"
    assert gap["macro_auc_low"] > 0
    assert gap["balanced_accuracy_low"] < gap["balanced_accuracy"] < gap["balanced_accuracy_high"]


def test_no_injected_gap_gives_an_interval_containing_zero() -> None:
    audit = _synthetic_audit(signals=(0.3, 0.3, 0.3), sizes=(600, 300, 300))
    gap = gaps_only(stratum_table(audit, LABEL, n_bootstrap=400)).iloc[0]
    for metric in METRICS:
        assert gap[f"{metric}_low"] <= gap[metric] <= gap[f"{metric}_high"]
        assert gap[f"{metric}_low"] < 0 < gap[f"{metric}_high"], (
            f"{metric} invented a gap where none was injected"
        )


def test_the_gap_is_lightest_minus_darkest() -> None:
    """Sign convention, fixed in the module docstring: positive means better on light skin."""
    reversed_audit = _synthetic_audit(signals=(0.05, 0.3, 0.5), sizes=(600, 300, 300))
    gap = gaps_only(stratum_table(reversed_audit, LABEL, n_bootstrap=200)).iloc[0]
    assert gap["balanced_accuracy"] < 0
    assert gap["macro_auc_high"] < 0


# --- the bootstrap behaves ----------------------------------------------------------------


def test_the_bootstrap_holds_the_stratum_size_fixed() -> None:
    """A thin stratum must be resampled to its own size, not to the frame's."""
    audit = _synthetic_audit(sizes=(600, 300, 27))
    mask = (audit.frame[f"{LABEL}_bin"] == "7-10").to_numpy()
    assert mask.sum() == 27

    seen: list[int] = []

    class Recording:
        """Delegates to a real Generator, noting the size of every draw.

        ``np.random.Generator`` is an immutable extension type, so its ``choice`` cannot be
        patched directly; ``default_rng`` is the seam.
        """

        def __init__(self, inner: np.random.Generator) -> None:
            self._inner = inner

        def choice(self, a, size=None, replace=True, **kwargs):
            seen.append(int(size))
            return self._inner.choice(a, size=size, replace=replace, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            "numpy.random.default_rng",
            lambda seed=None: Recording(np.random.Generator(np.random.PCG64(seed))),
        )
        bootstrap_stratum(audit, mask, n_bootstrap=5)
    assert seen == [27] * 5, "a 27-case stratum must be resampled to 27 cases, every time"


def test_the_bootstrap_is_seeded_and_reproducible() -> None:
    audit = _synthetic_audit()
    mask = (audit.frame[f"{LABEL}_bin"] == "4-6").to_numpy()
    first = bootstrap_stratum(audit, mask, n_bootstrap=50, seed=3)
    again = bootstrap_stratum(audit, mask, n_bootstrap=50, seed=3)
    different = bootstrap_stratum(audit, mask, n_bootstrap=50, seed=4)
    assert first == again
    assert first != different, "a different seed must give a different interval"


def test_the_gap_interval_widens_as_the_dark_stratum_thins() -> None:
    """The headline risk of this study: the darkest strata are tiny (27 cases for Monk India).

    The interval has to show that, or a thin stratum's gap would read as firmly as a thick
    one's.
    """
    wide = _synthetic_audit(sizes=(600, 300, 15), signals=(0.5, 0.3, 0.05), seed=11)
    narrow = _synthetic_audit(sizes=(600, 300, 400), signals=(0.5, 0.3, 0.05), seed=11)

    def width(audit: AuditFrame) -> float:
        light = (audit.frame[f"{LABEL}_bin"] == "1-3").to_numpy()
        dark = (audit.frame[f"{LABEL}_bin"] == "7-10").to_numpy()
        low, high = bootstrap_gap(audit, light, dark, n_bootstrap=300)["balanced_accuracy"]
        return high - low

    assert width(wide) > 2 * width(narrow)


# --- what the table has to carry ------------------------------------------------------------


def test_thin_strata_are_flagged_and_never_dropped() -> None:
    audit = _synthetic_audit(sizes=(600, 300, 27))
    table = stratum_table(audit, LABEL, n_bootstrap=50)
    assert set(table["stratum"]) == {*BINS, "gap (1-3 - 7-10)"}
    dark = table[table["stratum"] == "7-10"].iloc[0]
    assert dark["n"] == 27
    assert dark["thin"] is True or bool(dark["thin"]) is True
    assert THIN_STRATUM == 50
    assert not table[table["stratum"] == "1-3"].iloc[0]["thin"]


def test_every_table_carries_its_missingness_counts() -> None:
    audit = _synthetic_audit(statuses={"missing": 12, "declined": 5, "ungradable": 3})
    counts = missingness(audit, LABEL)
    assert counts == {"missing": 12, "declined": 5, "ungradable": 3}

    table = stratum_table(audit, LABEL, n_bootstrap=20)
    for reason in MISSINGNESS_REASONS:
        assert reason in table.columns
        assert (table[reason] == counts[reason]).all(), (
            "missingness is a property of the label, so it must appear on every row"
        )


def test_every_metric_arrives_with_an_interval() -> None:
    """D-004: a point estimate with no interval beside it is a bug, not a result."""
    table = stratum_table(_synthetic_audit(), LABEL, n_bootstrap=50)
    for metric in METRICS:
        assert {f"{metric}_low", f"{metric}_high"} <= set(table.columns)
        assert table[metric].notna().all()
        assert table[f"{metric}_low"].notna().all()


def test_format_interval_marks_the_undefined_cases() -> None:
    assert format_interval(float("nan"), 0.0, 1.0) == "undefined"
    assert "no interval" in format_interval(0.5, float("nan"), float("nan"))
    assert format_interval(0.5, 0.4, 0.6) == "+0.500 [+0.400, +0.600]"


def test_compare_labels_refuses_an_unknown_sample() -> None:
    with pytest.raises(ValueError, match="sample must be"):
        compare_labels("whatever", sample="most")


# --- the contrast between two labels' gaps --------------------------------------------------


def _with_second_label(audit: AuditFrame, *, swap: bool) -> AuditFrame:
    """Copy the audit with a second label column, ``monk_india``.

    ``swap=False`` copies the first label exactly, so the two labels agree case for case.
    ``swap=True`` exchanges the lightest and darkest strata, the most extreme possible
    disagreement about who is in the darkest stratum, which must give a contrast of about
    twice the gap.
    """
    frame = audit.frame.copy()
    source = frame[f"{LABEL}_bin"].astype(str)
    if swap:
        source = source.replace({BINS[0]: BINS[-1], BINS[-1]: BINS[0]})
    frame["monk_india_bin"] = pd.Categorical(source, categories=BINS, ordered=True)
    frame["monk_india_status"] = "ok"
    return AuditFrame(
        frame=frame,
        truth_index=audit.truth_index,
        predicted_index=audit.predicted_index,
        probabilities=audit.probabilities,
        class_names=audit.class_names,
        backbone=audit.backbone,
        sample="complete",
    )


def test_two_labels_that_agree_have_a_contrast_of_exactly_zero() -> None:
    """Identical strata must give an identical gap, resample by resample, not merely on
    average: the pairing is what makes the interval a statement about the labels."""
    audit = _with_second_label(_synthetic_audit(signals=(0.5, 0.3, 0.05)), swap=False)
    contrast = bootstrap_gap_contrast(audit, LABEL, "monk_india", n_bootstrap=100)
    for metric in METRICS:
        point, low, high = contrast[metric]
        assert point == pytest.approx(0.0, abs=1e-12)
        assert low == pytest.approx(0.0, abs=1e-12)
        assert high == pytest.approx(0.0, abs=1e-12)


def test_labels_that_disagree_about_the_darkest_stratum_move_the_verdict() -> None:
    audit = _with_second_label(_synthetic_audit(signals=(0.5, 0.3, 0.05)), swap=True)
    gap_a = gap_point(audit, LABEL)["balanced_accuracy"]
    gap_b = gap_point(audit, "monk_india")["balanced_accuracy"]
    assert gap_a > 0 > gap_b, "swapping the ends must flip the sign of the gap"

    point, low, high = bootstrap_gap_contrast(audit, LABEL, "monk_india", n_bootstrap=300)[
        "balanced_accuracy"
    ]
    assert point == pytest.approx(gap_a - gap_b)
    assert low > 0, "a label that reverses the verdict must give a contrast clear of zero"
    assert low < point < high


def test_the_contrast_is_paired_on_the_same_cases() -> None:
    """One draw of cases per resample, not one per label.

    Drawing independently for the two labels would add the two sampling errors together and
    widen the interval, which here would hide a real difference rather than invent one.
    """
    audit = _with_second_label(_synthetic_audit(signals=(0.5, 0.3, 0.05)), swap=False)
    sizes: list[int] = []

    class Recording:
        def __init__(self, inner: np.random.Generator) -> None:
            self._inner = inner

        def choice(self, a, size=None, replace=True, **kwargs):
            sizes.append(int(size))
            return self._inner.choice(a, size=size, replace=replace, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            "numpy.random.default_rng",
            lambda seed=None: Recording(np.random.Generator(np.random.PCG64(seed))),
        )
        bootstrap_gap_contrast(audit, LABEL, "monk_india", n_bootstrap=4)
    assert sizes == [len(audit.frame)] * 4


# --- S05 finding 3: the shared label space -------------------------------------------------


def test_shared_space_restricts_both_ends_to_the_same_classes() -> None:
    """A dark stratum holding two classes must be compared to the light one on those two."""
    audit = _synthetic_audit(sizes=(600, 300, 40))
    dark = (audit.frame[f"{LABEL}_bin"] == "7-10").to_numpy()
    light = (audit.frame[f"{LABEL}_bin"] == "1-3").to_numpy()
    # Strip class 2 out of the dark stratum by relabelling it to class 0.
    truth = audit.truth_index.copy()
    truth[dark & (truth == 2)] = 0
    audit = AuditFrame(
        frame=audit.frame,
        truth_index=truth,
        predicted_index=audit.predicted_index,
        probabilities=audit.probabilities,
        class_names=audit.class_names,
        backbone="synthetic",
        sample="all",
    )
    assert list(shared_classes(audit, light, dark)) == [0, 1]

    restricted = metrics_for(*audit.subset(light), np.array([0, 1]))
    assert restricted["n_classes_present"] == 2
    keep = light & np.isin(truth, [0, 1])
    manual, _ = macro_recall(truth[keep], audit.predicted_index[keep], 3, np.array([0, 1]))
    assert restricted["balanced_accuracy"] == pytest.approx(manual)

    gap = gaps_only(stratum_table(audit, LABEL, n_bootstrap=50)).iloc[0]
    assert (gap["light_n_classes"], gap["dark_n_classes"], gap["n_shared_classes"]) == (3, 2, 2)
    for metric in METRICS:
        assert gap[f"{metric}_shared_low"] <= gap[f"{metric}_shared"] <= gap[f"{metric}_shared_high"]


def test_contrast_rows_carry_their_denominators(monkeypatch) -> None:
    """D-023: a contrast is reported with the size of every stratum it rests on."""
    from skin_tone_labels import fairness

    monkeypatch.setattr(fairness, "TONE_LABELS", (LABEL, "monk_india"))
    audit = _with_second_label(_synthetic_audit(sizes=(600, 300, 27)), swap=False)
    row = contrast_table(audit, n_bootstrap=30).iloc[0]
    assert (row["n_dark_a"], row["n_dark_b"]) == (27, 27)
    assert row["n_light_a"] == 600
    assert bool(row["thin"]) is True
    for metric in METRICS:
        assert {f"{metric}_shared", f"{metric}_shared_low", f"{metric}_shared_moves"} <= set(row.index)


@pytest.mark.network
def test_the_saved_split_carries_the_current_tone_labels() -> None:
    """The split stores the tone labels (so S04 cannot re-join a different denominator), which
    means a fix to how a label is derived does not reach the audit until the split is
    refreshed. D-024 was exactly that: the D-012 tie rule was corrected in harmonize.py while
    split.parquet still held the old values. This fails if that ever happens again; the fix
    is ``targets.refresh_tone_labels(harmonize())``, never editing this test.
    """
    from skin_tone_labels.harmonize import harmonize
    from skin_tone_labels.targets import load_split

    split = load_split()
    tidy = harmonize().loc[split.index]
    for label in TONE_LABELS:
        saved = split[label].astype("Float64")
        current = tidy[label].astype("Float64")
        assert saved.equals(current), f"{label} in split.parquet is stale"
        assert split[f"{label}_bin"].astype(str).equals(tidy[f"{label}_bin"].astype(str))


# --- D-029: multiple comparisons ---------------------------------------------------------------


def test_holm_matches_the_textbook_step_down() -> None:
    from skin_tone_labels.fairness import holm

    # m = 4: sorted 0.01, 0.02, 0.03, 0.2 -> 0.04, 0.06, 0.06 (monotone), 0.2
    assert holm([0.03, 0.01, 0.2, 0.02]) == pytest.approx([0.06, 0.04, 0.2, 0.06])
    adjusted = holm([0.01, float("nan"), 0.04])
    assert adjusted[0] == pytest.approx(0.02) and math.isnan(adjusted[1])
    assert adjusted[2] == pytest.approx(0.04)


def test_bootstrap_p_agrees_with_the_interval() -> None:
    from skin_tone_labels.fairness import bootstrap_p

    rng = np.random.default_rng(0)
    clear = list(rng.normal(1.0, 0.3, size=4000))
    straddling = list(rng.normal(0.0, 1.0, size=4000))
    assert bootstrap_p(clear) < 0.01
    assert bootstrap_p(straddling) > 0.5


def test_contrast_table_carries_holm_columns(monkeypatch) -> None:
    from skin_tone_labels import fairness

    monkeypatch.setattr(fairness, "TONE_LABELS", (LABEL, "monk_india"))
    audit = _with_second_label(_synthetic_audit(signals=(0.5, 0.3, 0.05)), swap=True)
    row = contrast_table(audit, n_bootstrap=200).iloc[0]
    for metric in ("balanced_accuracy", "macro_auc"):
        assert row[f"{metric}_p_holm"] >= row[f"{metric}_p"]
    assert bool(row["balanced_accuracy_moves_holm"]) is True
    assert "accuracy_p_holm" not in row.index, "raw accuracy is outside the Holm family"


def test_contrast_rows_report_the_share_of_usable_resamples(monkeypatch) -> None:
    """S05 finding 7: an interval built on half the resamples must say so."""
    from skin_tone_labels import fairness
    from skin_tone_labels.fairness import usable_share

    assert usable_share([1.0, float("nan"), 2.0, float("nan")]) == pytest.approx(0.5)
    monkeypatch.setattr(fairness, "TONE_LABELS", (LABEL, "monk_india"))
    audit = _with_second_label(_synthetic_audit(sizes=(600, 300, 120)), swap=False)
    row = contrast_table(audit, n_bootstrap=50).iloc[0]
    assert 0.0 < row["balanced_accuracy_usable"] <= 1.0
    assert "macro_auc_shared_usable" in row.index
