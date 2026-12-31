"""Offline tests for the agreement statistics, on cases with known answers.

Two independent oracles are used, because a hand-rolled ordinal statistic that is subtly
wrong will still produce plausible numbers on real data:

* Krippendorff's alpha is checked against Krippendorff's own canonical 4-observer example,
  whose published values are 0.743 nominal, 0.815 ordinal, 0.849 interval.
* Quadratic-weighted kappa is checked against ``sklearn.metrics.cohen_kappa_score``.

Everything here runs offline and belongs to the fast suite.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import cohen_kappa_score

from skin_tone_labels.agreement import (
    SCALE_CATEGORIES,
    AgreementResult,
    agreement_by_band,
    agreement_table,
    bland_altman,
    categories_for,
    coincidence_matrix,
    compare,
    cross_scale_table,
    dermatologist_panel_alpha,
    krippendorff_alpha,
    match_rates,
    quadratic_weighted_kappa,
    spearman,
    subgroup_overlap,
)

FST = SCALE_CATEGORIES["fitzpatrick"]
MONK = SCALE_CATEGORIES["monk"]
NA = np.nan

#: Krippendorff's canonical reliability data, 12 units x 4 observers.
CANONICAL = np.array(
    [
        [1, 1, NA, 1],
        [2, 2, 3, 2],
        [3, 3, 3, 3],
        [3, 3, 3, 3],
        [2, 2, 2, 2],
        [1, 2, 3, 4],
        [4, 4, 4, 4],
        [1, 1, 2, 1],
        [2, 2, 2, 2],
        [NA, 5, 5, 5],
        [NA, NA, 1, 1],
        [NA, 3, NA, NA],
    ],
    dtype=float,
)


# --- Krippendorff's alpha against published values --------------------------------------


@pytest.mark.parametrize(
    ("level", "published"), [("nominal", 0.743), ("ordinal", 0.815), ("interval", 0.849)]
)
def test_alpha_reproduces_krippendorffs_canonical_example(level: str, published: float) -> None:
    got = krippendorff_alpha(CANONICAL, tuple(range(1, 6)), level)
    assert got == pytest.approx(published, abs=0.001)


def test_alpha_ignores_units_with_a_single_rating() -> None:
    """Unit 12 has one rating; it cannot contribute to agreement and must not shift it."""
    without_singleton = CANONICAL[:11]
    with_singleton = CANONICAL.copy()
    assert krippendorff_alpha(with_singleton, tuple(range(1, 6))) == pytest.approx(
        krippendorff_alpha(
            np.vstack([without_singleton, [[NA, 2, NA, NA]]]), tuple(range(1, 6))
        )
    )


def test_coincidence_matrix_matches_a_naive_loop() -> None:
    """The vectorised build must equal the textbook per-unit accumulation."""
    categories = tuple(range(1, 6))
    index = {c: i for i, c in enumerate(categories)}
    expected = np.zeros((5, 5))
    for row in CANONICAL:
        values = [int(v) for v in row if not np.isnan(v)]
        if len(values) < 2:
            continue
        for i, first in enumerate(values):
            for j, second in enumerate(values):
                if i != j:
                    expected[index[first], index[second]] += 1.0 / (len(values) - 1)
    assert np.allclose(coincidence_matrix(CANONICAL, categories), expected)


def test_coincidence_matrix_is_symmetric() -> None:
    matrix = coincidence_matrix(CANONICAL, tuple(range(1, 6)))
    assert np.allclose(matrix, matrix.T)


def test_alpha_rejects_values_outside_the_scale() -> None:
    with pytest.raises(ValueError, match="outside the scale"):
        krippendorff_alpha(np.array([[1.0, 7.0]]), FST)


# --- kappa against sklearn ----------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_kappa_matches_sklearn(seed: int) -> None:
    rng = np.random.default_rng(seed)
    a = rng.integers(1, 7, size=300)
    b = np.clip(a + rng.integers(-2, 3, size=300), 1, 6)
    assert quadratic_weighted_kappa(a, b, FST) == pytest.approx(
        cohen_kappa_score(a, b, weights="quadratic", labels=list(FST))
    )


def test_kappa_needs_the_declared_category_range() -> None:
    """Inferring categories from sparse, non-contiguous values inflates kappa.

    This is the sparse dark end of both scales, so it is not a hypothetical. Declaring the
    full 1-6 range gives 0.347; letting the three observed values stand in for the scale
    closes the gaps between them and reports 0.420.
    """
    a = np.array([1, 1, 3, 3, 6, 6, 1, 3, 6, 1])
    b = np.array([1, 3, 3, 6, 6, 1, 1, 6, 3, 1])
    declared = quadratic_weighted_kappa(a, b, FST)
    inferred = quadratic_weighted_kappa(a, b, (1, 3, 6))
    assert declared == pytest.approx(0.347, abs=0.001)
    assert inferred == pytest.approx(0.420, abs=0.001)
    assert inferred > declared


def test_alpha_is_invariant_to_the_declared_category_range() -> None:
    """Unobserved categories carry zero marginal weight, so alpha does not move."""
    stacked = np.array([[1.0, 1], [1, 3], [3, 3], [3, 6], [6, 6], [6, 1]])
    for level in ("ordinal", "interval"):
        assert krippendorff_alpha(stacked, FST, level) == pytest.approx(
            krippendorff_alpha(stacked, (1, 3, 6), level)
        )


# --- the three cases PLAN.md S02 asks for -------------------------------------------------


def test_perfect_agreement() -> None:
    a = np.array([1, 2, 3, 4, 5, 6, 2, 4])
    assert quadratic_weighted_kappa(a, a, FST) == pytest.approx(1.0)
    assert krippendorff_alpha(np.column_stack([a, a]), FST) == pytest.approx(1.0)
    assert match_rates(a, a) == (1.0, 1.0)
    limits = bland_altman(a, a)
    assert limits.bias == pytest.approx(0.0)
    assert limits.sd_difference == pytest.approx(0.0)


def test_perfect_disagreement_is_strongly_negative() -> None:
    """Raters who invert the scale agree far worse than chance."""
    a = np.array([1, 2, 3, 4, 5, 6] * 4)
    b = np.array([6, 5, 4, 3, 2, 1] * 4)
    assert quadratic_weighted_kappa(a, b, FST) < -0.9
    assert krippendorff_alpha(np.column_stack([a, b]), FST, "interval") < -0.9


def test_constant_offset_shows_as_bias_not_as_noise() -> None:
    """One rater reading two types darker than the other: the signal Bland-Altman is for."""
    a = np.array([1, 2, 3, 4, 1, 2, 3, 4])
    b = a + 2
    limits = bland_altman(a, b)
    assert limits.bias == pytest.approx(-2.0)
    assert limits.sd_difference == pytest.approx(0.0)
    assert limits.loa_lower == pytest.approx(-2.0)
    assert limits.loa_upper == pytest.approx(-2.0)
    # Exact match is zero even though the two raters rank every case identically.
    assert match_rates(a, b)[0] == pytest.approx(0.0)
    assert spearman(a, b) == pytest.approx(1.0)


def test_a_constant_offset_is_invisible_to_rank_correlation() -> None:
    """Why Spearman alone is not enough, and bias is reported beside it."""
    a = np.array([1, 2, 3, 4, 5, 6])
    assert spearman(a, a + 3) == pytest.approx(1.0)
    assert bland_altman(a, a + 3).bias == pytest.approx(-3.0)


def test_independent_raters_land_near_zero() -> None:
    rng = np.random.default_rng(7)
    a = rng.integers(1, 7, size=4000)
    b = rng.integers(1, 7, size=4000)
    assert abs(quadratic_weighted_kappa(a, b, FST)) < 0.05
    assert abs(krippendorff_alpha(np.column_stack([a, b]), FST)) < 0.05


# --- degenerate input ----------------------------------------------------------------------


def test_no_variance_is_undefined_not_perfect() -> None:
    """A tiny stratum where everyone said the same thing must not score 1.0."""
    constant = np.full(12, 3.0)
    assert np.isnan(quadratic_weighted_kappa(constant, constant, FST))
    assert np.isnan(krippendorff_alpha(np.column_stack([constant, constant]), FST))


def test_too_few_pairs_returns_nan() -> None:
    assert np.isnan(quadratic_weighted_kappa(np.array([3.0]), np.array([3.0]), FST))
    assert np.isnan(spearman(np.array([1.0, 2.0]), np.array([1.0, 2.0])))
    assert bland_altman(np.array([3.0]), np.array([4.0])).n == 1


def test_missing_values_are_dropped_pairwise_not_filled() -> None:
    a = np.array([1.0, 2.0, NA, 4.0])
    b = np.array([1.0, NA, 3.0, 4.0])
    assert match_rates(a, b) == (1.0, 1.0)
    assert bland_altman(a, b).n == 2


# --- scale separation, D-014 ----------------------------------------------------------------


def test_categories_for_refuses_to_mix_the_two_scales() -> None:
    assert categories_for("fst_self", "fst_derm_modal") == FST
    assert categories_for("monk_us", "monk_india") == MONK
    with pytest.raises(ValueError, match="not interconvertible"):
        categories_for("fst_self", "monk_us")


def test_compare_refuses_a_cross_scale_pair() -> None:
    tidy = _synthetic_tidy()
    with pytest.raises(ValueError, match="not interconvertible"):
        compare(tidy, "fst_self", "monk_us", draws=5)


# --- the pairwise comparison wrapper ----------------------------------------------------------


def _synthetic_tidy(n: int = 240, seed: int = 11) -> pd.DataFrame:
    """A tidy-shaped frame with a planted structure: derm reads 1 type lighter than self."""
    rng = np.random.default_rng(seed)
    truth = rng.integers(1, 7, size=n)
    frame = pd.DataFrame(
        {
            "fst_self": truth.astype(float),
            "fst_derm_1": np.clip(truth - 1, 1, 6).astype(float),
            "fst_derm_2": np.clip(truth - 1, 1, 6).astype(float),
            "fst_derm_3": np.clip(truth - 1, 1, 6).astype(float),
            "fst_derm_modal": np.clip(truth - 1, 1, 6).astype(float),
            "monk_us": rng.integers(1, 11, size=n).astype(float),
            "monk_india": rng.integers(1, 11, size=n).astype(float),
        }
    )
    frame.index.name = "case_id"
    return frame


def test_compare_recovers_a_planted_bias() -> None:
    result = compare(_synthetic_tidy(), "fst_self", "fst_derm_modal", draws=200)
    assert isinstance(result, AgreementResult)
    assert result.scale == "fitzpatrick"
    assert result.n_pairs == 240
    # Self-report reads darker than the dermatologist by design, clipped at the light end.
    assert 0.5 < result.bias < 1.0
    low, high = result.bias_ci
    assert low < result.bias < high
    assert low > 0, "the planted bias must be distinguishable from zero"


def test_bootstrap_intervals_bracket_the_point_estimate() -> None:
    result = compare(_synthetic_tidy(), "monk_us", "monk_india", draws=300)
    for value, (low, high) in (
        (result.kappa, result.kappa_ci),
        (result.alpha_ordinal, result.alpha_ordinal_ci),
        (result.bias, result.bias_ci),
    ):
        assert low <= value <= high, f"{value} outside [{low}, {high}]"


def test_bootstrap_is_seeded_and_reproducible() -> None:
    tidy = _synthetic_tidy()
    first = compare(tidy, "monk_us", "monk_india", draws=100)
    second = compare(tidy, "monk_us", "monk_india", draws=100)
    assert first.kappa_ci == second.kappa_ci
    assert first.bias_ci == second.bias_ci


def test_agreement_table_has_one_row_per_pair_and_no_bare_estimates() -> None:
    table = agreement_table(_synthetic_tidy(), (("fst_self", "fst_derm_modal"),), draws=50)
    assert len(table) == 1
    for estimate, interval in (
        ("kappa", "kappa_ci"), ("alpha_ordinal", "alpha_ordinal_ci"), ("bias", "bias_ci")
    ):
        assert estimate in table.columns
        assert interval in table.columns, f"{estimate} would be printed without an interval"


def test_cross_scale_table_reports_spearman_and_nothing_else() -> None:
    table = cross_scale_table(_synthetic_tidy(), (("fst_self", "monk_us"),))
    assert set(table.columns) == {"label_a", "label_b", "n_pairs", "spearman"}
    assert "kappa" not in table.columns


def test_panel_alpha_uses_all_three_raters() -> None:
    tidy = _synthetic_tidy()
    assert dermatologist_panel_alpha(tidy) == pytest.approx(1.0)
    tidy.loc[tidy.index[:80], "fst_derm_3"] = np.clip(
        tidy.loc[tidy.index[:80], "fst_derm_3"] + 3, 1, 6
    )
    assert dermatologist_panel_alpha(tidy) < 1.0


# --- subgroup membership, the statistic that needs no model ---------------------------------


def test_subgroup_overlap_counts_membership_not_agreement() -> None:
    """Two labels can rank alike and still disagree about who is in the darkest stratum."""
    tidy = pd.DataFrame(
        {
            "monk_us": [8.0, 8, 8, 8, 2, 2],
            "monk_india": [8.0, 2, 2, 2, 2, 2],
        }
    )
    overlap = subgroup_overlap(tidy, "monk_us", "monk_india", threshold=7)
    assert (overlap.n_a, overlap.n_b, overlap.n_both, overlap.n_either) == (4, 1, 1, 4)
    assert overlap.jaccard == pytest.approx(0.25)
    assert overlap.size_ratio == pytest.approx(4.0)


def test_subgroup_overlap_is_one_when_labels_agree_on_membership() -> None:
    tidy = pd.DataFrame({"monk_us": [8.0, 9, 2, 1], "monk_india": [7.0, 10, 3, 2]})
    overlap = subgroup_overlap(tidy, "monk_us", "monk_india", threshold=7)
    assert overlap.jaccard == pytest.approx(1.0)
    assert overlap.n_both == overlap.n_either == 2


def test_subgroup_overlap_is_nan_when_nobody_is_in_the_stratum() -> None:
    tidy = pd.DataFrame({"monk_us": [1.0, 2], "monk_india": [1.0, 2]})
    assert np.isnan(subgroup_overlap(tidy, "monk_us", "monk_india", threshold=7).jaccard)


def test_subgroup_overlap_refuses_cross_scale() -> None:
    with pytest.raises(ValueError, match="not interconvertible"):
        subgroup_overlap(_synthetic_tidy(), "fst_self", "monk_us", threshold=5)


def test_agreement_by_band_reports_bias_beside_kappa() -> None:
    """The bias column must exist, because the kappa column cannot be read alone."""
    table = agreement_by_band(
        _synthetic_tidy(), "monk_us", "monk_india", ((1, 3), (4, 6), (7, 10))
    )
    assert list(table["band"]) == ["1-3", "4-6", "7-10"]
    assert {"kappa", "bias", "sd_difference", "n"} <= set(table.columns)


def test_agreement_by_band_recovers_a_dark_end_only_shift() -> None:
    """A bias planted only at the dark end shows up there and not in the light band."""
    rng = np.random.default_rng(3)
    base = rng.integers(1, 11, size=600)
    shifted = base.astype(float).copy()
    shifted[base >= 7] = np.clip(shifted[base >= 7] - 3, 1, 10)
    tidy = pd.DataFrame({"monk_us": base.astype(float), "monk_india": shifted})
    table = agreement_by_band(tidy, "monk_us", "monk_india", ((1, 3), (7, 10))).set_index("band")
    assert table.loc["1-3", "bias"] == pytest.approx(0.0, abs=0.05)
    assert table.loc["7-10", "bias"] > 1.5
