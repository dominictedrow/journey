"""Pin the agreement numbers published in ``docs/RESEARCH.md`` section 3.

Point estimates only, so no bootstrap runs and the suite stays quick. The intervals in the
doc come from 2,000 draws; ``test_bootstrap_interval_is_stable`` checks one of them under
the ``slow`` mark.

As with the distribution tests: if one of these fails, the loader changed or the upstream
release did. Do not edit the expected value to match.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from skin_tone_labels.agreement import (
    SCALE_CATEGORIES,
    agreement_by_band,
    bland_altman,
    compare,
    cross_scale_table,
    dermatologist_panel_alpha,
    krippendorff_alpha,
    match_rates,
    quadratic_weighted_kappa,
    spearman,
    subgroup_overlap,
)
from skin_tone_labels.harmonize import harmonize

pytestmark = pytest.mark.network


@pytest.fixture(scope="module")
def tidy() -> pd.DataFrame:
    return harmonize()


def _pair(tidy: pd.DataFrame, a: str, b: str) -> tuple[np.ndarray, np.ndarray]:
    both = tidy[[a, b]].dropna()
    return (both[a].to_numpy(dtype=float), both[b].to_numpy(dtype=float))


# (label_a, label_b, n_pairs, kappa, alpha_ordinal, bias, exact, within_one)
SECTION_3 = [
    # Recomputed after D-024 fixed the D-012 tie rule; was 0.309 / 0.281 / 0.422 / 0.313 /
    # 0.732 under the bug. The loader was wrong, so these moved; the data did not change.
    ("fst_self", "fst_derm_modal", 1935, 0.310, 0.283, 0.429, 0.314, 0.734),
    ("fst_self", "fst_derm_1", 1878, 0.304, 0.268, 0.491, 0.311, 0.731),
    ("fst_self", "fst_derm_2", 559, 0.299, 0.296, 0.265, 0.267, 0.669),
    ("fst_self", "fst_derm_3", 554, 0.342, 0.370, 0.273, 0.303, 0.699),
    ("fst_derm_1", "fst_derm_2", 577, 0.597, 0.536, -0.267, 0.411, 0.877),
    ("fst_derm_1", "fst_derm_3", 576, 0.623, 0.549, -0.323, 0.443, 0.873),
    ("fst_derm_2", "fst_derm_3", 578, 0.506, 0.441, -0.050, 0.400, 0.824),
    ("monk_us", "monk_india", 5004, 0.632, 0.586, 0.351, 0.401, 0.836),
]


@pytest.mark.parametrize(
    ("label_a", "label_b", "n_pairs", "kappa", "alpha", "bias", "exact", "within_one"),
    SECTION_3,
    ids=[f"{a}_vs_{b}" for a, b, *_ in SECTION_3],
)
def test_section_3_row(
    tidy: pd.DataFrame,
    label_a: str,
    label_b: str,
    n_pairs: int,
    kappa: float,
    alpha: float,
    bias: float,
    exact: float,
    within_one: float,
) -> None:
    a, b = _pair(tidy, label_a, label_b)
    categories = SCALE_CATEGORIES["monk" if label_a.startswith("monk") else "fitzpatrick"]
    assert len(a) == n_pairs
    assert quadratic_weighted_kappa(a, b, categories) == pytest.approx(kappa, abs=0.001)
    assert krippendorff_alpha(np.column_stack([a, b]), categories) == pytest.approx(
        alpha, abs=0.001
    )
    assert bland_altman(a, b).bias == pytest.approx(bias, abs=0.001)
    observed_exact, observed_within_one = match_rates(a, b)
    assert observed_exact == pytest.approx(exact, abs=0.001)
    assert observed_within_one == pytest.approx(within_one, abs=0.001)


def test_the_delegated_passs_exact_match_figures_were_right(tidy: pd.DataFrame) -> None:
    """Section 3's original numbers came from a delegated pass. They hold up.

    This is recorded because the S00 handoff flagged them as unverified; they were
    incomplete, not wrong, and the distinction matters for how much the rest of that pass is
    trusted.
    """
    for label, expected_exact, expected_within_one in (
        ("fst_derm_1", 0.31, 0.73),
        ("fst_derm_2", 0.27, 0.67),
        ("fst_derm_3", 0.30, 0.70),
    ):
        exact, within_one = match_rates(*_pair(tidy, "fst_self", label))
        assert exact == pytest.approx(expected_exact, abs=0.005)
        assert within_one == pytest.approx(expected_within_one, abs=0.005)


def test_dermatologist_panel_alpha(tidy: pd.DataFrame) -> None:
    assert dermatologist_panel_alpha(tidy) == pytest.approx(0.511, abs=0.001)
    assert dermatologist_panel_alpha(tidy, "interval") == pytest.approx(0.571, abs=0.001)


def test_monk_pools_agree_better_than_two_dermatologists_do(tidy: pd.DataFrame) -> None:
    """The decoupling claim in section 3: high aggregate agreement, 4x subgroup difference."""
    monk = quadratic_weighted_kappa(
        *_pair(tidy, "monk_us", "monk_india"), SCALE_CATEGORIES["monk"]
    )
    derm_pairs = [
        quadratic_weighted_kappa(*_pair(tidy, a, b), SCALE_CATEGORIES["fitzpatrick"])
        for a, b in (("fst_derm_1", "fst_derm_2"), ("fst_derm_2", "fst_derm_3"))
    ]
    assert monk > max(derm_pairs)


# --- section 3.1, subgroup membership ---------------------------------------------------


def test_darkest_subgroup_overlap(tidy: pd.DataFrame) -> None:
    monk = subgroup_overlap(tidy, "monk_us", "monk_india", threshold=7)
    assert (monk.n_a, monk.n_b, monk.n_both, monk.n_either) == (206, 51, 42, 215)
    assert monk.jaccard == pytest.approx(0.195, abs=0.001)
    assert monk.size_ratio == pytest.approx(4.04, abs=0.01)

    fst = subgroup_overlap(tidy, "fst_self", "fst_derm_modal", threshold=5)
    assert (fst.n_a, fst.n_b, fst.n_both, fst.n_either) == (321, 115, 60, 376)
    assert fst.jaccard == pytest.approx(0.160, abs=0.001)


# --- section 3.2, bands and the range-restriction control --------------------------------


def test_bias_grows_monotonically_toward_the_dark_end(tidy: pd.DataFrame) -> None:
    table = agreement_by_band(
        tidy, "monk_us", "monk_india", ((1, 3), (4, 6), (7, 10))
    ).set_index("band")
    assert list(table["n"]) == [4331, 1584, 215]
    biases = table["bias"].tolist()
    assert biases == sorted(biases), "bias must increase from the light band to the dark one"
    assert biases[0] == pytest.approx(0.236, abs=0.001)
    assert biases[1] == pytest.approx(1.188, abs=0.001)
    assert biases[2] == pytest.approx(2.005, abs=0.001)


def test_kappa_also_falls_in_the_light_band(tidy: pd.DataFrame) -> None:
    """The control that stops the dark-end kappa collapse from being quoted as evidence.

    Overall kappa is 0.632. Restricting to the lightest band drops it to 0.309 even though
    agreement there is otherwise good (42% exact, 87% within one), so range restriction
    accounts for a large part of the fall to 0.052 at the dark end.
    """
    table = agreement_by_band(
        tidy, "monk_us", "monk_india", ((1, 3), (7, 10))
    ).set_index("band")
    assert table.loc["1-3", "kappa"] == pytest.approx(0.309, abs=0.001)
    assert table.loc["7-10", "kappa"] == pytest.approx(0.052, abs=0.001)
    overall = quadratic_weighted_kappa(
        *_pair(tidy, "monk_us", "monk_india"), SCALE_CATEGORIES["monk"]
    )
    assert table.loc["1-3", "kappa"] < overall - 0.3


def test_bias_persists_where_both_pools_agree_the_case_is_dark(tidy: pd.DataFrame) -> None:
    """Not a range-restriction artifact: conditioning on agreement still leaves a shift."""
    both = tidy[["monk_us", "monk_india"]].dropna()
    dark = both[(both["monk_us"] >= 7) & (both["monk_india"] >= 7)]
    light = both[(both["monk_us"] <= 3) & (both["monk_india"] <= 3)]
    assert len(dark) == 42
    assert len(light) == 3365
    dark_bias = bland_altman(dark["monk_us"].to_numpy(float), dark["monk_india"].to_numpy(float))
    light_bias = bland_altman(
        light["monk_us"].to_numpy(float), light["monk_india"].to_numpy(float)
    )
    assert dark_bias.bias == pytest.approx(0.429, abs=0.001)
    assert light_bias.bias == pytest.approx(-0.060, abs=0.001)


# --- cross-scale, section 3 and section 6 -------------------------------------------------


def test_dermatologist_fitzpatrick_tracks_monk_far_better_than_self_report_does(
    tidy: pd.DataFrame,
) -> None:
    """Section 6's argument, now empirical: the two Fitzpatrick columns differ in kind."""
    self_vs_us = spearman(*_pair(tidy, "fst_self", "monk_us"))
    derm_vs_us = spearman(*_pair(tidy, "fst_derm_modal", "monk_us"))
    assert self_vs_us == pytest.approx(0.284, abs=0.001)
    assert derm_vs_us == pytest.approx(0.554, abs=0.001)
    assert derm_vs_us > 1.8 * self_vs_us


def test_cross_scale_table_shape(tidy: pd.DataFrame) -> None:
    table = cross_scale_table(tidy)
    assert len(table) == 4
    assert table["spearman"].between(0, 1).all()


@pytest.mark.slow
def test_bootstrap_interval_is_stable(tidy: pd.DataFrame) -> None:
    """The published interval for the Monk pair, at the documented 2,000 draws."""
    result = compare(tidy, "monk_us", "monk_india", draws=2000)
    low, high = result.kappa_ci
    assert low == pytest.approx(0.612, abs=0.005)
    assert high == pytest.approx(0.651, abs=0.005)
    assert low < result.kappa < high
