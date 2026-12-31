"""Reproduce the label distributions in ``docs/RESEARCH.md``.

These numbers are the floor the whole study stands on: every agreement statistic and every
fairness gap is computed over these same cases. If a test here fails, either the upstream
SCIN release changed or the loader is wrong.

**Do not edit the expected numbers to make a test pass.** Find out which it is, write it
down, and if the release really did change, record a decision.

The fixture needs the two CSVs. They are fetched once into ``data/`` and cached, so only
the first run touches the network -- hence the ``network`` mark on the fixture's consumers.
"""

from __future__ import annotations

import pandas as pd
import pytest

from skin_tone_labels.harmonize import (
    FST_BIN_ORDER,
    MONK_BIN_ORDER,
    TONE_LABELS,
    harmonize,
    summarise_label,
)
from skin_tone_labels.load import N_CASES

pytestmark = pytest.mark.network


@pytest.fixture(scope="module")
def tidy() -> pd.DataFrame:
    return harmonize()


# --- RESEARCH.md section 2, Fitzpatrick ------------------------------------------------

# Self-reported, then dermatologist rater 1. Keys are scale points and missingness reasons.
EXPECTED_FST_SELF = {
    "1": 188, "2": 542, "3": 661, "4": 427, "5": 214, "6": 143,
    "missing": 2530, "declined": 328,
}
EXPECTED_FST_DERM_1 = {
    "1": 391, "2": 1432, "3": 1332, "4": 719, "5": 359, "6": 69,
    "ungradable": 731,
}

# --- RESEARCH.md section 2, Monk -------------------------------------------------------

EXPECTED_MONK_US = {
    "1": 577, "2": 1660, "3": 1265, "4": 687, "5": 361,
    "6": 248, "7": 137, "8": 57, "9": 11, "10": 2,
    "missing": 10, "ungradable": 18,
}
EXPECTED_MONK_INDIA = {
    "1": 187, "2": 2427, "3": 1591, "4": 522, "5": 177,
    "6": 63, "7": 35, "8": 14, "9": 3, "10": 0,
    "missing": 10, "ungradable": 4,
}


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("fst_self", EXPECTED_FST_SELF),
        ("fst_derm_1", EXPECTED_FST_DERM_1),
        ("monk_us", EXPECTED_MONK_US),
        ("monk_india", EXPECTED_MONK_INDIA),
    ],
)
def test_label_distribution(tidy: pd.DataFrame, label: str, expected: dict[str, int]) -> None:
    counts = summarise_label(tidy, label)
    actual = {k: int(v) for k, v in counts.items() if k != "total"}
    assert actual == expected


def test_case_count(tidy: pd.DataFrame) -> None:
    assert len(tidy) == N_CASES == 5033
    assert tidy["case_id"].is_unique


def test_monk_dark_tones_differ_fourfold_by_rater_geography(tidy: pd.DataFrame) -> None:
    """The headline of RESEARCH.md section 2: 455 US vs 115 India in tones 6-10.

    Already-published as a phenomenon (section 9.1, D-011); this pins the magnitude.
    """
    dark_us = int(tidy["monk_us"].between(6, 10).sum())
    dark_india = int(tidy["monk_india"].between(6, 10).sum())
    assert (dark_us, dark_india) == (455, 115)
    assert dark_us / dark_india == pytest.approx(3.96, abs=0.01)


def test_monk_gradability_is_high_for_both_pools(tidy: pd.DataFrame) -> None:
    """~99.6% either way, so the section 2 split is not a coverage artifact."""
    for pool in ("us", "india"):
        rate = tidy[f"monk_{pool}"].notna().mean()
        assert rate > 0.99, f"{pool} gradability fell to {rate:.4f}"


def test_dermatologists_assign_type_vi_half_as_often_as_self_report(tidy: pd.DataFrame) -> None:
    """RESEARCH.md section 2's second claim, and the spine of the write-up (section 6)."""
    assert int((tidy["fst_self"] == 6).sum()) == 143
    assert int((tidy["fst_derm_1"] == 6).sum()) == 69


# --- RESEARCH.md section 4, usable sample sizes ----------------------------------------


def test_condition_label_counts(tidy: pd.DataFrame) -> None:
    assert int(tidy["has_condition_label"].sum()) == 3061
    labelled = tidy[tidy["has_condition_label"]]
    raters = labelled["n_condition_raters"].value_counts()
    assert int(raters.get(1, 0)) == 2409
    assert int(raters.get(3, 0)) == 652


@pytest.mark.parametrize(
    ("label", "expected"),
    [("monk_india", 3055), ("monk_us", 3050), ("fst_derm_1", 2891), ("fst_self", 1464)],
)
def test_tone_labels_joined_against_condition_labels(
    tidy: pd.DataFrame, label: str, expected: int
) -> None:
    labelled = tidy[tidy["has_condition_label"]]
    assert int(labelled[label].notna().sum()) == expected


def test_four_way_complete_cases(tidy: pd.DataFrame) -> None:
    """The sample the full four-label comparison actually runs on.

    1,412, not the 1,464 that RESEARCH.md section 4 originally implied: 1,464 is the
    self-report count alone, and 52 of those cases are missing another tone label.
    """
    labelled = tidy[tidy["has_condition_label"]]
    assert int(labelled[TONE_LABELS].notna().all(axis=1).sum()) == 1412


def test_derm_modal_never_loses_a_case_to_rater_1(tidy: pd.DataFrame) -> None:
    """D-012: the modal label is defined wherever any rater graded, so it is a superset.

    Over all 5,033 cases it covers 68 that rater 1 did not grade; restricted to the cases
    that carry a condition label, which is the sample the audit runs on, it covers 48 more.
    """
    has_rater_1 = tidy["fst_derm_1"].notna()
    has_modal = tidy["fst_derm_modal"].notna()
    assert int((has_rater_1 & ~has_modal).sum()) == 0
    assert int(has_modal.sum()) == 4370
    assert int(has_rater_1.sum()) == 4302

    labelled = tidy[tidy["has_condition_label"]]
    assert int(labelled["fst_derm_modal"].notna().sum()) == 2939
    assert int(labelled["fst_derm_1"].notna().sum()) == 2891


# --- pre-registered bins, D-003 ---------------------------------------------------------


def test_bins_cover_every_value_and_drop_nothing(tidy: pd.DataFrame) -> None:
    for label in ("fst_self", "fst_derm_1", "fst_derm_modal"):
        binned = tidy[f"{label}_bin"]
        assert list(binned.cat.categories) == FST_BIN_ORDER
        assert int(binned.notna().sum()) == int(tidy[label].notna().sum())
    for pool in ("us", "india"):
        binned = tidy[f"monk_{pool}_bin"]
        assert list(binned.cat.categories) == MONK_BIN_ORDER
        assert int(binned.notna().sum()) == int(tidy[f"monk_{pool}"].notna().sum())


def test_binning_survives_an_empty_cell(tidy: pd.DataFrame) -> None:
    """Monk tone 10 has 2 cases for US raters and 0 for India (RESEARCH.md section 8.3)."""
    assert int((tidy["monk_us"] == 10).sum()) == 2
    assert int((tidy["monk_india"] == 10).sum()) == 0
    india_dark = tidy["monk_india_bin"] == "7-10"
    assert int(india_dark.sum()) == 52  # 35 + 14 + 3 + 0


def test_darkest_strata_are_thin(tidy: pd.DataFrame) -> None:
    """CLAUDE.md requires this to be stated wherever it matters; here it is asserted."""
    assert int((tidy["fst_derm_1"] == 6).sum()) == 69
    assert int(tidy["monk_us"].between(8, 10).sum()) == 70
    assert int(tidy["monk_india"].between(8, 10).sum()) == 17
