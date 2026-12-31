"""Offline unit tests for the harmonisation logic, on synthetic frames.

``test_distributions.py`` checks the real numbers but is ``network``-marked, so it is
skipped by the fast suite. These run every time and cover the parts where a silent bug
would be most expensive: the D-012 tie rule and the D-013 three-valued missingness.
"""

from __future__ import annotations

import pandas as pd
import pytest

from skin_tone_labels.harmonize import harmonize, summarise_label

# Columns the real CSVs carry, with the real spellings and value vocabularies.
_LABEL_COLUMNS = [
    "dermatologist_gradable_for_skin_condition_1",
    "dermatologist_gradable_for_skin_condition_2",
    "dermatologist_gradable_for_skin_condition_3",
    "dermatologist_skin_condition_on_label_name",
    "dermatologist_skin_condition_confidence",
    "weighted_skin_condition_label",
    "dermatologist_gradable_for_fitzpatrick_skin_type_1",
    "dermatologist_gradable_for_fitzpatrick_skin_type_2",
    "dermatologist_gradable_for_fitzpatrick_skin_type_3",
    "dermatologist_fitzpatrick_skin_type_label_1",
    "dermatologist_fitzpatrick_skin_type_label_2",
    "dermatologist_fitzpatrick_skin_type_label_3",
    "gradable_for_monk_skin_tone_india",
    "gradable_for_monk_skin_tone_us",
    "monk_skin_tone_label_india",
    "monk_skin_tone_label_us",
]


def build(rows: list[dict[str, str]]) -> pd.DataFrame:
    """Harmonize synthetic rows. Unspecified columns default to empty, as in the CSVs."""
    cases = pd.DataFrame(
        {
            "case_id": [str(i) for i in range(len(rows))],
            "fitzpatrick_skin_type": [r.get("fst_self", "") for r in rows],
        },
        dtype=str,
    )
    labels = pd.DataFrame(
        {"case_id": [str(i) for i in range(len(rows))]}
        | {col: [r.get(col, "") for r in rows] for col in _LABEL_COLUMNS},
        dtype=str,
    )
    return harmonize(cases, labels)


def derm(*values: str, gradable: str = "YES") -> dict[str, str]:
    """A row with the given dermatologist Fitzpatrick raters filled in."""
    row: dict[str, str] = {}
    for i, value in enumerate(values, start=1):
        row[f"dermatologist_fitzpatrick_skin_type_label_{i}"] = value
        row[f"dermatologist_gradable_for_fitzpatrick_skin_type_{i}"] = gradable
    return row


# --- D-012: collapsing dermatologist raters ---------------------------------------------


@pytest.mark.parametrize(
    ("raters", "expected", "why"),
    [
        (("FST3",), 3, "one rater is that rater"),
        (("FST3", "FST3", "FST5"), 3, "a two-to-one majority is the mode"),
        (("FST1", "FST1", "FST1"), 1, "unanimous"),
        (("FST2", "FST5"), 4, "two raters disagreeing: median 3.5 rounded darker (D-012)"),
        (("FST1", "FST3"), 2, "an even-count median that is already whole is not shifted"),
        (("FST2", "FST4"), 3, "not the darker rater's value: that was the pre-D-024 bug"),
        (("FST2", "FST4", "FST6"), 4, "three all different: the median"),
        (("FST5", "FST6"), 6, "adjacent tie also goes darker"),
        ((), None, "no rater graded"),
        (("", "FST4", ""), 4, "gaps between raters do not shift the answer"),
    ],
)
def test_derm_modal_tie_rule(raters: tuple[str, ...], expected: int | None, why: str) -> None:
    tidy = build([derm(*raters)])
    actual = tidy["fst_derm_modal"].iloc[0]
    if expected is None:
        assert pd.isna(actual), why
    else:
        assert int(actual) == expected, why


def test_derm_modal_tie_rule_shrinks_rather_than_inflates_the_headline() -> None:
    """The tie rule must push dermatologist labels darker, toward self-report, not away.

    Self-reporters claim type VI about twice as often as dermatologists assign it. A tie
    rule rounding lighter would widen that gap and so flatter this repo's own argument.
    """
    tied = build([derm("FST2", "FST5"), derm("FST4", "FST6"), derm("FST1", "FST3")])
    lighter = pd.Series([2, 4, 1])
    assert (tied["fst_derm_modal"].to_numpy() > lighter.to_numpy()).all()


def test_derm_n_raters_counts_only_graded_raters() -> None:
    tidy = build([derm("FST1", "FST2", "FST3"), derm("FST1"), derm(), derm("", "FST2")])
    assert list(tidy["fst_derm_n_raters"]) == [3, 1, 0, 1]


# --- D-013: three-valued missingness ------------------------------------------------------


def test_self_report_declined_is_not_merged_with_missing() -> None:
    tidy = build([{"fst_self": "NONE_IDENTIFIED"}, {"fst_self": ""}, {"fst_self": "FST4"}])
    assert list(tidy["fst_self_status"]) == ["declined", "missing", "ok"]
    assert tidy["fst_self"].isna().sum() == 2, "both non-answers are NA for analysis"


def test_monk_ungradable_is_not_merged_with_missing() -> None:
    tidy = build(
        [
            {"gradable_for_monk_skin_tone_us": "False"},
            {"gradable_for_monk_skin_tone_us": "True", "monk_skin_tone_label_us": "7"},
            {},
        ]
    )
    assert list(tidy["monk_us_status"]) == ["ungradable", "ok", "missing"]


def test_derm_modal_ungradable_is_not_merged_with_missing() -> None:
    """S05 finding 2: every NA dermatologist value used to be reported as "missing"."""
    tidy = build(
        [
            {"dermatologist_gradable_for_fitzpatrick_skin_type_1": "NO"},
            {},
            derm("FST3"),
            {
                "dermatologist_gradable_for_fitzpatrick_skin_type_1": "NO",
                "dermatologist_fitzpatrick_skin_type_label_2": "FST4",
                "dermatologist_gradable_for_fitzpatrick_skin_type_2": "YES",
            },
        ]
    )
    assert list(tidy["fst_derm_modal_status"]) == ["ungradable", "missing", "ok", "ok"], (
        "a value from any rater is ok even if another rater found the images ungradable"
    )


def test_summarise_label_accounts_for_every_case() -> None:
    """A table whose parts do not sum to the whole is how a denominator goes missing."""
    tidy = build(
        [
            {"fst_self": "FST1"},
            {"fst_self": "FST6"},
            {"fst_self": "NONE_IDENTIFIED"},
            {"fst_self": ""},
        ]
    )
    counts = summarise_label(tidy, "fst_self")
    assert int(counts["total"]) == 4
    assert int(counts.drop("total").sum()) == 4
    assert int(counts["1"]) == 1 and int(counts["6"]) == 1
    assert int(counts["declined"]) == 1 and int(counts["missing"]) == 1


def test_summarise_label_keeps_unobserved_scale_points() -> None:
    """Monk 10 is 0 for India raters and that zero has to show up as a row."""
    tidy = build([{"monk_skin_tone_label_india": "2"}])
    counts = summarise_label(tidy, "monk_india")
    assert int(counts["10"]) == 0
    assert [str(i) for i in range(1, 11)] == [k for k in counts.index if k.isdigit()]


def test_summarise_label_rejects_a_non_tone_column() -> None:
    tidy = build([{"fst_self": "FST2"}])
    with pytest.raises(KeyError, match="not a tone label"):
        summarise_label(tidy, "has_condition_label")


# --- D-003: pre-registered bins -------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [("FST1", "I-II"), ("FST2", "I-II"), ("FST3", "III-IV"),
     ("FST4", "III-IV"), ("FST5", "V-VI"), ("FST6", "V-VI")],
)
def test_fitzpatrick_bins(value: str, expected: str) -> None:
    assert build([{"fst_self": value}])["fst_self_bin"].iloc[0] == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [("1", "1-3"), ("3", "1-3"), ("4", "4-6"), ("6", "4-6"),
     ("7", "7-10"), ("9", "7-10"), ("10", "7-10")],
)
def test_monk_bins_including_tone_ten(value: str, expected: str) -> None:
    tidy = build([{"monk_skin_tone_label_us": value}])
    assert tidy["monk_us_bin"].iloc[0] == expected


def test_bins_are_ordered_so_lightest_and_darkest_are_comparable() -> None:
    tidy = build([{"fst_self": "FST1"}, {"fst_self": "FST6"}])
    binned = tidy["fst_self_bin"]
    assert binned.cat.ordered
    assert binned.iloc[0] < binned.iloc[1]


# --- condition labels -------------------------------------------------------------------


def test_empty_dict_is_not_a_condition_label() -> None:
    """SCIN writes "{}" for an unlabelled case; reading it as a label inflates 3,061 to 5,033."""
    tidy = build(
        [
            {"weighted_skin_condition_label": "{}"},
            {"weighted_skin_condition_label": ""},
            {"weighted_skin_condition_label": "{'Eczema': 0.41, 'Psoriasis': 0.41}"},
        ]
    )
    assert list(tidy["has_condition_label"]) == [False, False, True]
    assert tidy["weighted_skin_condition_label"].notna().sum() == 1


def test_condition_raters_counted_from_the_three_valued_enum() -> None:
    """These cells are not YES/NO: a NO_IMAGE_QUALITY_INSUFFICIENT rater still took part."""
    tidy = build(
        [
            {
                "dermatologist_gradable_for_skin_condition_1": "DEFAULT_YES_IMAGE_QUALITY_SUFFICIENT",
                "dermatologist_gradable_for_skin_condition_2": "NO_IMAGE_QUALITY_INSUFFICIENT",
            },
            {"dermatologist_gradable_for_skin_condition_1": "DEFAULT_YES_IMAGE_QUALITY_SUFFICIENT"},
            {},
        ]
    )
    assert list(tidy["n_condition_raters"]) == [2, 1, 0]


# --- structural guarantees ----------------------------------------------------------------


def test_mismatched_case_ids_raise_rather_than_drop_rows() -> None:
    cases = pd.DataFrame({"case_id": ["a", "b"], "fitzpatrick_skin_type": ["FST1", "FST2"]})
    labels = pd.DataFrame({"case_id": ["a", "c"]} | {col: ["", ""] for col in _LABEL_COLUMNS})
    with pytest.raises(ValueError, match="present in only one CSV"):
        harmonize(cases, labels)


def test_case_id_is_both_index_and_column() -> None:
    tidy = build([{"fst_self": "FST1"}, {"fst_self": "FST2"}])
    assert tidy.index.name == "case_id"
    assert list(tidy["case_id"]) == list(tidy.index)
