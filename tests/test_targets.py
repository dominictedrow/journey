"""Offline tests for the prediction target and the fixed split.

The split and the label space are pre-registered (D-017 to D-019). These tests exist so that
a later session cannot quietly re-cut either one: they pin the vocabulary rule, the soft-target
construction and the fold assignment, and they check that `save_split` refuses to overwrite.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from skin_tone_labels.targets import (
    CONDITION_VOCAB_SIZE,
    OTHER_CLASS,
    build_split_frame,
    condition_vocabulary,
    differentials,
    hard_labels,
    load_split,
    make_split,
    parse_differential,
    save_split,
    soft_targets,
)

TONE_COLUMNS = {
    "fst_self": 3.0,
    "fst_derm_modal": 3.0,
    "monk_us": 4.0,
    "monk_india": 4.0,
}


def fake_tidy(differential_strings: list[str]) -> pd.DataFrame:
    """A minimal tidy-shaped frame carrying only what targets.py reads."""
    n = len(differential_strings)
    frame = pd.DataFrame(
        {
            "case_id": [f"case{i}" for i in range(n)],
            "has_condition_label": True,
            "weighted_skin_condition_label": pd.array(differential_strings, dtype="string"),
            **{column: [value] * n for column, value in TONE_COLUMNS.items()},
        }
    )
    for column in TONE_COLUMNS:
        frame[f"{column}_bin"] = pd.Categorical(["III-IV"] * n)
    return frame.set_index(frame["case_id"].astype("string"), drop=False)


# --- parsing ----------------------------------------------------------------------------


def test_parse_differential_reads_a_dict_literal() -> None:
    assert parse_differential("{'Eczema': 0.41, 'Psoriasis': 0.18}") == {
        "Eczema": 0.41,
        "Psoriasis": 0.18,
    }


def test_parse_differential_rejects_a_non_dict() -> None:
    with pytest.raises(TypeError, match="expected a dict literal"):
        parse_differential("[1, 2, 3]")


def test_differentials_keeps_each_cases_own_keys() -> None:
    """Regression: pandas infers a pyarrow struct for a Series of dicts.

    That unions the key sets of every row and fills the absent ones with None, so a
    two-condition differential comes back with as many keys as the dataset has conditions.
    """
    tidy = fake_tidy(["{'Eczema': 1.0}", "{'Psoriasis': 0.5, 'Tinea': 0.5}"])
    parsed = differentials(tidy)
    assert parsed.dtype == object
    assert parsed.iloc[0] == {"Eczema": 1.0}
    assert set(parsed.iloc[1]) == {"Psoriasis", "Tinea"}
    assert all(value is not None for d in parsed for value in d.values())


# --- vocabulary -------------------------------------------------------------------------


def test_vocabulary_ranks_by_how_often_a_condition_leads_its_differential() -> None:
    tidy = fake_tidy(
        ["{'A': 0.9, 'B': 0.1}"] * 5 + ["{'B': 0.9, 'C': 0.1}"] * 3 + ["{'C': 1.0}"] * 1
    )
    assert condition_vocabulary(tidy, size=3) == ["A", "B", "C"]


def test_vocabulary_breaks_ties_by_name_not_by_dict_order() -> None:
    tidy = fake_tidy(["{'Zebra': 1.0}", "{'Apple': 1.0}"])
    assert condition_vocabulary(tidy, size=2) == ["Apple", "Zebra"]


def test_vocabulary_is_the_declared_size() -> None:
    tidy = fake_tidy([f"{{'C{i}': 1.0}}" for i in range(40)])
    assert len(condition_vocabulary(tidy)) == CONDITION_VOCAB_SIZE


# --- soft targets -----------------------------------------------------------------------


def test_soft_targets_rows_sum_to_one_and_keep_every_case() -> None:
    tidy = fake_tidy(["{'A': 0.6, 'Rare': 0.4}", "{'A': 1.0}", "{'Rare': 1.0}"])
    soft = soft_targets(tidy, ["A"])
    assert list(soft.columns) == ["A", OTHER_CLASS]
    assert len(soft) == 3
    assert np.allclose(soft.to_numpy().sum(axis=1), 1.0)


def test_other_absorbs_off_vocabulary_mass_rather_than_renormalising() -> None:
    """A mostly-rare case must read as mostly Other, not as a confident vocabulary case."""
    tidy = fake_tidy(["{'A': 0.1, 'Rare': 0.9}"])
    soft = soft_targets(tidy, ["A"])
    assert soft.loc["case0", "A"] == pytest.approx(0.1)
    assert soft.loc["case0", OTHER_CLASS] == pytest.approx(0.9)


def test_soft_targets_normalise_a_differential_that_does_not_sum_to_one() -> None:
    tidy = fake_tidy(["{'A': 2.0, 'B': 2.0}"])
    soft = soft_targets(tidy, ["A", "B"])
    assert soft.loc["case0", "A"] == pytest.approx(0.5)
    assert soft.loc["case0", OTHER_CLASS] == pytest.approx(0.0)


def test_hard_label_is_the_top_of_the_soft_target() -> None:
    tidy = fake_tidy(["{'A': 0.7, 'B': 0.3}", "{'B': 0.6, 'A': 0.4}", "{'Rare': 1.0}"])
    labels = hard_labels(soft_targets(tidy, ["A", "B"]))
    assert list(labels) == ["A", "B", OTHER_CLASS]


def test_hard_label_ties_go_to_the_class_with_more_total_mass() -> None:
    """D-028: a tie is resolved by the prevalence prior, not by column order. Other is the
    last column, so column order used to hand every Other-involving tie to a named class."""
    tidy = fake_tidy(
        ["{'A': 0.5, 'Rare': 0.5}"]  # A vs Other, tied
        + ["{'Rare': 1.0}"] * 3  # makes Other the heaviest class overall
        + ["{'A': 0.5, 'B': 0.5}"]  # A vs B, tied; A is heavier overall
        + ["{'A': 1.0}"]
    )
    labels = hard_labels(soft_targets(tidy, ["A", "B"]))
    assert labels.iloc[0] == OTHER_CLASS
    assert labels.iloc[4] == "A"


# --- the split --------------------------------------------------------------------------


def _labels(counts: dict[str, int]) -> pd.Series:
    values = [name for name, n in counts.items() for _ in range(n)]
    return pd.Series(values, index=[f"case{i}" for i in range(len(values))], name="condition")


def test_split_assigns_every_case_exactly_one_fold() -> None:
    folds = make_split(_labels({"A": 60, "B": 40, "C": 25}))
    assert len(folds) == 125
    assert set(folds.unique()) == {0, 1, 2, 3, 4}
    assert (folds >= 0).all()


def test_split_is_stratified_by_condition() -> None:
    labels = _labels({"A": 500, "B": 250, "C": 125})
    frame = pd.DataFrame({"condition": labels, "fold": make_split(labels)})
    overall = frame["condition"].value_counts(normalize=True)
    for fold in range(5):
        share = frame[frame["fold"] == fold]["condition"].value_counts(normalize=True)
        assert (share - overall).abs().max() < 0.02


def test_split_is_seeded() -> None:
    labels = _labels({"A": 100, "B": 60})
    assert make_split(labels, seed=1).equals(make_split(labels, seed=1))
    assert not make_split(labels, seed=1).equals(make_split(labels, seed=2))


def test_split_frame_carries_tone_labels_so_s04_never_rejoins(tmp_path) -> None:
    tidy = fake_tidy(["{'A': 1.0}"] * 40 + ["{'B': 1.0}"] * 40)
    frame = build_split_frame(tidy)
    assert {"case_id", "fold", "condition"} <= set(frame.columns)
    assert set(TONE_COLUMNS) <= set(frame.columns)
    assert all(f"{column}_bin" in frame.columns for column in TONE_COLUMNS)
    assert frame["p_A"].notna().all()


def test_save_split_refuses_to_overwrite(tmp_path) -> None:
    """A moved split silently invalidates every result computed against the old one."""
    tidy = fake_tidy(["{'A': 1.0}"] * 40 + ["{'B': 1.0}"] * 40)
    save_split(tidy, root=tmp_path)
    assert load_split(root=tmp_path).shape[0] == 80
    with pytest.raises(FileExistsError, match="fixed"):
        save_split(tidy, root=tmp_path)


def test_load_split_round_trips(tmp_path) -> None:
    tidy = fake_tidy(["{'A': 1.0}"] * 40 + ["{'B': 1.0}"] * 40)
    save_split(tidy, root=tmp_path)
    loaded = load_split(root=tmp_path)
    assert list(loaded["condition"]) == list(build_split_frame(tidy)["condition"])
