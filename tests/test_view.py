"""The app's numbers come from these helpers; check they read the audit faithfully."""

from __future__ import annotations

import math

import pandas as pd

from skin_tone_labels.fairness import TONE_LABELS
from skin_tone_labels.view import gaps, read_gap, strata


def _fairness() -> pd.DataFrame:
    rows = []
    for k, label in enumerate(TONE_LABELS):
        for stratum, n in (("light", 900), ("mid", 400), ("dark", 30)):
            rows.append({"label": label, "sample": "all", "stratum": stratum, "n": n}
                        | {"macro_auc": 0.7, "macro_auc_low": 0.6, "macro_auc_high": 0.8})
        point = [-0.1, 0.05, 0.2, float("nan")][k]
        rows.append(
            {"label": label, "sample": "all", "stratum": "gap (light - dark)", "n": 930,
             "macro_auc": point, "macro_auc_low": point - 0.05, "macro_auc_high": point + 0.05,
             "macro_auc_shared": 0.0, "macro_auc_shared_low": -0.1, "macro_auc_shared_high": 0.1}
        )
    return pd.DataFrame(rows)


def test_read_gap_uses_the_sign_convention() -> None:
    assert read_gap(0.1, 0.02, 0.2).endswith("worse on darker skin")
    assert read_gap(-0.1, -0.2, -0.02).endswith("worse on lighter skin")
    assert read_gap(0.05, -0.01, 0.1).startswith("no clear disparity")
    assert read_gap(float("nan"), 0, 1) == "undefined"


def test_gaps_reads_one_row_per_label_and_the_darkest_n() -> None:
    table = gaps(_fairness(), "macro_auc", "all", "all")
    assert list(table["label"]) == list(TONE_LABELS)
    assert (table["n_dark"] == 30).all()
    assert table.loc[0, "verdict"].endswith("lighter skin")
    assert table.loc[2, "verdict"].endswith("darker skin")
    assert math.isnan(table.loc[3, "gap"]) and table.loc[3, "verdict"] == "undefined"


def test_gaps_switches_to_the_shared_space_columns() -> None:
    table = gaps(_fairness(), "macro_auc", "all", "shared")
    assert (table["gap"] == 0.0).all()


def test_strata_excludes_the_gap_row_and_flags_thin_strata() -> None:
    table = strata(_fairness(), "monk_us", "macro_auc", "all")
    assert list(table["stratum"]) == ["light", "mid", "dark"]
    assert list(table["thin"]) == [False, False, True]
