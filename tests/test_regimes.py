"""The regime split is the check that separates skill from memory, so pin its dates.

Every window here is a claim about when a series moved, taken from ``docs/RESEARCH.md`` §5
and §2. A quiet edit to one of them would change which weeks count as "the event" and
therefore change every per-regime number in the write-up, so the boundaries are asserted
rather than left to the table.
"""

from __future__ import annotations

import pandas as pd
import pytest

from chokepoint import regimes as rg
from chokepoint import results as rs


def test_every_window_is_well_formed():
    for window in rg.REGIME_WINDOWS:
        assert window.chokepoint.startswith("chokepoint")
        assert window.regime and window.regime != rg.BASELINE
        assert window.note.strip(), f"{window.regime} has no note explaining the date"
        if window.end is not None:
            assert window.start_week < window.end_week, f"{window.regime} ends before it starts"


def test_the_red_sea_window_follows_portwatch_not_the_news():
    """The Galaxy Leader was seized 2023-11-19; the series moved from 2023-12-16.

    The question a regime split answers is whether the model's error changed when the level
    changed, and the level changed when the ships rerouted.
    """
    labels = rg.label_weeks(
        "chokepoint4", pd.DatetimeIndex(["2023-11-19", "2023-12-10", "2023-12-17"])
    )
    assert labels.iloc[0] == rg.BASELINE
    assert labels.iloc[1] == rg.BASELINE
    assert labels.iloc[2] == "red_sea_diversion"


def test_the_reroutes_other_side_is_labelled_too():
    """Cape of Good Hope rose 49 -> 86. A split that only labelled falls would miss it."""
    labels = rg.label_weeks("chokepoint7", pd.DatetimeIndex(["2024-02-04"]))
    assert labels.iloc[0] == "red_sea_diversion"


def test_a_later_window_wins_where_two_overlap():
    """2026 Red Sea sits inside the open-ended diversion; the finer event is the useful one."""
    labels = rg.label_weeks(
        "chokepoint4", pd.DatetimeIndex(["2026-07-12", "2026-07-26", "2026-09-06"])
    )
    assert labels.iloc[0] == "red_sea_diversion"
    assert labels.iloc[1] == "red_sea_blockade_2026"
    assert labels.iloc[2] == "red_sea_blockade_2026"


def test_the_panama_windows_match_portwatchs_own_event_dates():
    """§2's suggested labels: onset 2023-03-01, acute 2023-11-03 to 2024-08-05, then normal."""
    labels = rg.label_weeks(
        "chokepoint2",
        pd.DatetimeIndex(["2023-02-26", "2023-03-05", "2023-11-05", "2024-08-04", "2024-09-01"]),
    )
    assert list(labels) == [
        rg.BASELINE,
        "panama_drought_onset",
        "panama_drought_acute",
        "panama_drought_acute",
        rg.BASELINE,
    ]


def test_the_2026_panama_episode_is_its_own_regime():
    """A second, milder restriction cycle, not a continuation of the 2023-24 drought."""
    labels = rg.label_weeks("chokepoint2", pd.DatetimeIndex(["2026-07-05", "2026-10-18"]))
    assert set(labels) == {"panama_draft_2026"}


def test_hormuz_is_both_labelled_and_excluded_and_they_are_separate_mechanisms():
    """The label says the level moved; D-007 says the measurement cannot be trusted.

    Conflating them would be a mistake in either direction: dropping the label would hide
    the step change, and dropping the exclusion would score a model against GPS-jammed
    counts that RESEARCH §5 records as having unquantified error.
    """
    labels = rg.label_weeks("chokepoint6", pd.DatetimeIndex(["2026-02-22", "2026-03-01"]))
    assert list(labels) == [rg.BASELINE, "hormuz_war"]

    window = next(w for w in rg.REGIME_WINDOWS if w.regime == "hormuz_war")
    assert window.start_week == rs.HORMUZ_HEADLINE_CUTOFF, (
        "the regime window and the headline exclusion start on the same day; if they ever "
        "diverge, say which moved and why"
    )


def test_an_unlabelled_chokepoint_is_all_baseline():
    labels = rg.label_weeks("chokepoint5", pd.DatetimeIndex(["2024-02-04", "2026-09-06"]))
    assert set(labels) == {rg.BASELINE}


def test_regime_frame_covers_exactly_the_weeks_it_was_given():
    weekly = pd.DataFrame(
        {
            "portid": ["chokepoint4"] * 3 + ["chokepoint5"] * 2,
            "week_start": pd.to_datetime(
                ["2023-12-10", "2023-12-17", "2026-07-26", "2023-12-17", "2026-07-26"]
            ),
        }
    )
    frame = rg.regime_frame(weekly)
    assert len(frame) == 5
    assert set(frame.columns) == {"chokepoint", "week_start", "regime"}
    lookup = dict(zip(zip(frame["chokepoint"], frame["week_start"], strict=True), frame["regime"],
                      strict=True))
    assert lookup[("chokepoint4", pd.Timestamp("2023-12-17"))] == "red_sea_diversion"
    assert lookup[("chokepoint4", pd.Timestamp("2026-07-26"))] == "red_sea_blockade_2026"
    assert lookup[("chokepoint5", pd.Timestamp("2026-07-26"))] == rg.BASELINE


def test_regime_frame_needs_the_columns_it_says_it_needs():
    with pytest.raises(KeyError, match="portid"):
        rg.regime_frame(pd.DataFrame({"week_start": pd.to_datetime(["2024-01-07"])}))


def test_the_cape_2026_window_is_marked_as_unexplained():
    """RESEARCH §5 says the cause was not investigated; the note must not pretend otherwise."""
    window = next(w for w in rg.REGIME_WINDOWS if w.regime == "cape_decline_2026")
    assert "not investigated" in window.note
