"""The announcement contract (S04, D-035): written before either parser existed.

Every case here is a real document sequence from the ACP or SCA archive, cut down to the
rows that matter, because the resolution rule is only worth trusting on the cases that
actually happened.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from chokepoint import announcements as ann
from chokepoint import backtest, features

NaT = pd.NaT


def frame(rows: list[tuple]) -> pd.DataFrame:
    """(source_id, announced_on, measure, value, from, to[, action])."""
    records = []
    for row in rows:
        source_id, announced, measure, value, start, end, *rest = row
        records.append(
            {
                "source_id": source_id,
                "announced_on": announced,
                "measure": measure,
                "value": value,
                "effective_from": start,
                "effective_to": end,
                "action": rest[0] if rest else "set",
                "revises": "",
                "note": "",
            }
        )
    return pd.DataFrame(records)


# The hardest ACP case: A-48-2023 (30 Oct 2023) announced 22/20/18 slots, and A-54-2023
# (15 Dec 2023) raised them to 24 from 16 January, before February arrived.
SLOTS = frame(
    [
        ("A-48-2023", "2023-10-30", "booking_slots_total", 25, "2023-11-03", "2023-11-06"),
        ("A-48-2023", "2023-10-30", "booking_slots_total", 24, "2023-11-07", "2023-11-30"),
        ("A-48-2023", "2023-10-30", "booking_slots_total", 22, "2023-12-01", "2023-12-31"),
        ("A-48-2023", "2023-10-30", "booking_slots_total", 20, "2024-01-01", "2024-01-31"),
        ("A-48-2023", "2023-10-30", "booking_slots_total", 18, "2024-02-01", NaT),
        ("A-54-2023", "2023-12-15", "booking_slots_total", 24, "2024-01-16", NaT),
    ]
)


def value_on(resolved: pd.DataFrame, day: str) -> float:
    return float(resolved.loc[resolved["date"] == pd.Timestamp(day), "value"].iloc[0])


# --------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------


def test_validate_returns_the_canonical_columns_sorted_by_announcement():
    out = ann.validate_announcements(SLOTS.iloc[::-1])
    assert tuple(out.columns) == ann.ANNOUNCEMENT_COLUMNS
    assert out["announced_on"].is_monotonic_increasing


def test_validate_refuses_an_outcome_column_in_parser_output():
    with pytest.raises(ann.AnnouncementError, match="extra columns"):
        ann.validate_announcements(SLOTS.assign(outcome="realised"))


def test_validate_refuses_an_undated_announcement():
    with pytest.raises(ann.AnnouncementError, match="announced_on"):
        ann.validate_announcements(SLOTS.assign(announced_on=NaT))


def test_validate_refuses_a_range_that_ends_before_it_starts():
    bad = frame([("A-1-2024", "2024-01-01", "draft_neopanamax_ft", 44, "2024-02-01", "2024-01-01")])
    with pytest.raises(ann.AnnouncementError, match="before it starts"):
        ann.validate_announcements(bad)


def test_validate_refuses_a_set_with_no_value_and_a_cancel_with_one():
    with pytest.raises(ann.AnnouncementError, match="no value"):
        ann.validate_announcements(
            frame([("A-1-2024", "2024-01-01", "draft_neopanamax_ft", np.nan, "2024-01-02", NaT)])
        )
    with pytest.raises(ann.AnnouncementError, match="cancel"):
        ann.validate_announcements(
            frame([("SCA-1", "2024-01-01", "rebate_pct.container", 5, "2024-01-02", NaT, "cancel")])
        )


def test_validate_enforces_the_measure_vocabulary():
    with pytest.raises(ann.AnnouncementError, match="vocabulary"):
        ann.validate_announcements(SLOTS, measures=["draft_neopanamax_ft"])
    ann.validate_announcements(SLOTS, measures=["booking_slots_total"])


def test_validate_refuses_the_same_document_setting_one_day_twice():
    with pytest.raises(ann.AnnouncementError, match="repeat"):
        ann.validate_announcements(pd.concat([SLOTS, SLOTS.iloc[[0]]]))


# --------------------------------------------------------------------------------------
# Resolution: latest announced wins, day by day
# --------------------------------------------------------------------------------------


def test_announced_18_in_february_is_what_was_known_in_november():
    known = ann.resolve(SLOTS, as_of="2023-11-15", start="2024-02-01", end="2024-02-07")
    assert (known["value"] == 18).all()
    assert (known["source_id"] == "A-48-2023").all()


def test_the_realised_february_is_24_not_18():
    realised = ann.resolve(SLOTS, as_of=None, start="2024-01-01", end="2024-02-29")
    assert value_on(realised, "2024-01-15") == 20  # A-48's January held until the 15th
    assert value_on(realised, "2024-01-16") == 24
    assert value_on(realised, "2024-02-10") == 24


def test_a_document_issued_after_as_of_is_invisible():
    before = ann.resolve(SLOTS, as_of="2023-12-14", start="2024-01-20", end="2024-01-20")
    after = ann.resolve(SLOTS, as_of="2023-12-15", start="2024-01-20", end="2024-01-20")
    assert before["value"].iloc[0] == 20
    assert after["value"].iloc[0] == 24


def test_a_postponement_restates_and_overrides_only_the_days_it_covers():
    # A-20-2023: 44.5 from 24 May, 44.0 from 30 May. A-22-2023 (29 May): 44.5 holds to 12
    # June, 44.0 from 13 June, 43.5 from 25 June.
    drafts = frame(
        [
            ("A-20-2023", "2023-05-03", "draft_neopanamax_ft", 44.5, "2023-05-24", "2023-05-29"),
            ("A-20-2023", "2023-05-03", "draft_neopanamax_ft", 44.0, "2023-05-30", NaT),
            ("A-22-2023", "2023-05-29", "draft_neopanamax_ft", 44.5, "2023-05-29", "2023-06-12"),
            ("A-22-2023", "2023-05-29", "draft_neopanamax_ft", 44.0, "2023-06-13", "2023-06-24"),
            ("A-22-2023", "2023-05-29", "draft_neopanamax_ft", 43.5, "2023-06-25", NaT),
        ]
    )
    realised = ann.resolve(drafts, as_of=None, start="2023-05-24", end="2023-06-30")
    assert value_on(realised, "2023-05-24") == 44.5  # before A-22 covers anything
    assert value_on(realised, "2023-06-01") == 44.5
    assert value_on(realised, "2023-06-13") == 44.0
    assert value_on(realised, "2023-06-28") == 43.5
    in_may = ann.resolve(drafts, as_of="2023-05-10", start="2023-06-01", end="2023-06-01")
    assert in_may["value"].iloc[0] == 44.0


def test_a_cancel_paints_nothing_in_force_but_keeps_its_source():
    # SCA Cir 3/2025: 15% rebate for 90 days from 15 May 2025; renewed twice; suspended
    # from 7 April 2026 by Periodical 3/2026.
    rebate = frame(
        [
            ("SCA-432", "2025-05-13", "rebate_pct.container_130k", 15, "2025-05-15", "2025-08-12"),
            ("SCA-450", "2025-07-29", "rebate_pct.container_130k", 15, "2025-07-29", "2025-12-31"),
            ("SCA-466", "2025-11-17", "rebate_pct.container_130k", 15, "2025-11-17", "2026-06-30"),
            ("SCA-470", "2026-04-02", "rebate_pct.container_130k", np.nan, "2026-04-07", NaT, "cancel"),
        ]
    )
    realised = ann.resolve(rebate, as_of=None, start="2025-05-01", end="2026-07-31")
    assert np.isnan(value_on(realised, "2025-05-14"))
    assert value_on(realised, "2025-09-01") == 15
    assert np.isnan(value_on(realised, "2026-05-01"))
    may = realised.loc[realised["date"] == pd.Timestamp("2026-05-01")].iloc[0]
    assert may["source_id"] == "SCA-470"
    # As known in June 2025, the rebate ended on 12 August.
    june = ann.resolve(rebate, as_of="2025-06-30", start="2025-09-01", end="2025-09-01")
    assert np.isnan(june["value"].iloc[0]) and june["source_id"].iloc[0] == ""


def test_outcomes_label_the_a48_rows_the_way_the_record_does():
    labels = ann.outcomes(SLOTS, reference="2024-06-30")
    canonical = ann.validate_announcements(SLOTS)
    by_value = dict(zip(canonical["value"].astype(int).astype(str) + canonical["source_id"], labels))
    assert by_value["22A-48-2023"] == "realised"
    assert by_value["20A-48-2023"] == "partially_realised"
    assert by_value["18A-48-2023"] == "superseded"
    assert by_value["24A-54-2023"] == "realised"


def test_outcomes_mark_a_future_step_not_yet_effective():
    future = frame([("SCA-523", "2026-12-23", "surcharge_pct.container", 17, "2027-03-15", NaT)])
    assert ann.outcomes(future, reference="2026-12-31").iloc[0] == "not_yet_effective"


# --------------------------------------------------------------------------------------
# Fixed-lead weekly rows
# --------------------------------------------------------------------------------------


def weekly(lead: int, **kwargs) -> pd.DataFrame:
    weeks = pd.date_range("2024-01-07", "2024-02-25", freq="7D")  # Sundays
    return ann.weekly_at_lead(
        SLOTS,
        source="acp_advisories",
        geography="panama",
        variables={"booking_slots_total": "booking_slots_total"},
        weeks=weeks,
        lead_weeks=lead,
        **kwargs,
    )


def test_lead_rows_never_know_a_document_issued_after_their_origin():
    for lead in (2, 4):
        out = weekly(lead)
        assert (out["available_at"] <= out["week_start"] - pd.Timedelta(weeks=lead)).all()


def test_lead_rows_carry_what_was_believed_not_what_happened():
    out = weekly(4).set_index("week_start")["value"]
    # Week of 4 Feb 2024 at lead 4 is as of 7 Jan: A-54 (15 Dec) already said 24.
    assert out[pd.Timestamp("2024-02-04")] == 24
    lead8 = ann.weekly_at_lead(
        SLOTS,
        source="acp_advisories",
        geography="panama",
        variables={"booking_slots_total": "booking_slots_total"},
        weeks=[pd.Timestamp("2024-02-04")],
        lead_weeks=8,
    )
    # As of 10 Dec 2023, only A-48 existed: February was going to be 18.
    assert lead8["value"].iloc[0] == 18
    assert lead8["available_at"].iloc[0] == pd.Timestamp("2023-10-30")


def test_a_week_straddling_two_values_is_their_daily_mean():
    out = weekly(2).set_index("week_start")["value"]
    # Week of 14 Jan 2024: 14-15 at 20, 16-20 at 24.
    assert out[pd.Timestamp("2024-01-14")] == pytest.approx((2 * 20 + 5 * 24) / 7)


def test_feature_names_carry_the_lead_and_pass_the_feature_contract():
    out = weekly(2)
    assert set(out["feature"]) == {"acp_advisories.panama.booking_slots_total_lead2w"}
    features.validate_features(out, source="acp_advisories")


def test_a_default_fills_uncovered_days_and_is_stamped_at_the_origin():
    outage = frame(
        [("A-10-2024", "2024-04-09", "lane_outage_gatun", 1, "2024-05-07", "2024-05-14")]
    )
    weeks = pd.date_range("2024-04-28", "2024-05-19", freq="7D")
    out = ann.weekly_at_lead(
        outage,
        source="acp_advisories",
        geography="panama",
        variables={"lane_outage_gatun": "lane_outage_gatun"},
        weeks=weeks,
        lead_weeks=2,
        defaults={"lane_outage_gatun": 0.0},
    ).set_index("week_start")
    assert out.loc[pd.Timestamp("2024-04-28"), "value"] == 0
    assert out.loc[pd.Timestamp("2024-04-28"), "available_at"] == pd.Timestamp("2024-04-14")
    assert out.loc[pd.Timestamp("2024-05-05"), "value"] == pytest.approx(5 / 7)
    assert out.loc[pd.Timestamp("2024-05-05"), "available_at"] == pd.Timestamp("2024-04-09")


def test_without_a_default_an_uncovered_week_has_no_row():
    early = ann.weekly_at_lead(
        SLOTS,
        source="acp_advisories",
        geography="panama",
        variables={"booking_slots_total": "booking_slots_total"},
        weeks=[pd.Timestamp("2023-10-29")],
        lead_weeks=2,
    )
    assert early.empty


def test_weeks_must_be_sundays():
    with pytest.raises(ann.AnnouncementError, match="Sunday"):
        ann.weekly_at_lead(
            SLOTS,
            source="acp_advisories",
            geography="panama",
            variables={"booking_slots_total": "booking_slots_total"},
            weeks=[pd.Timestamp("2024-01-08")],
            lead_weeks=2,
        )


def test_lead_rows_survive_the_harness_cutoff_at_their_own_horizon():
    out = weekly(2)
    week = pd.Timestamp("2024-02-04")
    known = backtest.features_as_known(out, week - pd.Timedelta(weeks=2))
    assert week in set(known["week_start"])


def test_a_restated_value_is_realised_not_superseded():
    """A-12-2024 restates A-10-2024's 24 slots for 7-15 May. A-10 was not wrong."""
    restated = frame(
        [
            ("A-10-2024", "2024-04-09", "booking_slots_total", 24, "2024-05-07", "2024-05-14"),
            ("A-12-2024", "2024-04-15", "booking_slots_total", 24, "2024-05-07", "2024-05-15"),
        ]
    )
    assert list(ann.outcomes(restated, reference="2024-06-30")) == ["realised", "realised"]


# --------------------------------------------------------------------------------------
# The ground truth is itself checked against the contract it specifies
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("source", "vocabulary"),
    [("acp_advisories", list(ann.ACP_MEASURES)), ("sca_circulars", ann.SCA_MEASURE_PATTERN)],
)
def test_ground_truth_obeys_its_own_contract_and_outcomes(source, vocabulary):
    truth = ann.load_ground_truth(source)
    rows = truth.loc[truth["measure"] != "none"]
    canonical = ann.validate_announcements(
        rows.drop(columns="outcome"), measures=vocabulary, name=source
    )
    labels = ann.outcomes(canonical, reference="2026-12-31")
    expected = rows.sort_values("announced_on", kind="stable")["outcome"].tolist()
    assert labels.tolist() == expected


def test_the_hard_case_is_in_the_acp_ground_truth_and_labelled_superseded():
    truth = ann.load_ground_truth("acp_advisories")
    feb = truth.loc[
        (truth["source_id"] == "A-48-2023") & (truth["effective_from"] == pd.Timestamp("2024-02-01"))
    ]
    assert feb["value"].iloc[0] == 18 and feb["outcome"].iloc[0] == "superseded"


def test_a_document_number_comes_from_the_document_not_the_index():
    """The index row labelled A-22-2024 serves A-43-2024's PDF."""
    truth = ann.load_ground_truth("acp_advisories")
    assert "A-43-2024" in set(truth["source_id"]) and "A-22-2024" not in set(truth["source_id"])


def test_sca_measure_pattern_accepts_lineages_and_refuses_free_text():
    assert ann.SCA_MEASURE_PATTERN.fullmatch("route_rebate_max_pct.container.c2_2016")
    assert ann.SCA_MEASURE_PATTERN.fullmatch("surcharge_pct.crude_tanker_laden")
    assert not ann.SCA_MEASURE_PATTERN.fullmatch("surcharge_pct.containers")
    assert not ann.SCA_MEASURE_PATTERN.fullmatch("rebate_pct.container.c3_2025")


def test_scoring_a_perfect_parse_is_one_and_a_dropped_row_costs_recall():
    truth = ann.load_ground_truth("sca_circulars")
    perfect = truth.loc[truth["measure"] != "none"].drop(columns="outcome")
    report = ann.score_against_ground_truth(perfect, truth)
    assert report["row_precision"] == report["row_recall"] == 1.0
    assert all(f["recall"] == 1.0 for f in report["fields"].values())
    worse = perfect.iloc[1:].copy()
    worse.loc[worse.index[0], "value"] = 99.0
    report = ann.score_against_ground_truth(worse, truth)
    assert report["row_recall"] < 1.0 and report["row_precision"] == 1.0
    assert report["fields"]["value"]["precision"] < 1.0
    assert len(report["missed"]) == 1 and report["field_errors"][0]["field"] == "value"


def test_scoring_counts_a_row_for_a_none_document_as_spurious():
    truth = ann.load_ground_truth("sca_circulars")
    perfect = truth.loc[truth["measure"] != "none"].drop(columns="outcome")
    extra = frame([("SCA-429", "2025-02-10", "rebate_pct.container", 5, "2025-03-01", NaT)])
    report = ann.score_against_ground_truth(pd.concat([perfect, extra]), truth)
    assert report["row_precision"] < 1.0 and report["spurious"]


@pytest.mark.parametrize(
    ("source", "vocabulary"),
    [
        ("acp_advisories_holdout", list(ann.ACP_MEASURES)),
        ("sca_circulars_holdout", ann.SCA_MEASURE_PATTERN),
    ],
)
def test_holdout_sets_load_and_obey_the_contract(source, vocabulary):
    truth = ann.load_ground_truth(source)
    rows = truth.loc[truth["measure"] != "none"].drop(columns="outcome")
    assert len(rows) >= 4
    ann.validate_announcements(rows, measures=vocabulary, name=source)
