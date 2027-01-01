"""The builder-facing contract for every covariate source (S03).

Written before ``features.py`` exists, per ``docs/PLAN.md``. Six builders write one source
module each and they share nothing but this contract, so what it fails to pin, six people
will each decide differently.

The contract is one sentence: **a covariate is a long frame of**
``(week_start, feature, value, available_at)`` **whose ``available_at`` is a publication
date, shifted once at construction time** (D-006). Everything below is a consequence.

Three of these tests exist because the mistake they catch is silent rather than loud:

*   ``test_a_reference_period_key_is_caught_by_the_preflight_guard`` — a covariate keyed on
    the period it describes instead of the date it was printed produces an empty column at
    every origin and a results table that looks identical to a real run (D-025).
*   ``test_duplicate_week_and_feature_is_refused`` — a duplicated key does not raise
    anywhere downstream, it silently averages or silently wins, depending on which pandas
    call sees it first.
*   ``test_weekly_from_daily_will_not_default_its_availability_lag`` — a weekly mean of
    daily data is not knowable until the week ends. Stamping it with ``week_start`` leaks
    up to six days, which is smaller than any publication lag in the project and therefore
    invisible in every plot.
"""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from chokepoint import backtest, calendar, features

# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def sundays(start: str, periods: int) -> pd.DatetimeIndex:
    """``periods`` consecutive Sunday-start weeks from ``start``, which must be a Sunday."""
    first = pd.Timestamp(start)
    assert first.day_of_week == calendar.WEEK_START_SUNDAY, f"{start} is not a Sunday"
    return pd.date_range(first, periods=periods, freq="7D")


def simple_frame(
    *,
    feature: str = "economic.global.brent_spot",
    periods: int = 10,
    start: str = "2024-01-07",
    lag_days: int = 7,
) -> pd.DataFrame:
    weeks = sundays(start, periods)
    return pd.DataFrame(
        {
            "week_start": weeks,
            "feature": feature,
            "value": [float(i) for i in range(periods)],
            "available_at": weeks + pd.Timedelta(days=lag_days),
        }
    )


# --------------------------------------------------------------------------------------
# The schema itself
# --------------------------------------------------------------------------------------


def test_feature_columns_are_the_harness_columns_and_nothing_else():
    """``features`` does not get to invent a second feature schema."""
    assert features.FEATURE_COLUMNS == backtest.FEATURE_COLUMNS
    assert features.FEATURE_COLUMNS == ("week_start", "feature", "value", "available_at")


def test_validate_returns_the_frame_in_the_canonical_column_order():
    scrambled = simple_frame().loc[:, ["value", "available_at", "feature", "week_start"]]
    out = features.validate_features(scrambled)
    assert tuple(out.columns) == features.FEATURE_COLUMNS


def test_validate_pins_the_dtypes():
    frame = simple_frame()
    frame["week_start"] = frame["week_start"].astype(str)
    frame["available_at"] = frame["available_at"].astype(str)
    frame["value"] = frame["value"].astype("int64")
    out = features.validate_features(frame)
    assert pd.api.types.is_datetime64_any_dtype(out["week_start"])
    assert pd.api.types.is_datetime64_any_dtype(out["available_at"])
    assert out["value"].dtype == "float64"
    assert out["feature"].dtype == "object" or isinstance(out["feature"].dtype, pd.StringDtype)


def test_validate_sorts_by_feature_then_week():
    shuffled = simple_frame(periods=6).sample(frac=1.0, random_state=0)
    out = features.validate_features(shuffled)
    assert out["week_start"].is_monotonic_increasing
    assert out.equals(features.validate_features(out))  # idempotent


@pytest.mark.parametrize("column", features.FEATURE_COLUMNS)
def test_a_missing_column_is_refused_by_name(column: str):
    frame = simple_frame().drop(columns=[column])
    with pytest.raises(features.FeatureError, match=column):
        features.validate_features(frame)


def test_extra_columns_are_refused_rather_than_quietly_dropped():
    """A builder carrying its own scratch column has misunderstood the interface."""
    frame = simple_frame().assign(reference_period="2024-01")
    with pytest.raises(features.FeatureError, match="reference_period"):
        features.validate_features(frame)


def test_an_empty_frame_with_the_right_columns_is_valid():
    """``assemble`` must survive a source that legitimately has nothing in range."""
    empty = pd.DataFrame({column: [] for column in features.FEATURE_COLUMNS})
    out = features.validate_features(empty)
    assert len(out) == 0
    assert tuple(out.columns) == features.FEATURE_COLUMNS


# --------------------------------------------------------------------------------------
# Availability is a publication date (D-006)
# --------------------------------------------------------------------------------------


def test_a_missing_availability_date_is_refused():
    frame = simple_frame()
    frame.loc[2, "available_at"] = pd.NaT
    with pytest.raises(features.FeatureError, match="available_at"):
        features.validate_features(frame)


def test_an_availability_date_before_the_week_is_allowed_because_that_is_an_announcement():
    """The whole Panama and Suez thesis lives in this row shape (D-003, D-015).

    A draft restriction announced in March for May is *known* in March. A guard blunt
    enough to insist ``available_at >= week_start`` would delete the only covariate family
    with genuine lead time.
    """
    weeks = sundays("2024-03-03", 4)
    announced = pd.DataFrame(
        {
            "week_start": weeks,
            "feature": "acp.panama.max_draft_ft",
            "value": [48.0, 47.5, 47.0, 47.0],
            "available_at": pd.Timestamp("2024-02-01"),
        }
    )
    out = features.validate_features(announced)
    assert (out["available_at"] < out["week_start"]).all()


def test_published_at_shifts_a_reference_period_to_its_publication_date():
    reference = pd.Series(sundays("2024-01-07", 3))
    published = features.published_at(reference, lag_days=21)
    assert (published - reference == pd.Timedelta(days=21)).all()


def test_published_at_refuses_a_negative_lag():
    """A negative lag is a covariate published before the period it describes.

    That is a forecast, not an observation, and it is built by stamping the publication
    date directly — not by passing a negative number to a function named for a lag.
    """
    with pytest.raises(ValueError, match="lag"):
        features.published_at(pd.Series(sundays("2024-01-07", 2)), lag_days=-7)


# --------------------------------------------------------------------------------------
# Feature names
# --------------------------------------------------------------------------------------


def test_feature_name_builds_the_three_segment_grammar():
    assert (
        features.feature_name("openmeteo", "panama", "precipitation_sum")
        == "openmeteo.panama.precipitation_sum"
    )


def test_parse_feature_name_round_trips():
    name = features.feature_name("enso", "nino34", "alert_status")
    assert features.parse_feature_name(name) == ("enso", "nino34", "alert_status")


@pytest.mark.parametrize(
    "bad",
    [
        "OpenMeteo.panama.precip",  # capitals
        "openmeteo.panama",  # two segments
        "openmeteo.panama.precip.sum",  # four segments
        "openmeteo..precip",  # empty segment
        "openmeteo.panama.precip sum",  # space
        "openmeteo.panama.precip-sum",  # hyphen
        "1meteo.panama.precip",  # leading digit
    ],
)
def test_a_name_off_the_grammar_is_refused(bad: str):
    frame = simple_frame(feature=bad)
    with pytest.raises(features.FeatureError, match="feature name"):
        features.validate_features(frame)


def test_an_unknown_geography_is_refused_and_the_message_says_what_to_do():
    """Six builders left to name places freely produce ``panama``, ``panama_canal`` and
    ``pan`` for one place, and nothing downstream can join them back together."""
    frame = simple_frame(feature="openmeteo.panama_canal_zone.precipitation_sum")
    with pytest.raises(features.FeatureError) as excinfo:
        features.validate_features(frame)
    message = str(excinfo.value)
    assert "panama_canal_zone" in message
    assert "GEOGRAPHIES" in message


def test_every_chokepoint_geography_maps_back_to_a_portid():
    """The join S05 has to make: a feature's geography to the series it predicts."""
    for portid, geography in features.CHOKEPOINT_GEOGRAPHY.items():
        assert geography in features.GEOGRAPHIES
        assert portid.startswith("chokepoint")


def test_validate_can_require_that_every_row_belongs_to_one_source():
    """A builder's own test asserts its module emits only its own namespace."""
    frame = pd.concat(
        [simple_frame(feature="enso.nino34.oni"), simple_frame(feature="economic.global.gscpi")],
        ignore_index=True,
    )
    features.validate_features(frame)  # fine in the assembled frame
    with pytest.raises(features.FeatureError, match="economic"):
        features.validate_features(frame, source="enso")


# --------------------------------------------------------------------------------------
# Values
# --------------------------------------------------------------------------------------


def test_a_nan_value_is_refused():
    """The null column that reads as 'no waves' (D-005): a source that returns nulls for a
    period it does not cover must emit no row, not a row holding NaN."""
    frame = simple_frame()
    frame.loc[3, "value"] = float("nan")
    with pytest.raises(features.FeatureError, match="NaN"):
        features.validate_features(frame)


def test_an_infinite_value_is_refused():
    frame = simple_frame()
    frame.loc[1, "value"] = float("inf")
    with pytest.raises(features.FeatureError, match="finite"):
        features.validate_features(frame)


def test_a_non_numeric_value_is_refused_rather_than_coerced():
    """``enso`` has a categorical alert status. It is encoded as a number by the source,
    with the mapping in the module, not left as a string for a model to guess at."""
    frame = simple_frame()
    frame["value"] = frame["value"].astype(object)
    frame.loc[0, "value"] = "El Nino Advisory"
    with pytest.raises(features.FeatureError, match="numeric"):
        features.validate_features(frame)


def test_duplicate_week_and_feature_is_refused():
    frame = pd.concat([simple_frame(periods=3), simple_frame(periods=3)], ignore_index=True)
    with pytest.raises(features.FeatureError, match="duplicate"):
        features.validate_features(frame)


def test_two_vintages_of_one_week_are_still_a_duplicate():
    """Point-in-time sources are tempting to express as one row per vintage. They are not.

    ``run_backtest`` filters on ``available_at`` and then hands the model every surviving
    row; two vintages of the same week would both survive and the model would see the
    week twice. A revised series is a **separate feature** — ``..._vintage1`` — or it is
    reduced to the latest vintage known at the origin by the source itself.
    """
    first = simple_frame(periods=2, lag_days=7)
    revised = simple_frame(periods=2, lag_days=35)
    with pytest.raises(features.FeatureError, match="duplicate"):
        features.validate_features(pd.concat([first, revised], ignore_index=True))


# --------------------------------------------------------------------------------------
# Weeks
# --------------------------------------------------------------------------------------


def test_week_start_is_the_projects_sunday_anchor_not_iso():
    """D-022. Six builders, six chances to reach for ``freq='W'``, which is Sunday-*end*."""
    monday_anchored = simple_frame()
    monday_anchored["week_start"] = monday_anchored["week_start"] + pd.Timedelta(days=1)
    with pytest.raises(features.FeatureError, match="Sunday"):
        features.validate_features(monday_anchored)


def test_a_timestamp_with_a_time_of_day_is_refused():
    frame = simple_frame()
    frame.loc[0, "week_start"] = frame.loc[0, "week_start"] + pd.Timedelta(hours=9)
    with pytest.raises(features.FeatureError, match="midnight"):
        features.validate_features(frame)


def test_week_start_of_agrees_with_the_calendar_module():
    days = pd.Series(pd.date_range("2024-01-01", periods=40, freq="D"))
    anchored = features.week_start_of(days)
    assert set(anchored.dt.day_of_week.unique()) == {calendar.WEEK_START_SUNDAY}
    assert ((days - anchored).dt.days.between(0, 6)).all()
    # And it is the same arithmetic the weekly panel was built with.
    panel = calendar.weekly_index(
        pd.DataFrame({"date": days, "portid": "chokepoint2", "n_total": 1.0}),
        drop_partial=False,
    )
    assert set(panel["week_start"]) <= set(anchored)


def test_weekly_from_daily_will_not_default_its_availability_lag():
    """``available_lag_days`` is keyword-only and required, by design."""
    daily = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-07", periods=28, freq="D"),
            "level_ft": 84.0,
        }
    )
    with pytest.raises(TypeError):
        features.weekly_from_daily(daily, value_columns=["level_ft"])  # type: ignore[call-arg]


def test_weekly_from_daily_stamps_availability_after_the_week_ends():
    daily = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-07", periods=21, freq="D"),
            "level_ft": [84.0] * 21,
        }
    )
    weekly = features.weekly_from_daily(
        daily, value_columns=["level_ft"], available_lag_days=1
    )
    assert len(weekly) == 3
    # The week runs Sunday to Saturday, so a mean over it is knowable on the Sunday after.
    assert (weekly["available_at"] - weekly["week_start"] == pd.Timedelta(days=7)).all()
    assert set(weekly["week_start"].dt.day_of_week) == {calendar.WEEK_START_SUNDAY}


def test_weekly_from_daily_drops_a_partial_week_by_default():
    daily = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-07", periods=10, freq="D"),
            "level_ft": 84.0,
        }
    )
    weekly = features.weekly_from_daily(
        daily, value_columns=["level_ft"], available_lag_days=1
    )
    assert len(weekly) == 1  # the 3-day tail is not a week


# --------------------------------------------------------------------------------------
# as_feature_rows: the one melt every builder uses
# --------------------------------------------------------------------------------------


def test_as_feature_rows_melts_a_wide_weekly_frame():
    weekly = pd.DataFrame(
        {
            "week_start": sundays("2024-01-07", 3),
            "available_at": sundays("2024-01-07", 3) + pd.Timedelta(days=7),
            "precipitation_sum": [1.0, 2.0, 3.0],
            "wind_speed_10m_max": [4.0, 5.0, 6.0],
        }
    )
    long = features.as_feature_rows(
        weekly,
        source="openmeteo",
        geography="panama",
        variables=("precipitation_sum", "wind_speed_10m_max"),
    )
    assert tuple(long.columns) == features.FEATURE_COLUMNS
    assert set(long["feature"]) == {
        "openmeteo.panama.precipitation_sum",
        "openmeteo.panama.wind_speed_10m_max",
    }
    assert len(long) == 6
    features.validate_features(long, source="openmeteo")


def test_as_feature_rows_renames_variables_when_given_a_mapping():
    weekly = pd.DataFrame(
        {
            "week_start": sundays("2024-01-07", 2),
            "available_at": sundays("2024-01-07", 2),
            "GATUN_LAKE_LEVEL(FEET)": [84.1, 84.0],
        }
    )
    long = features.as_feature_rows(
        weekly,
        source="gatun",
        geography="gatun_lake",
        variables={"GATUN_LAKE_LEVEL(FEET)": "level_ft"},
    )
    assert set(long["feature"]) == {"gatun.gatun_lake.level_ft"}


def test_as_feature_rows_drops_nan_rows_rather_than_emitting_them():
    """A source with a gap emits no row for that week. The harness reads 'no row' as
    'not known', which is the truth; it would read NaN as a number."""
    weekly = pd.DataFrame(
        {
            "week_start": sundays("2024-01-07", 3),
            "available_at": sundays("2024-01-07", 3),
            "wave_height_max": [1.0, float("nan"), 2.0],
        }
    )
    long = features.as_feature_rows(
        weekly, source="openmeteo", geography="cape", variables=("wave_height_max",)
    )
    assert len(long) == 2


# --------------------------------------------------------------------------------------
# assemble
# --------------------------------------------------------------------------------------


def test_assemble_concatenates_and_validates():
    combined = features.assemble(
        simple_frame(feature="enso.nino34.oni", periods=4),
        simple_frame(feature="economic.global.gscpi", periods=4),
    )
    assert len(combined) == 8
    assert tuple(combined.columns) == features.FEATURE_COLUMNS


def test_assemble_refuses_two_sources_claiming_the_same_feature_name():
    with pytest.raises(features.FeatureError, match="twice"):
        features.assemble(
            simple_frame(feature="enso.nino34.oni", periods=2, start="2024-01-07"),
            simple_frame(feature="enso.nino34.oni", periods=2, start="2024-03-03"),
        )


def test_assemble_accepts_no_frames_at_all():
    empty = features.assemble()
    assert len(empty) == 0
    assert tuple(empty.columns) == features.FEATURE_COLUMNS


def test_pivot_features_is_as_known_wide_for_a_model():
    long = features.assemble(
        simple_frame(feature="enso.nino34.oni", periods=4),
        simple_frame(feature="economic.global.gscpi", periods=4),
    )
    wide = features.pivot_features(long)
    assert list(wide.columns) == ["economic.global.gscpi", "enso.nino34.oni"]
    assert wide.index.name == "week_start"
    assert len(wide) == 4


# --------------------------------------------------------------------------------------
# The source interface the six builders implement
# --------------------------------------------------------------------------------------


def test_source_meta_carries_the_publication_story():
    """'Maybe you used the covariates wrong' is the first objection to a null, so each
    source states its own publication lag and lead time in code, not in a handoff."""
    meta = features.SourceMeta(
        name="gatun",
        url="https://evtms-rpts.pancanal.com/eng/h2o/Download_Gatun_Lake_Water_Level_History.csv",
        licence="none stated; fetched at run time, nothing committed (D-008)",
        cadence="daily",
        publication="Daily level is published the following day; the projection CSV serves "
        "only the current vintage and is archived per snapshot.",
        lead="none for the observed level; the projection carries ~4 weeks",
        geographies=("gatun_lake",),
    )
    assert meta.name == "gatun"
    assert meta.geographies == ("gatun_lake",)


def test_source_meta_geographies_must_be_known():
    with pytest.raises(features.FeatureError, match="GEOGRAPHIES"):
        features.SourceMeta(
            name="gatun",
            url="https://example.invalid",
            licence="x",
            cadence="daily",
            publication="x",
            lead="x",
            geographies=("atlantis",),
        )


def test_a_source_satisfies_the_protocol_structurally():
    """What a builder hands back: ``META``, a network ``fetch``, and a pure ``to_features``."""

    class Stub:
        meta = features.SourceMeta(
            name="economic",
            url="https://api.eia.gov/v2/petroleum/pri/spt/data/",
            licence="US Government public domain",
            cadence="daily",
            publication="Spot prices publish next business day.",
            lead="none",
            geographies=("global",),
        )

        def fetch(self, *, start, end, snapshot_date=None, client=None):
            return pd.DataFrame({"date": [start], "brent_spot": [80.0]})

        def to_features(self, raw):
            return simple_frame(feature="economic.global.brent_spot", periods=2)

    source: features.CovariateSource = Stub()
    frame = source.to_features(source.fetch(start=date(2024, 1, 7), end=date(2024, 1, 14)))
    features.validate_features(frame, source=source.meta.name)


# --------------------------------------------------------------------------------------
# Integration with the harness: the guards actually bite
# (``weekly_panel`` and ``harness_smoke`` come from tests/conftest.py)
# --------------------------------------------------------------------------------------


def test_an_assembled_frame_passes_the_preflight_guard(weekly_panel: pd.DataFrame):
    weeks = weekly_panel["week_start"]
    frame = features.validate_features(
        pd.DataFrame(
            {
                "week_start": weeks,
                "feature": "gatun.gatun_lake.level_ft",
                "value": 84.0,
                "available_at": weeks + pd.Timedelta(days=7),
            }
        )
    )
    folds = backtest.rolling_origins(
        pd.DatetimeIndex(weeks), horizon=2, min_train=52, step=4
    )
    backtest.assert_features_usable(frame, folds)  # does not raise


def test_a_reference_period_key_is_caught_by_the_preflight_guard(weekly_panel: pd.DataFrame):
    """The S02 finding, re-asserted from the feature side: a covariate stamped with the
    period it describes rather than the date it was printed is the failure that produces a
    full results table out of no data at all (D-025)."""
    weeks = weekly_panel["week_start"]
    frame = features.validate_features(
        pd.DataFrame(
            {
                "week_start": weeks,
                "feature": "economic.global.gscpi",
                "value": 1.0,
                # Published three years after the week it covers: unreachable at every origin.
                "available_at": weeks + pd.Timedelta(days=365 * 3),
            }
        )
    )
    folds = backtest.rolling_origins(
        pd.DatetimeIndex(weeks), horizon=2, min_train=52, step=4
    )
    with pytest.raises(backtest.LeakageError, match="unavailable at every forecast origin"):
        backtest.assert_features_usable(frame, folds)


def test_an_announced_feature_survives_the_cutoff_filter():
    """``features_as_known`` keeps a future week that was already announced. This is the
    mechanism the Panama and Suez channels depend on, checked end to end."""
    weeks = sundays("2024-03-03", 6)
    announced = features.validate_features(
        pd.DataFrame(
            {
                "week_start": weeks,
                "feature": "acp.panama.booking_slots",
                "value": [24.0, 24.0, 22.0, 22.0, 22.0, 24.0],
                "available_at": pd.Timestamp("2024-02-15"),
            }
        )
    )
    known = backtest.features_as_known(announced, "2024-03-03")
    assert len(known) == 6
    assert (known["week_start"] > pd.Timestamp("2024-03-03")).sum() == 5


def test_a_feature_frame_runs_through_one_origin_of_the_real_harness(
    weekly_panel: pd.DataFrame,
):
    """The smoke test every builder's module is wired through before it is believed.

    A fetcher whose own unit tests pass can still emit a frame the harness refuses, and
    the harness is the only judge that matters.
    """
    weeks = weekly_panel["week_start"]
    frame = features.assemble(
        pd.DataFrame(
            {
                "week_start": weeks,
                "feature": "gatun.gatun_lake.level_ft",
                "value": [84.0 - (i % 7) * 0.1 for i in range(len(weeks))],
                "available_at": weeks + pd.Timedelta(days=7),
            }
        )
    )

    class SeesFeatures:
        name = "sees_features"

        def __init__(self) -> None:
            self.widths: list[int] = []

        def forecast(self, y, horizon, *, X=None, X_future=None):
            self.widths.append(0 if X is None else len(X))
            return float(y.iloc[-1])

    model = SeesFeatures()
    scored = backtest.run_backtest(
        weekly_panel,
        [model],
        chokepoints=["chokepoint2"],
        horizons=[2],
        min_train=52,
        step=20,
        features=frame,
    )
    assert len(scored) > 0
    assert all(width > 0 for width in model.widths), "the model was handed no covariates"


# --------------------------------------------------------------------------------------
# The registry
# --------------------------------------------------------------------------------------


def test_the_registry_names_every_planned_source():
    from chokepoint import sources

    assert set(sources.SOURCE_MODULES) == {
        "gatun",
        "enso",
        "openmeteo",
        "cds_seasonal",
        "economic",
        "calendar_features",
        "acp_advisories",  # S04
        "sca_circulars",  # S04
    }


def test_an_unwritten_source_is_reported_not_raised_at_import():
    """A fleet of six builders means some modules do not exist for most of a session."""
    from chokepoint import sources

    state = sources.available()
    assert set(state) == set(sources.SOURCE_MODULES)
    assert all(isinstance(ready, bool) for ready in state.values())


def test_loading_an_unknown_source_says_what_is_known():
    from chokepoint import sources

    with pytest.raises(KeyError, match="not a planned source"):
        sources.load("baltic_dry")


# --------------------------------------------------------------------------------------
# Single-vintage forecast products (D-032)
# --------------------------------------------------------------------------------------


def single_vintage_frame() -> pd.DataFrame:
    """What a forecast product looks like when only today's issue has been archived.

    The ACP water-level projection and EIA's STEO both serve the current vintage only, so
    in a fresh snapshot every row of theirs is stamped with today. The rows are correct and
    they are unusable: no past origin could have seen them.
    """
    future = sundays("2027-01-17", 4)
    return pd.DataFrame(
        {
            "week_start": future,
            "feature": "gatun.gatun_lake.projected_level_ft_lead2w",
            "value": [82.1, 82.0, 81.8, 81.7],
            "available_at": pd.Timestamp("2026-12-31"),
        }
    )


def test_availability_report_names_the_first_origin_each_feature_could_serve():
    frame = features.assemble(
        simple_frame(feature="economic.global.brent_spot", periods=4, start="2026-11-01"),
        single_vintage_frame(),
    )
    report = features.availability_report(frame)
    assert set(report["feature"]) == {
        "economic.global.brent_spot",
        "gatun.gatun_lake.projected_level_ft_lead2w",
    }
    row = report.set_index("feature").loc["gatun.gatun_lake.projected_level_ft_lead2w"]
    assert row["first_available"] == pd.Timestamp("2026-12-31")
    assert row["rows"] == 4


def test_drop_unusable_removes_a_single_vintage_product_and_says_so():
    frame = features.assemble(
        simple_frame(feature="economic.global.brent_spot", periods=4, start="2026-11-01"),
        single_vintage_frame(),
    )
    kept, dropped = features.drop_unusable(frame, last_cutoff="2026-12-27")
    assert set(kept["feature"]) == {"economic.global.brent_spot"}
    assert list(dropped["feature"]) == ["gatun.gatun_lake.projected_level_ft_lead2w"]
    assert dropped.iloc[0]["rows"] == 4
    # And what is left now satisfies the guard that would otherwise have aborted the run.
    folds = backtest.rolling_origins(
        pd.DatetimeIndex(sundays("2026-01-04", 52)), horizon=2, min_train=40
    )
    backtest.assert_features_usable(kept, folds)


def test_drop_unusable_is_not_called_for_you():
    """It is explicit, and the guard it relieves stays in place.

    An automatic drop is exactly the silent failure D-025 is about: the run would report
    exogenous-only results produced without the covariate it was supposed to test, and the
    results table would look identical. So the caller asks for the drop, in one place, and
    gets back a frame it has to print.
    """
    frame = features.assemble(single_vintage_frame())
    folds = backtest.rolling_origins(
        pd.DatetimeIndex(sundays("2026-01-04", 52)), horizon=2, min_train=40
    )
    with pytest.raises(backtest.LeakageError):
        backtest.assert_features_usable(frame, folds)


def test_drop_unusable_keeps_an_announcement_that_lands_before_the_cutoff():
    """An announced future week is usable; a forecast nobody had yet is not. Both have
    ``week_start`` in the future, so the test is availability, never the week."""
    weeks = sundays("2024-03-03", 4)
    announced = features.validate_features(
        pd.DataFrame(
            {
                "week_start": weeks,
                "feature": "acp.panama.booking_slots",
                "value": [24.0, 22.0, 22.0, 24.0],
                "available_at": pd.Timestamp("2024-02-01"),
            }
        )
    )
    kept, dropped = features.drop_unusable(announced, last_cutoff="2024-02-25")
    assert len(kept) == 4
    assert dropped.empty
