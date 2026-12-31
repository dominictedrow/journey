"""Daily to weekly aggregation, and the data defects that aggregation can hide.

The project forecasts **weekly** throughput 2-4 weeks ahead, so every daily series passes
through here exactly once. Two things are deliberate.

Partial weeks are dropped
-------------------------
The first and last week of a fetch are almost never seven days long. Under ``how="sum"`` a
three-day week reads as a 57% collapse in traffic, and a model trained through that learns
a cliff that is an artifact of where the download stopped. Under ``how="mean"`` it is
merely noisy. Both are wrong, so by default a week that is not complete is not emitted, and
``n_days`` is carried on every row so a caller can check rather than trust.

Defective days are flagged, never silently averaged over
--------------------------------------------------------
``docs/RESEARCH.md`` §1 lists three blackout days: 2022-05-12, 2023-02-14 and 2024-01-09.
**Checked against the 2026-12-31 snapshot, none of the three is defective.** Totals across
all 28 chokepoints on those days run 1.041, 1.010 and 0.890 of the centred 29-day median,
and Suez reads 67 transits on 2022-05-12 against 60/68/63/75 on the days either side.
Either PortWatch has since backfilled them or the dates were wrong when they were written
down. Dropping them as missing would discard three good days, so they are kept, and
:data:`DOCUMENTED_DEFECT_DAYS` records the check instead of the exclusion (D-021).

The days that *are* defective look nothing like those three. They are platform-wide AIS
coverage gaps, where many chokepoints fall together on the same day:
2021-10-11 puts 14 of 28 below 60% of their own local median with Luzon Strait at exactly
zero, and 2019-04-30 and 2025-12-08 do the same to 8 and 9 of them. A single chokepoint
dropping is a trade event worth forecasting; two thirds of the world's straits dropping on
one day is a telemetry outage. :func:`coverage_outliers` is that detector, written so the
finding is reproducible rather than asserted.

Nothing here excludes anything from scoring. The loader's job is to make the defect
visible and addressable; whether a flagged week is dropped from a results table is a
scoring decision, and it belongs to the backtest harness with a decision row behind it.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

import pandas as pd

__all__ = [
    "DOCUMENTED_DEFECT_DAYS",
    "OUTLIER_MIN_CHOKEPOINTS",
    "OUTLIER_RATIO",
    "WEEK_STARTS_ON",
    "WEEK_START_MONDAY",
    "WEEK_START_SUNDAY",
    "coverage_outliers",
    "week_start_of",
    "weekly_index",
]

WEEK_START_MONDAY = 0
WEEK_START_SUNDAY = 6

#: **Weeks start on Sunday**, in Python's weekday numbering where Monday is 0.
#:
#: This is not the ISO convention and it is chosen on evidence (D-022). The bar this whole
#: project is scored against is the baseline table in ``docs/RESEARCH.md`` §6, and that
#: table was computed on Sunday-start weeks. Reproducing it under Monday-start weeks leaves
#: a mean absolute error of 0.28pp across the 48 cells with six cells off by more than
#: 0.5pp; under Sunday-start weeks the same reproduction lands at **0.054pp mean, 0.200pp
#: worst case, and not one cell off by 0.5pp**. Since every claim in this project is of the
#: form "better or not better than that bar", agreeing with the bar's own week convention
#: matters more than agreeing with ISO 8601. Pass ``week_starts_on=WEEK_START_MONDAY`` for
#: an ISO run; it is a one-argument robustness variant, not a rewrite.
WEEK_STARTS_ON = WEEK_START_SUNDAY

#: The blackout days ``docs/RESEARCH.md`` §1 records, with what the data actually shows.
#: Kept as a record of a check that was made, not as an exclusion list (D-021).
DOCUMENTED_DEFECT_DAYS: dict[date, str] = {
    date(2022, 5, 12): (
        "RESEARCH §1 lists this as a blackout day. Not defective in the 2026-12-31 "
        "snapshot: all-chokepoint total is 1.041x the centred 29-day median, and Suez "
        "reads 67 against 60/68/63/75 on the surrounding days. Not excluded."
    ),
    date(2023, 2, 14): (
        "RESEARCH §1 blackout day. Not defective in the 2026-12-31 snapshot: total is "
        "1.010x the centred 29-day median. Not excluded."
    ),
    date(2024, 1, 9): (
        "RESEARCH §1 blackout day. Total is 0.890x the centred 29-day median in the "
        "2026-12-31 snapshot — low, but 30-odd days in the series are lower and it is "
        "well inside ordinary variation. Not excluded."
    ),
}

#: A day is a candidate coverage gap when at least this many chokepoints fall below
#: :data:`OUTLIER_RATIO` of their own centred local median on the same day. Both numbers
#: are conventions, not findings, which is why they are named and overridable.
OUTLIER_RATIO = 0.6
OUTLIER_MIN_CHOKEPOINTS = 6
_MEDIAN_WINDOW = 29


def week_start_of(
    stamps: pd.Series | pd.DatetimeIndex,
    *,
    week_starts_on: int = WEEK_STARTS_ON,
) -> pd.Series | pd.DatetimeIndex:
    """The first day of the week each stamp belongs to, Sunday-anchored by default.

    Public because it is the **one** place the project's week anchor is implemented
    (D-022). The target panel, the regime windows and every S03 covariate have to agree
    on which Sunday a Wednesday belongs to, and six modules each reaching for pandas'
    ``freq="W"`` — which is Sunday-*ending*, not Sunday-starting — would not agree.

    Arithmetic rather than resampling, so a series with gaps in it still lands in the
    right bucket and the anchor stays an argument rather than a frequency alias.
    """
    if week_starts_on not in range(7):
        raise ValueError(
            f"week_starts_on must be 0 (Monday) to 6 (Sunday), not {week_starts_on!r}"
        )
    if isinstance(stamps, pd.DatetimeIndex):
        offset = (stamps.day_of_week - week_starts_on) % 7
        return (stamps - pd.to_timedelta(offset, unit="D")).normalize()
    moments = pd.to_datetime(stamps)
    offset = (moments.dt.day_of_week - week_starts_on) % 7
    return (moments - pd.to_timedelta(offset, unit="D")).dt.normalize()


def coverage_outliers(
    daily: pd.DataFrame,
    *,
    value_column: str = "n_total",
    ratio: float = OUTLIER_RATIO,
    min_chokepoints: int = OUTLIER_MIN_CHOKEPOINTS,
    window: int = _MEDIAN_WINDOW,
) -> pd.DataFrame:
    """Find days that look like a platform-wide AIS gap rather than a trade event.

    Each chokepoint is compared against **its own** centred rolling median, so a busy
    strait and a quiet one are judged on the same scale, and a day is reported when
    ``min_chokepoints`` or more of them fall below ``ratio`` of that median together.

    The centred median means this is a diagnostic, not a feature: it uses days after the
    day it judges, so it must never be computed inside a backtest fold. It exists to be
    run once over a snapshot and written into a handoff.

    Returns one row per flagged day with the count and the names, worst first.
    """
    required = {"date", "portid", value_column}
    missing = required - set(daily.columns)
    if missing:
        raise KeyError(f"coverage_outliers needs columns {sorted(missing)}")

    wide = (
        daily.pivot_table(index="date", columns="portid", values=value_column, aggfunc="sum")
        .sort_index()
        .astype("float64")
    )
    medians = wide.rolling(window, center=True, min_periods=window // 2).median()
    # A median of zero carries no scale to compare against — Bering sits at zero for most
    # of the year — so those cells are not judged at all rather than judged as a collapse.
    below = (wide < ratio * medians) & (medians > 0)

    counts = below.sum(axis=1)
    flagged = counts[counts >= min_chokepoints]
    if flagged.empty:
        return pd.DataFrame(columns=["date", "n_chokepoints_low", "share_of_total", "chokepoints"])

    rows = []
    totals = wide.sum(axis=1)
    total_medians = totals.rolling(window, center=True, min_periods=window // 2).median()
    for day, count in flagged.sort_values(ascending=False).items():
        names = sorted(below.columns[below.loc[day]].tolist())
        denominator = total_medians.get(day)
        rows.append(
            {
                "date": day,
                "n_chokepoints_low": int(count),
                "share_of_total": (
                    round(float(totals[day] / denominator), 3)
                    if denominator and denominator > 0
                    else None
                ),
                "chokepoints": ",".join(names),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["n_chokepoints_low", "date"], ascending=[False, True]
    ).reset_index(drop=True)


def weekly_index(
    daily: pd.DataFrame,
    *,
    value_columns: Sequence[str] | None = None,
    how: str = "mean",
    group_column: str = "portid",
    exclude_days: Sequence[date] | None = None,
    drop_partial: bool = True,
    week_starts_on: int = WEEK_STARTS_ON,
) -> pd.DataFrame:
    """Aggregate a tidy daily panel to weeks, Sunday-start by default (:data:`WEEK_STARTS_ON`).

    ``how="mean"`` gives mean transits per day in the week and is the project default: it
    is the form ``docs/RESEARCH.md`` §6 quotes its baseline WAPE figures in, and it
    degrades gracefully when a week is short. ``how="sum"`` gives weekly totals and does
    not — read ``n_days`` before using it.

    ``exclude_days`` drops the named days before aggregating and is **empty by default**.
    Nothing is dropped unless a caller asks, and any week that lost a day is marked by
    ``n_days < 7`` and by ``has_excluded_day``.

    Returns one row per ``(group_column, week_start)`` carrying ``week_start``,
    ``week_end``, the aggregated values, ``n_days`` and ``has_excluded_day``.
    """
    if how not in {"mean", "sum"}:
        raise ValueError(f"how must be 'mean' or 'sum', not {how!r}")
    if week_starts_on not in range(7):
        raise ValueError(f"week_starts_on must be 0 (Monday) to 6 (Sunday), not {week_starts_on!r}")
    if "date" not in daily.columns or group_column not in daily.columns:
        raise KeyError(f"weekly_index needs a 'date' column and a {group_column!r} column")

    frame = daily.copy()
    frame["date"] = pd.to_datetime(frame["date"])

    if value_columns is None:
        value_columns = [
            column
            for column in frame.columns
            if column not in {"date", group_column, "portname"}
            and pd.api.types.is_numeric_dtype(frame[column])
        ]
    value_columns = list(value_columns)
    if not value_columns:
        raise ValueError("weekly_index found no numeric value columns to aggregate")

    excluded = {pd.Timestamp(day) for day in (exclude_days or ())}
    frame["_excluded"] = frame["date"].isin(excluded)
    kept = frame.loc[~frame["_excluded"]].copy()

    # The first day of the week each date belongs to, from the one implementation of the
    # project's week anchor.
    def _week_start(stamps: pd.Series) -> pd.Series:
        return week_start_of(stamps, week_starts_on=week_starts_on)

    kept["week_start"] = _week_start(kept["date"])

    aggregations: dict[str, str] = {column: how for column in value_columns}
    grouped = kept.groupby([group_column, "week_start"], as_index=False, observed=True).agg(
        {**aggregations, "date": "nunique"}
    )
    grouped = grouped.rename(columns={"date": "n_days"})

    # How many days each week *should* have had, counted from the unfiltered input, so a
    # week that is short because a day was excluded is distinguishable from one that is
    # short because the download stopped mid-week.
    frame["week_start"] = _week_start(frame["date"])
    available = (
        frame.groupby([group_column, "week_start"], as_index=False, observed=True)
        .agg(n_days_available=("date", "nunique"), has_excluded_day=("_excluded", "any"))
    )
    grouped = grouped.merge(available, on=[group_column, "week_start"], how="left")

    grouped["week_end"] = grouped["week_start"] + pd.Timedelta(days=6)
    if drop_partial:
        grouped = grouped.loc[grouped["n_days_available"] == 7]

    if "portname" in daily.columns and group_column == "portid":
        names = daily.drop_duplicates("portid").set_index("portid")["portname"]
        grouped["portname"] = grouped["portid"].map(names)

    ordered = [
        group_column,
        *(["portname"] if "portname" in grouped.columns else []),
        "week_start",
        "week_end",
        *value_columns,
        "n_days",
        "has_excluded_day",
    ]
    return (
        grouped.loc[:, ordered]
        .sort_values([group_column, "week_start"], kind="stable")
        .reset_index(drop=True)
    )
