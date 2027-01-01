"""The covariate interface: what every source module in ``chokepoint.sources`` must produce.

S03 writes six fetchers in parallel and they share nothing but this module, so what this
module fails to fix, six builders will each fix differently. It is frozen before any of
them starts, for the reason ``docs/PLAN.md`` gives: a builder that has to invent an
interface will invent a different one from its sibling.

**The contract.** A covariate is a long frame of :data:`FEATURE_COLUMNS` —
``(week_start, feature, value, available_at)`` — in which

*   ``week_start`` is the Sunday-anchored week the value describes (D-022),
*   ``feature`` is ``<source>.<geography>.<variable>``, lower snake case in three segments,
*   ``value`` is a finite float, and a week with no observation has **no row** rather than
    a row holding NaN,
*   ``available_at`` is the date the value was **published**, shifted once here at
    construction time, never the period it describes (D-006).

That last column is the whole project. A monthly index covering September is not known in
September; a draft restriction announced in March for May *is* known in March. Both of
those are expressible in one column of publication dates and neither is expressible in a
library-level embargo, which is why ``docs/RESEARCH.md`` §8.7 found no forecasting library
that handles it and why this is hand-rolled.

**Why there are no per-horizon feature columns.** ``docs/PLAN.md`` S03 suggested building
``x_h2`` and ``x_h4`` with different vintage lags and letting ``mlforecast``'s
``horizon_feature_templates`` route them per horizon. The long frame makes that
unnecessary: availability is a property of each **row**, so a covariate known two weeks
ahead but not four is one feature whose rows stop being available at the right distance
from each origin, and :func:`chokepoint.backtest.features_as_known` does the routing. Two
differently-lagged copies of one covariate would also trip the duplicate-key check below,
which is the correct outcome — the model would otherwise see the same week twice (D-029).

**What this module deliberately does not do.** It does not fetch. :func:`validate_features`
and the helpers here are pure and offline, so every source module splits into a
network-marked ``fetch`` and a pure ``to_features`` that the fast suite can test without
touching someone else's service.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Protocol, runtime_checkable

import pandas as pd

from chokepoint.backtest import FEATURE_COLUMNS
from chokepoint.calendar import WEEK_START_SUNDAY, WEEK_STARTS_ON, week_start_of

__all__ = [
    "CHOKEPOINT_GEOGRAPHY",
    "FEATURE_COLUMNS",
    "FEATURE_DTYPES",
    "FEATURE_NAME_PATTERN",
    "GEOGRAPHIES",
    "NAME_SEGMENT_PATTERN",
    "CovariateSource",
    "FeatureError",
    "SourceMeta",
    "as_feature_rows",
    "assemble",
    "availability_report",
    "drop_unusable",
    "feature_name",
    "parse_feature_name",
    "pivot_features",
    "published_at",
    "validate_features",
    "week_start_of",
    "weekly_from_daily",
]


class FeatureError(ValueError):
    """A covariate frame breaks the contract in a way no downstream code would notice."""


#: The dtypes :func:`validate_features` pins. ``value`` is float even where the underlying
#: quantity is a count or a category code: the harness hands this column to models that
#: expect a number, and a nullable integer silently becomes ``object`` on concatenation.
FEATURE_DTYPES: dict[str, str] = {
    "week_start": "datetime64[ns]",
    "feature": "string",
    "value": "float64",
    "available_at": "datetime64[ns]",
}

#: ``<source>.<geography>.<variable>``, lower snake case, exactly three segments.
#:
#: Three rather than free-form because S05 and the write-up both have to group features by
#: where they came from and what they describe, and splitting a name is the only grouping
#: that survives a builder adding a variable nobody listed. Transforms live inside the
#: variable segment — ``precipitation_sum_28d`` — not in a fourth segment.
FEATURE_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*\.[a-z][a-z0-9_]+$")

#: One segment of that grammar, for checking a source or geography name on its own.
NAME_SEGMENT_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")

#: The place vocabulary, fixed so that six builders cannot produce ``panama``,
#: ``panama_canal`` and ``pan`` for one place. A source needing a geography that is not
#: here reports it to the lead rather than inventing one: the names are a join key, and a
#: join key invented in parallel does not join.
GEOGRAPHIES: dict[str, str] = {
    # Chokepoints in the headline set, named for the place rather than the portid so that
    # a reader of a feature name knows what it refers to.
    "suez": "Suez Canal (chokepoint1)",
    "panama": "Panama Canal (chokepoint2)",
    "bosporus": "Bosporus Strait (chokepoint3)",
    "bab_el_mandeb": "Bab el-Mandeb Strait (chokepoint4)",
    "malacca": "Strait of Malacca (chokepoint5)",
    "hormuz": "Strait of Hormuz (chokepoint6)",
    "cape": "Cape of Good Hope (chokepoint7)",
    "gibraltar": "Strait of Gibraltar (chokepoint8)",
    # Basins and water bodies: the physical catchment a covariate describes, which is not
    # the same place as the chokepoint it affects.
    "gatun_lake": "Gatun Lake, the Panama Canal's water supply",
    "panama_watershed": "The Panama Canal watershed box used for gridded precipitation",
    "nino34": "The Nino-3.4 region, 5N-5S 170W-120W",
    "red_sea": "The Red Sea and Gulf of Aden transit corridor",
    # Economic and calendar geographies.
    "global": "No geography: a world aggregate or a global index",
    "china": "Mainland China",
    "us": "United States",
    "us_gulf": "The US Gulf grain export range",
    "europe": "Europe or the euro area",
    "middle_east": "The Middle East, for regional risk and holiday features",
    "asia": "Asia, for regional aggregates",
}

#: Which geography describes each scored chokepoint. The join S05 makes when it asks "which
#: covariates are about the series I am forecasting?"
CHOKEPOINT_GEOGRAPHY: dict[str, str] = {
    "chokepoint1": "suez",
    "chokepoint2": "panama",
    "chokepoint3": "bosporus",
    "chokepoint4": "bab_el_mandeb",
    "chokepoint5": "malacca",
    "chokepoint6": "hormuz",
    "chokepoint7": "cape",
    "chokepoint8": "gibraltar",
}


# --------------------------------------------------------------------------------------
# Names
# --------------------------------------------------------------------------------------


def feature_name(source: str, geography: str, variable: str) -> str:
    """Build and check one feature name. Builders call this instead of f-stringing."""
    name = f"{source}.{geography}.{variable}"
    if not FEATURE_NAME_PATTERN.match(name):
        raise FeatureError(
            f"{name!r} is not a valid feature name. The grammar is "
            "'<source>.<geography>.<variable>', lower snake case, exactly three segments; "
            "put any transform inside the variable segment."
        )
    if geography not in GEOGRAPHIES:
        raise FeatureError(_unknown_geography_message([geography]))
    return name


def parse_feature_name(name: str) -> tuple[str, str, str]:
    """``'enso.nino34.oni'`` -> ``('enso', 'nino34', 'oni')``."""
    if not FEATURE_NAME_PATTERN.match(name):
        raise FeatureError(f"{name!r} is not a valid feature name")
    source, geography, variable = name.split(".")
    return source, geography, variable


def _unknown_geography_message(unknown: Sequence[str]) -> str:
    return (
        f"unknown geography {sorted(set(unknown))} in a feature name. The place vocabulary "
        "is fixed in features.GEOGRAPHIES so that six source modules cannot name one place "
        "three ways; a feature's geography is a join key. Report the geography you need to "
        "the session lead and it is added to GEOGRAPHIES — do not invent one, and do not "
        "reuse a near-miss."
    )


# --------------------------------------------------------------------------------------
# Publication dates
# --------------------------------------------------------------------------------------


def published_at(
    reference: pd.Series | pd.DatetimeIndex, *, lag_days: int
) -> pd.Series | pd.DatetimeIndex:
    """Shift a reference period to the date it was published (D-006).

    ``lag_days`` is measured from the ``week_start`` the row describes, so a monthly index
    covering a week and printed three weeks after that week's Sunday carries
    ``lag_days=21``. The shift is applied **once, here**, and the result is what the
    backtester reads; nothing downstream re-lags anything.

    A negative lag is refused. A covariate published before the period it describes is a
    forecast or an announcement — a CDS seasonal forecast, an ACP advisory, an SCA toll
    circular — and the honest way to express one is to stamp the actual publication date,
    not to subtract days from the period it talks about.
    """
    if lag_days < 0:
        raise ValueError(
            f"lag_days={lag_days} is negative. A value published before the period it "
            "describes is a forecast or an announcement: stamp its real publication date "
            "in available_at instead of back-dating the reference period."
        )
    shift = pd.Timedelta(days=int(lag_days))
    if isinstance(reference, pd.DatetimeIndex):
        return reference + shift
    return pd.to_datetime(reference) + shift


# --------------------------------------------------------------------------------------
# Weekly alignment
# --------------------------------------------------------------------------------------


def weekly_from_daily(
    daily: pd.DataFrame,
    *,
    value_columns: Sequence[str],
    available_lag_days: int,
    how: str = "mean",
    date_column: str = "date",
    min_days: int = 7,
    week_starts_on: int = WEEK_STARTS_ON,
) -> pd.DataFrame:
    """Aggregate a daily covariate to Sunday weeks and stamp its availability.

    ``available_lag_days`` is **required and keyword-only**, counted from the last day the
    week covers — the Saturday. A weekly mean of daily data is not knowable until the week
    has finished, so ``available_at = week_start + 6 days + available_lag_days``: a source
    that publishes next-day passes ``1``, one that publishes after a weekend passes ``3``,
    and ``0`` says the value is known on the Saturday itself. There is no default because
    stamping a weekly aggregate with ``week_start`` leaks up to six days, which is smaller
    than every publication lag in the project and therefore invisible in every plot and
    every diagnostic.

    Weeks shorter than ``min_days`` are dropped. A seven-day mean over three days is a
    different quantity, and the place to notice that is here, not in a model's residuals.
    """
    if how not in {"mean", "sum", "min", "max", "last", "first"}:
        raise ValueError(f"unsupported aggregation {how!r}")
    if date_column not in daily.columns:
        raise FeatureError(f"weekly_from_daily needs a {date_column!r} column")
    missing = [column for column in value_columns if column not in daily.columns]
    if missing:
        raise FeatureError(f"weekly_from_daily: {missing} are not columns of this frame")
    if available_lag_days < 0:
        raise ValueError("available_lag_days must be >= 0")

    frame = daily.loc[:, [date_column, *value_columns]].copy()
    frame[date_column] = pd.to_datetime(frame[date_column])
    frame["week_start"] = week_start_of(frame[date_column], week_starts_on=week_starts_on)

    grouped = frame.groupby("week_start", as_index=False).agg(
        {**{column: how for column in value_columns}, date_column: "nunique"}
    )
    grouped = grouped.rename(columns={date_column: "n_days"})
    grouped = grouped.loc[grouped["n_days"] >= int(min_days)].reset_index(drop=True)
    grouped["available_at"] = (
        grouped["week_start"] + pd.Timedelta(days=6 + int(available_lag_days))
    )
    return grouped.loc[:, ["week_start", "available_at", *value_columns, "n_days"]]


# --------------------------------------------------------------------------------------
# The melt
# --------------------------------------------------------------------------------------


def as_feature_rows(
    frame: pd.DataFrame,
    *,
    source: str,
    geography: str,
    variables: Sequence[str] | Mapping[str, str],
    week_column: str = "week_start",
    available_column: str = "available_at",
) -> pd.DataFrame:
    """Melt a wide weekly frame into :data:`FEATURE_COLUMNS` rows.

    ``variables`` is either the columns to take, or a mapping from column name to variable
    slug for sources whose own column names are not valid name segments —
    ``{"GATUN_LAKE_LEVEL(FEET)": "level_ft"}``.

    Rows whose value is missing are **dropped, not emitted as NaN**. The harness reads an
    absent row as "not known at this origin", which is true; it would read NaN as a number
    and hand it to a model (D-005: the marine API's null wave column reads as "no waves").
    """
    for column in (week_column, available_column):
        if column not in frame.columns:
            raise FeatureError(f"as_feature_rows needs a {column!r} column")
    mapping = (
        dict(variables)
        if isinstance(variables, Mapping)
        else {column: column for column in variables}
    )
    if not mapping:
        raise FeatureError("as_feature_rows was given no variables to melt")
    missing = [column for column in mapping if column not in frame.columns]
    if missing:
        raise FeatureError(f"as_feature_rows: {missing} are not columns of this frame")

    blocks: list[pd.DataFrame] = []
    for column, variable in mapping.items():
        block = pd.DataFrame(
            {
                "week_start": pd.to_datetime(frame[week_column]),
                "feature": feature_name(source, geography, variable),
                "value": pd.to_numeric(frame[column], errors="coerce"),
                "available_at": pd.to_datetime(frame[available_column]),
            }
        )
        blocks.append(block.loc[block["value"].notna()])

    melted = (
        pd.concat(blocks, ignore_index=True)
        if blocks
        else pd.DataFrame({name: [] for name in FEATURE_COLUMNS})
    )
    return validate_features(melted, source=source)


# --------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------


def validate_features(
    frame: pd.DataFrame, *, source: str | None = None, name: str = "feature frame"
) -> pd.DataFrame:
    """Return ``frame`` in canonical form, or raise :class:`FeatureError`.

    Canonical means: exactly :data:`FEATURE_COLUMNS` in that order, the dtypes in
    :data:`FEATURE_DTYPES`, sorted by feature then week, index reset. Every check below
    exists because what it catches is otherwise silent — a bad frame produces a results
    table that looks exactly like a good one.

    Pass ``source`` in a source module's own tests to assert that it emits only its own
    namespace.
    """
    if not isinstance(frame, pd.DataFrame):
        raise FeatureError(f"{name} is a {type(frame).__name__}, not a DataFrame")

    present = list(frame.columns)
    missing = [column for column in FEATURE_COLUMNS if column not in present]
    if missing:
        raise FeatureError(
            f"{name} is missing {missing}. A covariate is "
            f"{FEATURE_COLUMNS} and nothing else."
        )
    extra = [column for column in present if column not in FEATURE_COLUMNS]
    if extra:
        raise FeatureError(
            f"{name} carries extra columns {extra}. Reference periods, vintages, n_days "
            "and scratch columns do not travel to the harness: fold what matters into "
            "available_at or into the feature name, and drop the rest here, where it is "
            "visible, rather than in a merge three modules away."
        )

    out = frame.loc[:, list(FEATURE_COLUMNS)].copy()

    # --- values -----------------------------------------------------------------
    if not pd.api.types.is_numeric_dtype(out["value"]):
        coerced = pd.to_numeric(out["value"], errors="coerce")
        if coerced.isna().any() and out["value"].notna().any():
            offenders = out.loc[coerced.isna() & out["value"].notna(), "value"]
            raise FeatureError(
                f"{name}: 'value' is not numeric — {list(offenders.unique()[:3])}. A "
                "categorical covariate is encoded to a number by its own source module, "
                "with the mapping stated there, not left as a string for a model to guess."
            )
        out["value"] = coerced
    out["value"] = out["value"].astype("float64")

    if len(out):
        if out["value"].isna().any():
            offenders = sorted(set(out.loc[out["value"].isna(), "feature"].astype(str)))
            raise FeatureError(
                f"{name}: {int(out['value'].isna().sum())} rows hold NaN "
                f"({offenders[:5]}). A week with no observation has no row; a NaN row is a "
                "number as far as the harness is concerned."
            )
        finite = out["value"].abs() != float("inf")
        if not finite.all():
            offenders = sorted(set(out.loc[~finite, "feature"].astype(str)))
            raise FeatureError(
                f"{name}: {int((~finite).sum())} rows are not finite ({offenders[:5]}). "
                "An infinity is usually a ratio divided by a zero week."
            )

    # --- names ------------------------------------------------------------------
    out["feature"] = out["feature"].astype("string")
    if len(out):
        if out["feature"].isna().any():
            raise FeatureError(f"{name}: some rows have no feature name")
        names = sorted(set(out["feature"].astype(str)))
        bad = [one for one in names if not FEATURE_NAME_PATTERN.match(one)]
        if bad:
            raise FeatureError(
                f"{name}: invalid feature name(s) {bad[:5]}. The grammar is "
                "'<source>.<geography>.<variable>', lower snake case, exactly three "
                "segments, transforms inside the variable segment."
            )
        unknown = sorted({one.split(".")[1] for one in names} - set(GEOGRAPHIES))
        if unknown:
            raise FeatureError(f"{name}: {_unknown_geography_message(unknown)}")
        if source is not None:
            foreign = sorted({one.split(".")[0] for one in names} - {source})
            if foreign:
                raise FeatureError(
                    f"{name}: expected only features from source {source!r} but found "
                    f"{foreign}. A source module emits its own namespace and no other."
                )

    # --- weeks ------------------------------------------------------------------
    out["week_start"] = pd.to_datetime(out["week_start"], errors="coerce")
    if len(out):
        if out["week_start"].isna().any():
            raise FeatureError(f"{name}: some rows have an unparseable 'week_start'")
        if (out["week_start"] != out["week_start"].dt.normalize()).any():
            raise FeatureError(
                f"{name}: some 'week_start' values carry a time of day and are not "
                "midnight. A week is a date, and a stray timestamp breaks every join "
                "against the weekly panel without raising anything."
            )
        wrong = out.loc[out["week_start"].dt.day_of_week != WEEK_START_SUNDAY, "week_start"]
        if len(wrong):
            raise FeatureError(
                f"{name}: {len(wrong)} rows are not anchored to a Sunday, first "
                f"{wrong.iloc[0].date()}. Weeks start on Sunday in this project (D-022), "
                "because the baseline table every claim is measured against was computed "
                "that way. Use features.week_start_of, and note that pandas' freq='W' is "
                "Sunday-ending, not Sunday-starting."
            )

    # --- availability -------------------------------------------------------------
    out["available_at"] = pd.to_datetime(out["available_at"], errors="coerce")
    if len(out) and out["available_at"].isna().any():
        offenders = sorted(set(out.loc[out["available_at"].isna(), "feature"].astype(str)))
        raise FeatureError(
            f"{name}: {int(out['available_at'].isna().sum())} rows have no usable "
            f"'available_at' ({offenders[:5]}). A missing publication date cannot be "
            "assumed to be in the past — that assumption is the error the whole guard "
            "exists to stop (D-006)."
        )

    # --- keys ---------------------------------------------------------------------
    if len(out):
        duplicated = out.duplicated(subset=["feature", "week_start"], keep=False)
        if duplicated.any():
            worst = (
                out.loc[duplicated]
                .groupby(["feature", "week_start"])
                .size()
                .sort_values(ascending=False)
            )
            first_key, count = next(iter(worst.items()))
            raise FeatureError(
                f"{name}: {int(duplicated.sum())} duplicate (feature, week_start) rows, "
                f"worst {first_key[0]} at {first_key[1].date()} x{count}. Nothing "
                "downstream raises on this: the model is handed the week twice. Two "
                "vintages of one week are two features, or they are reduced to the latest "
                "vintage known at the origin by the source itself."
            )

    for column, dtype in FEATURE_DTYPES.items():
        if column != "value":
            out[column] = out[column].astype(dtype)
    out["value"] = out["value"].astype("float64")

    return out.sort_values(["feature", "week_start"], kind="stable").reset_index(drop=True)


def assemble(*frames: pd.DataFrame, name: str = "assembled features") -> pd.DataFrame:
    """Concatenate validated source frames into the one frame ``run_backtest`` takes.

    Refuses a feature name supplied by more than one frame. Two sources claiming one name
    is not a merge conflict a human would spot in a results table — it is a column whose
    rows come from two different places and whose availability dates mean two different
    things.
    """
    if not frames:
        return validate_features(pd.DataFrame({column: [] for column in FEATURE_COLUMNS}))

    validated = [validate_features(frame, name=f"{name} part {i}") for i, frame in enumerate(frames)]
    owners: dict[str, list[int]] = {}
    for index, frame in enumerate(validated):
        for one in sorted(set(frame["feature"].astype(str))):
            owners.setdefault(one, []).append(index)
    shared = {one: parts for one, parts in owners.items() if len(parts) > 1}
    if shared:
        detail = ", ".join(f"{one} from parts {parts}" for one, parts in sorted(shared.items()))
        raise FeatureError(
            f"{len(shared)} feature name(s) are supplied twice: {detail}. One feature has "
            "one source; if two sources measure the same quantity, they are two features "
            "and the comparison between them is a result, not a merge."
        )
    return validate_features(pd.concat(validated, ignore_index=True), name=name)


def availability_report(frame: pd.DataFrame) -> pd.DataFrame:
    """Per feature: how many rows, which weeks it covers, and when it was first knowable.

    The table to read before believing any covariate did any work. ``first_available`` is
    the one column that matters: a feature whose earliest publication date falls after the
    last forecast origin contributed nothing to the run, however many rows it has.
    """
    validated = validate_features(frame)
    if validated.empty:
        return pd.DataFrame(
            columns=[
                "feature",
                "rows",
                "first_week",
                "last_week",
                "first_available",
                "last_available",
            ]
        )
    grouped = validated.groupby("feature", observed=True).agg(
        rows=("value", "size"),
        first_week=("week_start", "min"),
        last_week=("week_start", "max"),
        first_available=("available_at", "min"),
        last_available=("available_at", "max"),
    )
    return grouped.reset_index()


def drop_unusable(
    frame: pd.DataFrame,
    *,
    last_cutoff: pd.Timestamp | str | date,
    name: str = "feature frame",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split off the features no forecast origin in a run could have seen (D-032).

    Returns ``(kept, dropped)``, where ``dropped`` is an :func:`availability_report` of the
    features whose earliest publication date falls after ``last_cutoff``.

    **This is not called for you, and it does not weaken the guard it relieves.** The
    guard, ``backtest.assert_features_usable``, refuses such a feature precisely because a
    silent drop would let a run report exogenous-only results produced without the
    covariate it was meant to test, with a results table that looks identical either way
    (D-025). So the caller asks for the split, in one place, and gets back a frame it is
    expected to print.

    What lands here is not a bug in most cases. It is the shape of a **single-vintage
    forecast product**: the ACP water-level projection and EIA's STEO both serve only the
    current issue, so in a fresh snapshot every row they carry is stamped with today and no
    past origin could have had it. Those features become usable as vintages accumulate
    under ``data/snapshots/`` (D-004), which is why each fetch archives its own. An
    *announced* future week, by contrast, survives: availability is the test, never the
    week it describes.
    """
    moment = pd.Timestamp(last_cutoff)
    report = availability_report(frame)
    if report.empty:
        return validate_features(frame), report
    unusable = report.loc[report["first_available"] > moment]
    if unusable.empty:
        return validate_features(frame), report.iloc[0:0]
    validated = validate_features(frame, name=name)
    kept = validated.loc[~validated["feature"].isin(set(unusable["feature"]))]
    return validate_features(kept, name=name), unusable.reset_index(drop=True)


def pivot_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Long feature rows to a wide ``week_start x feature`` frame, for a model to read.

    ``available_at`` is dropped, so this is only ever called on rows that have already been
    filtered to one origin by :func:`chokepoint.backtest.features_as_known`. Calling it on
    an unfiltered frame and handing the result to a model is the leak the harness exists to
    prevent, and no guard downstream of here can see it.
    """
    validated = validate_features(frame)
    wide = validated.pivot_table(
        index="week_start", columns="feature", values="value", aggfunc="last"
    )
    wide.columns = [str(column) for column in wide.columns]
    wide.columns.name = None
    return wide.sort_index().loc[:, sorted(wide.columns)]


# --------------------------------------------------------------------------------------
# The source interface
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SourceMeta:
    """What a source module states about itself, in code rather than in a handoff.

    ``publication`` and ``lead`` are not documentation for its own sake. The first
    objection to a null result is "maybe you used the covariates wrong", and the answer has
    to be a per-covariate statement of when each value was actually available and how much
    lead time it carries — next to the code that applies the shift, where it can be checked
    against it.
    """

    name: str
    url: str
    licence: str
    cadence: str
    publication: str
    lead: str
    geographies: tuple[str, ...] = ()
    variables: tuple[str, ...] = ()
    notes: str = ""
    extras: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not NAME_SEGMENT_PATTERN.match(self.name):
            raise FeatureError(
                f"source name {self.name!r} is not a valid first name segment: lower snake "
                "case, starting with a letter."
            )
        unknown = sorted(set(self.geographies) - set(GEOGRAPHIES))
        if unknown:
            raise FeatureError(_unknown_geography_message(unknown))

    def feature(self, geography: str, variable: str) -> str:
        """This source's name for one covariate."""
        return feature_name(self.name, geography, variable)


@runtime_checkable
class CovariateSource(Protocol):
    """One covariate family: a network fetch and a pure transform, kept apart.

    The split is the testable seam. ``fetch`` talks to someone else's service and is
    exercised by a ``network``-marked test with a cassette; ``to_features`` is pure, runs
    in the fast suite against a small recorded payload, and is where every availability
    decision lives. A module that does the shifting inside ``fetch`` cannot be tested
    offline, and a covariate whose availability logic is untested is the one thing this
    project cannot afford.
    """

    meta: SourceMeta

    def fetch(
        self,
        *,
        start: date,
        end: date,
        snapshot_date: date | None = None,
        client: Any | None = None,
    ) -> pd.DataFrame:
        """Pull the raw series. Snapshots and manifest rows go through ``fetch.py``."""
        ...

    def to_features(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Pure: raw frame in, :data:`FEATURE_COLUMNS` out, availability shifted once."""
        ...
