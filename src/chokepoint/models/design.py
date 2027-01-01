"""The design matrix every covariate model reads. Lead-owned and frozen (D-037).

One rule builds every row, training and forecast alike: **row ``s`` holds what was known
``h`` weeks before week ``s``.** A horizon-``h`` model is trained on the pairs
``(information at s - h, y[s])`` and asked for ``y[origin + h]`` from the information at the
origin, so the mapping it learns is the mapping it is used for. A design that gave training
rows the *latest* vintage and the forecast row an older one would fit on one thing and
predict from another. That leak is a few days in size, so no plot would ever show it.

Three kinds of column
---------------------
**Lead features** (``..._lead2w``, ``..._lead4w``): announced policy, already point-in-time.
The value in row ``s`` is the feature's row for week ``s``, whose ``available_at`` is at most
``s - N`` weeks by construction (D-035). It is usable at horizon ``h`` only when ``N >= h``.
Under the oracle, every lead is usable: the harness then hands over the realised rows, and
the shortest lead is the nearest thing the frame holds to the realised schedule.

**Monthly lead features** (``..._lead3m``: CDS seasonal, EIA STEO; D-043): a forecast
*for the month containing week* ``s``, issued ``N`` months earlier. Row ``s`` is the
feature's row for week ``s``, kept only if its ``available_at`` is at most ``s - h`` weeks,
and ``NaN`` otherwise. Unlike a weekly lead, the month length and the issue date vary, so
the mask is per row rather than a fixed ``N >= h`` test. Under the oracle the masked column
is unchanged and ``<name>__realised``, the unmasked row, is added beside it.

**State features** (everything else, e.g. Gatun lake level): the latest value *published*
by ``s - h`` weeks, an as-of join on ``available_at`` and never on ``week_start`` (D-006).
Under the oracle, the value describing week ``s`` itself, whenever it was published.

**Target lags** (``lags=True`` only, the D-001 variant that breaks the premise):
``_y_last``, ``_y_mean4`` and ``_y_mean52``, the value at ``s - h`` and the trailing means ending
there. The leading underscore keeps them outside the ``source.geo.var`` namespace, so no
ablation or placebo can mistake them for a covariate.

Missing is missing
------------------
A lead feature with no row for a week means that **nothing was announced** (D-037). It stays
``NaN`` here. :func:`with_presence` is the linear-model encoding, zero-fill plus a
``__present`` indicator. Trees take the ``NaN`` as it is.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = [
    "LAG_COLUMNS",
    "LEAD_PATTERN",
    "MONTHLY_LEAD_PATTERN",
    "REALISED_SUFFIX",
    "Design",
    "design_matrix",
    "drop_constant",
    "is_lag_column",
    "lead_months",
    "lead_weeks",
    "usable_at",
    "with_presence",
]

LEAD_PATTERN = re.compile(r"_lead(\d+)w$")
#: A forecast for the month containing the row's week, issued N months earlier (D-043).
MONTHLY_LEAD_PATTERN = re.compile(r"_lead(\d+)m$")
LAG_COLUMNS: tuple[str, ...] = ("_y_last", "_y_mean4", "_y_mean52")
PRESENT_SUFFIX = "__present"
#: The oracle's concurrent value of a state feature, added beside its as-of column (D-041).
REALISED_SUFFIX = "__realised"
_WEEK = pd.Timedelta(days=7)


def lead_weeks(feature: str) -> int | None:
    """``N`` for a ``..._leadNw`` feature, ``None`` for a state feature."""
    match = LEAD_PATTERN.search(str(feature))
    return int(match.group(1)) if match else None


def lead_months(feature: str) -> int | None:
    """``N`` for a ``..._leadNm`` feature, ``None`` otherwise."""
    match = MONTHLY_LEAD_PATTERN.search(str(feature))
    return int(match.group(1)) if match else None


def usable_at(feature: str, horizon: int, *, oracle: bool = False) -> bool:
    """Whether a feature may enter a horizon-``h`` design at all."""
    lead = lead_weeks(feature)
    return oracle or lead is None or lead >= int(horizon)


def is_lag_column(column: str) -> bool:
    return str(column) in LAG_COLUMNS


@dataclass(frozen=True)
class Design:
    """A horizon-``h`` design at one origin.

    ``train`` and ``target`` are aligned on ``week_start``, and every ``train`` row has a
    target. ``predict`` holds the weeks ``origin + 1 .. origin + h`` in order, because
    SARIMAX needs the exogenous path. Its **last** row is the week being forecast.
    ``columns`` is shared by both frames.
    """

    train: pd.DataFrame
    target: pd.Series
    predict: pd.DataFrame
    horizon: int
    columns: tuple[str, ...]


def _rows(X: pd.DataFrame | None, X_future: pd.DataFrame | None) -> pd.DataFrame:
    parts = [part for part in (X, X_future) if part is not None and len(part)]
    if not parts:
        return pd.DataFrame(columns=["week_start", "feature", "value", "available_at"])
    rows = pd.concat(parts, ignore_index=True)
    rows = rows.assign(
        week_start=pd.to_datetime(rows["week_start"]).astype("datetime64[ns]"),
        available_at=pd.to_datetime(rows["available_at"]).astype("datetime64[ns]"),
        feature=rows["feature"].astype(str),
        value=rows["value"].astype("float64"),
    )
    # X and X_future never share a (feature, week) in the harness. If a caller passes
    # overlapping frames, the later-published row is what was known last.
    return rows.sort_values(["feature", "week_start", "available_at"]).drop_duplicates(
        ["feature", "week_start"], keep="last"
    )


def _lead_column(rows: pd.DataFrame, weeks: pd.DatetimeIndex) -> pd.Series:
    return rows.set_index("week_start")["value"].reindex(weeks)


def _realised_column(rows: pd.DataFrame, weeks: pd.DatetimeIndex) -> pd.Series:
    return rows.set_index("week_start")["value"].reindex(weeks)


def _monthly_lead_column(
    rows: pd.DataFrame, weeks: pd.DatetimeIndex, horizon: int
) -> pd.Series:
    # Week s's own row, if it was published by s - h. A later issue for the same month is
    # not the same quantity under another lead, so nothing falls back to it.
    indexed = rows.set_index("week_start")
    value = indexed["value"].reindex(weeks)
    published = indexed["available_at"].reindex(weeks)
    known = published <= (weeks - horizon * _WEEK)
    return value.where(known.to_numpy())


def _state_column(rows: pd.DataFrame, weeks: pd.DatetimeIndex, horizon: int) -> pd.Series:
    # Latest published value as of s - h. If two rows share a publication date, the later
    # week is the fresher reading.
    published = rows.sort_values(["available_at", "week_start"])[["available_at", "value"]]
    asked = pd.DataFrame({"week_start": weeks, "as_of": weeks - horizon * _WEEK})
    joined = pd.merge_asof(
        asked.sort_values("as_of"),
        published.rename(columns={"available_at": "as_of"}),
        on="as_of",
        direction="backward",
    )
    return joined.set_index("week_start")["value"].reindex(weeks)


def _lag_columns(y: pd.Series, weeks: pd.DatetimeIndex, horizon: int) -> pd.DataFrame:
    origin_of = weeks - horizon * _WEEK
    last = y.reindex(origin_of).to_numpy()
    mean4 = y.rolling(4, min_periods=4).mean().reindex(origin_of).to_numpy()
    mean52 = y.rolling(52, min_periods=52).mean().reindex(origin_of).to_numpy()
    return pd.DataFrame(
        {"_y_last": last, "_y_mean4": mean4, "_y_mean52": mean52}, index=weeks
    )


def design_matrix(
    y: pd.Series,
    horizon: int,
    *,
    X: pd.DataFrame | None = None,
    X_future: pd.DataFrame | None = None,
    features: Sequence[str] | None = None,
    lags: bool = False,
    oracle: bool = False,
) -> Design:
    """Build the horizon-``h`` design at the origin ``y.index[-1]``.

    ``X`` and ``X_future`` are exactly what :func:`chokepoint.backtest.run_backtest` hands a
    forecaster: already cut to what was known at the origin, or realised under the oracle.
    ``features`` restricts the covariates (ablation and placebo runs use this). ``None``
    means every feature present. ``oracle`` must match the run's ``allow_future_covariates``.

    Training rows start where their own origin ``s - h`` exists in ``y``. With ``lags`` they
    start 52 weeks later still, so ``_y_mean52`` is defined. Nothing is interpolated.

    **The oracle design nests the real one (D-041).** Under ``oracle`` every column of the
    real design is built exactly as the real run builds it: the as-of join on
    ``available_at`` never reaches past ``s - h``, so the extra rows the oracle is handed
    cannot change it. The oracle then *adds* columns: ``<state>__realised`` and
    ``<monthly lead>__realised``, the value for week ``s`` itself, and every ``_leadNw`` feature too short for this horizon (N < h). So
    the oracle holds everything the real run knows plus the future, and its score is a fair
    ceiling for the model rather than a swap of one information set for another.
    """
    horizon = int(horizon)
    if horizon < 1:
        raise ValueError(f"horizon must be at least 1, not {horizon}")
    y = y.astype("float64").sort_index()
    y.index = pd.DatetimeIndex(y.index).astype("datetime64[ns]")
    origin = y.index[-1]
    path = pd.DatetimeIndex([origin + step * _WEEK for step in range(1, horizon + 1)])
    weeks = y.index.append(path)

    rows = _rows(X, X_future)
    names = sorted(rows["feature"].unique()) if features is None else sorted(set(features))
    names = [name for name in names if usable_at(name, horizon, oracle=oracle)]
    grouped = dict(tuple(rows.groupby("feature"))) if len(rows) else {}

    columns: dict[str, pd.Series] = {}
    for name in names:
        block = grouped.get(name)
        if block is None:
            continue
        if lead_weeks(name) is not None:
            columns[name] = _lead_column(block, weeks)
        elif lead_months(name) is not None:
            columns[name] = _monthly_lead_column(block, weeks, horizon)
            if oracle:
                columns[name + REALISED_SUFFIX] = _realised_column(block, weeks)
        else:
            columns[name] = _state_column(block, weeks, horizon)
            if oracle:
                columns[name + REALISED_SUFFIX] = _realised_column(block, weeks)
    full = pd.DataFrame(columns, index=weeks)
    if lags:
        full = full.join(_lag_columns(y, weeks, horizon))

    first_train = y.index[0] + horizon * _WEEK
    if lags:
        first_train = first_train + 51 * _WEEK
    train_weeks = y.index[y.index >= first_train]
    ordered = tuple(full.columns)
    return Design(
        train=full.loc[train_weeks, list(ordered)],
        target=y.loc[train_weeks],
        predict=full.loc[path, list(ordered)],
        horizon=horizon,
        columns=ordered,
    )


def with_presence(design: Design) -> Design:
    """The linear-model encoding of "nothing announced" (D-037).

    Each covariate column with a missing value in either frame becomes the value zero-filled
    plus a ``<name>__present`` 0/1 indicator. Target lags are never missing after the
    training start, so they pass through.
    """
    train, predict = design.train.copy(), design.predict.copy()
    for column in design.columns:
        if is_lag_column(column):
            continue
        if train[column].isna().any() or predict[column].isna().any():
            for frame in (train, predict):
                frame[column + PRESENT_SUFFIX] = frame[column].notna().astype("float64")
                frame[column] = frame[column].fillna(0.0)
    return Design(train, design.target, predict, design.horizon, tuple(train.columns))


def drop_constant(design: Design) -> Design:
    """Drop columns constant (or all-missing) over the training rows.

    Such a column carries no information a model can use at this origin. A linear model
    cannot even identify its coefficient. Which columns survive therefore changes from one
    origin to the next, and that is correct.
    """
    keep = [
        column
        for column in design.columns
        if design.train[column].nunique(dropna=False) > 1
        and not design.train[column].isna().all()
    ]
    return Design(
        design.train[keep], design.target, design.predict[keep], design.horizon, tuple(keep)
    )


def as_array(frame: pd.DataFrame) -> np.ndarray:
    return frame.to_numpy(dtype="float64", na_value=np.nan)
