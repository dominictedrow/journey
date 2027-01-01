"""The rolling-origin harness, and the leakage guard that makes its numbers mean anything.

Everything in this project is a claim of the form "better, or not better, than a trailing
mean at 3.9-7.9% WAPE". That claim is worth nothing if the model saw a number it could not
have had at the forecast origin, so this module is written to make that hard rather than to
make it convenient.

Four things are deliberate, and each one is a failure mode that has a name
--------------------------------------------------------------------------
**Models are stateless.** :class:`Forecaster` has one method and no ``fit``. ``docs/PLAN.md``
calls reusing a fitted model across origins "the silent failure to hunt for" — it produces
plausible numbers that are quietly contaminated, and it is the sort of thing a speed
optimisation introduces six sessions later. A model that cannot hold state between origins
cannot reuse one. Refitting 6 series x ~250 origins x 8 models is nothing on CPU
(RESEARCH §8.7), so there is no cost to pay for the guarantee.

**Covariates are cut on publication date, never on reference period** (D-006).
:func:`features_as_known` filters on ``available_at`` alone. This is the asymmetry the whole
project rests on: an ACP draft restriction announced on 1 March for 1 May *is* known on
1 March, so a guard that filtered on the reference period would discard the only covariate
family with genuine lead time (D-003, D-015), while a guard that filtered on nothing would
hand the model next month's CPI print. The rule is the same one ``fetch.as_of`` applies to
raw sources, enforced here per fold.

**A feature that is never available is an error, not an empty column.** The pre-flight check
in :func:`assert_features_usable` refuses a feature whose availability dates put it out of
reach at every origin in the run. That is the exact signature of a covariate keyed on its
reference period, and the reason it must fail loudly is that the results table looks
identical whether the column was absent or merely empty — the run would call itself
exogenous while being exogenous-free.

**The oracle is a mode, not an accident.** A realised future value and a genuinely announced
one are indistinguishable once both carry a past availability date, so no guard can detect
perfect foresight from the data. ``allow_future_covariates=True`` is therefore the only way
to get it, and it **renames the model** to ``<name>:oracle`` in every emitted row, because
the danger of the exhibit is not running it — PREREGISTRATION requires it — but reading its
numbers as if they were real.

What this module does not do
----------------------------
It does not build features and it does not know what a covariate is. Feature construction,
including shifting each source by its own publication lag, happens in S03 and arrives here
as a long frame of :data:`FEATURE_COLUMNS`. No forecasting library handles per-feature
availability dates (RESEARCH §8.7 checked five), which is why this is hand-rolled rather
than delegated to ``skforecast`` or ``mlforecast``.
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any, Protocol, runtime_checkable

import pandas as pd

from chokepoint import results as rs

__all__ = [
    "FEATURE_COLUMNS",
    "MIN_TRAIN_WEEKS",
    "SEASONAL_FLOOR_WEEKS",
    "Fold",
    "Forecaster",
    "LeakageError",
    "assert_features_usable",
    "assert_no_leakage",
    "features_as_known",
    "rolling_origins",
    "run_backtest",
]

#: Minimum training length, in weeks. SARIMAX with an annual seasonal term needs at least
#: two full cycles to identify it; 104 weeks is that floor and 156 clears it with margin,
#: which also puts the first origin in early 2022 — after COVID (RESEARCH §8.7).
MIN_TRAIN_WEEKS = 156

#: The floor below which annual seasonal terms are unidentified. Recorded so that a session
#: lowering ``min_train`` for a robustness run can see what it is trading away.
SEASONAL_FLOOR_WEEKS = 104

#: The long feature-frame schema. ``week_start`` is the week the value *describes*;
#: ``available_at`` is the date it was *published*. They are different columns because the
#: difference between them is the entire subject of D-006.
FEATURE_COLUMNS: tuple[str, ...] = ("week_start", "feature", "value", "available_at")

_WINDOW_TYPES = ("expanding", "sliding")
_WEEK = pd.Timedelta(days=7)


class LeakageError(RuntimeError):
    """A model was about to be handed a number it could not have had at the origin.

    Raised, never warned. A warning inside a 250-origin loop is a line of scrollback, and
    the whole point of this project is that its numbers can be trusted by a stranger.
    """


@runtime_checkable
class Forecaster(Protocol):
    """One origin in, one number out. No ``fit``, so there is no state to carry forward.

    ``y`` is the training target, indexed by ``week_start`` and ending **exactly** at the
    forecast origin. ``horizon`` is the number of weeks ahead being forecast; a forecaster
    returns the single value for ``origin + horizon`` and not a path, because that is what
    is scored (direct multi-horizon, one model per horizon).

    ``X`` is the covariate history as known at the origin, long-form
    :data:`FEATURE_COLUMNS`. ``X_future`` is the subset describing weeks *after* the origin
    and up to the target week that was nonetheless already published — announced policy,
    and nothing else unless the caller asked for the oracle.
    """

    name: str

    def forecast(
        self,
        y: pd.Series,
        horizon: int,
        *,
        X: pd.DataFrame | None = None,
        X_future: pd.DataFrame | None = None,
    ) -> float: ...


@dataclass(frozen=True)
class Fold:
    """One forecast origin, with everything needed to reconstruct it without rerunning."""

    index: int
    cutoff: pd.Timestamp
    target_week: pd.Timestamp
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    horizon: int
    gap: int
    window_type: str
    n_train: int


# --------------------------------------------------------------------------------------
# Fold geometry
# --------------------------------------------------------------------------------------


def rolling_origins(
    weeks: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    *,
    horizon: int,
    min_train: int = MIN_TRAIN_WEEKS,
    window_type: str = "expanding",
    step: int = 1,
    first_origin: pd.Timestamp | str | date | None = None,
) -> list[Fold]:
    """Enumerate the forecast origins of a rolling-origin evaluation.

    Expanding window by default; ``window_type="sliding"`` holds the training length at
    ``min_train`` and is the one-line robustness variant RESEARCH §8.7 asks for.

    ``gap`` is not a parameter because it is not a choice: a horizon-``h`` forecast skips
    the ``h-1`` weeks between the origin and the scored week, and those weeks are what makes
    consecutive forecasts overlap. It is recorded on every fold so the Newey-West lag count
    in S05 is derived from the same number the forecasts were made with, rather than
    retyped.

    The week calendar must be gapless. A missing week shifts every horizon by one without
    changing anything a results table would show, so it is refused rather than interpolated.
    """
    if window_type not in _WINDOW_TYPES:
        raise ValueError(f"window_type must be one of {_WINDOW_TYPES}, not {window_type!r}")
    if horizon < 1:
        raise ValueError(f"horizon must be at least 1 week, not {horizon}")
    if step < 1:
        raise ValueError(f"step must be at least 1, not {step}")

    index = pd.DatetimeIndex(pd.to_datetime(pd.Index(weeks))).sort_values()
    if index.has_duplicates:
        raise ValueError("the week calendar contains duplicate weeks")
    if len(index) > 1:
        spacing = index.to_series().diff().dropna().unique()
        if len(spacing) != 1 or spacing[0] != _WEEK:
            raise ValueError(
                "the week calendar is not consecutive: weeks must be exactly 7 days apart, "
                f"found gaps of {sorted({pd.Timedelta(gap).days for gap in spacing})} days. "
                "A missing week silently shifts every horizon, so it is not guessed at."
            )

    if min_train < 1:
        raise ValueError(f"min_train must be at least 1 week, not {min_train}")
    if len(index) < min_train + horizon:
        raise ValueError(
            f"series is too short: {len(index)} weeks, but a {min_train}-week minimum "
            f"train plus a {horizon}-week horizon needs {min_train + horizon}"
        )

    first_position = min_train - 1
    if first_origin is not None:
        wanted = pd.Timestamp(first_origin)
        candidates = index[index >= wanted]
        if len(candidates) == 0:
            raise ValueError(f"first_origin {wanted.date()} is after the end of the series")
        first_position = max(first_position, int(index.get_loc(candidates[0])))

    last_position = len(index) - 1 - horizon
    folds: list[Fold] = []
    for fold_index, position in enumerate(range(first_position, last_position + 1, step)):
        cutoff = index[position]
        target_week = index[position + horizon]
        if window_type == "expanding":
            train_start = index[0]
            n_train = position + 1
        else:
            train_start = index[position - min_train + 1]
            n_train = min_train
        folds.append(
            Fold(
                index=fold_index,
                cutoff=cutoff,
                target_week=target_week,
                train_start=train_start,
                train_end=cutoff,
                test_start=target_week,
                test_end=target_week,
                horizon=horizon,
                gap=horizon - 1,
                window_type=window_type,
                n_train=n_train,
            )
        )
    return folds


# --------------------------------------------------------------------------------------
# The leakage guard
# --------------------------------------------------------------------------------------


def _availability(features: pd.DataFrame) -> pd.Series:
    if "available_at" not in features.columns:
        raise KeyError(
            "feature frames must carry an 'available_at' column. A frame with no "
            "publication date cannot be checked for leakage, and an uncheckable frame is "
            "not accepted (D-006)."
        )
    return pd.to_datetime(features["available_at"], errors="coerce")


def assert_no_leakage(
    features: pd.DataFrame, cutoff: pd.Timestamp | str | date, *, where: str = ""
) -> None:
    """Raise :class:`LeakageError` if any row postdates ``cutoff`` or has no vintage.

    A missing availability date is treated as leakage rather than as a free pass, for the
    same reason ``fetch.as_of`` refuses one: an unknown publication date cannot be assumed
    to be in the past, and assuming it is, is precisely the error this guard exists to stop.
    """
    if features is None or len(features) == 0:
        return
    moment = pd.Timestamp(cutoff)
    available = _availability(features)

    unknown = available.isna()
    if unknown.any():
        names = sorted(set(features.loc[unknown, "feature"].astype(str)))
        raise LeakageError(
            f"{int(unknown.sum())} feature rows have no usable availability date "
            f"({', '.join(names[:5])}){f' in {where}' if where else ''}. A missing "
            "publication date cannot be assumed to be in the past."
        )

    late = available > moment
    if late.any():
        offenders = (
            features.loc[late]
            .assign(available_at=available.loc[late])
            .groupby("feature")["available_at"]
            .max()
            .sort_values(ascending=False)
        )
        detail = ", ".join(
            f"{name} published {stamp.date()}" for name, stamp in offenders.head(5).items()
        )
        raise LeakageError(
            f"{int(late.sum())} feature rows postdate the forecast origin "
            f"{moment.date()}{f' in {where}' if where else ''}: {detail}. Every covariate "
            "is keyed by publication date, not reference period (D-006)."
        )


def features_as_known(
    features: pd.DataFrame, cutoff: pd.Timestamp | str | date
) -> pd.DataFrame:
    """The feature rows that had been published by ``cutoff``.

    Filtered on ``available_at`` and on nothing else. A row whose ``week_start`` is in the
    future survives if it was already announced — that is the point — and a row describing
    last month is dropped if it had not been printed yet.
    """
    moment = pd.Timestamp(cutoff)
    available = _availability(features)
    if available.isna().any():
        raise LeakageError(
            "features_as_known: some rows have no availability date, so 'as known at "
            f"{moment.date()}' is undefined for them"
        )
    return features.loc[available <= moment].copy()


def assert_features_usable(features: pd.DataFrame, folds: Sequence[Fold]) -> None:
    """Refuse a feature that is out of reach at every origin in the run.

    This is the pre-flight check, and it is the non-obvious half of the guard. Filtering on
    availability is correct but silent: a covariate accidentally keyed on its reference
    period, or stamped with a publication date years after the week it describes, simply
    yields an empty column at every fold. The run then reports exogenous-only results that
    were produced with no exogenous data at all, and the table looks the same either way.
    """
    if features is None or len(features) == 0 or not folds:
        return
    last_cutoff = max(fold.cutoff for fold in folds)
    available = _availability(features)
    reachable = available <= last_cutoff
    by_feature = features.assign(_reachable=reachable).groupby("feature")["_reachable"].any()
    unusable = sorted(by_feature.index[~by_feature].astype(str))
    if unusable:
        earliest = (
            features.loc[features["feature"].isin(unusable)]
            .assign(available_at=available)
            .groupby("feature")["available_at"]
            .min()
        )
        detail = ", ".join(
            f"{name} first available {stamp.date()}" for name, stamp in earliest.items()
        )
        raise LeakageError(
            f"{len(unusable)} feature(s) are unavailable at every forecast origin in this "
            f"run (last origin {last_cutoff.date()}): {detail}. That is the signature of a "
            "covariate keyed on its reference period instead of its publication date "
            "(D-006). Dropping it silently would let the run report exogenous-only results "
            "produced with no exogenous data."
        )


# --------------------------------------------------------------------------------------
# The run
# --------------------------------------------------------------------------------------


def _series_for(weekly: pd.DataFrame, chokepoint: str, target: str) -> pd.Series:
    block = weekly.loc[weekly["portid"] == chokepoint]
    if block.empty:
        raise KeyError(f"{chokepoint!r} is not in this weekly panel")
    series = (
        block.set_index("week_start")[target].astype("float64").sort_index()
    )
    if series.isna().any():
        raise ValueError(
            f"{chokepoint}: {int(series.isna().sum())} missing weeks in {target!r}. A NaN "
            "in the target is a gap the model would fill with whatever its library does; "
            "decide what it means before backtesting on it."
        )
    return series


def run_backtest(
    weekly: pd.DataFrame,
    models: Sequence[Forecaster],
    *,
    target: str = "n_total",
    chokepoints: Sequence[str] | None = None,
    horizons: Sequence[int] = (2, 4),
    min_train: int = MIN_TRAIN_WEEKS,
    window_type: str = "expanding",
    step: int = 1,
    first_origin: pd.Timestamp | str | date | None = None,
    features: pd.DataFrame | None = None,
    allow_future_covariates: bool = False,
    seed: int = 0,
    snapshot_date: date | str | None = None,
    source: str | None = None,
    extra_config: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Run the rolling-origin evaluation and return :data:`results.FORECAST_COLUMNS` rows.

    One row per ``(model, chokepoint, horizon, fold)``. Rows come back in the order they
    were produced — chokepoint, then horizon, then origin, then model — and are not sorted,
    so a caller holding a ledger of model calls can line the two up.

    ``allow_future_covariates`` is the oracle switch (PREREGISTRATION, Falsification
    exhibits). It hands each model the realised covariate values for the weeks between the
    origin and the target week regardless of when they were published, and renames every
    model in the output to ``<name>:oracle``. If the model still cannot beat a trailing
    mean, the covariates carry no signal and no model will find one.
    """
    if not models:
        raise ValueError("run_backtest needs at least one model")
    for column in ("portid", "week_start", target):
        if column not in weekly.columns:
            raise KeyError(f"run_backtest needs a {column!r} column in the weekly panel")
    if features is not None:
        missing = [column for column in FEATURE_COLUMNS if column not in features.columns]
        if missing:
            raise KeyError(f"feature frame is missing columns {missing}")
        features = features.assign(
            week_start=pd.to_datetime(features["week_start"]),
            available_at=pd.to_datetime(features["available_at"], errors="coerce"),
        )

    series_names = list(chokepoints) if chokepoints is not None else sorted(
        weekly["portid"].astype(str).unique()
    )
    horizons = [int(horizon) for horizon in horizons]
    model_names = [model.name for model in models]
    if len(set(model_names)) != len(model_names):
        raise ValueError(f"two models share a name: {model_names}")

    config: dict[str, Any] = {
        "target": target,
        "chokepoints": series_names,
        "horizons": horizons,
        "min_train": int(min_train),
        "window_type": window_type,
        "step": int(step),
        "first_origin": None if first_origin is None else str(pd.Timestamp(first_origin).date()),
        "models": model_names,
        "features": (
            sorted(features["feature"].astype(str).unique()) if features is not None else []
        ),
        "oracle": bool(allow_future_covariates),
        "seed": int(seed),
        "snapshot_date": None if snapshot_date is None else str(snapshot_date),
        **(dict(extra_config) if extra_config else {}),
    }
    run_config_hash = rs.config_hash(config)
    run_id = rs.run_id_for(config)
    block = rs.provenance(source=source)
    suffix = ":oracle" if allow_future_covariates else ""

    rows: list[dict[str, Any]] = []
    for chokepoint in series_names:
        series = _series_for(weekly, chokepoint, target)
        for horizon in horizons:
            folds = rolling_origins(
                series.index,
                horizon=horizon,
                min_train=min_train,
                window_type=window_type,
                step=step,
                first_origin=first_origin,
            )
            if features is not None:
                assert_features_usable(features, folds)
            for fold in folds:
                y_train = series.loc[fold.train_start : fold.cutoff]
                if y_train.index[-1] != fold.cutoff:
                    raise LeakageError(
                        f"{chokepoint}: training target ends {y_train.index[-1].date()}, "
                        f"not at the origin {fold.cutoff.date()}"
                    )
                y_true = float(series.loc[fold.target_week])

                history: pd.DataFrame | None = None
                announced: pd.DataFrame | None = None
                if features is not None:
                    known = features_as_known(features, fold.cutoff)
                    history = known.loc[known["week_start"] <= fold.cutoff]
                    if allow_future_covariates:
                        # Everything up to the target week that ``history`` and the known
                        # future rows do not already hold, including past weeks published
                        # after the origin. Without those, the oracle's newest training rows
                        # would be missing the realised values it exists to supply (D-041).
                        unknown = _availability(features) > fold.cutoff
                        announced = features.loc[
                            (
                                (features["week_start"] > fold.cutoff)
                                | unknown
                            )
                            & (features["week_start"] <= fold.target_week)
                        ].copy()
                    else:
                        announced = known.loc[
                            (known["week_start"] > fold.cutoff)
                            & (known["week_start"] <= fold.target_week)
                        ]
                    # The self-check: assert on exactly what is about to be handed over,
                    # so a refactor that slices on week_start instead of available_at
                    # trips on the first fold rather than in a results table.
                    assert_no_leakage(history, fold.cutoff, where=f"{chokepoint} history")
                    if not allow_future_covariates:
                        assert_no_leakage(
                            announced, fold.cutoff, where=f"{chokepoint} announced"
                        )

                for model in models:
                    started = time.perf_counter()
                    prediction = model.forecast(
                        y_train.copy(),
                        horizon,
                        X=None if history is None else history.copy(),
                        X_future=None if announced is None else announced.copy(),
                    )
                    elapsed = time.perf_counter() - started
                    rows.append(
                        {
                            "run_id": run_id,
                            "model": f"{model.name}{suffix}",
                            "chokepoint": chokepoint,
                            "fold": fold.index,
                            "horizon": horizon,
                            "target": target,
                            "cutoff": fold.cutoff,
                            "target_week": fold.target_week,
                            "step": horizon,
                            "y_true": y_true,
                            "y_pred": float(prediction),
                            "train_start": fold.train_start,
                            "train_end": fold.train_end,
                            "test_start": fold.test_start,
                            "test_end": fold.test_end,
                            "gap": fold.gap,
                            "window_type": fold.window_type,
                            "n_train": fold.n_train,
                            "seed": int(seed),
                            "fit_seconds": elapsed,
                            "snapshot_date": "" if snapshot_date is None else str(snapshot_date),
                            "config_hash": run_config_hash,
                            "manifest_hash": block["manifest_hash"],
                            "git_sha": block["git_sha"],
                            "pkg_versions": block["pkg_versions"],
                        }
                    )

    frame = pd.DataFrame(rows, columns=list(rs.FORECAST_COLUMNS))
    for column, dtype in rs.FORECAST_DTYPES.items():
        frame[column] = frame[column].astype(dtype)
    rs.validate_forecasts(frame)
    return frame


def train_tails(
    weekly: pd.DataFrame,
    *,
    target: str = "n_total",
    chokepoints: Sequence[str] | None = None,
    horizons: Iterable[int] = (2, 4),
    min_train: int = MIN_TRAIN_WEEKS,
    first_origin: pd.Timestamp | str | date | None = None,
) -> dict[tuple[str, int], list[float]]:
    """The in-sample series MASE scales by, keyed as :func:`results.score_forecasts` wants.

    MASE's denominator is the in-sample MAE of a naive forecast, so it must come from the
    training data and not from the scored weeks. Taken at the **first** origin, which is the
    smallest training set any fold saw: using the last origin's longer history would scale
    every fold by information the early ones did not have.
    """
    tails: dict[tuple[str, int], list[float]] = {}
    names = list(chokepoints) if chokepoints is not None else sorted(
        weekly["portid"].astype(str).unique()
    )
    for chokepoint in names:
        series = _series_for(weekly, chokepoint, target)
        for horizon in horizons:
            folds = rolling_origins(
                series.index, horizon=int(horizon), min_train=min_train,
                first_origin=first_origin,
            )
            first = folds[0]
            tails[(chokepoint, int(horizon))] = (
                series.loc[first.train_start : first.cutoff].tolist()
            )
    return tails
