"""The baselines the project is scored against, and the two univariate models beside them.

Everything here is **univariate by construction**. A baseline that could look at a covariate
would stop being a baseline: the whole claim this project makes is of the form "exogenous
covariates beat, or do not beat, what you get from the target's own history alone", and the
right-hand side of that sentence has to be computed from the target's own history alone.
``forecast`` therefore accepts ``X`` and ``X_future`` to satisfy
:class:`chokepoint.backtest.Forecaster` and reads neither.

Why these six
-------------
``last``, ``mean4``, ``mean52`` and ``snaive`` are the four baselines of the
``docs/RESEARCH.md`` §6 table, and their names are load-bearing: ``tests/baseline_pins.json``
keys the published cells off them and :data:`chokepoint.results.BENCHMARK` selects the bar
per series from ``"mean4"`` and ``"mean52"`` (D-023). Renaming one would not break a test, it
would quietly change which number a model is held to. ``ets`` and ``sarima`` are not
baselines in that sense — they are the univariate statistical models that a reader will ask
about, run so that the answer is measured rather than asserted.

The arithmetic is duplicated on purpose
---------------------------------------
``tests/test_research_baselines.py`` implements the same four baselines independently, in
about twenty lines, and reproduces the published table with them. That file is the reference
and this module agrees with it; two independent implementations of a 4-week mean agreeing is
worth more than one helper imported twice. The place they could disagree is ``snaive``,
which is anchored on the **target** week and not on the origin — see :class:`SeasonalNaive`.

Short history raises, it never falls back
-----------------------------------------
Asking ``mean52`` for a forecast from 40 weeks of history is a caller error, and the
tempting response — average the 40 weeks that are there — is the worst available one. It
returns a plausible number computed by a different estimator than the one named in the
results table, so two runs with different ``min_train`` become incomparable while both look
fine. The caller controls ``min_train``; this module's job is to say when that control was
set wrong.

No state between calls
----------------------
No ``fit``, no cached fit, no module-level instances shared across runs.
:data:`NAIVE_BASELINES` and :func:`default_pool` hand back fresh objects every time, both
because ``run_backtest`` refuses two models that share a name and because a pool reused
across runs is exactly the "silent failure to hunt for" that the stateless
:class:`~chokepoint.backtest.Forecaster` protocol exists to make impossible.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = [
    "ETS",
    "NAIVE_BASELINES",
    "SARIMA",
    "SEASON",
    "FitFailure",
    "LastValue",
    "SeasonalNaive",
    "TrailingMean",
    "default_pool",
]

#: Weeks in the annual cycle. Weekly data has no integer-week year, so this is 52 and the
#: quarter-day drift it carries is why ``snaive`` is a baseline and not a seasonal model.
SEASON = 52


class FitFailure(RuntimeError):
    """A statistical model would not fit, or fitted to a non-finite forecast.

    Raised rather than returned as NaN. A NaN forecast propagates into a WAPE as a silently
    dropped origin, which changes the denominator of every later significance test (D-016)
    without changing anything a results table shows.
    """


def _checked(series: pd.Series, *, baseline: str, needs: int, why: str) -> np.ndarray:
    """Validate the training target and return it as a plain float array.

    The array is plain on purpose: ``statsmodels`` warns, and in places guesses, when it is
    handed a :class:`~pandas.DatetimeIndex` with no ``freq`` set, which is what
    :func:`chokepoint.calendar.weekly_index` produces. Nothing here needs the index — the
    harness has already pinned the origin to the last observation — so the index is dropped
    at the boundary rather than argued with.
    """
    values = np.asarray(series, dtype="float64")
    if values.ndim != 1:
        raise ValueError(f"{baseline}: y must be one-dimensional, got shape {values.shape}")
    if len(values) < needs:
        raise ValueError(
            f"{baseline}: got {len(values)} weeks of history, needs {needs} ({why}). "
            "Raise min_train rather than letting the baseline fall back to a shorter "
            "window: a quiet fallback makes two runs incomparable while both look fine."
        )
    if not np.isfinite(values).all():
        raise ValueError(
            f"{baseline}: y contains {int((~np.isfinite(values)).sum())} non-finite values. "
            "The harness guarantees a gapless, NaN-free target; decide what the gap means "
            "before forecasting through it."
        )
    return values


def _checked_horizon(horizon: int, *, baseline: str) -> int:
    horizon = int(horizon)
    if horizon < 1:
        raise ValueError(f"{baseline}: horizon must be at least 1 week, not {horizon}")
    return horizon


@dataclass(frozen=True)
class LastValue:
    """The last observed week, carried forward. ``last``.

    The naive forecast, and **not** the bar this project is scored against (CLAUDE.md,
    "Beat the right baseline"). It is reported every time because the quiet way a weak
    result gets dressed up is by comparing it to this one.
    """

    name: str = "last"

    def forecast(
        self,
        y: pd.Series,
        horizon: int,
        *,
        X: pd.DataFrame | None = None,
        X_future: pd.DataFrame | None = None,
    ) -> float:
        _checked_horizon(horizon, baseline=self.name)
        values = _checked(y, baseline=self.name, needs=1, why="the observation at the origin")
        return float(values[-1])


@dataclass(frozen=True)
class TrailingMean:
    """The mean of the last ``window`` weeks, held flat across the horizon. ``mean4``/``mean52``.

    ``mean4`` is the bar on every headline series (D-040). ``mean52`` wins at Panama on the
    pre-drought §6 window (D-023), but not on the scored window, which contains the drought. Both are here
    as one class with a window because they are one estimator: weekly transit counts have
    little usable autocorrelation at two to four weeks, so the only question a trailing mean
    answers is how many weeks of noise to average over before the level itself has moved.

    The window is counted back from the origin inclusive, which is what
    ``test_research_baselines._baseline_errors`` does with ``series.iloc[index - 3 : index +
    1]``; the forecast does not depend on ``horizon`` at all.
    """

    window: int
    name: str = ""

    def __post_init__(self) -> None:
        if self.window < 1:
            raise ValueError(f"window must be at least 1 week, not {self.window}")
        if not self.name:
            object.__setattr__(self, "name", f"mean{self.window}")

    def forecast(
        self,
        y: pd.Series,
        horizon: int,
        *,
        X: pd.DataFrame | None = None,
        X_future: pd.DataFrame | None = None,
    ) -> float:
        _checked_horizon(horizon, baseline=self.name)
        values = _checked(
            y,
            baseline=self.name,
            needs=self.window,
            why=f"a full {self.window}-week trailing window ending at the origin",
        )
        return float(values[-self.window :].mean())


@dataclass(frozen=True)
class SeasonalNaive:
    """The same week one year before the **target** week. ``snaive``.

    This is the one baseline whose definition can be got wrong without anything looking
    wrong. The target is ``horizon`` weeks after the origin, so the value returned is the
    observation 52 weeks before *that*, at position ``n - 1 + horizon - 52`` of a length-``n``
    training series — ``y.iloc[-51]`` at ``horizon=2``, not ``y.iloc[-52]``. Anchoring on the
    origin instead would compare the target week against the week a year before the *origin*,
    which is a different week of the year, and the error it introduces is a couple of percent
    — large enough to move a cell of the §6 table, small enough to read as noise.
    ``tests/test_research_baselines.py`` is the authority and uses
    ``series.iloc[target_index - 52]``.

    Beyond ``horizon = 52`` the anchor would fall after the origin, so there is nothing to
    return and the call raises rather than reaching for the nearest available week.
    """

    name: str = "snaive"
    season: int = SEASON

    def forecast(
        self,
        y: pd.Series,
        horizon: int,
        *,
        X: pd.DataFrame | None = None,
        X_future: pd.DataFrame | None = None,
    ) -> float:
        horizon = _checked_horizon(horizon, baseline=self.name)
        if horizon > self.season:
            raise ValueError(
                f"{self.name}: horizon {horizon} is beyond the {self.season}-week season, so "
                f"the week {self.season} weeks before the target week is itself after the "
                "origin and has not been observed. No history length fixes this."
            )
        needs = self.season + 1 - horizon
        values = _checked(
            y,
            baseline=self.name,
            needs=needs,
            why=(
                f"the week {self.season} weeks before the target, which at horizon {horizon} "
                f"sits {needs} weeks back from the end of the training series"
            ),
        )
        return float(values[len(values) - 1 + horizon - self.season])


@dataclass(frozen=True)
class ETS:
    """Exponential smoothing via :class:`statsmodels.tsa.exponential_smoothing.ets.ETSModel`.

    **Defaults to ETS(A,N,N)**: additive error, no trend, no seasonal term. Both omissions
    are deliberate and both are arguable, which is why they are arguments.

    *No seasonal term.* An annual weekly season needs 52 initial seasonal states. At the
    project's ``MIN_TRAIN_WEEKS`` of 156 that is a third of the sample spent on the
    seasonal figure alone, and ``backtest.SEASONAL_FLOOR_WEEKS`` records 104 as the floor
    below which it is simply unidentified. On top of that the fit is an order of magnitude
    slower at ~250 origins x 6 series x 2 horizons. If weekly seasonality matters at a
    chokepoint, ``snaive`` already measures what it is worth; pass ``seasonal="add"`` to
    ask the question properly in a robustness run rather than carrying the cost by default.

    *No trend.* A two-to-four week horizon is short enough that an estimated weekly trend
    is mostly extrapolated noise, and an undamped one is the classic way a baseline model
    loses to a flat line. ``trend="add"`` with ``damped_trend=True`` is the sane variant.

    So the default is close to simple exponential smoothing, and that is the honest
    position: it is here to be beaten or not beaten, not to win.
    """

    name: str = "ets"
    error: str = "add"
    trend: str | None = None
    damped_trend: bool = False
    seasonal: str | None = None
    seasonal_periods: int = SEASON

    def required_history(self) -> int:
        """Weeks of history the configured state space needs before it means anything.

        One observation per free initial state and a couple to estimate a smoothing
        parameter from: 3 for a level, 5 with a trend, and with a seasonal term two full
        cycles, which is the floor ``backtest.SEASONAL_FLOOR_WEEKS`` names. These are
        floors, not claims that the fit is well determined there.
        """
        if self.seasonal is not None:
            return 2 * self.seasonal_periods
        return 5 if self.trend is not None else 3

    def forecast(
        self,
        y: pd.Series,
        horizon: int,
        *,
        X: pd.DataFrame | None = None,
        X_future: pd.DataFrame | None = None,
    ) -> float:
        horizon = _checked_horizon(horizon, baseline=self.name)
        values = _checked(
            y,
            baseline=self.name,
            needs=self.required_history(),
            why=(
                f"the initial states of ETS(error={self.error}, trend={self.trend}, "
                f"seasonal={self.seasonal})"
            ),
        )
        from statsmodels.tsa.exponential_smoothing.ets import ETSModel

        with warnings.catch_warnings():
            # Convergence and initialisation chatter, once per origin, is scrollback and
            # nothing else: the fit either produced a finite forecast, which is checked
            # below, or it did not, which raises.
            warnings.simplefilter("ignore")
            try:
                fitted = ETSModel(
                    values,
                    error=self.error,
                    trend=self.trend,
                    damped_trend=self.damped_trend,
                    seasonal=self.seasonal,
                    seasonal_periods=self.seasonal_periods if self.seasonal else None,
                    initialization_method="estimated",
                ).fit(disp=False)
                path = np.asarray(fitted.forecast(horizon), dtype="float64")
            # Broad on purpose: statsmodels raises LinAlgError, ValueError and its own
            # ConvergenceWarning-as-error out of the same call, and all of them mean the
            # same thing to the caller -- this origin produced no forecast.
            except Exception as error:
                raise FitFailure(
                    f"{self.name}: fit failed on {len(values)} weeks ending at the origin "
                    f"({type(error).__name__}: {error})"
                ) from error
        return _finite(path, baseline=self.name, horizon=horizon, n=len(values))


@dataclass(frozen=True)
class SARIMA:
    """ARIMA via :class:`statsmodels.tsa.statespace.sarimax.SARIMAX`, at a fixed order.

    **Defaults to ARIMA(1,0,1) with a constant and no seasonal term.** One AR term for the
    short-run persistence that makes a 4-week-ahead forecast anything other than the sample
    mean, one MA term for the measurement noise in an AIS-derived count, no differencing and
    a constant so the forecast reverts to the series level instead of drifting off it —
    transit counts are bounded by canal capacity, so a random walk is the wrong prior.

    **The order is fixed and is not searched.** Selecting an order per origin by AIC is a
    model choice made 250 times on data that the fold is about to be scored on, and it turns
    one reported number into a distribution over specifications nobody can reproduce. If a
    different order is wanted, it is a constructor argument and a row in ``DECISIONS.md``.
    ``pmdarima`` is not installed and must not be; CLAUDE.md pins the environment's shared
    packages.

    The seasonal order is off for the reason given in :class:`ETS`: an annual term at
    ``s=52`` is unidentified on 156 weeks and expensive at every origin.
    """

    name: str = "sarima"
    order: tuple[int, int, int] = (1, 0, 1)
    seasonal_order: tuple[int, int, int, int] = (0, 0, 0, 0)
    trend: str | None = "c"
    enforce_stationarity: bool = True
    enforce_invertibility: bool = True

    def required_history(self) -> int:
        """Weeks needed for the configured order: one per free parameter, plus one.

        The free parameters are the AR and MA coefficients, the constant if there is one,
        and the innovation variance, which is a parameter of the fit even though it is not
        part of the order; the differences consume an observation each. A seasonal order
        raises the floor to two full cycles, for the reason given in
        :meth:`ETS.required_history`. These are floors below which the fit is meaningless,
        not lengths at which it is well determined.
        """
        p, d, q = self.order
        seasonal_p, seasonal_d, seasonal_q, season = self.seasonal_order
        needs = p + d + q + (1 if self.trend else 0) + 2
        if season and (seasonal_p or seasonal_d or seasonal_q):
            needs = max(needs, 2 * season)
        return needs

    def forecast(
        self,
        y: pd.Series,
        horizon: int,
        *,
        X: pd.DataFrame | None = None,
        X_future: pd.DataFrame | None = None,
    ) -> float:
        horizon = _checked_horizon(horizon, baseline=self.name)
        values = _checked(
            y,
            baseline=self.name,
            needs=self.required_history(),
            why=f"the parameters of SARIMA{self.order}x{self.seasonal_order}",
        )
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                fitted = SARIMAX(
                    values,
                    order=self.order,
                    seasonal_order=self.seasonal_order,
                    trend=self.trend,
                    enforce_stationarity=self.enforce_stationarity,
                    enforce_invertibility=self.enforce_invertibility,
                ).fit(disp=False)
                path = np.asarray(fitted.forecast(horizon), dtype="float64")
            # Broad on purpose: statsmodels raises LinAlgError, ValueError and its own
            # ConvergenceWarning-as-error out of the same call, and all of them mean the
            # same thing to the caller -- this origin produced no forecast.
            except Exception as error:
                raise FitFailure(
                    f"{self.name}: SARIMA{self.order}x{self.seasonal_order} failed on "
                    f"{len(values)} weeks ending at the origin "
                    f"({type(error).__name__}: {error})"
                ) from error
        return _finite(path, baseline=self.name, horizon=horizon, n=len(values))


def _finite(path: np.ndarray, *, baseline: str, horizon: int, n: int) -> float:
    """The last step of a forecast path, or :class:`FitFailure` if it is not a number."""
    if len(path) != horizon:
        raise FitFailure(
            f"{baseline}: asked for {horizon} steps and got {len(path)} back"
        )
    value = float(path[-1])
    if not np.isfinite(value):
        raise FitFailure(
            f"{baseline}: fitted on {n} weeks and forecast {value} at horizon {horizon}. "
            "A non-finite forecast is reported as a failure rather than carried into the "
            "scores as a dropped origin."
        )
    return value


#: The four baselines of the ``docs/RESEARCH.md`` §6 table, in reporting order.
#:
#: Shared at module level rather than rebuilt per call, which is safe here only because
#: every class above is a frozen dataclass holding configuration and no fit: there is no
#: state for one run to leave behind for the next. :func:`default_pool` returns fresh
#: instances for callers that would rather not take that on trust.
NAIVE_BASELINES: tuple[LastValue, TrailingMean, TrailingMean, SeasonalNaive] = (
    LastValue(),
    TrailingMean(4),
    TrailingMean(52),
    SeasonalNaive(),
)


def default_pool() -> list[LastValue | TrailingMean | SeasonalNaive | ETS | SARIMA]:
    """All six univariate models, freshly constructed, in reporting order.

    Fresh instances rather than a reused module-level list: ``run_backtest`` refuses two
    models that share a name, and a pool that outlives a run is the shape a cached fit
    would hide in if one of these ever grew one.
    """
    return [LastValue(), TrailingMean(4), TrailingMean(52), SeasonalNaive(), ETS(), SARIMA()]
