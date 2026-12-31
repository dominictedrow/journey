"""The baselines, checked against hand arithmetic and against the reference implementation.

``src/chokepoint/baselines.py`` is the module the whole results table is measured relative
to, so there is no part of it that is too simple to test. Three things are being pinned.

**The arithmetic, on series where the answer is obvious by inspection.** A trailing mean is
four lines and nobody reviews four lines carefully; the series here are ramps and short
integer sequences precisely so that a reader can check the expected value without trusting
either implementation.

**The ``snaive`` anchor.** The seasonal naive forecast is the same week one year before the
**target** week, not before the origin, and the two differ by exactly ``horizon`` weeks. On
real transit counts that is a difference of a percent or two — enough to move a cell of the
``docs/RESEARCH.md`` §6 table, not enough to look like a bug. The series in
:func:`test_snaive_is_anchored_on_the_target_week` is built so the two candidate answers are
different numbers, and the test asserts both that the right one comes back and that the
wrong one does not.

**Agreement with ``tests/test_research_baselines.py``.** That module implements the same
four baselines independently and reproduces the published table with them, which makes it
the authority rather than a peer. :func:`test_agrees_with_the_reference_implementation`
walks the same origins with both and asserts every forecast matches. The walk is duplicated
there, deliberately; what is being compared is the baseline arithmetic, not the loop.

Refusal is tested as hard as arithmetic
---------------------------------------
Every baseline raises ``ValueError`` on history too short for it rather than quietly
averaging whatever is there. The quiet fallback is the failure worth a test: it returns a
plausible number from a different estimator than the one named in the results table, so a
run with a lower ``min_train`` stays comparable-looking while having stopped being
comparable.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_research_baselines import PROTOCOL, _baseline_errors

from chokepoint import backtest as bt
from chokepoint import baselines as bl
from chokepoint import calendar as cal

FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_panel.csv"


def _weeks(values, start: str = "2020-01-05") -> pd.Series:
    """A gapless Sunday-start weekly series, which is what the harness hands a model."""
    index = pd.date_range(start, periods=len(values), freq="7D", name="week_start")
    return pd.Series(np.asarray(values, dtype="float64"), index=index, dtype="float64")


@pytest.fixture(scope="module")
def weekly() -> pd.DataFrame:
    """The offline weekly panel: 3 chokepoints, 2019-2022, no network, no licensed data."""
    daily = pd.read_csv(FIXTURE, parse_dates=["date"])
    return cal.weekly_index(daily, value_columns=["n_total"], how="mean")


@pytest.fixture(scope="module")
def suez(weekly: pd.DataFrame) -> pd.Series:
    series = (
        weekly.loc[weekly["portid"] == "chokepoint1"]
        .set_index("week_start")["n_total"]
        .astype("float64")
        .sort_index()
    )
    assert len(series) > 200, "the fixture should carry four years of weeks"
    return series


# --------------------------------------------------------------------------------------
# The arithmetic
# --------------------------------------------------------------------------------------


def test_last_returns_the_observation_at_the_origin():
    y = _weeks([10, 20, 30, 40, 55])
    assert bl.LastValue().forecast(y, 2) == 55.0
    # It does not depend on the horizon: the naive forecast is flat by definition.
    assert bl.LastValue().forecast(y, 4) == 55.0


def test_mean4_averages_the_last_four_weeks_inclusive_of_the_origin():
    # The last four are 30, 40, 50, 60 -> 45. The 1000 is outside the window and would
    # dominate the answer if the window were counted wrong.
    y = _weeks([1000, 10, 20, 30, 40, 50, 60])
    assert bl.TrailingMean(4).forecast(y, 2) == pytest.approx(45.0)
    assert bl.TrailingMean(4).forecast(y, 4) == pytest.approx(45.0)


def test_mean52_averages_exactly_the_last_fifty_two_weeks():
    # 60 weeks: the first eight are zero and must not be in the average. The remaining 52
    # are all 13, so the answer is 13 exactly if and only if the window is right.
    y = _weeks([0.0] * 8 + [13.0] * 52)
    assert bl.TrailingMean(52).forecast(y, 2) == pytest.approx(13.0)
    assert len(y) == 60


def test_trailing_mean_names_itself_from_its_window():
    assert bl.TrailingMean(4).name == "mean4"
    assert bl.TrailingMean(52).name == "mean52"


@pytest.mark.parametrize("window", [0, -1])
def test_trailing_mean_refuses_a_nonsense_window(window):
    with pytest.raises(ValueError, match="window must be at least 1"):
        bl.TrailingMean(window)


@pytest.mark.parametrize(("horizon", "expected"), [(2, 109.0), (4, 111.0)])
def test_snaive_is_anchored_on_the_target_week(horizon, expected):
    """The off-by-``horizon`` error this baseline invites, pinned at h=2 and h=4.

    A 60-week ramp whose value at position ``i`` is ``100 + i``, so every position is a
    different number. With 60 weeks of history the origin sits at position 59 and the
    target at ``59 + horizon``; the answer is the observation 52 weeks before the **target**,
    at position ``7 + horizon`` — 109 at h=2 and 111 at h=4.

    The origin-anchored answer, ``y.iloc[-52]`` = 108, is the same number at both horizons,
    which is exactly why the mistake is invisible on real data: a wrong seasonal naive still
    produces a smooth, plausible series of forecasts.
    """
    y = _weeks([100.0 + position for position in range(60)])
    origin_anchored = float(y.iloc[-52])
    assert origin_anchored == 108.0

    answer = bl.SeasonalNaive().forecast(y, horizon)
    assert answer == expected
    assert answer != origin_anchored
    assert answer == float(y.iloc[len(y) - 1 + horizon - 52])


def test_snaive_matches_the_reference_indexing_rule():
    """``y.iloc[-(53 - horizon)]``, stated the other way round, on the same ramp."""
    y = _weeks([100.0 + position for position in range(60)])
    for horizon in (1, 2, 3, 4, 8):
        assert bl.SeasonalNaive().forecast(y, horizon) == float(y.iloc[-(53 - horizon)])


# --------------------------------------------------------------------------------------
# The protocol
# --------------------------------------------------------------------------------------


def test_every_model_satisfies_the_forecaster_protocol():
    for model in bl.default_pool():
        assert isinstance(model, bt.Forecaster), f"{model!r} is not a Forecaster"
        assert callable(model.forecast)


def test_the_names_are_the_pinned_strings():
    """D-023 selects the benchmark per series from these strings; they are load-bearing."""
    assert [model.name for model in bl.NAIVE_BASELINES] == ["last", "mean4", "mean52", "snaive"]
    assert [model.name for model in bl.default_pool()] == [
        "last",
        "mean4",
        "mean52",
        "snaive",
        "ets",
        "sarima",
    ]


def test_default_pool_hands_back_fresh_instances():
    first, second = bl.default_pool(), bl.default_pool()
    assert [model.name for model in first] == [model.name for model in second]
    for left, right in zip(first, second, strict=True):
        assert left is not right


def test_baselines_ignore_the_covariate_frames():
    """Univariate by definition: the kwargs are accepted and not read."""
    y = _weeks([10.0, 20.0, 30.0, 40.0])
    features = pd.DataFrame(
        {
            "week_start": [pd.Timestamp("2020-01-26")],
            "feature": ["anything"],
            "value": [999.0],
            "available_at": [pd.Timestamp("2020-01-26")],
        }
    )
    for model in bl.NAIVE_BASELINES[:2]:
        bare = model.forecast(y, 2)
        assert model.forecast(y, 2, X=features, X_future=features) == bare


@pytest.mark.parametrize("name", ["last", "mean4", "snaive"])
def test_forecast_holds_no_state_between_calls(name):
    """Two different training series, three calls, and the first answer comes back."""
    model = next(m for m in bl.default_pool() if m.name == name)
    low = _weeks([100.0 + position for position in range(60)])
    high = _weeks([500.0 + 2.0 * position for position in range(60)])

    first = model.forecast(low, 2)
    second = model.forecast(high, 2)
    third = model.forecast(low, 2)

    assert first == third, "the answer changed after the model saw other data"
    assert first != second


# --------------------------------------------------------------------------------------
# Refusal on short history
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model", "weeks", "horizon", "needs"),
    [
        (bl.TrailingMean(4), 3, 2, 4),
        (bl.TrailingMean(52), 40, 2, 52),
        (bl.SeasonalNaive(), 50, 2, 51),
        (bl.SeasonalNaive(), 48, 4, 49),
        (bl.ETS(), 2, 2, 3),
        (bl.SARIMA(), 3, 2, 5),
    ],
)
def test_short_history_raises_naming_what_it_needed(model, weeks, horizon, needs):
    y = _weeks([float(position) for position in range(weeks)])
    with pytest.raises(ValueError) as caught:
        model.forecast(y, horizon)
    message = str(caught.value)
    assert model.name in message
    assert f"got {weeks} weeks" in message
    assert f"needs {needs}" in message


def test_last_value_needs_only_one_week():
    assert bl.LastValue().forecast(_weeks([7.0]), 4) == 7.0
    with pytest.raises(ValueError, match="needs 1"):
        bl.LastValue().forecast(_weeks([]), 2)


def test_snaive_refuses_a_horizon_past_the_season():
    """At h >= 53 the anchor week is itself after the origin, so no history length helps."""
    y = _weeks([float(position) for position in range(200)])
    with pytest.raises(ValueError, match="beyond the 52-week season"):
        bl.SeasonalNaive().forecast(y, 53)
    # One week inside the season still works, from a long enough series.
    assert bl.SeasonalNaive().forecast(y, 52) == float(y.iloc[-1])


@pytest.mark.parametrize("model", bl.default_pool())
def test_every_model_refuses_a_zero_or_negative_horizon(model):
    y = _weeks([float(position) for position in range(120)])
    with pytest.raises(ValueError, match="horizon must be at least 1"):
        model.forecast(y, 0)


def test_seasonal_ets_demands_two_full_cycles():
    """The ``SEASONAL_FLOOR_WEEKS`` argument, as a constructor option rather than prose."""
    model = bl.ETS(seasonal="add")
    assert model.required_history() == 2 * bl.SEASON == bt.SEASONAL_FLOOR_WEEKS
    with pytest.raises(ValueError, match="needs 104"):
        model.forecast(_weeks([float(i) for i in range(60)]), 2)


def test_non_finite_target_is_refused():
    y = _weeks([10.0, 20.0, np.nan, 40.0])
    with pytest.raises(ValueError, match="non-finite"):
        bl.TrailingMean(4).forecast(y, 2)


# --------------------------------------------------------------------------------------
# The statistical models
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["ets", "sarima"])
@pytest.mark.parametrize("horizon", [2, 4])
def test_statistical_models_return_a_finite_float(suez, name, horizon):
    """On the synthetic fixture, at the project's own training length.

    Both fits take tens of milliseconds on 156 weeks, so neither is marked ``slow``; if
    that ever stops being true the default configuration has changed and the comment in
    :class:`chokepoint.baselines.ETS` about the cost of a seasonal term is the place to look.
    """
    model = next(m for m in bl.default_pool() if m.name == name)
    y = suez.iloc[: bt.MIN_TRAIN_WEEKS]
    answer = model.forecast(y, horizon)
    assert isinstance(answer, float)
    assert np.isfinite(answer)
    # A forecast an order of magnitude away from the recent level is not a pass.
    assert 0.2 * y.iloc[-52:].mean() < answer < 5.0 * y.iloc[-52:].mean()


def test_the_statistical_models_are_not_order_searching():
    """Fixed orders, per CLAUDE.md: a per-origin AIC search is 250 unreproducible choices."""
    assert bl.SARIMA().order == (1, 0, 1)
    assert bl.SARIMA().seasonal_order == (0, 0, 0, 0)
    assert bl.ETS().seasonal is None
    assert bl.ETS().trend is None


def test_fit_failure_is_raised_not_returned_as_nan(suez):
    """A broken configuration must not come back as a quietly dropped origin."""
    y = suez.iloc[: bt.MIN_TRAIN_WEEKS]
    with pytest.raises(bl.FitFailure):
        bl.ETS(error="nonsense").forecast(y, 2)


# --------------------------------------------------------------------------------------
# Agreement with the reference implementation, and with the harness
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("horizon", [2, 4])
def test_agrees_with_the_reference_implementation(suez, horizon):
    """Every forecast, at every origin of the reference walk, from both implementations.

    ``tests/test_research_baselines._baseline_errors`` is what reproduced the published
    table, so this is the assertion that makes the §6 bar and this module the same bar. The
    loop below mirrors that function's origin walk; the baselines inside it are this
    module's.
    """
    series = suez
    reference = _baseline_errors(series, horizon)

    mine: dict[str, list[float]] = {name: [] for name in reference}
    models = {model.name: model for model in bl.NAIVE_BASELINES}
    first_origin = pd.Timestamp(PROTOCOL["first_origin"])
    for index, origin in enumerate(series.index):
        if origin < first_origin:
            continue
        if index + horizon >= len(series):
            break
        history = series.iloc[: index + 1]
        for name, model in models.items():
            try:
                mine[name].append(model.forecast(history, horizon))
            except ValueError:
                # The reference omits an origin when the window does not fit; this module
                # raises at the same origins, which is the agreement being checked.
                pass

    for name, (_actual, forecast) in reference.items():
        assert len(mine[name]) == len(forecast), f"{name}: different number of origins"
        assert mine[name] == pytest.approx([float(value) for value in forecast]), name
    assert len(mine["last"]) > 50, "the walk should cover a useful number of origins"


def test_run_backtest_accepts_the_naive_pool(weekly):
    """The cross-check: the pool goes through the real harness and produces real rows.

    Scored here with WAPE rather than imported from ``metrics``, so that this test is still
    an independent check of the pool and not a check that two of S02's modules agree.
    """
    frame = bt.run_backtest(weekly, list(bl.NAIVE_BASELINES), horizons=(2, 4))

    assert not frame.empty
    assert set(frame["model"]) == {"last", "mean4", "mean52", "snaive"}
    assert frame["y_pred"].notna().all()
    assert np.isfinite(frame["y_pred"]).all()
    # Every model answered at every origin: no silent gaps in the panel.
    counts = frame.groupby("model").size()
    assert counts.nunique() == 1, f"models disagree on the number of origins: {dict(counts)}"
    assert (frame["cutoff"] < frame["target_week"]).all()

    totals = (
        frame.assign(
            error=(frame["y_true"] - frame["y_pred"]).abs(),
            scale=frame["y_true"].abs(),
        )
        .groupby(["chokepoint", "horizon", "model"])[["error", "scale"]]
        .sum()
    )
    wape = 100.0 * totals["error"] / totals["scale"]
    beaten = [
        (chokepoint, horizon)
        for chokepoint in frame["chokepoint"].unique()
        for horizon in (2, 4)
        if wape[(chokepoint, horizon, "mean4")] < wape[(chokepoint, horizon, "last")]
    ]
    assert beaten, (
        "the 4-week mean lost to the last-value naive on every series and horizon of the "
        f"fixture, which is not what the §6 table says happens:\n{wape}"
    )


@pytest.mark.slow
def test_run_backtest_accepts_the_whole_pool(weekly):
    """``ets`` and ``sarima`` through the real harness, refitted at every origin.

    Marked ``slow`` for the refits, not for any one of them: 300 folds x 6 models is about
    eleven seconds on the fixture, of which ``sarima`` is ~31ms a fit and ``ets`` ~4ms. The
    assertion worth having here is the one the per-model unit tests cannot make — that
    nothing in the pool returns NaN or raises at *some* origin partway through a run, which
    is how a model configuration that is merely fragile announces itself.
    """
    frame = bt.run_backtest(weekly, bl.default_pool(), horizons=(2, 4))
    assert set(frame["model"]) == {"last", "mean4", "mean52", "snaive", "ets", "sarima"}
    assert np.isfinite(frame["y_pred"]).all()
    counts = frame.groupby("model").size()
    assert counts.nunique() == 1, f"models disagree on the number of origins: {dict(counts)}"
