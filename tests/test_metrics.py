"""What the metrics must be, pinned on arrays small enough to check by hand.

Every value asserted in the first half of this file is computable with a pencil. That is
the point: a metric module is the one place in a research repo where a plausible-looking
bug is invisible, because the output is a float and every float looks like a result. A
WAPE returning a fraction instead of a percentage, a MASE dividing by the wrong lag, a
RelMAE inverted — none of those would raise, none would look wrong in a table, and all
three would change what the project claims.

Three things get more attention than their line count suggests.

**WAPE is not MAPE.** These series contain weeks of zero transits during closures, so MAPE
is infinite on real data and WAPE is not. There is a test with a zero actual in it that
asserts the finiteness directly, rather than trusting the definition.

**The MASE denominator is lag-1 by default** (``docs/RESEARCH.md`` §8.4, settled from M4's
own ``M4-info.csv``). The test asserts the actual arithmetic of the lag-1 denominator, not
merely that ``seasonality=1`` and ``seasonality=52`` give different answers — two wrong
denominators also differ.

**Every degenerate case documented in ``metrics.py`` is asserted here.** The module draws a
line between caller mistakes, which raise ``ValueError``, and inputs for which no answer
exists, which return ``nan``. A line like that is worth nothing if it is only in a
docstring.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from chokepoint import metrics

# ---------------------------------------------------------------------------
# Hand-computed values
# ---------------------------------------------------------------------------


def test_mae_is_the_mean_of_the_absolute_errors():
    # |1-2| + |2-4| + |3-6| = 1 + 2 + 3 = 6, over 3 origins.
    assert metrics.mae([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) == pytest.approx(2.0)


def test_wape_on_the_known_case_the_backtest_suite_also_pins():
    """The §6 bar is quoted in this number's units, so it is pinned in two files.

    ``tests/test_backtest.py::test_wape_on_a_known_case_is_the_same_number_the_reproduction
    _test_computes`` asserts the same case independently. Duplication is deliberate: the
    two files are owned by different builders and the agreement is the check.
    """
    # Absolute errors 1 + 2 + 3 = 6; actuals sum to 60; as a percentage, 10%.
    assert metrics.wape([10.0, 20.0, 30.0], [11.0, 18.0, 33.0]) == pytest.approx(
        100.0 * 6.0 / 60.0
    )


def test_wape_is_expressed_as_a_percentage_not_a_fraction():
    """Guard the factor of 100 on its own, because nothing else in a table would show it."""
    assert metrics.wape([10.0, 20.0, 30.0], [11.0, 18.0, 33.0]) == pytest.approx(10.0)
    assert metrics.wape([100.0], [110.0]) == pytest.approx(10.0)


def test_mase_on_a_hand_computed_case():
    y_train = np.array([10.0, 12.0, 11.0, 15.0])  # lag-1 diffs: 2, 1, 4 -> mean 7/3
    y_true = np.array([14.0, 16.0])
    y_pred = np.array([15.0, 14.0])  # absolute errors 1 and 2 -> MAE 1.5
    assert metrics.mase(y_true, y_pred, y_train=y_train) == pytest.approx(1.5 / (7.0 / 3.0))


def test_rel_mae_on_a_hand_computed_case():
    y_true = np.array([10.0, 20.0, 30.0])
    y_pred = np.array([11.0, 22.0, 27.0])  # errors 1, 2, 3 -> MAE 2
    benchmark = np.array([14.0, 24.0, 34.0])  # errors 4, 4, 4 -> MAE 4
    assert metrics.rel_mae(y_true, y_pred, y_pred_benchmark=benchmark) == pytest.approx(0.5)


def test_rel_mae_above_one_means_worse_than_the_benchmark():
    y_true = np.array([10.0, 20.0, 30.0])
    worse = np.array([18.0, 28.0, 38.0])  # MAE 8
    benchmark = np.array([14.0, 24.0, 34.0])  # MAE 4
    assert metrics.rel_mae(y_true, worse, y_pred_benchmark=benchmark) == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# Fixed points: a perfect forecast, and the benchmark against itself
# ---------------------------------------------------------------------------


def test_a_perfect_forecast_scores_zero_on_every_metric():
    y_true = np.array([10.0, 20.0, 30.0])
    y_train = np.array([8.0, 11.0, 9.0, 14.0])
    benchmark = np.array([12.0, 17.0, 34.0])

    assert metrics.mae(y_true, y_true) == 0.0
    assert metrics.wape(y_true, y_true) == 0.0
    assert metrics.mase(y_true, y_true, y_train=y_train) == 0.0
    assert metrics.rel_mae(y_true, y_true, y_pred_benchmark=benchmark) == 0.0


def test_rel_mae_of_the_benchmark_against_itself_is_exactly_one():
    """Exactly 1.0, not approximately: it is the same float divided by itself.

    This is the fixed point the whole RelMAE table is read against, so it is asserted
    without a tolerance.
    """
    y_true = np.array([10.0, 20.0, 30.0, 25.0])
    benchmark = np.array([13.0, 17.0, 34.0, 21.0])
    assert metrics.rel_mae(y_true, benchmark, y_pred_benchmark=benchmark) == 1.0


# ---------------------------------------------------------------------------
# WAPE is not MAPE, and WAPE is scale-free
# ---------------------------------------------------------------------------


def test_wape_is_finite_where_mape_would_be_infinite():
    """A closed week is a zero actual, and MAPE divides by it. WAPE divides by the total.

    This is the concrete reason ``docs/RESEARCH.md`` §8.4 refuses to headline a per-period
    percentage metric on these series.
    """
    y_true = np.array([0.0, 5.0, 5.0])  # a fully closed week
    y_pred = np.array([2.0, 5.0, 5.0])

    with np.errstate(divide="ignore"):
        mape_terms = np.abs(y_true - y_pred) / np.abs(y_true)
    assert np.isinf(mape_terms).any(), "the fixture must be one MAPE actually blows up on"

    value = metrics.wape(y_true, y_pred)
    assert math.isfinite(value)
    assert value == pytest.approx(100.0 * 2.0 / 10.0)


def test_wape_is_unchanged_by_rescaling_both_series():
    """Scale-free within a series.

    Note what this does *not* buy: WAPE being invariant to the units of one series says
    nothing about comparing two series. Malacca and Bering differ by two orders of
    magnitude in transits per week, and averaging their WAPEs is not the WAPE of anything
    (RESEARCH §8.4). The project reports WAPE per chokepoint for that reason.
    """
    y_true = np.array([10.0, 20.0, 30.0, 0.0, 15.0])
    y_pred = np.array([11.0, 18.0, 33.0, 2.0, 14.0])
    base = metrics.wape(y_true, y_pred)

    for factor in (0.001, 7.0, 1000.0):
        assert metrics.wape(y_true * factor, y_pred * factor) == pytest.approx(base)


# ---------------------------------------------------------------------------
# The MASE denominator
# ---------------------------------------------------------------------------


def _seasonal_train(n: int = 160, period: int = 52) -> np.ndarray:
    """A series with a strong 52-period cycle and a slow drift, so the two lags differ.

    The cycle is exactly 52 long, so a lag-52 naive sees only the drift and has a small
    in-sample error, while a lag-1 naive walks across the cycle and has a large one. That
    gap is what makes the two MASE columns tell different stories about the same forecast.
    """
    t = np.arange(n, dtype="float64")
    return 100.0 + 30.0 * np.sin(2.0 * np.pi * t / period) + 0.01 * t


def test_mase_default_denominator_is_the_lag_one_naive():
    """Assert the arithmetic, not just that the two seasonalities disagree.

    ``seasonality=1`` must be the plain random-walk denominator, because M4's own
    ``M4-info.csv`` sets the Weekly frequency to 1 and the M4 benchmark code scales by the
    in-sample MAE of a lag-``freq`` naive (RESEARCH §8.4). A number produced against any
    other denominator is not comparable to a published M4 number.
    """
    y_train = _seasonal_train()
    y_true = np.array([120.0, 118.0, 125.0, 130.0])
    y_pred = np.array([122.0, 115.0, 128.0, 126.0])

    expected_denominator = float(np.mean(np.abs(np.diff(y_train))))
    expected = metrics.mae(y_true, y_pred) / expected_denominator

    assert metrics.mase(y_true, y_pred, y_train=y_train) == pytest.approx(expected)
    assert metrics.mase(y_true, y_pred, y_train=y_train, seasonality=1) == pytest.approx(expected)


def test_mase_seasonality_52_uses_the_lag_52_denominator_and_differs_from_lag_1():
    y_train = _seasonal_train()
    y_true = np.array([120.0, 118.0, 125.0, 130.0])
    y_pred = np.array([122.0, 115.0, 128.0, 126.0])

    expected_denominator = float(np.mean(np.abs(y_train[52:] - y_train[:-52])))
    expected = metrics.mae(y_true, y_pred) / expected_denominator

    seasonal = metrics.mase(y_true, y_pred, y_train=y_train, seasonality=52)
    assert seasonal == pytest.approx(expected)

    # On a strongly seasonal series the lag-52 naive is far more accurate in sample than
    # the lag-1 naive, so the scaled error against it is correspondingly larger.
    plain = metrics.mase(y_true, y_pred, y_train=y_train, seasonality=1)
    assert seasonal != pytest.approx(plain)
    assert seasonal > plain


# ---------------------------------------------------------------------------
# Degenerate inputs, one test per documented decision
# ---------------------------------------------------------------------------


def test_empty_input_returns_nan_rather_than_raising():
    """Decision: empty is "no answer exists", not a caller mistake.

    The mean of nothing is undefined, and an empty block means no forecasts were produced,
    which the results frame should carry as a missing cell.
    """
    empty = np.array([], dtype="float64")
    assert math.isnan(metrics.mae(empty, empty))
    assert math.isnan(metrics.wape(empty, empty))
    assert math.isnan(metrics.mase(empty, empty, y_train=np.array([1.0, 2.0, 3.0])))
    assert math.isnan(metrics.rel_mae(empty, empty, y_pred_benchmark=empty))


def test_length_mismatch_raises_value_error():
    """Decision: a caller mistake. The harness lost or duplicated a forecast origin."""
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0])

    for call in (
        lambda: metrics.mae(y_true, y_pred),
        lambda: metrics.wape(y_true, y_pred),
        lambda: metrics.mase(y_true, y_pred, y_train=np.array([1.0, 2.0, 3.0])),
        lambda: metrics.rel_mae(y_true, y_pred, y_pred_benchmark=y_true),
    ):
        with pytest.raises(ValueError, match="same length"):
            call()


def test_rel_mae_raises_when_the_benchmark_series_is_the_wrong_length():
    y_true = np.array([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="same length"):
        metrics.rel_mae(y_true, y_true, y_pred_benchmark=np.array([1.0, 2.0]))


def test_two_dimensional_input_raises_rather_than_broadcasting():
    """Decision: a caller mistake. Broadcasting would return a number computed over the
    wrong pairs, and it would look exactly like a score."""
    with pytest.raises(ValueError, match="1-D"):
        metrics.wape(np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([[1.0, 2.0], [3.0, 4.0]]))
    with pytest.raises(ValueError, match="1-D"):
        metrics.mase(
            np.array([1.0, 2.0]), np.array([1.0, 2.0]), y_train=np.array([[1.0, 2.0], [3.0, 4.0]])
        )


def test_wape_returns_nan_when_the_actuals_sum_to_zero():
    """Decision: zero denominator is nan, not an exception, and nan consistently across
    all three ratio metrics.

    A chokepoint closed for the whole scoring window has no scale to express an error
    relative to. Raising would abort the scoring of every other regime block in the run
    (see ``results._metric_value``), and no float is the honest answer.
    """
    assert math.isnan(metrics.wape(np.zeros(4), np.array([1.0, 2.0, 0.0, 3.0])))
    # Even a perfect forecast of an all-zero series: 0/0 has no answer either.
    assert math.isnan(metrics.wape(np.zeros(4), np.zeros(4)))


def test_mase_returns_nan_when_the_training_series_is_constant():
    """A flat ``y_train`` gives a lag-1 naive with zero in-sample error."""
    y_train = np.full(10, 42.0)
    assert math.isnan(metrics.mase(np.array([1.0, 2.0]), np.array([1.5, 2.5]), y_train=y_train))


def test_mase_returns_nan_when_the_training_tail_is_shorter_than_the_seasonality():
    """This is how a short training tail shows up in the ``seasonality=52`` column."""
    y_train = np.arange(20, dtype="float64")
    y_true = np.array([1.0, 2.0])
    y_pred = np.array([1.5, 2.5])

    assert math.isnan(metrics.mase(y_true, y_pred, y_train=y_train, seasonality=52))
    # Exactly `seasonality` points leaves no differences to average, so also nan.
    assert math.isnan(metrics.mase(y_true, y_pred, y_train=y_train, seasonality=20))
    assert not math.isnan(metrics.mase(y_true, y_pred, y_train=y_train, seasonality=19))


def test_mase_rejects_a_non_positive_seasonality():
    """Decision: a caller mistake. Zero and negative are not lags."""
    for bad in (0, -1, -52):
        with pytest.raises(ValueError, match="positive lag"):
            metrics.mase(
                np.array([1.0, 2.0]), np.array([1.5, 2.5]), y_train=np.arange(10.0), seasonality=bad
            )


def test_rel_mae_returns_nan_when_the_benchmark_is_perfect():
    """A benchmark with zero MAE is not a scale to measure a model against."""
    y_true = np.array([10.0, 20.0, 30.0])
    assert math.isnan(metrics.rel_mae(y_true, np.array([9.0, 21.0, 29.0]), y_pred_benchmark=y_true))
    # Both perfect: 0/0 is missing, not 1.0. Calling it 1.0 would read as "no skill
    # difference" when in truth there is no comparison to make.
    assert math.isnan(metrics.rel_mae(y_true, y_true, y_pred_benchmark=y_true))


def test_nan_in_any_input_propagates_to_nan():
    """Decision: propagate, never drop.

    Dropping the NaN origins would quietly change how many origins the average covers
    while the ``n_origins`` column in the results frame went on claiming the original
    count — a number that is wrong and documented as right.
    """
    y_true = np.array([10.0, 20.0, 30.0])
    with_nan = np.array([10.0, np.nan, 30.0])
    y_train = np.array([8.0, 11.0, 9.0, 14.0])
    train_with_nan = np.array([8.0, np.nan, 9.0, 14.0])

    assert math.isnan(metrics.mae(with_nan, y_true))
    assert math.isnan(metrics.mae(y_true, with_nan))
    assert math.isnan(metrics.wape(with_nan, y_true))
    assert math.isnan(metrics.wape(y_true, with_nan))
    assert math.isnan(metrics.mase(y_true, with_nan, y_train=y_train))
    assert math.isnan(metrics.mase(y_true, y_true, y_train=train_with_nan))
    assert math.isnan(metrics.rel_mae(y_true, with_nan, y_pred_benchmark=y_true + 1.0))
    assert math.isnan(metrics.rel_mae(y_true, y_true + 1.0, y_pred_benchmark=with_nan))


# ---------------------------------------------------------------------------
# Interface shape
# ---------------------------------------------------------------------------


def test_every_metric_returns_a_plain_python_float():
    """``results.score_forecasts`` writes these straight into a frame column."""
    y_true = np.array([10.0, 20.0, 30.0])
    y_pred = np.array([11.0, 18.0, 33.0])
    y_train = np.array([8.0, 11.0, 9.0, 14.0])

    values = [
        metrics.mae(y_true, y_pred),
        metrics.wape(y_true, y_pred),
        metrics.mase(y_true, y_pred, y_train=y_train),
        metrics.rel_mae(y_true, y_pred, y_pred_benchmark=y_true + 1.0),
    ]
    for value in values:
        assert type(value) is float


def test_metrics_accept_anything_asarray_can_coerce():
    """Lists and integer arrays, not only float64 arrays: the harness passes both."""
    assert metrics.wape([10, 20, 30], [11, 18, 33]) == pytest.approx(10.0)
    assert metrics.wape(
        np.array([10, 20, 30], dtype="int64"), np.array([11, 18, 33], dtype="int64")
    ) == pytest.approx(10.0)


def test_module_exports_only_the_four_frozen_metrics():
    """sMAPE and RMSSE are not here, deliberately (RESEARCH §8.4)."""
    assert metrics.__all__ == ["mae", "mase", "rel_mae", "wape"]
    assert not hasattr(metrics, "smape")
    assert not hasattr(metrics, "rmsse")
