"""The scalar arithmetic of scoring, and nothing else.

Four functions, each taking numpy arrays and returning a Python ``float``. There are no
DataFrames here, no result rows, no knowledge of folds, runs, regimes or chokepoints.
That line is deliberate and it is load-bearing: ``CLAUDE.md`` gives the lead ownership of
the coupling point between the harness and the metrics, while ``docs/PLAN.md`` gives this
module to a builder. The way to honour both is to keep the frame-shaped aggregation in
:func:`chokepoint.results.score_forecasts` and keep the arithmetic here (D-024). A
groupby or a column name appearing in this file means the line has been crossed.

Which metrics, and why only these
---------------------------------
``docs/RESEARCH.md`` §8.4 names three families and skips the rest. **WAPE** because the
3.9-7.9% bar in §6 is quoted in it. **MASE** because it is the M-competition lingua franca
and makes the result legible to anyone who has read a forecasting paper. **RelMAE**
because a table of values clustered on 1.00 with HAC intervals straddling 1.00 is the most
legible artifact a null result has, and a null is the expected result here (D-009).

RMSSE is skipped: it is a column with no argument behind it. sMAPE is not implemented at
all, not merely demoted — it is asymmetric and undefined at zero, and these transit counts
reach zero during closures, so a headline sMAPE would be an artifact of the closures rather
than a measurement of skill.

Degenerate inputs: one rule, applied three times
------------------------------------------------
Two kinds of bad input exist and they are treated differently.

A **caller mistake** raises ``ValueError``: mismatched lengths between ``y_true`` and
``y_pred``, an array that is not 1-D, a seasonality below 1. Nothing a caller can pass as
data makes any of those sensible, and the alternative — a quietly broadcast subtraction
against a 2-D array — produces a number that looks like a score and is not one.

**No answer exists** returns ``nan``: empty input, a zero denominator, or a NaN anywhere in
the inputs. This matches :func:`chokepoint.results._metric_value`, which already returns
NaN when a metric's inputs are unavailable, and for the same reason: a missing MASE
denominator on one regime block must not abort the scoring of the other forty. A zero
denominator is a property of the data, not a mistake — all-zero actuals happen during a
full closure, a flat training tail happens on a quiet chokepoint, and a benchmark that is
exactly right happens. None of those can be fixed by calling differently, so none of them
raises. NaN propagates rather than being dropped, because dropping it would silently change
how many origins the average is taken over while the ``n_origins`` column in the results
frame went on claiming the original count.

Hyndman & Koehler, doi 10.1016/j.ijforecast.2006.03.001, is the reference for MASE.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

__all__ = ["mae", "mase", "rel_mae", "wape"]


def _as_1d(name: str, values: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Coerce to a 1-D float64 array, raising on anything that is not a vector.

    A 2-D array here is a caller mistake, not data: numpy would broadcast it against the
    other argument and hand back a plausible-looking number computed over the wrong pairs.
    """
    array = np.asarray(values, dtype="float64")
    if array.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {array.shape}")
    return array


def _aligned(
    y_true: npt.ArrayLike, y_pred: npt.ArrayLike
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Coerce both series and insist they are the same length.

    Unequal lengths mean the harness lost or duplicated a forecast origin somewhere
    upstream. That is a bug to find, not a number to report, so it raises.
    """
    true = _as_1d("y_true", y_true)
    pred = _as_1d("y_pred", y_pred)
    if true.shape != pred.shape:
        raise ValueError(
            f"y_true and y_pred must be the same length, got {true.size} and {pred.size}"
        )
    return true, pred


def mae(y_true: npt.ArrayLike, y_pred: npt.ArrayLike) -> float:
    """Mean absolute error, in the units of the series.

    Reported as the raw ingredient of MASE and RelMAE rather than as a headline. On its
    own it is not comparable across chokepoints: Malacca and Bering differ by two orders
    of magnitude in transits per week, so a MAE of 3 is excellent at one and catastrophic
    at the other.

    Returns ``nan`` on empty input or if either series contains NaN. Raises ``ValueError``
    if the two series differ in length.
    """
    true, pred = _aligned(y_true, y_pred)
    if true.size == 0:
        return float("nan")
    if np.isnan(true).any() or np.isnan(pred).any():
        return float("nan")
    return float(np.mean(np.abs(true - pred)))


def wape(y_true: npt.ArrayLike, y_pred: npt.ArrayLike) -> float:
    """Weighted absolute percentage error: ``100 * sum|y_true - y_pred| / sum|y_true|``.

    **Expressed as a percentage**, because the baseline bar this whole project is scored
    against — ``docs/RESEARCH.md`` §6, 3.9-7.9% on the headline series — is quoted in those
    units, and a metric that silently returned a fraction would make every comparison
    against that bar wrong by a factor of 100.

    This is **not** the mean of per-period percentage errors. That is MAPE, and MAPE is
    unusable here: it divides by each actual in turn, and these series contain weeks of
    zero transits during closures, so a single closed week sends it to infinity. WAPE
    divides once, by the total, so a zero week costs it nothing.

    WAPE is scale-free but **not unit-free across series** (RESEARCH §8.4). Multiplying a
    series and its forecast by a constant leaves WAPE unchanged, so it is valid *within* a
    chokepoint. Averaging it *across* chokepoints of very different volume is dubious: the
    mean of Malacca's WAPE and Bering's WAPE is not the WAPE of anything, and it hides
    which of the two the model actually failed at. Report per chokepoint.

    Returns ``nan`` when ``sum|y_true|`` is zero — a chokepoint closed for the whole
    scoring window has no scale to express an error relative to, and there is no number
    that would be the honest answer. Also ``nan`` on empty input or NaN input. Raises
    ``ValueError`` on a length mismatch.
    """
    true, pred = _aligned(y_true, y_pred)
    if true.size == 0:
        return float("nan")
    if np.isnan(true).any() or np.isnan(pred).any():
        return float("nan")
    denominator = float(np.sum(np.abs(true)))
    if denominator == 0.0:
        return float("nan")
    return 100.0 * float(np.sum(np.abs(true - pred))) / denominator


def mase(
    y_true: npt.ArrayLike,
    y_pred: npt.ArrayLike,
    *,
    y_train: npt.ArrayLike,
    seasonality: int = 1,
) -> float:
    """Mean absolute scaled error: MAE over the in-sample MAE of a lag-``s`` naive forecast.

    The denominator is ``mean(|y_train[s:] - y_train[:-s]|)`` for ``s = seasonality``,
    computed on the **training** data, as Hyndman & Koehler define it
    (doi 10.1016/j.ijforecast.2006.03.001). Below 1 means the model beat an in-sample naive
    forecast of that lag; above 1 means it did not.

    **The default is ``seasonality=1``, and that is the headline.** The denominator
    question is settled from the primary source, not from folklore: M4's own
    ``M4-info.csv`` sets the Weekly frequency to **1**, and the M4 benchmark code computes
    the denominator as the in-sample MAE of a lag-``freq`` naive. So M4 scored weekly series
    against a plain random walk, not a 52-week seasonal naive, and ``seasonality=1`` is what
    makes a number here comparable to a published M4 number (RESEARCH §8.4).
    ``seasonality=52`` is a clearly-labelled second column and never the headline: quoting
    it as *the* MASE would be comparing against a different benchmark from everyone else
    while using the same metric name.

    Returns ``nan`` when the denominator cannot be formed — a constant ``y_train`` gives a
    lag-``s`` naive with zero in-sample error, and dividing by it has no meaningful answer —
    or when ``y_train`` is no longer than ``seasonality``, which is how a short training
    tail shows up in the ``seasonality=52`` column. Also ``nan`` on empty or NaN input.
    Raises ``ValueError`` on a ``y_true``/``y_pred`` length mismatch, or a ``seasonality``
    below 1, which is not a lag.
    """
    if seasonality < 1:
        raise ValueError(f"seasonality must be a positive lag, not {seasonality!r}")
    numerator = mae(y_true, y_pred)
    train = _as_1d("y_train", y_train)
    if train.size <= seasonality or np.isnan(train).any():
        return float("nan")
    denominator = float(np.mean(np.abs(train[seasonality:] - train[:-seasonality])))
    if denominator == 0.0:
        return float("nan")
    return numerator / denominator


def rel_mae(
    y_true: npt.ArrayLike, y_pred: npt.ArrayLike, *, y_pred_benchmark: npt.ArrayLike
) -> float:
    """Relative MAE: ``mae(y_true, y_pred) / mae(y_true, y_pred_benchmark)``.

    Below 1 means better than the benchmark, above 1 means worse, and exactly 1 means the
    two made the same size of error on average. The benchmark is whichever naive baseline
    is strongest for that series and horizon (``docs/RESEARCH.md`` §6, D-023) — the caller
    picks it; this function only divides.

    This is the metric the project leans on hardest, because of what a null result looks
    like when it is reported honestly. A table of RelMAE values clustered on 1.00 with HAC
    intervals straddling 1.00 is the single most legible artifact of a null (RESEARCH
    §8.4): it says "no skill" in a form a reader can check at a glance, without needing to
    be told what a p-value of 0.31 does and does not mean.

    Returns ``nan`` when the benchmark's MAE is zero. A benchmark that is exactly right at
    every origin is not a scale to measure a model against, and both 0/0 and x/0 are
    answers the table should show as missing rather than as a skill score. Also ``nan`` on
    empty or NaN input. Raises ``ValueError`` if either forecast differs in length from
    ``y_true``.
    """
    numerator = mae(y_true, y_pred)
    denominator = mae(y_true, y_pred_benchmark)
    if denominator == 0.0:
        return float("nan")
    return numerator / denominator
