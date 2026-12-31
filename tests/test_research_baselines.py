"""Reproduce the ``docs/RESEARCH.md`` §6 baseline table from the pinned snapshot.

This is the test the whole project leans on. Every claim it will make is of the form
"better, or not better, than a trailing 4-week mean at 3.9-7.9% WAPE", and that bar came
out of a research pass whose code no longer exists. Until the bar is reproducible from
this repository's own loader it is a quoted number, not a measurement, and a model that
beat it would prove nothing.

What is asserted
----------------
All 48 cells of the published table — 6 chokepoints x 4 baselines x 2 horizons — within
the per-cell tolerance in ``tests/baseline_pins.json``, and the mean absolute deviation
across all of them within the tighter aggregate bound. Both tolerances are read from that
file with the reason for each recorded next to it, so widening one to make a failure go
away shows up in a diff.

The protocol was recovered, not documented
------------------------------------------
RESEARCH §6 records only "weekly means, data before 2023-10-01, forecast origins from early
2021", which does not pin the week anchor and does not pin "early". A sweep over three week
anchors and three origin starts found Sunday-start weeks with origins from 2021-02-01
reproduces the table to 0.054pp mean absolute error, against 0.28pp with six cells over
0.5pp for Monday-start weeks (D-022). The sweep is why :data:`chokepoint.calendar.
WEEK_STARTS_ON` is Sunday.

The baselines are computed here, locally and deliberately
---------------------------------------------------------
``src/chokepoint/baselines.py`` and ``metrics.py`` do not exist yet; they are S02's, and
S02 freezes their interface. Writing them here first would pre-empt that interface with
whatever shape this test happened to need. So the four baselines and WAPE are implemented
in this module in about twenty lines, and when S02 lands, this test becomes the thing that
checks S02's implementations agree with it. Two independent implementations of a 4-week
mean agreeing is worth more than one shared helper being imported twice.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from chokepoint import calendar as cal
from chokepoint import fetch
from chokepoint import portwatch as pw

PINS = json.loads((Path(__file__).parent / "baseline_pins.json").read_text(encoding="utf-8"))
SNAPSHOT_DATE = date.fromisoformat(PINS["snapshot"]["date"])
PROTOCOL = PINS["protocol"]
PUBLISHED = {
    portid: values
    for portid, values in PINS["published_table"].items()
    if not portid.startswith("_")
}

# The snapshot is third-party data and is never committed (D-008), so a clone without it
# skips rather than fails. `make check` fetches first, which is how CI gets past this.
_snapshot_missing = pytest.mark.skipif(
    fetch.snapshot_path(pw.SOURCE, snapshot_date=SNAPSHOT_DATE).is_file() is False,
    reason=(
        f"no {SNAPSHOT_DATE} snapshot of {pw.SOURCE}. Fetch it with "
        "`python -m chokepoint.portwatch --snapshot`."
    ),
)

pytestmark = _snapshot_missing


@pytest.fixture(scope="module")
def weekly() -> pd.DataFrame:
    daily = pw.load_daily(snapshot_date=SNAPSHOT_DATE)
    return cal.weekly_index(
        daily,
        value_columns=[PROTOCOL["target"]],
        how=PROTOCOL["aggregation"],
        week_starts_on=PROTOCOL["week_starts_on"],
    )


def _wape(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Weighted absolute percentage error, as a percentage.

    Sum of absolute errors over sum of actuals — not the mean of per-period percentage
    errors, which is MAPE and would blow up on Bering's zero days.
    """
    return 100.0 * float(np.abs(actual - forecast).sum() / np.abs(actual).sum())


def _baseline_errors(series: pd.Series, horizon: int) -> dict[str, tuple[list, list]]:
    """Walk the forecast origins, collecting (actual, forecast) for each baseline.

    No model is fitted, so there is nothing to refit; the point is the walk itself, which
    is the same expanding-origin walk S02's harness formalises.
    """
    collected: dict[str, tuple[list, list]] = {
        name: ([], []) for name in ("last", "mean4", "mean52", "snaive")
    }
    first_origin = pd.Timestamp(PROTOCOL["first_origin"])
    for index, origin in enumerate(series.index):
        if origin < first_origin:
            continue
        target_index = index + horizon
        if target_index >= len(series):
            break
        actual = series.iloc[target_index]

        forecasts: dict[str, float] = {"last": series.iloc[index]}
        if index >= 3:
            forecasts["mean4"] = series.iloc[index - 3 : index + 1].mean()
        if index >= 51:
            forecasts["mean52"] = series.iloc[index - 51 : index + 1].mean()
        if target_index >= 52:
            # Same week last year, relative to the *target* week, not the origin.
            forecasts["snaive"] = series.iloc[target_index - 52]

        for name, value in forecasts.items():
            collected[name][0].append(actual)
            collected[name][1].append(value)
    return collected


def _series(weekly: pd.DataFrame, portid: str) -> pd.Series:
    series = (
        weekly.loc[weekly["portid"] == portid]
        .set_index("week_start")[PROTOCOL["target"]]
        .astype("float64")
        .sort_index()
    )
    return series.loc[series.index < pd.Timestamp(PROTOCOL["train_cutoff"])]


@pytest.fixture(scope="module")
def reproduced(weekly: pd.DataFrame) -> dict:
    """The whole table, computed once: {portid: {model: {horizon: wape}}} plus origin counts."""
    table: dict = {}
    origins: dict[int, set[int]] = {horizon: set() for horizon in PROTOCOL["horizons"]}
    for portid in PUBLISHED:
        series = _series(weekly, portid)
        table[portid] = {}
        for horizon in PROTOCOL["horizons"]:
            collected = _baseline_errors(series, horizon)
            for name, (actual, forecast) in collected.items():
                table[portid].setdefault(name, {})[horizon] = _wape(
                    np.asarray(actual, dtype=float), np.asarray(forecast, dtype=float)
                )
                origins[horizon].add(len(actual))
    return {"table": table, "origins": origins}


def test_snapshot_is_the_one_the_table_was_pinned_against():
    """The hash is the whole point of the manifest: a number cites the data it scored."""
    frame = pw.load_daily(snapshot_date=SNAPSHOT_DATE)
    assert len(frame) == PINS["snapshot"]["rows"]
    assert fetch.frame_sha256(frame, sort_by=pw.SORT_KEY) == PINS["snapshot"]["sha256"], (
        "The snapshot no longer hashes to the pinned value. PortWatch restates history in "
        "method batches, so this is probably data and not a bug — investigate which rows "
        "moved, then add a new pin row. Do not edit the existing one (CLAUDE.md, Tests)."
    )


@pytest.mark.parametrize("portid", sorted(PUBLISHED))
@pytest.mark.parametrize("model", ["last", "mean4", "mean52", "snaive"])
@pytest.mark.parametrize("horizon", [2, 4])
def test_published_cell_reproduces(reproduced, portid, model, horizon):
    expected = PUBLISHED[portid][model][0 if horizon == 2 else 1]
    actual = reproduced["table"][portid][model][horizon]
    tolerance = PINS["tolerances"]["per_cell_pp"]
    assert actual == pytest.approx(expected, abs=tolerance), (
        f"{PUBLISHED[portid]['name']} {model} h={horizon}: "
        f"reproduced {actual:.2f}% against published {expected}% "
        f"(tolerance {tolerance}pp)"
    )


def test_mean_absolute_deviation_across_the_whole_table(reproduced):
    """The aggregate bound, which is the stronger of the two assertions."""
    deviations = [
        abs(
            reproduced["table"][portid][model][horizon]
            - PUBLISHED[portid][model][0 if horizon == 2 else 1]
        )
        for portid in PUBLISHED
        for model in ("last", "mean4", "mean52", "snaive")
        for horizon in (2, 4)
    ]
    assert len(deviations) == 48
    mean_absolute = float(np.mean(deviations))
    assert mean_absolute <= PINS["tolerances"]["mean_absolute_pp"], (
        f"mean absolute deviation {mean_absolute:.4f}pp across 48 cells exceeds "
        f"{PINS['tolerances']['mean_absolute_pp']}pp"
    )


@pytest.mark.parametrize("horizon", [2, 4])
def test_origin_count_is_the_pinned_denominator(reproduced, horizon):
    """D-016: the origin count is the denominator for every later significance test."""
    counts = reproduced["origins"][horizon]
    assert len(counts) == 1, f"baselines disagree on the number of origins: {counts}"
    assert counts.pop() == PINS["origin_counts"][f"horizon_{horizon}"]


def test_four_week_mean_beats_the_short_window_baselines(reproduced):
    """The 4-week mean beats last-value and seasonal-naive on every series.

    This is the part of CLAUDE.md's "beat the right baseline" rule that holds without
    qualification, and it is asserted rather than left in prose because the quiet way this
    project could fail is by scoring itself against the last-value naive.
    """
    for portid in PUBLISHED:
        for horizon in (2, 4):
            mean4 = reproduced["table"][portid]["mean4"][horizon]
            for model in ("last", "snaive"):
                assert mean4 <= reproduced["table"][portid][model][horizon], (
                    f"{PUBLISHED[portid]['name']} h={horizon}: the 4-week mean "
                    f"({mean4:.2f}%) lost to {model} "
                    f"({reproduced['table'][portid][model][horizon]:.2f}%)"
                )


@pytest.mark.parametrize("horizon", [2, 4])
def test_strongest_baseline_per_series_agrees_with_the_published_table(reproduced, horizon):
    """Which baseline wins, per series, must match the published table — including Panama.

    **Panama is the exception and it is pinned here on purpose** (D-023). On the published
    figures the 52-week mean beats the 4-week mean at Panama at both horizons, 4.8 against
    4.9 at h=2 and 4.9 against 5.6 at h=4, and the reproduction agrees. That is coherent
    with RESEARCH §6's own note that Panama weekly counts have almost no autocorrelation at
    4 weeks: with nothing to extrapolate, the better estimator of the level is the one
    averaged over more weeks, and a 4-week window is mostly averaging noise.

    It matters because Panama is co-primary (D-003, D-015) and because CLAUDE.md names the
    trailing 4-week mean as *the* bar. At Panama h=4 that bar is 0.7pp too lenient:
    clearing 5.6% by the pre-registered 10% relative margin lands at 5.04%, which is still
    beaten by a 52-week mean that this table already measured at 4.9%. A model could pass
    pre-registration at Panama and lose to an average.
    """
    models = ("last", "mean4", "mean52", "snaive")
    index = 0 if horizon == 2 else 1
    for portid in PUBLISHED:
        published_best = min(models, key=lambda m: PUBLISHED[portid][m][index])
        reproduced_best = min(models, key=lambda m: reproduced["table"][portid][m][horizon])
        assert reproduced_best == published_best, (
            f"{PUBLISHED[portid]['name']} h={horizon}: reproduction says "
            f"{reproduced_best} is strongest, the published table says {published_best}"
        )


@pytest.mark.parametrize("horizon", [2, 4])
def test_panama_is_the_series_where_the_designated_bar_is_not_the_strongest(
    reproduced, horizon
):
    """Pin the exception itself, so it cannot quietly stop being true (D-023).

    If Panama's 4-week mean ever becomes the strongest baseline, this test fails and the
    warning written into CLAUDE.md and PREREGISTRATION.md about scoring Panama against the
    52-week mean should be withdrawn. Until then it stands.
    """
    panama = reproduced["table"]["chokepoint2"]
    assert panama["mean52"][horizon] < panama["mean4"][horizon], (
        f"Panama h={horizon}: the 52-week mean ({panama['mean52'][horizon]:.2f}%) no "
        f"longer beats the 4-week mean ({panama['mean4'][horizon]:.2f}%)"
    )
    for portid in PUBLISHED:
        if portid == "chokepoint2":
            continue
        series = reproduced["table"][portid]
        assert series["mean4"][horizon] <= series["mean52"][horizon], (
            f"{PUBLISHED[portid]['name']} h={horizon} has joined Panama: the 52-week mean "
            "now beats the 4-week mean here too, so the bar needs restating for it as well."
        )


def test_the_bar_is_in_the_range_claude_md_quotes(reproduced):
    """START_HERE quotes 'a trailing 4-week mean gets 4-8% WAPE'. Check that claim."""
    values = [
        reproduced["table"][portid]["mean4"][horizon]
        for portid in PUBLISHED
        for horizon in (2, 4)
    ]
    assert 3.5 <= min(values) <= 4.5, f"best 4-week-mean WAPE is {min(values):.2f}%"
    assert max(values) <= 8.0, f"worst 4-week-mean WAPE is {max(values):.2f}%"
