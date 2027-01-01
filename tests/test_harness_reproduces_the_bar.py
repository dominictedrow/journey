"""The end-to-end check: the whole S02 stack reproduces the bar it will be judged against.

``tests/test_research_baselines.py`` reproduces the ``docs/RESEARCH.md`` §6 table by walking
the forecast origins by hand, with its own twenty-line baselines and its own WAPE. This file
reproduces the same 48 cells through the **production path** instead —
``backtest.run_backtest`` driving ``baselines.NAIVE_BASELINES``, scored by
``results.score_forecasts`` calling ``metrics.wape``.

Why both exist
--------------
They are not duplicates, they are a cross-check, and the project's central claim rests on
it. Every result this project will report is of the form "better, or not better, than a
trailing mean at 3.9-7.9% WAPE". If the harness that produces the model's number and the
reproduction that establishes the bar disagree by even a tenth of a point, the comparison is
between two different measurements and the headline means nothing.

So the bar is now reproduced three independent ways, and they agree:

1.  S01's hand-rolled origin walk in ``tests/test_research_baselines.py`` — 0.054pp mean
    absolute error across the 48 cells, 0.200pp worst.
2.  ``tests/test_baselines.py``, which asserts ``baselines.py`` agrees with that walk
    forecast-by-forecast rather than only in aggregate.
3.  This file, through the harness, the result schema and the metric module.

A failure here is not a tolerance to widen (``CLAUDE.md``, Tests). It means one of three
things, in rough order of likelihood: PortWatch restated history, in which case investigate
which rows moved and add a **new** pin row; the harness and the hand walk have drifted
apart, in which case the harness is wrong until proven otherwise, because the hand walk is
what the published table was recovered with; or a baseline's arithmetic changed.

The protocol is pinned, not re-derived
--------------------------------------
``docs/RESEARCH.md`` §6 records only "weekly means, data before 2023-10-01, forecast origins
from early 2021", which pins neither the week anchor nor "early". S01 swept three anchors
against three origin starts and recovered Sunday-start weeks from 2021-02-01 (D-022). That
recovery lives in ``tests/baseline_pins.json`` and is read from there, including both
tolerances and the reason each one is the number it is. Do not re-derive it here.

``min_train`` is 52 rather than :data:`chokepoint.backtest.MIN_TRAIN_WEEKS` because the
published protocol starts its origins in February 2021, earlier than a 156-week minimum
train would allow on series beginning in 2019. That is a property of the table being
reproduced, not a relaxation of the project's own evaluation, which uses 156 (RESEARCH §8.7).
52 is the longest window any of the four baselines needs, so none of them is silently
truncated.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from chokepoint import backtest as bt
from chokepoint import baselines as bl
from chokepoint import calendar as cal
from chokepoint import fetch
from chokepoint import portwatch as pw
from chokepoint import results as rs

PINS = json.loads((Path(__file__).parent / "baseline_pins.json").read_text(encoding="utf-8"))
SNAPSHOT_DATE = date.fromisoformat(PINS["snapshot"]["date"])
PROTOCOL = PINS["protocol"]
PUBLISHED = {
    portid: values
    for portid, values in PINS["published_table"].items()
    if not portid.startswith("_")
}
MODELS = ("last", "mean4", "mean52", "snaive")

#: The published protocol's origins begin before a 156-week train is available. See the
#: module docstring: this is the table's property, not a loosening of the project's own
#: evaluation. 52 is the longest window any of these four baselines needs.
PROTOCOL_MIN_TRAIN = 52

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        fetch.snapshot_path(pw.SOURCE, snapshot_date=SNAPSHOT_DATE).is_file() is False,
        reason=(
            f"no {SNAPSHOT_DATE} snapshot of {pw.SOURCE}. Fetch it with "
            "`python -m chokepoint.portwatch --snapshot`."
        ),
    ),
]


@pytest.fixture(scope="module")
def weekly() -> pd.DataFrame:
    """The weekly panel the published table was computed on, truncated as §6 truncates it."""
    daily = pw.load_daily(snapshot_date=SNAPSHOT_DATE)
    frame = cal.weekly_index(
        daily,
        value_columns=[PROTOCOL["target"]],
        how=PROTOCOL["aggregation"],
        week_starts_on=PROTOCOL["week_starts_on"],
    )
    return frame.loc[frame["week_start"] < pd.Timestamp(PROTOCOL["train_cutoff"])]


@pytest.fixture(scope="module")
def forecasts(weekly: pd.DataFrame) -> pd.DataFrame:
    """Every baseline forecast for the published protocol, through the real harness."""
    return bt.run_backtest(
        weekly,
        list(bl.NAIVE_BASELINES),
        target=PROTOCOL["target"],
        chokepoints=sorted(PUBLISHED),
        horizons=PROTOCOL["horizons"],
        min_train=PROTOCOL_MIN_TRAIN,
        first_origin=PROTOCOL["first_origin"],
        snapshot_date=PINS["snapshot"]["date"],
        source=pw.SOURCE,
    )


@pytest.fixture(scope="module")
def wape_table(forecasts: pd.DataFrame) -> pd.Series:
    """WAPE per (chokepoint, model, horizon), scored by the production aggregation.

    ``headline_only=False`` because the published table includes Hormuz across its whole
    span. The D-007 exclusion applies to this project's own headline results, not to a
    reproduction of someone else's table, and conflating the two would make the Hormuz cells
    unreproducible for a reason that has nothing to do with the code.
    """
    scored = rs.score_forecasts(forecasts, metric_names=("wape",), headline_only=False)
    return scored.set_index(["chokepoint", "model", "horizon"])["metric_value"]


def _published(portid: str, model: str, horizon: int) -> float:
    return PUBLISHED[portid][model][0 if horizon == 2 else 1]


# --------------------------------------------------------------------------------------
# The reproduction
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("portid", sorted(PUBLISHED))
@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("horizon", [2, 4])
def test_published_cell_reproduces_through_the_harness(wape_table, portid, model, horizon):
    expected = _published(portid, model, horizon)
    actual = float(wape_table.loc[(portid, model, horizon)])
    tolerance = PINS["tolerances"]["per_cell_pp"]
    assert actual == pytest.approx(expected, abs=tolerance), (
        f"{PUBLISHED[portid]['name']} {model} h={horizon}: the harness reproduced "
        f"{actual:.2f}% against a published {expected}% (tolerance {tolerance}pp). This is "
        "not a tolerance to widen — see this module's docstring."
    )


def test_mean_absolute_deviation_across_the_whole_table(wape_table):
    """The aggregate bound, and the stronger of the two assertions.

    A change that shifted every cell by a tenth of a point would pass the per-cell bound
    and fail this one, which is the failure mode a pipeline bug actually has.
    """
    deviations = [
        abs(float(wape_table.loc[(portid, model, horizon)]) - _published(portid, model, horizon))
        for portid in PUBLISHED
        for model in MODELS
        for horizon in (2, 4)
    ]
    assert len(deviations) == 48
    mean_absolute = float(np.mean(deviations))
    assert mean_absolute <= PINS["tolerances"]["mean_absolute_pp"], (
        f"mean absolute deviation {mean_absolute:.4f}pp across 48 cells exceeds "
        f"{PINS['tolerances']['mean_absolute_pp']}pp"
    )


@pytest.mark.parametrize("horizon", [2, 4])
def test_the_harness_and_the_hand_walk_agree_with_each_other(wape_table, weekly, horizon):
    """The cross-check proper: two implementations, not two comparisons to a third thing.

    Both paths could sit inside the published table's 0.3pp per-cell tolerance while
    differing from *each other* by nearly twice it, because that tolerance exists to absorb
    a table quoted to one decimal place and small PortWatch restatements. Since every claim
    this project makes is a difference between two numbers the production path produces, the
    two paths agreeing matters more than either one agreeing with the table — so this is
    asserted at 1e-6pp, not at the published tolerance. They compute the same arithmetic on
    the same origins and there is no reason for them to differ at all.
    """
    from test_research_baselines import PROTOCOL as REF_PROTOCOL
    from test_research_baselines import _baseline_errors, _wape

    assert REF_PROTOCOL == PROTOCOL, (
        "the two reproductions no longer share a protocol, so their agreement would be "
        "meaningless"
    )

    for portid in sorted(PUBLISHED):
        series = (
            weekly.loc[weekly["portid"] == portid]
            .set_index("week_start")[PROTOCOL["target"]]
            .astype("float64")
            .sort_index()
        )
        collected = _baseline_errors(series, horizon)
        for model in MODELS:
            actual, forecast = collected[model]
            by_hand = _wape(
                np.asarray(actual, dtype=float), np.asarray(forecast, dtype=float)
            )
            by_harness = float(wape_table.loc[(portid, model, horizon)])
            assert by_harness == pytest.approx(by_hand, abs=1e-6), (
                f"{PUBLISHED[portid]['name']} {model} h={horizon}: the harness says "
                f"{by_harness:.6f}% and the hand walk says {by_hand:.6f}%. These must be "
                "the same number; the project compares models against this bar."
            )


@pytest.mark.parametrize("horizon", [2, 4])
def test_the_origin_count_is_the_pinned_denominator(forecasts, horizon):
    """D-016: the denominator travels with the number, and it is pinned.

    A silent change here would move every p-value in S05 while leaving the WAPE figures
    looking entirely plausible.
    """
    counts = (
        forecasts.loc[forecasts["horizon"] == horizon]
        .groupby(["chokepoint", "model"])
        .size()
        .unique()
    )
    assert len(counts) == 1, f"the series disagree on the number of origins: {sorted(counts)}"
    assert int(counts[0]) == PINS["origin_counts"][f"horizon_{horizon}"]


def test_the_scored_table_reports_its_own_denominator(wape_table, forecasts):
    """Every metric row carries ``n_origins``; a metric without its n is not reportable."""
    scored = rs.score_forecasts(forecasts, metric_names=("wape",), headline_only=False)
    assert scored["n_origins"].gt(0).all()
    for horizon in (2, 4):
        block = scored.loc[scored["horizon"] == horizon]
        assert set(block["n_origins"]) == {PINS["origin_counts"][f"horizon_{horizon}"]}


# --------------------------------------------------------------------------------------
# D-023, measured through the production path rather than quoted
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("horizon", [2, 4])
def test_panama_really_is_the_series_where_the_52_week_mean_wins(wape_table, horizon):
    """The §6 fact behind D-023, re-measured by the code that scores the models.

    On the pre-2023-10 window the 52-week mean really is Panama's strongest baseline. D-040
    withdrew it as Panama's *bar*: on the scored window, which contains the drought, the
    4-week mean is strongest, and the rule is "strongest on the window being scored". The
    measured fact stays pinned here. The bar itself is pinned in ``tests/test_backtest.py``.
    """
    panama = rs.PANAMA
    mean52 = float(wape_table.loc[(panama, "mean52", horizon)])
    mean4 = float(wape_table.loc[(panama, "mean4", horizon)])
    assert mean52 < mean4, (
        f"Panama h={horizon}: the 52-week mean ({mean52:.2f}%) no longer beats the 4-week "
        f"mean ({mean4:.2f}%). D-023 and the benchmark table need withdrawing."
    )
    # D-040: the bar is the rule's (mean4), not this window's winner.
    assert rs.benchmark_for(panama, horizon) == "mean4"


@pytest.mark.parametrize("horizon", [2, 4])
def test_the_benchmark_table_names_the_strongest_baseline_everywhere(wape_table, horizon):
    """What ``results.benchmark_for`` claims, checked against what the harness measured.

    Panama is exempt: on this pre-drought window its strongest baseline is mean52, which
    D-040 deliberately does not make its bar (see the test above).
    """
    for portid in PUBLISHED:
        if portid == rs.PANAMA:
            continue
        measured = {
            model: float(wape_table.loc[(portid, model, horizon)]) for model in MODELS
        }
        strongest = min(measured, key=lambda model: measured[model])
        assert rs.benchmark_for(portid, horizon) == strongest, (
            f"{PUBLISHED[portid]['name']} h={horizon}: the harness measures {strongest} as "
            f"strongest ({measured[strongest]:.2f}%), but results.benchmark_for says "
            f"{rs.benchmark_for(portid, horizon)}. The project would be scoring against a "
            "bar that is not the strongest naive baseline (D-023)."
        )


def test_the_benchmarks_rel_mae_is_exactly_one(forecasts):
    """A sanity check on the aggregation's benchmark wiring, free with RelMAE.

    If ``score_forecasts`` ever mismatched folds between a model and its benchmark, every
    RelMAE would be subtly wrong and nothing else would show it. The benchmark compared
    against itself must be exactly 1.0.
    """
    scored = rs.score_forecasts(forecasts, metric_names=("rel_mae",), headline_only=False)
    for _, row in scored.iterrows():
        if row["model"] == row["benchmark"]:
            assert row["metric_value"] == 1.0, (
                f"{row['chokepoint']} h={row['horizon']}: the benchmark's RelMAE against "
                f"itself is {row['metric_value']}, not 1.0 — folds are misaligned"
            )


# --------------------------------------------------------------------------------------
# The regime split and MASE, on the real snapshot over its full span
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def full_span() -> pd.DataFrame:
    """The whole weekly panel, untruncated. The regimes all start after 2023."""
    daily = pw.load_daily(snapshot_date=SNAPSHOT_DATE)
    return cal.weekly_index(
        daily,
        value_columns=[PROTOCOL["target"]],
        how=PROTOCOL["aggregation"],
        week_starts_on=PROTOCOL["week_starts_on"],
    )


@pytest.fixture(scope="module")
def scored_by_regime(full_span: pd.DataFrame) -> pd.DataFrame:
    """The project's own evaluation, not the §6 reproduction: 156-week train, every regime.

    This is the first place `backtest.train_tails`, `regimes.regime_frame` and
    `results.score_forecasts` run against each other rather than in isolation, which is why
    it exists as a fixture rather than inside one test.
    """
    from chokepoint import regimes as rg

    chokepoints = sorted(PUBLISHED)
    forecasts = bt.run_backtest(
        full_span,
        list(bl.NAIVE_BASELINES),
        target=PROTOCOL["target"],
        chokepoints=chokepoints,
        horizons=(2, 4),
        min_train=bt.MIN_TRAIN_WEEKS,
        snapshot_date=PINS["snapshot"]["date"],
        source=pw.SOURCE,
    )
    return rs.score_forecasts(
        forecasts,
        train_tails=bt.train_tails(
            full_span, target=PROTOCOL["target"], chokepoints=chokepoints, horizons=(2, 4)
        ),
        regimes=rg.regime_frame(full_span),
        headline_only=True,
    )


def test_the_regimes_partition_the_origins_exactly(scored_by_regime):
    """Every scored origin lands in exactly one regime, and they sum back to ``all``.

    The aggregation builds the ``all`` rows and the per-regime rows from two copies of the
    same frame, so a labelling bug would show up as a partition that does not add up — a
    double-counted origin or a lost one — long before it showed up as a wrong WAPE.
    """
    block = scored_by_regime.loc[scored_by_regime["metric_name"] == "wape"]
    for (chokepoint, horizon, model), rows in block.groupby(
        ["chokepoint", "horizon", "model"]
    ):
        total = int(rows.loc[rows["regime"] == "all", "n_origins"].iloc[0])
        parts = int(rows.loc[rows["regime"] != "all", "n_origins"].sum())
        assert parts == total, (
            f"{chokepoint} {model} h={horizon}: the regimes hold {parts} origins but the "
            f"pooled row claims {total}. An origin has been double-counted or dropped."
        )


def test_mase_is_populated_once_train_tails_are_supplied(scored_by_regime):
    """``score_forecasts`` returns NaN MASE without ``train_tails``, which is the default.

    That default is a trap worth a test: a caller who forgets the argument gets a full
    column of NaN rather than an error, and a NaN column in a results table reads as
    "metric not applicable" rather than "you forgot an argument".
    """
    mase_rows = scored_by_regime.loc[
        (scored_by_regime["metric_name"] == "mase") & (scored_by_regime["regime"] == "all")
    ]
    assert not mase_rows.empty
    assert mase_rows["metric_value"].notna().all()
    assert (mase_rows["metric_value"] > 0).all()


def test_the_trailing_mean_beats_a_lag_one_naive_in_sample_on_most_series(scored_by_regime):
    """A MASE sanity check with teeth: the numbers must be in a believable range.

    MASE below 1 means the forecast beat an in-sample lag-1 naive. The 4-week mean should
    manage that on these series, and a 52-week mean should not — it is averaging over a
    year of level changes. If both came back near 1.00, or either came back near zero, the
    denominator is being computed from the wrong series.
    """
    rows = scored_by_regime.loc[
        (scored_by_regime["metric_name"] == "mase") & (scored_by_regime["regime"] == "all")
    ].set_index(["chokepoint", "model", "horizon"])["metric_value"]
    better = sum(
        float(rows.loc[(portid, "mean4", 4)]) < float(rows.loc[(portid, "mean52", 4)])
        for portid in PUBLISHED
    )
    assert better == len(PUBLISHED), (
        "the 52-week mean scored better than the 4-week mean on MASE somewhere; check the "
        "denominator is the training tail and not the scored weeks"
    )


def test_the_hormuz_exclusion_removes_exactly_the_post_cutoff_weeks(full_span):
    """D-007, measured: the rows exist, and headline scoring is what drops them."""
    forecasts = bt.run_backtest(
        full_span,
        [bl.NAIVE_BASELINES[0]],
        target=PROTOCOL["target"],
        chokepoints=["chokepoint6"],
        horizons=(2,),
        min_train=bt.MIN_TRAIN_WEEKS,
    )
    kept = rs.headline_rows(forecasts)
    dropped = len(forecasts) - len(kept)
    assert dropped > 0, "the snapshot reaches past 2026-03-01, so some weeks must be dropped"
    assert (kept["target_week"] < rs.HORMUZ_HEADLINE_CUTOFF).all()
    assert (
        forecasts.loc[forecasts["target_week"] >= rs.HORMUZ_HEADLINE_CUTOFF].shape[0]
        == dropped
    )


def test_every_regime_cell_carries_a_denominator_small_enough_to_distrust(scored_by_regime):
    """Some regime windows are very short, and the table must say so rather than imply power.

    ``cape_decline_2026`` is a handful of weeks. A WAPE computed on it is a number, but it
    is not evidence, and D-016 exists so that a reader sees the ``n`` next to it. This
    asserts the ``n`` is always there and always truthful, not that it is large.
    """
    assert scored_by_regime["n_origins"].gt(0).all()
    small = scored_by_regime.loc[scored_by_regime["n_origins"] < 30, "regime"].unique()
    assert len(small) > 0, (
        "no short regime windows found, which is unexpected — check the labelling ran at all"
    )


def test_provenance_cites_the_snapshot_the_numbers_came_from(forecasts):
    """A number in the README must be traceable to the data that produced it."""
    assert set(forecasts["snapshot_date"]) == {PINS["snapshot"]["date"]}
    assert set(forecasts["manifest_hash"]) == {PINS["snapshot"]["sha256"]}, (
        "the forecasts do not cite the pinned snapshot hash; the provenance block would "
        "point at data other than the data that was scored"
    )
