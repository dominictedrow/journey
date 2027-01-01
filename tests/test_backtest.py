"""The leakage guard, written before the harness it guards.

This file exists first on purpose (``docs/PLAN.md`` S02). The premise of the project is
that exogenous data are used **as they were known at the forecast origin**, and the only
thing standing between that premise and a quietly broken one is a harness that refuses to
hand a model a number it could not have had. A harness that cannot fail these tests is not
a harness, so the tests are written before there is anything to pass them.

Three distinct failures are covered, because they fail differently
-----------------------------------------------------------------
1.  **Covariate vintage leakage** (D-006), the one RESEARCH §8.7 says will actually bite:
    a feature keyed by its reference period rather than its publication date. A monthly
    index covering September is not known in September. The harness checks
    ``available_at`` against the origin on every fold and raises rather than warning,
    because a warning in a 250-origin loop is a line of scrollback.
2.  **Target leakage**: training ``y`` that extends past the origin. Cheap to check,
    catastrophic to miss, and it is the one a refactor introduces by accident.
3.  **Model reuse across origins**: the plan calls refitting at every origin "the silent
    failure to hunt for". The harness makes it structurally impossible by giving models a
    single stateless ``forecast`` call, and these tests pin that it really is called once
    per origin.

The announced-policy case is tested as hard as the leakage case. A draft restriction
announced on 1 March for 1 May is *known* on 1 March, and a guard so blunt that it drops
it would destroy the only channel where exogenous-only forecasting has a plausible edge
(D-003, D-015). ``features_as_known`` must keep a future **reference period** whose
**availability date** is in the past, and there is a test that it does.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from chokepoint import backtest as bt
from chokepoint import calendar as cal
from chokepoint import fetch
from chokepoint import portwatch as pw
from chokepoint import results as rs

PINS = json.loads((Path(__file__).parent / "baseline_pins.json").read_text(encoding="utf-8"))
FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_panel.csv"


# --------------------------------------------------------------------------------------
# Fixtures and test doubles
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def weekly() -> pd.DataFrame:
    """The offline weekly panel: 3 chokepoints, 2019-2022, no network, no licensed data."""
    daily = pd.read_csv(FIXTURE, parse_dates=["date"])
    return cal.weekly_index(daily, value_columns=["n_total"], how="mean")


@pytest.fixture
def weeks(weekly: pd.DataFrame) -> pd.DatetimeIndex:
    series = weekly.loc[weekly["portid"] == "chokepoint1"]
    return pd.DatetimeIndex(series["week_start"].sort_values().unique())


class Recorder:
    """A model that answers with a constant and remembers everything it was handed.

    It is the instrument for every assertion about what the harness passes in. The
    constant answer keeps the arithmetic out of the way; the ledger is the point.
    """

    def __init__(self, name: str = "recorder", answer: float = 0.0) -> None:
        self.name = name
        self.answer = answer
        self.calls: list[dict] = []

    def forecast(
        self,
        y: pd.Series,
        horizon: int,
        *,
        X: pd.DataFrame | None = None,
        X_future: pd.DataFrame | None = None,
    ) -> float:
        self.calls.append(
            {
                "y": y.copy(),
                "horizon": horizon,
                "X": None if X is None else X.copy(),
                "X_future": None if X_future is None else X_future.copy(),
            }
        )
        return self.answer


class LastValue:
    """A minimal real forecaster, so fold geometry can be checked on known arithmetic."""

    name = "last"

    def forecast(self, y, horizon, *, X=None, X_future=None):
        return float(y.iloc[-1])


def _features(rows: list[tuple[str, str, float, str]]) -> pd.DataFrame:
    """Build a feature frame from (week_start, feature, value, available_at) tuples."""
    frame = pd.DataFrame(rows, columns=list(bt.FEATURE_COLUMNS))
    frame["week_start"] = pd.to_datetime(frame["week_start"])
    frame["available_at"] = pd.to_datetime(frame["available_at"])
    frame["value"] = frame["value"].astype("float64")
    return frame


# --------------------------------------------------------------------------------------
# 1. The leakage guard itself
# --------------------------------------------------------------------------------------


def test_assert_no_leakage_raises_when_a_feature_postdates_the_origin():
    """The single assertion this whole file is built around (D-006)."""
    cutoff = pd.Timestamp("2022-03-06")
    leaky = _features(
        [
            ("2022-02-27", "gatun_level", 24.1, "2022-03-01"),
            ("2022-03-06", "gatun_level", 23.8, "2022-03-20"),  # published after the origin
        ]
    )
    with pytest.raises(bt.LeakageError) as excinfo:
        bt.assert_no_leakage(leaky, cutoff)
    message = str(excinfo.value)
    assert "gatun_level" in message
    assert "2022-03-20" in message, "the guard must name the offending availability date"


def test_assert_no_leakage_passes_a_clean_frame():
    cutoff = pd.Timestamp("2022-03-06")
    clean = _features(
        [
            ("2022-02-27", "gatun_level", 24.1, "2022-03-01"),
            ("2022-03-06", "gatun_level", 23.8, "2022-03-06"),
        ]
    )
    bt.assert_no_leakage(clean, cutoff)  # must not raise


def test_a_missing_availability_date_is_leakage_not_a_free_pass():
    """An unknown publication date cannot be assumed to be in the past (cf. ``fetch.as_of``)."""
    cutoff = pd.Timestamp("2022-03-06")
    holed = _features([("2022-02-27", "enso_oni", 0.4, "2022-03-01")])
    holed.loc[0, "available_at"] = pd.NaT
    with pytest.raises(bt.LeakageError):
        bt.assert_no_leakage(holed, cutoff)


def test_the_guard_rejects_a_frame_that_is_missing_the_availability_column():
    """A feature frame with no ``available_at`` is not checkable, so it is not accepted."""
    cutoff = pd.Timestamp("2022-03-06")
    unkeyed = _features([("2022-02-27", "enso_oni", 0.4, "2022-03-01")]).drop(
        columns=["available_at"]
    )
    with pytest.raises(KeyError, match="available_at"):
        bt.assert_no_leakage(unkeyed, cutoff)


# --------------------------------------------------------------------------------------
# 2. The announced-policy case, which the guard must NOT destroy
# --------------------------------------------------------------------------------------


def test_an_announced_future_restriction_survives_the_guard():
    """The ACP channel: reference period in the future, availability date in the past.

    This is the asymmetry the project rests on (D-003, D-015). A guard that filtered on
    the reference period would drop exactly the covariate that carries lead time, and the
    project would be left testing whether weather predicts shipping, which RESEARCH §8.7
    expects to be a null for a different and less interesting reason.
    """
    cutoff = pd.Timestamp("2022-03-06")
    announced = _features(
        [
            ("2022-05-01", "acp_max_draft_ft", 44.0, "2022-03-01"),  # announced 2 months early
            ("2022-05-08", "acp_max_draft_ft", 44.0, "2022-03-01"),
        ]
    )
    bt.assert_no_leakage(announced, cutoff)
    known = bt.features_as_known(announced, cutoff)
    assert len(known) == 2, "an announced future restriction must survive as-known filtering"


def test_features_as_known_cuts_on_availability_not_reference_period():
    cutoff = pd.Timestamp("2022-03-06")
    mixed = _features(
        [
            ("2022-01-02", "cpi_monthly", 7.5, "2022-02-10"),  # old period, published in time
            ("2022-02-06", "cpi_monthly", 7.9, "2022-03-10"),  # old period, published too late
            ("2022-05-01", "acp_max_draft_ft", 44.0, "2022-03-01"),  # future period, announced
        ]
    )
    known = bt.features_as_known(mixed, cutoff)
    assert set(zip(known["feature"], known["week_start"].dt.date, strict=True)) == {
        ("cpi_monthly", date(2022, 1, 2)),
        ("acp_max_draft_ft", date(2022, 5, 1)),
    }


# --------------------------------------------------------------------------------------
# 3. The harness enforces the guard on every fold, not just when asked
# --------------------------------------------------------------------------------------


def test_run_backtest_refuses_a_feature_that_is_never_available(weekly: pd.DataFrame):
    """The signature of a covariate keyed on its reference period instead of its vintage.

    A value describing June 2022 but stamped as published in 2026 is unavailable at every
    forecast origin in the run, so the column reaches no model and the run quietly becomes
    an exogenous-free one that still calls itself exogenous. Silently dropping it is worse
    than failing, because the results table looks identical either way. This is the
    pre-flight check that makes the mistake loud (D-006).
    """
    leaky = _features(
        [
            ("2022-06-05", "gatun_level", 23.8, "2026-01-01"),  # published years later
        ]
    )
    with pytest.raises(bt.LeakageError, match="gatun_level"):
        bt.run_backtest(
            weekly,
            [Recorder()],
            chokepoints=["chokepoint1"],
            horizons=[2],
            features=leaky,
        )


def test_run_backtest_runs_clean_when_features_are_properly_dated(weekly: pd.DataFrame):
    clean = _features(
        [
            (str(week.date()), "gatun_level", 24.0, str(week.date()))
            for week in pd.DatetimeIndex(weekly["week_start"].unique())
        ]
    )
    forecasts = bt.run_backtest(
        weekly,
        [Recorder()],
        chokepoints=["chokepoint1"],
        horizons=[2],
        features=clean,
    )
    assert len(forecasts) > 0


def test_the_model_never_receives_a_covariate_it_could_not_have_had(weekly: pd.DataFrame):
    """Check the ledger, not the exception: what actually reached the model.

    ``assert_no_leakage`` could be correct and the harness still hand the model a
    different, unchecked frame. The recorder closes that gap.
    """
    every_week = pd.DatetimeIndex(weekly["week_start"].unique())
    # Each week's value is published one week after the week it describes: a realistic lag.
    lagged = _features(
        [
            (str(week.date()), "cpi_monthly", 1.0, str((week + pd.Timedelta(days=7)).date()))
            for week in every_week
        ]
    )
    recorder = Recorder()
    bt.run_backtest(
        weekly,
        [recorder],
        chokepoints=["chokepoint1"],
        horizons=[2],
        features=lagged,
    )
    assert recorder.calls, "the recorder was never called, so this test proved nothing"
    for call in recorder.calls:
        cutoff = call["y"].index[-1]
        for frame in (call["X"], call["X_future"]):
            if frame is None or frame.empty:
                continue
            assert frame["available_at"].max() <= cutoff, (
                "the harness handed the model a covariate published after the origin"
            )


# --------------------------------------------------------------------------------------
# 4. Target leakage
# --------------------------------------------------------------------------------------


def test_training_target_never_extends_past_the_origin(weekly: pd.DataFrame):
    recorder = Recorder()
    forecasts = bt.run_backtest(
        weekly, [recorder], chokepoints=["chokepoint1"], horizons=[2, 4]
    )
    assert len(recorder.calls) == len(forecasts)
    for call, (_, row) in zip(recorder.calls, forecasts.iterrows(), strict=True):
        assert call["y"].index[-1] == row["cutoff"], "y must end exactly at the origin"
        assert call["y"].index.max() < row["target_week"], "y must not reach the scored week"
        assert call["y"].index.is_monotonic_increasing
        assert not call["y"].isna().any(), "a NaN in y hides a gap the model will fill wrong"


def test_the_scored_week_is_the_origin_plus_the_horizon(weekly: pd.DataFrame):
    forecasts = bt.run_backtest(
        weekly, [LastValue()], chokepoints=["chokepoint1"], horizons=[2, 4]
    )
    offset = (forecasts["target_week"] - forecasts["cutoff"]).dt.days
    assert (offset == forecasts["horizon"] * 7).all()


def test_gap_defaults_to_the_weeks_the_horizon_skips(weekly: pd.DataFrame):
    """``gap`` is the overlap channel RESEARCH §8.7 names; it is h-1, and it is recorded."""
    forecasts = bt.run_backtest(
        weekly, [LastValue()], chokepoints=["chokepoint1"], horizons=[2, 4]
    )
    assert (forecasts["gap"] == forecasts["horizon"] - 1).all()


# --------------------------------------------------------------------------------------
# 5. Refit at every origin
# --------------------------------------------------------------------------------------


def test_every_origin_gets_its_own_call(weekly: pd.DataFrame, weeks: pd.DatetimeIndex):
    """Reusing a fitted model across origins is the silent failure (``docs/PLAN.md`` S02)."""
    folds = bt.rolling_origins(weeks, horizon=2)
    recorder = Recorder()
    bt.run_backtest(weekly, [recorder], chokepoints=["chokepoint1"], horizons=[2])
    assert len(recorder.calls) == len(folds)
    cutoffs = [call["y"].index[-1] for call in recorder.calls]
    assert cutoffs == [fold.cutoff for fold in folds]
    assert len(set(cutoffs)) == len(cutoffs), "the same origin was scored twice"


def test_the_training_window_grows_by_exactly_one_week_per_origin(weekly: pd.DataFrame):
    recorder = Recorder()
    bt.run_backtest(weekly, [recorder], chokepoints=["chokepoint1"], horizons=[2])
    lengths = [len(call["y"]) for call in recorder.calls]
    assert lengths == list(range(lengths[0], lengths[0] + len(lengths)))


def test_forecasters_are_stateless_by_construction():
    """The interface has one method and no ``fit``, so there is no state to leak."""
    assert not hasattr(bt.Forecaster, "fit")
    assert hasattr(bt.Forecaster, "forecast")


# --------------------------------------------------------------------------------------
# 6. Fold geometry
# --------------------------------------------------------------------------------------


def test_minimum_train_is_156_weeks(weeks: pd.DatetimeIndex):
    """104 weeks is the identification floor; 156 clears SARIMAX with margin (RESEARCH §8.7)."""
    assert bt.MIN_TRAIN_WEEKS == 156
    folds = bt.rolling_origins(weeks, horizon=2)
    assert folds[0].n_train == 156
    assert folds[0].train_start == weeks[0]
    assert folds[0].cutoff == weeks[155]


def test_no_fold_scores_a_week_outside_the_series(weeks: pd.DatetimeIndex):
    for horizon in (2, 4):
        folds = bt.rolling_origins(weeks, horizon=horizon)
        assert folds[-1].target_week == weeks[-1]
        for fold in folds:
            assert fold.target_week in set(weeks)


def test_a_longer_horizon_yields_fewer_origins(weeks: pd.DatetimeIndex):
    assert len(bt.rolling_origins(weeks, horizon=2)) - 2 == len(
        bt.rolling_origins(weeks, horizon=4)
    )


def test_sliding_window_keeps_the_train_length_fixed(weeks: pd.DatetimeIndex):
    """The one-line robustness variant RESEARCH §8.7 asks for."""
    folds = bt.rolling_origins(weeks, horizon=2, window_type="sliding")
    assert {fold.n_train for fold in folds} == {bt.MIN_TRAIN_WEEKS}
    assert folds[0].train_start == weeks[0]
    assert folds[-1].train_start > folds[0].train_start


def test_expanding_window_keeps_the_train_start_fixed(weeks: pd.DatetimeIndex):
    folds = bt.rolling_origins(weeks, horizon=2)
    assert {fold.train_start for fold in folds} == {weeks[0]}


def test_rolling_origins_rejects_a_gappy_calendar():
    """A missing week silently shifts every horizon by one; it must not be guessed at."""
    gappy = pd.DatetimeIndex(["2022-01-02", "2022-01-09", "2022-01-23"])
    with pytest.raises(ValueError, match="consecutive|gap"):
        bt.rolling_origins(gappy, horizon=1, min_train=2)


def test_rolling_origins_refuses_a_series_too_short_to_train_on(weeks: pd.DatetimeIndex):
    with pytest.raises(ValueError, match="156|too short"):
        bt.rolling_origins(weeks[:100], horizon=2)


def test_first_origin_can_be_pinned_for_the_published_protocol(weeks: pd.DatetimeIndex):
    """The §6 reproduction needs origins from 2021-02-01, which is earlier than 156 weeks."""
    folds = bt.rolling_origins(
        weeks, horizon=2, min_train=4, first_origin=pd.Timestamp("2021-02-07")
    )
    assert folds[0].cutoff == pd.Timestamp("2021-02-07")


# --------------------------------------------------------------------------------------
# 7. The oracle must be asked for, never stumbled into
# --------------------------------------------------------------------------------------


def test_the_oracle_is_opt_in_and_labelled(weekly: pd.DataFrame):
    """Perfect-foresight covariates are a pre-registered exhibit, not a default.

    The oracle cannot be detected from a feature frame — a realised future value and a
    genuinely announced one look identical once both carry an availability date in the
    past. So it is a **mode**, and the two things that make it safe are that it must be
    asked for and that it renames the model. An oracle row that reached a results table
    under the model's ordinary name would be read as skill (PREREGISTRATION, Falsification
    exhibits).
    """
    every_week = pd.DatetimeIndex(weekly["week_start"].unique())
    # Published a month after the week it describes: ordinary lag, never known ahead.
    lagged = _features(
        [
            (str(week.date()), "enso_oni", 0.4, str((week + pd.Timedelta(days=28)).date()))
            for week in every_week
        ]
    )

    honest = Recorder()
    rows = bt.run_backtest(
        weekly, [honest], chokepoints=["chokepoint1"], horizons=[2], features=lagged
    )
    assert (rows["model"] == "recorder").all()
    for call in honest.calls:
        cutoff = call["y"].index[-1]
        future = call["X_future"]
        if future is not None and not future.empty:
            assert future["available_at"].max() <= cutoff, (
                "without the oracle flag the harness must never reach past the origin"
            )

    seer = Recorder()
    oracle = bt.run_backtest(
        weekly,
        [seer],
        chokepoints=["chokepoint1"],
        horizons=[2],
        features=lagged,
        allow_future_covariates=True,
    )
    assert (oracle["model"] == "recorder:oracle").all(), (
        "an oracle run must be labelled in the results, or it will be read as a real one"
    )
    reached_forward = [
        call
        for call in seer.calls
        if call["X_future"] is not None
        and not call["X_future"].empty
        and call["X_future"]["available_at"].max() > call["y"].index[-1]
    ]
    assert reached_forward, "the oracle flag did nothing; the exhibit would be vacuous"


# --------------------------------------------------------------------------------------
# 8. The results rows
# --------------------------------------------------------------------------------------


def test_forecast_rows_match_the_frozen_schema(weekly: pd.DataFrame):
    forecasts = bt.run_backtest(
        weekly, [LastValue()], chokepoints=["chokepoint1", "chokepoint2"], horizons=[2, 4]
    )
    assert list(forecasts.columns) == list(rs.FORECAST_COLUMNS)
    rs.validate_forecasts(forecasts)


def test_every_row_carries_provenance(weekly: pd.DataFrame):
    """A number with no provenance block is a claim, not a result (CLAUDE.md, Results)."""
    forecasts = bt.run_backtest(
        weekly, [LastValue()], chokepoints=["chokepoint1"], horizons=[2]
    )
    for column in ("git_sha", "pkg_versions", "config_hash", "run_id"):
        assert forecasts[column].notna().all()
        assert (forecasts[column].astype(str).str.len() > 0).all()
    assert forecasts["run_id"].nunique() == 1


def test_the_run_id_and_config_hash_are_deterministic(weekly: pd.DataFrame):
    """Two identical runs must be comparable; a timestamped run_id would hide a drift."""
    kwargs = {"chokepoints": ["chokepoint1"], "horizons": [2]}
    first = bt.run_backtest(weekly, [LastValue()], **kwargs)
    second = bt.run_backtest(weekly, [LastValue()], **kwargs)
    assert first["config_hash"].iloc[0] == second["config_hash"].iloc[0]
    assert first["run_id"].iloc[0] == second["run_id"].iloc[0]
    # ``fit_seconds`` is wall-clock and is the one column that legitimately differs
    # between two identical runs. Everything else must be identical to the bit.
    pd.testing.assert_frame_equal(
        first.drop(columns=["fit_seconds"]), second.drop(columns=["fit_seconds"])
    )


def test_changing_the_horizon_changes_the_config_hash(weekly: pd.DataFrame):
    two = bt.run_backtest(weekly, [LastValue()], chokepoints=["chokepoint1"], horizons=[2])
    four = bt.run_backtest(weekly, [LastValue()], chokepoints=["chokepoint1"], horizons=[4])
    assert two["config_hash"].iloc[0] != four["config_hash"].iloc[0]


def test_results_are_written_and_read_back_unchanged(weekly: pd.DataFrame, tmp_path: Path):
    forecasts = bt.run_backtest(
        weekly, [LastValue()], chokepoints=["chokepoint1"], horizons=[2]
    )
    path = rs.write_forecasts(forecasts, root=tmp_path)
    assert path.suffix == ".parquet"
    pd.testing.assert_frame_equal(rs.read_forecasts(path), forecasts)


# --------------------------------------------------------------------------------------
# 9. The benchmark is the strongest naive baseline per series and horizon (D-023)
# --------------------------------------------------------------------------------------


def test_panama_is_benchmarked_on_the_4_week_mean_since_d040():
    """Dom's D-040 decision, enforced in code rather than in prose.

    It replaces D-023's 52-week-mean exception. That exception was right on the §6 window
    and inverted on the scored one. The §6 fact itself is still pinned in
    test_research_baselines.py.
    """
    assert rs.benchmark_for("chokepoint2", 2) == "mean4"
    assert rs.benchmark_for("chokepoint2", 4) == "mean4"
    assert rs.BENCHMARK == {}


@pytest.mark.parametrize(
    "portid", ["chokepoint1", "chokepoint4", "chokepoint5", "chokepoint6", "chokepoint7"]
)
@pytest.mark.parametrize("horizon", [2, 4])
def test_every_other_headline_series_is_benchmarked_on_the_4_week_mean(portid, horizon):
    assert rs.benchmark_for(portid, horizon) == "mean4"


def test_the_benchmark_departs_from_the_published_table_only_where_d040_says():
    """Derive the strongest baseline from the published numbers rather than trusting the mapping.

    Before D-040 the bar *was* the published table's strongest baseline. D-040 evaluates the
    rule on the scored window instead, and the two disagree at exactly one series: Panama,
    where the pre-drought table favours the 52-week mean and the scored window does not.
    Any other disagreement is a typo in ``BENCHMARK`` or a restated pin, and fails here.
    """
    published = {
        portid: values
        for portid, values in PINS["published_table"].items()
        if not portid.startswith("_")
    }
    departures = set()
    for portid, values in published.items():
        for index, horizon in enumerate((2, 4)):
            naive = {name: values[name][index] for name in ("last", "mean4", "mean52", "snaive")}
            strongest = min(naive, key=lambda name: naive[name])
            if rs.benchmark_for(portid, horizon) != strongest:
                departures.add((portid, horizon, strongest))
    assert departures == {("chokepoint2", 2, "mean52"), ("chokepoint2", 4, "mean52")}


def test_hormuz_headline_exclusion_is_a_scoring_decision_the_harness_applies():
    """D-007: the rows are real, the headline scoring drops them after 2026-03-01."""
    assert rs.HORMUZ_HEADLINE_CUTOFF == pd.Timestamp("2026-03-01")
    scored = pd.DataFrame(
        {
            "chokepoint": ["chokepoint6", "chokepoint6", "chokepoint1"],
            "target_week": pd.to_datetime(["2026-02-01", "2026-04-05", "2026-04-05"]),
        }
    )
    kept = rs.headline_rows(scored)
    assert len(kept) == 2
    assert not (
        (kept["chokepoint"] == "chokepoint6")
        & (kept["target_week"] >= rs.HORMUZ_HEADLINE_CUTOFF)
    ).any()


# --------------------------------------------------------------------------------------
# 10. The harness reproduces the §6 bar — the cross-check against S01's implementation
# --------------------------------------------------------------------------------------

_snapshot_missing = pytest.mark.skipif(
    fetch.snapshot_path(
        pw.SOURCE, snapshot_date=date.fromisoformat(PINS["snapshot"]["date"])
    ).is_file()
    is False,
    reason="no pinned PortWatch snapshot; run `python -m chokepoint.portwatch --snapshot`",
)


@_snapshot_missing
@pytest.mark.slow
@pytest.mark.parametrize("horizon", [2, 4])
def test_the_harness_reproduces_the_pinned_origin_count(horizon: int):
    """The denominator for every test in S05, recovered through the harness this time.

    ``tests/test_research_baselines.py`` walks the origins by hand and gets 136 and 134.
    The harness must agree, or one of the two walks is off by a week and every p-value in
    S05 inherits the error.
    """
    protocol = PINS["protocol"]
    daily = pw.load_daily(snapshot_date=date.fromisoformat(PINS["snapshot"]["date"]))
    weekly = cal.weekly_index(
        daily,
        value_columns=[protocol["target"]],
        how=protocol["aggregation"],
        week_starts_on=protocol["week_starts_on"],
    )
    weekly = weekly.loc[weekly["week_start"] < pd.Timestamp(protocol["train_cutoff"])]
    series = pd.DatetimeIndex(
        weekly.loc[weekly["portid"] == "chokepoint1", "week_start"].sort_values().unique()
    )
    folds = bt.rolling_origins(
        series,
        horizon=horizon,
        min_train=52,
        first_origin=pd.Timestamp(protocol["first_origin"]),
    )
    assert len(folds) == PINS["origin_counts"][f"horizon_{horizon}"]


def test_wape_on_a_known_case_is_the_same_number_the_reproduction_test_computes():
    """Guard the one metric the §6 bar is quoted in, independently of Builder B's module.

    WAPE is sum of absolute errors over sum of actuals, as a percentage. It is *not* the
    mean of per-period percentage errors; that is MAPE, and it blows up on the zero days
    that exist in these series.
    """
    from chokepoint import metrics

    actual = np.array([10.0, 20.0, 30.0])
    forecast = np.array([11.0, 18.0, 33.0])
    assert metrics.wape(actual, forecast) == pytest.approx(100.0 * 6.0 / 60.0)
