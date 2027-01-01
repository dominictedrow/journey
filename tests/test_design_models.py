"""The D-037 design matrix and the four S05 covariate models. Synthetic, fast."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from chokepoint import backtest as bt
from chokepoint.models import covariate_pool
from chokepoint.models import design as dz

WEEK = pd.Timedelta(days=7)
SLOTS = "acp_advisories.panama.booking_slots_total_lead2w"
SLOTS4 = "acp_advisories.panama.booking_slots_total_lead4w"
LEVEL = "gatun.gatun_lake.level_ft"


def _weeks(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2019-01-06", periods=n, freq="7D")


def _frame(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["week_start", "feature", "value", "available_at"])


def test_state_feature_is_an_as_of_join_on_publication_date():
    weeks = _weeks(20)
    y = pd.Series(np.arange(20.0), index=weeks)
    # Each week's level is published 10 days after the week starts.
    X = _frame([(w, LEVEL, float(i), w + pd.Timedelta(days=10)) for i, w in enumerate(weeks)])
    design = dz.design_matrix(y, 2, X=X)
    # Row i reads the latest value published by w_i - 14 days. Value j is out at w_j + 10,
    # so 7j + 10 <= 7i - 14 gives j = i - 4, not the i - 2 a week_start join would give.
    for i in range(5, 20):
        assert design.train.loc[weeks[i], LEVEL] == pytest.approx(i - 4)
    # The forecast row (origin + 2) reads what was published by the origin: index 19-2 = 17.
    assert design.predict.iloc[-1][LEVEL] == pytest.approx(17)


def test_oracle_adds_the_concurrent_state_value_beside_the_as_of_one():
    """D-041: the oracle adds the realised value. It does not replace the as-of value."""
    weeks = _weeks(20)
    y = pd.Series(np.arange(20.0), index=weeks)
    X = _frame([(w, LEVEL, float(i), w + pd.Timedelta(days=10)) for i, w in enumerate(weeks)])
    design = dz.design_matrix(y, 2, X=X, oracle=True)
    assert design.train.loc[weeks[10], LEVEL + dz.REALISED_SUFFIX] == 10
    assert design.train.loc[weeks[10], LEVEL] == 6  # the as-of value the real run sees


@pytest.mark.parametrize("horizon", [2, 4])
def test_the_oracle_design_nests_the_real_design(horizon):
    """Every real column is in the oracle design with identical values, so the oracle can
    only add information (D-041). At h=4 it also adds the too-short lead2w announcement."""
    weeks = _weeks(40)
    y = pd.Series(np.arange(40.0), index=weeks)
    origin = weeks[29]
    rows = [(w, LEVEL, float(i), w + pd.Timedelta(days=10)) for i, w in enumerate(weeks)]
    rows += [(w, SLOTS, 100.0 + i, w - 2 * WEEK) for i, w in enumerate(weeks)]
    rows += [(w, SLOTS4, 200.0 + i, w - 4 * WEEK) for i, w in enumerate(weeks)]
    frame = _frame(rows)
    target = origin + horizon * WEEK
    known = bt.features_as_known(frame, origin)
    X = known.loc[known["week_start"] <= origin]
    real_future = known.loc[(known["week_start"] > origin) & (known["week_start"] <= target)]
    late = pd.to_datetime(frame["available_at"]) > origin
    oracle_future = frame.loc[
        ((frame["week_start"] > origin) | late) & (frame["week_start"] <= target)
    ]
    y_train = y.loc[:origin]

    real = dz.design_matrix(y_train, horizon, X=X, X_future=real_future)
    perfect = dz.design_matrix(y_train, horizon, X=X, X_future=oracle_future, oracle=True)

    assert set(real.columns) <= set(perfect.columns)
    real_cols = list(real.columns)
    pd.testing.assert_frame_equal(perfect.train[real_cols], real.train)
    pd.testing.assert_frame_equal(perfect.predict[real_cols], real.predict)
    added = set(perfect.columns) - set(real.columns)
    expected = {LEVEL + dz.REALISED_SUFFIX} | ({SLOTS} if horizon == 4 else set())
    assert added == expected
    # The training tail is complete: the newest weeks, published after the origin, are
    # realised in the oracle (audit a2).
    assert perfect.train[LEVEL + dz.REALISED_SUFFIX].iloc[-2:].notna().all()


def test_lead_feature_usable_only_when_lead_covers_horizon():
    assert dz.usable_at(SLOTS, 2) and not dz.usable_at(SLOTS, 4)
    assert dz.usable_at(SLOTS4, 4) and dz.usable_at(SLOTS, 4, oracle=True)
    assert dz.usable_at(LEVEL, 4)
    weeks = _weeks(30)
    y = pd.Series(1.0, index=weeks)
    X = _frame([(w, SLOTS, 1.0, w - 2 * WEEK) for w in weeks])
    assert SLOTS not in dz.design_matrix(y, 4, X=X).columns
    assert SLOTS in dz.design_matrix(y, 2, X=X).columns


def test_nothing_announced_stays_missing_and_presence_encodes_it():
    weeks = _weeks(30)
    y = pd.Series(30.0, index=weeks)
    X = _frame([(w, SLOTS, 24.0, w - 2 * WEEK) for w in weeks[20:]])
    design = dz.design_matrix(y, 2, X=X)
    assert design.train[SLOTS].isna().sum() == 18  # rows 2..19
    encoded = dz.with_presence(design)
    assert encoded.train[SLOTS].isna().sum() == 0
    assert encoded.train[SLOTS + "__present"].sum() == 10
    assert set(encoded.train.loc[encoded.train[SLOTS + "__present"] == 0, SLOTS]) == {0.0}


def test_lag_columns_read_the_row_origin_only():
    weeks = _weeks(80)
    y = pd.Series(np.arange(80.0), index=weeks)
    design = dz.design_matrix(y, 4, lags=True)
    first = design.train.index[0]
    assert first == weeks[4 + 51]
    row = design.train.loc[weeks[60]]
    assert row["_y_last"] == 56 and row["_y_mean4"] == pytest.approx(54.5)
    assert design.predict.iloc[-1]["_y_last"] == 79


def _panel(n=200, seed=0):
    rng = np.random.default_rng(seed)
    weeks = _weeks(n)
    slots = np.where((np.arange(n) % 60) > 40, 20.0, np.nan)  # sparse "restriction" episodes
    y = 30.0 - np.nan_to_num(36 - slots, nan=0.0) * 0.5 + rng.normal(0, 0.5, n)
    weekly = pd.DataFrame({"portid": "chokepoint2", "week_start": weeks, "n_total": y})
    rows = [(w, SLOTS, s, w - 2 * WEEK) for w, s in zip(weeks, slots) if not np.isnan(s)]
    rows += [(w, SLOTS4, s, w - 4 * WEEK) for w, s in zip(weeks, slots) if not np.isnan(s)]
    rows += [(w, LEVEL, rng.normal(80, 1), w + pd.Timedelta(days=3)) for w in weeks]
    return weekly, _frame(rows)


@pytest.mark.parametrize("name", ["sarimax_exog", "gbm_exog", "gbm_lags", "sarimax_lags"])
def test_models_use_the_announced_channel_through_the_real_harness(name):
    weekly, features = _panel()
    kwargs = {"chokepoints": ["chokepoint2"], "horizons": [2, 4], "min_train": 100, "step": 5}
    if name == "sarimax_lags":
        kwargs["step"] = 20
    model = covariate_pool(names=[name])
    with_x = bt.run_backtest(weekly, model, features=features, **kwargs)
    without = bt.run_backtest(weekly, covariate_pool(names=[name]), **kwargs)
    err = lambda f: (f["y_true"] - f["y_pred"]).abs().sum()
    # Exogenous-only models have nothing else to go on. The plus-lags variants already read
    # the episodes from the target's own lags, so they are only required to gain.
    bar = 0.6 if name.endswith("_exog") else 1.0
    assert err(with_x) < bar * err(without)


class _Recorder:
    """Records what the harness hands a model, and forecasts zero."""

    name = "recorder"

    def __init__(self):
        self.calls = []

    def forecast(self, y, horizon, *, X=None, X_future=None):
        self.calls.append((y.index[-1], horizon, X, X_future))
        return 0.0


def test_the_oracle_harness_hands_over_past_weeks_published_after_the_origin():
    """Audit a2: the oracle sees every row up to the target week, the real run only what
    was published by the origin, and the two hand-offs never overlap."""
    weekly, features = _panel(n=120)
    for oracle_mode in (False, True):
        recorder = _Recorder()
        bt.run_backtest(weekly, [recorder], features=features, chokepoints=["chokepoint2"],
                        horizons=[4], min_train=100, step=10,
                        allow_future_covariates=oracle_mode)
        for origin, horizon, X, X_future in recorder.calls:
            target = origin + horizon * WEEK
            handed = pd.concat([X, X_future])
            assert not handed.duplicated(["feature", "week_start"]).any()
            expected = features.loc[features["week_start"] <= target]
            if not oracle_mode:
                expected = expected.loc[pd.to_datetime(expected["available_at"]) <= origin]
            assert len(handed) == len(expected)
            # The Gatun level for the origin week is out three days later: oracle only.
            has_origin_level = (
                (handed["feature"] == LEVEL) & (handed["week_start"] == origin)
            ).any()
            assert has_origin_level == oracle_mode


def test_exog_only_with_no_covariates_is_the_training_mean():
    weekly, _ = _panel()
    y = weekly.set_index("week_start")["n_total"]
    for model in covariate_pool(names=["sarimax_exog", "gbm_exog"]):
        design = dz.design_matrix(y, 2)
        assert model.forecast(y, 2) == pytest.approx(design.target.mean())


def test_pool_refuses_unknown_names():
    with pytest.raises(KeyError):
        covariate_pool(names=["gbm"])


MONTHLY = "cds_seasonal.panama_watershed.precip_mm_lead3m"


def _monthly_rows(weeks: pd.DatetimeIndex) -> pd.DataFrame:
    # A lead-3 forecast for each Sunday's month: issued on the 5th, two months before it.
    rows = []
    for w in weeks:
        month = w.to_period("M").to_timestamp()
        issue = month - pd.DateOffset(months=2) + pd.Timedelta(days=4)
        rows.append((w, MONTHLY, float(month.month), issue))
    return _frame(rows)


@pytest.mark.parametrize("horizon", [2, 4])
def test_monthly_lead_reads_its_own_week_masked_by_publication(horizon):
    """D-043 (audit a1): a ``_leadNm`` row is the forecast for week s's month. It is kept
    only if published by s - h, never replaced by a later issue's different lead."""
    weeks = _weeks(60)
    y = pd.Series(np.arange(60.0), index=weeks)
    X = _monthly_rows(weeks)
    design = dz.design_matrix(y, horizon, X=X)
    col = design.train[MONTHLY]
    published = X.set_index("week_start")["available_at"]
    for week, value in col.items():
        if published[week] <= week - horizon * WEEK:
            assert value == week.month
        else:
            assert np.isnan(value)
    assert col.notna().sum() > 0


def test_the_oracle_nests_a_monthly_lead_and_adds_the_unmasked_row():
    weeks = _weeks(60)
    y = pd.Series(np.arange(60.0), index=weeks)
    X = _monthly_rows(weeks)
    # Make one week's issue late, so the mask bites and the oracle has something to add.
    late = weeks[40]
    X.loc[X["week_start"] == late, "available_at"] = late
    real = dz.design_matrix(y, 2, X=X)
    perfect = dz.design_matrix(y, 2, X=X, oracle=True)
    pd.testing.assert_frame_equal(perfect.train[list(real.columns)], real.train)
    assert np.isnan(real.train.loc[late, MONTHLY])
    assert perfect.train.loc[late, MONTHLY + dz.REALISED_SUFFIX] == late.month


def test_a_monthly_lead_is_not_a_state_or_weekly_lead_feature():
    assert dz.lead_months(MONTHLY) == 3 and dz.lead_weeks(MONTHLY) is None
    assert dz.lead_months(SLOTS) is None and dz.lead_months(LEVEL) is None
    assert dz.lead_months("economic.us.brent_usd_lead0m") == 0
