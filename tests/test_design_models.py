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


def test_oracle_state_feature_is_concurrent():
    weeks = _weeks(20)
    y = pd.Series(np.arange(20.0), index=weeks)
    X = _frame([(w, LEVEL, float(i), w + pd.Timedelta(days=10)) for i, w in enumerate(weeks)])
    design = dz.design_matrix(y, 2, X=X, oracle=True)
    assert design.train.loc[weeks[10], LEVEL] == 10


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


def test_exog_only_with_no_covariates_is_the_training_mean():
    weekly, _ = _panel()
    y = weekly.set_index("week_start")["n_total"]
    for model in covariate_pool(names=["sarimax_exog", "gbm_exog"]):
        design = dz.design_matrix(y, 2)
        assert model.forecast(y, 2) == pytest.approx(design.target.mean())


def test_pool_refuses_unknown_names():
    with pytest.raises(KeyError):
        covariate_pool(names=["gbm"])
