"""Labels job: decision-slot mapping, row building and registry pinning (component doc §4)."""

from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from qt.common.config import load
from qt.features.build import decision_time
from qt.labels.build import asset_rows, decision_slots, params, sync_registry

S = load()


def test_decision_slots_same_day_or_next():
    ready = pd.Series(
        pd.to_datetime(
            [
                "2026-11-24 21:30Z",  # 16:30 ET equity close -> 18:00 ET same day
                "2026-11-25 00:05Z",  # crypto UTC-day bar, 19:05 ET -> next day's 18:00 ET
                "2026-11-24 23:00Z",  # exactly 18:00 ET -> that slot
            ]
        )
    )
    got = decision_slots(ready, "18:00")
    assert list(got) == [decision_time(date(2026, 11, 24), "18:00"),
                         decision_time(date(2026, 11, 25), "18:00"),
                         decision_time(date(2026, 11, 24), "18:00")]  # fmt: skip


def test_asset_rows_no_lookahead_and_keys():
    n = 120
    rng = np.random.default_rng(1)
    days = pd.bdate_range("2026-01-01", periods=n).date
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    close_at = pd.Timedelta(hours=16, minutes=30)
    ready = [pd.Timestamp(d, tz="America/New_York") + close_at for d in days]
    bars = pd.DataFrame({"date": days, "adj_close": close, "released_at": ready})
    rows = asset_rows(bars, None, "etf", False, S)
    h = S.config.labels.horizon["etf"]
    # no row before sigma has its history, none whose horizon hasn't elapsed
    assert len(rows) == n - S.config.labels.sigma_min_periods - h
    assert (rows["known_at"] > rows["decision_at"]).all()
    assert rows["decision_at"].is_unique and set(rows["label"]) <= {-1, 0, 1}
    # changing a close after the last row's horizon leaves every written row unchanged
    bars2 = bars.copy()
    bars2.loc[n - 1, "adj_close"] *= 2
    rows2 = asset_rows(bars2, None, "etf", False, S)
    pd.testing.assert_frame_equal(rows.iloc[:-1].reset_index(drop=True),
                                  rows2.iloc[:-1].reset_index(drop=True))  # fmt: skip


def test_registry_pins_config(db_conn):
    sync_registry(db_conn, S)
    sync_registry(db_conn, S)  # same config: no-op
    n = db_conn.execute("SELECT count(*) FROM label_registry").fetchone()[0]
    assert n == 1
    lab = S.config.labels.model_copy(
        update={"barrier_mult": {**S.config.labels.barrier_mult, "equity": 2.0}}
    )
    changed = replace(S, config=S.config.model_copy(update={"labels": lab}))
    assert params(changed) != params(S)
    with pytest.raises(RuntimeError, match="bump"):
        sync_registry(db_conn, changed)
