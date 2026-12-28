"""market_cash labels (D-068): market_labels symbols vs cash, same barrier rule."""

import numpy as np
import pandas as pd

from qt.common.config import load
from qt.labels.barrier import benchmark_for, triple_barrier
from qt.labels.build import MARKET_NAME, asset_rows, params, sync_registry

S = load()
L = S.config.labels
CLOSE_AT = pd.Timedelta(hours=16, minutes=30)


def _bars(close, start="2026-01-01"):
    days = pd.bdate_range(start, periods=len(close)).date
    ready = [pd.Timestamp(d, tz="America/New_York") + CLOSE_AT for d in days]
    return pd.DataFrame({"date": days, "adj_close": close, "released_at": ready})


def _series(n=140, seed=3):
    return 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 0.01, n)))


def test_triple_barrier_params_keep_pre_market_keys():
    assert set(params(S)) == {"horizon", "benchmark", "crypto_majors", "crypto_alt_benchmark",
                              "sigma_span", "sigma_min_periods", "barrier_mult"}  # fmt: skip
    assert set(params(S, MARKET_NAME)) == {"horizon", "sigma_span", "sigma_min_periods",
                                           "barrier_mult", "market_labels"}  # fmt: skip


def test_market_labels_only_spy_and_btc():
    assert L.market_labels == {"equity": "SPY", "crypto": "BTC"}


def test_spy_vs_cash_hand_computed():
    # flat-ish warmup gives tiny sigma; then a jump up in the first forward day crosses the barrier
    h, span = L.horizon["equity"], L.sigma_min_periods
    steps = np.where(np.arange(span + h + 2) % 2 == 0, 0.01, -0.01)
    close = 100 * np.exp(np.concatenate([[0], np.cumsum(steps)]))
    i = span  # first row with sigma
    close[i + 1 :] = close[i] * 1.2  # +18% log jump on day i+1, then flat
    rows = asset_rows(_bars(close), None, "equity", False, S)
    r = np.diff(np.log(close), prepend=np.nan)
    sigma = pd.Series(r).ewm(span=L.sigma_span, min_periods=L.sigma_min_periods).std()[i]
    assert np.log(1.2) > L.barrier_mult["equity"] * sigma * np.sqrt(h)
    row = rows.iloc[0]
    assert row["label"] == 1 and row["sigma"] == sigma
    assert np.isclose(row["excess_ret"], np.log(1.2))  # vs cash: raw log return over the horizon
    assert np.isclose(row["meta_target"], np.log(1.2) / (sigma * np.sqrt(h)))


def test_btc_market_cash_equals_triple_barrier():
    assert benchmark_for("crypto", "BTC", L) is None  # triple_barrier BTC is already vs cash
    bars = _bars(_series())
    got = asset_rows(bars, None, "crypto", False, S)
    tb = triple_barrier(bars["adj_close"].to_numpy(), None, L.horizon["crypto"],
                        L.barrier_mult["crypto"], L.sigma_span, L.sigma_min_periods)  # fmt: skip
    want = tb.label[tb.known_idx >= 0].astype(int)
    assert np.array_equal(got["label"].to_numpy(), want)


def test_market_cash_no_lookahead():
    n = 140
    close = _series(n)
    bars = _bars(close)
    rows = asset_rows(bars, None, "equity", False, S)
    assert (rows["known_at"] > rows["decision_at"]).all()
    T = rows["decision_at"].iloc[10]
    want = rows[rows["decision_at"] == T].iloc[0]
    # truncate after the label's known_at: the label decided at T is unchanged
    cut = int((pd.to_datetime(bars["released_at"], utc=True) <= want["known_at"]).sum())
    again = asset_rows(bars.iloc[:cut].reset_index(drop=True), None, "equity", False, S)
    got = again[again["decision_at"] == T].iloc[0]
    assert (got[["label", "meta_target", "excess_ret", "sigma", "known_at"]]
            == want[["label", "meta_target", "excess_ret", "sigma", "known_at"]]).all()  # fmt: skip
    # data after known_at cannot matter either
    bars2 = bars.copy()
    bars2.loc[cut:, "adj_close"] *= 3
    later = asset_rows(bars2, None, "equity", False, S)
    assert later[later["decision_at"] == T].iloc[0]["label"] == want["label"]


def test_market_registry_is_separate(db_conn):
    sync_registry(db_conn, S)
    sync_registry(db_conn, S, MARKET_NAME)
    names = {r[0] for r in db_conn.execute("SELECT label_name FROM label_registry")}
    assert names == {"triple_barrier", MARKET_NAME}
