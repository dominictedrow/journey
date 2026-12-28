"""InputBuilder: pure transforms on hand-built frames, plus one real-DB build (skips w/o DB)."""

from __future__ import annotations

from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from qt.common import config
from qt.db.conn import connect
from qt.rules import inputs
from qt.rules.types import CANDIDATE_COLUMNS, Book, EngineState


def test_pivot_wide_dedups_and_sorts():
    long = pd.DataFrame({"date": pd.to_datetime(["2024-01-03", "2024-01-02", "2024-01-02"]),
                         "asset_id": [1, 1, 1], "value": [3.0, 1.0, 2.0]})  # fmt: skip
    w = inputs.pivot_wide(long)
    assert list(w[1]) == [2.0, 3.0]  # last duplicate wins, rows sorted by date


def test_key_dates_crypto_bar_keys_to_next_et_day():
    ra = pd.Series(pd.to_datetime(["2024-06-11 20:00", "2024-06-11 00:00", "2024-12-10 21:30"],
                                  utc=True))  # fmt: skip
    k = inputs.key_dates(ra, "18:00")
    # equity bar (16:00 ET) keys to its own day; crypto released 00:00Z = 20:00 ET the day before
    assert list(k.dt.strftime("%Y-%m-%d")) == ["2024-06-11", "2024-06-11", "2024-12-10"]


def test_no_lookahead_cut_released():
    t = datetime.fromisoformat("2024-06-10T22:00:00+00:00")
    df = pd.DataFrame({"x": [1, 2], "released_at": pd.to_datetime(
        ["2024-06-10 20:00:00", "2024-06-10 22:00:01"], utc=True)})  # fmt: skip
    assert list(inputs.cut_released(df, t)["x"]) == [1]


def test_trailing_mean_needs_full_window():
    dv = pd.DataFrame({1: [10.0, 20.0, np.nan, 40.0, 50.0]})
    adv = inputs.trailing_mean(dv, 2)
    assert np.isnan(adv[1].iloc[0]) and adv[1].iloc[1] == 15.0
    assert np.isnan(adv[1].iloc[2]) and np.isnan(adv[1].iloc[3]) and adv[1].iloc[4] == 45.0


def test_count_fcf_positive():
    cfo = {date(2024, m, 28): v for m, v in zip((3, 6, 9, 12), (10.0, 5.0, 8.0, 2.0), strict=True)}
    capex = {date(2024, 3, 28): 4.0, date(2024, 6, 28): 6.0, date(2024, 9, 28): 1.0,
             date(2024, 12, 28): 1.0}  # fmt: skip
    assert inputs.count_fcf_positive(cfo, capex, 4) == 3.0  # Q2 is -1
    assert inputs.count_fcf_positive(cfo, capex, 2) == 2.0  # only the last two
    assert np.isnan(inputs.count_fcf_positive(cfo, {}, 4))


def test_first_session_of_week_holiday_monday():
    # Mon 2024-01-15 (MLK) is a holiday: Tuesday opens the week
    s = [date(2024, 1, d) for d in (10, 11, 12, 16, 17, 18, 19, 22)]
    assert inputs.first_sessions_of_week(s) == {date(2024, 1, 10), date(2024, 1, 16),
                                                date(2024, 1, 22)}  # fmt: skip


def test_fill_rows_mapping():
    bars = pd.DataFrame({
        "asset_id": [1, 1, 2, 2], "asset_class": ["equity", "equity", "crypto", "crypto"],
        "date": pd.to_datetime(["2024-06-07", "2024-06-10", "2024-06-08", "2024-06-09"]),
        "open": [1.0, 2.0, 3.0, 4.0], "vwap": [1.5, 2.5, 3.5, 4.5]})  # fmt: skip
    nxt = lambda s: date(2024, 6, 10) if s == date(2024, 6, 7) else date(2024, 6, 11)  # noqa: E731
    f = inputs.fill_rows(bars, [date(2024, 6, 7)], nxt)
    assert f.loc[(date(2024, 6, 7), 1), "vwap"] == 2.5  # next session (Monday), not Friday
    assert f.loc[(date(2024, 6, 7), 2), "open"] == 3.0  # crypto: UTC day after T's ET date
    assert list(f.columns) == ["vwap", "open", "asset_class"]


@pytest.fixture(scope="module")
def real_conn(settings):
    try:
        c = connect(settings, "primary", autocommit=True)
    except Exception:
        pytest.skip("primary DB not reachable: run `docker compose up -d`")
    with c:
        if not c.execute(
            "SELECT 1 FROM features WHERE feature_name = 'comp_value' LIMIT 1"
        ).fetchone():
            pytest.skip("primary DB has no feature history")
        yield c


def test_real_build_2024_session(real_conn, settings, capsys):
    cfg = config.load(profile="dev").config
    sess = date(2024, 6, 12)
    b = inputs.InputBuilder(real_conn, cfg, sess, sess)
    scores = pd.DataFrame({"s": 0.1, "c": 0.6}, index=pd.Index([], name="asset_id"))
    inp = b.build(sess, Book(cash=1e4), EngineState(), frozenset(), scores)
    c = inp.candidates
    required = [k for k, (_, req, _) in CANDIDATE_COLUMNS.items() if req]
    cov = c[[k for k in CANDIDATE_COLUMNS if k in c.columns]].notna().mean().round(3)
    print("COVERAGE", len(c), cov.to_dict())
    assert set(required) <= set(c.columns)
    for k in ("price", "atr", "sigma_63d", "history_days", "adv_usd", "ticker", "asset_class"):
        assert c[k].notna().mean() > 0.9, k
    assert len(inp.returns) >= 63 and inp.asof.tzinfo is not None
    assert inp.regime.quadrant in {"goldilocks", "reflation", "stagflation", "deflation"}
    f = b.fills([sess])
    assert {"vwap", "open", "asset_class"} <= set(f.columns) and len(f) > 400


def test_pivot_wide_last_is_by_input_order_after_stable_sort():
    long = pd.DataFrame({"date": pd.to_datetime(["2024-01-02", "2024-01-02", "2024-01-01"]),
                         "asset_id": [1, 1, 1], "value": [1.0, 2.0, 0.0]})  # fmt: skip
    assert list(inputs.pivot_wide(long)[1]) == [0.0, 2.0]  # order-independent of date shuffling


def test_fill_rows_excludes_unknown_asset_classes():
    bars = pd.DataFrame({
        "asset_id": [1, 2], "asset_class": ["equity", "index"],
        "date": pd.to_datetime(["2024-06-10", "2024-06-10"]),
        "open": [1.0, 2.0], "vwap": [1.5, 2.5]})  # fmt: skip
    f = inputs.fill_rows(bars, [date(2024, 6, 7)], lambda s: date(2024, 6, 10))
    assert list(f.index.get_level_values("asset_id")) == [1]


def test_real_build_never_reads_the_holdout(real_conn):
    cfg = config.load(profile="dev").config
    hs = cfg.validation.holdout.start
    last = date(hs.year, hs.month, hs.day) - pd.Timedelta(days=3)
    b = inputs.InputBuilder(real_conn, cfg, last, last)
    assert (b.bars["ts"] < pd.Timestamp(hs, tz="UTC")).all()
    for f in b.feat.values():
        assert f.empty or f.index.max() < pd.Timestamp(hs)
    assert b.px.index.max() < pd.Timestamp(hs) + pd.Timedelta(days=1)


def test_px_ffill_stops_after_max_staleness():
    # the limit math used in _derive: a bar is carried at most ceil(N * 7 / 5) calendar days
    n = 5
    lim = -(-n * 7 // 5)
    days = pd.date_range("2024-01-01", periods=30)
    px = pd.Series([1.0] + [np.nan] * 29, index=days).ffill(limit=lim)
    assert px.notna().sum() == lim + 1 and np.isnan(px.iloc[lim + 1])


def _synthetic_input_builder(
    cfg,
    session: date,
    *,
    n_equities: int,
    n_equities_with_features: int,
    n_crypto_with_features: int = 0,
) -> inputs.InputBuilder:
    b = inputs.InputBuilder.__new__(inputs.InputBuilder)
    b.cfg = cfg
    b.rc = cfg.rules
    b.run_et = cfg.features.build.run_et
    b.cal = inputs.TradingCalendar(cfg.calendar)
    b._conn = None
    b._lo = session
    b._start = session
    b._end = session
    b._live = True
    b._cap = None
    b._news_loaded = True
    b._news_shock = pd.DataFrame(dtype=float)
    b._news_shock_pct = pd.DataFrame(dtype=float)
    b._votes_loaded = True
    b._votes = inputs.summarize_votes(pd.DataFrame())
    b.sessions = [session]
    b._first_week = {session}

    eq_ids = list(range(1, n_equities + 1))
    cr_ids = [10_001, 10_002, 10_003]
    all_ids = eq_ids + cr_ids
    b.assets = pd.DataFrame(
        {
            "ticker": [f"EQ{i}" for i in eq_ids] + ["BTC/USD", "ETH/USD", "SOL/USD"],
            "asset_class": ["equity"] * n_equities + ["crypto"] * 3,
            "gics_sector": ["Information Technology"] * n_equities + [None] * 3,
            "tradable": [True] * len(all_ids),
        },
        index=pd.Index(all_ids, name="asset_id"),
    )

    snap = pd.Timestamp("2026-01-01", tz="UTC")
    b._mem = pd.DataFrame(
        [
            {"snapshot_at": snap, "ticker": f"EQ{i}", "source": "w", "asset_id": i,
             "released_at": snap}
            for i in eq_ids
        ]
    )
    b._mem_rel = [snap] if eq_ids else []
    b._mem_cache = {}
    b._fund = {}

    d = pd.Timestamp(session)
    covered_ids = eq_ids[:n_equities_with_features] + cr_ids[:n_crypto_with_features]
    b.feat = {}
    for fname in inputs.FEATURE_NAMES:
        if covered_ids:
            b.feat[fname] = pd.DataFrame(
                [[0.02] * len(covered_ids)],
                index=pd.DatetimeIndex([d]),
                columns=pd.Index(covered_ids, name="asset_id"),
            )
        else:
            b.feat[fname] = pd.DataFrame(dtype=float)

    b.reg = {
        "quad_goldilocks": pd.Series([1.0], index=pd.DatetimeIndex([d])),
        "quad_reflation": pd.Series([0.0], index=pd.DatetimeIndex([d])),
        "quad_stagflation": pd.Series([0.0], index=pd.DatetimeIndex([d])),
        "quad_deflation": pd.Series([0.0], index=pd.DatetimeIndex([d])),
        "hmm_p_stress": pd.Series([0.1], index=pd.DatetimeIndex([d])),
        "stress_score": pd.Series([0.0], index=pd.DatetimeIndex([d])),
    }
    b.px = pd.DataFrame(
        [[100.0] * len(all_ids)], index=pd.DatetimeIndex([d]), columns=pd.Index(all_ids)
    )
    b.adv = pd.DataFrame(
        [[1e8] * len(all_ids)], index=pd.DatetimeIndex([d]), columns=pd.Index(all_ids)
    )
    b.rets = pd.DataFrame(
        [[0.001] * len(all_ids)], index=pd.DatetimeIndex([d]), columns=pd.Index(all_ids)
    )
    b.high_n = pd.DataFrame(
        [[False] * len(all_ids)], index=pd.DatetimeIndex([d]), columns=pd.Index(all_ids)
    )
    b.sessions_idx = pd.DatetimeIndex([d])
    return b


def test_input_builder_marks_features_stale_when_500_equity_universe_missing_rows(settings):
    cfg = settings.config
    sess = date(2026, 12, 21)
    empty_scores = pd.DataFrame(index=pd.Index([], name="asset_id"))

    # 1. 2026-12-21 scenario: 500 tradable equities, 0 raw feature rows -> stale=("features",).
    b_zero = _synthetic_input_builder(cfg, sess, n_equities=500, n_equities_with_features=0)
    inp_zero = b_zero.build(sess, Book(cash=1e5), EngineState(), frozenset(), empty_scores)
    assert inp_zero.stale_feeds == ("features",)

    # 2. 2026-12-15 scenario: 500 tradable equities, 3 crypto rows & 0 equity rows -> stale.
    b_crypto_only = _synthetic_input_builder(
        cfg, sess, n_equities=500, n_equities_with_features=0, n_crypto_with_features=3
    )
    inp_crypto_only = b_crypto_only.build(
        sess, Book(cash=1e5), EngineState(), frozenset(), empty_scores
    )
    assert inp_crypto_only.stale_feeds == ("features",)

    # 3. Healthy 500-equity session (480 / 500 = 96% >= 50% covered) -> stale_feeds == ().
    b_healthy = _synthetic_input_builder(cfg, sess, n_equities=500, n_equities_with_features=480)
    inp_healthy = b_healthy.build(sess, Book(cash=1e5), EngineState(), frozenset(), empty_scores)
    assert inp_healthy.stale_feeds == ()

    # 4. Tiny 4-equity synthetic test fixture (< 50 equities) -> never false-triggers stale.
    b_tiny = _synthetic_input_builder(cfg, sess, n_equities=4, n_equities_with_features=0)
    inp_tiny = b_tiny.build(sess, Book(cash=1e5), EngineState(), frozenset(), empty_scores)
    assert inp_tiny.stale_feeds == ()
