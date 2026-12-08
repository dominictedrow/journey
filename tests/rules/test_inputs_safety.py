"""Unit tests for Wave 2 Rules & Inputs Safety:
- InputBuilder._derive() deduplication on (asset_id, key) keeping latest date
- Book.nav() / Book.weights() non-finite price guards & drawdown breaker safety
- Newly wired rules contracts (p_up_std, p_up, p_down, barriers, news_shock_pct, catalyst_days_ago)
- Lazy / live-refresh news_shock & model_votes loading in InputBuilder.build()
"""

from __future__ import annotations

import logging
import math
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest

from qt.common.config import load
from qt.rules import breakers
from qt.rules.inputs import (
    FEATURE_NAMES,
    NEWS_SHOCK_FEATURE,
    REGIME_NAMES,
    InputBuilder,
    label_barriers,
    latest_news_events,
    news_shock_percentiles,
    summarize_votes,
)
from qt.rules.reasons import Reason
from qt.rules.types import Book, EngineInput, EngineState, Position, Regime

CFG = load().config


# ---------------------------------------------------------------- helpers
class _FakeResult:
    def __init__(self, rows: list[tuple]) -> None:
        self._rows = rows

    def fetchall(self) -> list[tuple]:
        return list(self._rows)


class _FakeConn:
    """Minimal DB connection stub tracking SQL queries for news_shock and model_votes."""

    def __init__(
        self,
        *,
        news_rows: list[tuple] | None = None,
        vote_rows: list[tuple] | None = None,
    ) -> None:
        self.news_rows: list[tuple] = list(news_rows or [])
        self.vote_rows: list[tuple] = list(vote_rows or [])
        self.news_queries = 0
        self.vote_queries = 0
        self.vote_queries_log: list[tuple[str, tuple]] = []

    def execute(self, sql: str, params=()):
        if "FROM features" in sql and params and params[0] == NEWS_SHOCK_FEATURE:
            self.news_queries += 1
            return _FakeResult(self.news_rows)
        if "FROM model_votes" in sql:
            self.vote_queries += 1
            self.vote_queries_log.append((sql, tuple(params)))
            return _FakeResult(self.vote_rows)
        raise AssertionError(f"Unexpected SQL in _FakeConn: {sql!r} params={params!r}")


def _make_builder(
    *,
    conn=None,
    session: date = date(2024, 6, 12),
    live: bool = False,
    bars: pd.DataFrame | None = None,
) -> InputBuilder:
    """Construct an InputBuilder without touching a real DB."""
    b = InputBuilder.__new__(InputBuilder)
    b.cfg = CFG
    b.rc = CFG.rules
    b.run_et = CFG.features.build.run_et
    b._conn = conn
    b._lo = session - pd.Timedelta(days=10)
    b._end = session
    b._live = live
    b._cap = None if live else pd.Timestamp(CFG.validation.holdout.start, tz="UTC")
    b._news_loaded = False
    b._news_shock = pd.DataFrame(dtype=float)
    b._news_shock_pct = pd.DataFrame(dtype=float)
    b._votes_loaded = False
    b._votes = summarize_votes(pd.DataFrame())
    b.sessions = [
        date(2024, 6, 10),
        date(2024, 6, 11),
        date(2024, 6, 12),
        date(2024, 6, 13),
    ]
    b._first_week = {date(2024, 6, 10)}
    b.assets = pd.DataFrame(
        {
            "ticker": ["AAA", "BBB", "BTC/USD"],
            "asset_class": ["equity", "equity", "crypto"],
            "gics_sector": ["Tech", "Tech", None],
            "tradable": [True, True, True],
        },
        index=pd.Index([1, 2, 3], name="asset_id"),
    )
    d = pd.Timestamp(session)
    b.feat = {name: pd.DataFrame(dtype=float) for name in FEATURE_NAMES}
    b.feat["atr_14_pct"] = pd.DataFrame({1: [0.02], 2: [0.02], 3: [0.05]}, index=[d])
    b.feat["rvol_63d"] = pd.DataFrame({1: [0.25], 2: [0.20], 3: [0.60]}, index=[d])
    b.feat["ret_1d"] = pd.DataFrame(
        {1: [0.01, 0.01, 0.01], 2: [0.0, 0.01, 0.0], 3: [0.02, -0.01, 0.03]},
        index=pd.to_datetime(["2024-06-10", "2024-06-11", "2024-06-12"]),
    )
    b.reg = {name: pd.Series(dtype=float) for name in REGIME_NAMES}
    b._mem_rel = []
    b._mem = pd.DataFrame(columns=["asset_id", "released_at", "in_index"])
    b._mem_cache = {0: {1, 2}}
    b._fund = {}
    if bars is not None:
        b.bars = bars
    else:
        b.bars = pd.DataFrame(
            {
                "asset_id": [1, 2, 3],
                "date": pd.to_datetime([session, session, session]),
                "key": pd.to_datetime([session, session, session]),
                "close": [100.0, 50.0, 60000.0],
                "volume": [1_000_000.0, 500_000.0, 100.0],
                "open": [99.0, 49.0, 59500.0],
                "vwap": [100.0, 50.0, 60000.0],
                "asset_class": ["equity", "equity", "crypto"],
            }
        )
    b._derive(date(2024, 6, 10), session)
    return b


def _pos(aid: int, qty: float = 10.0, entry_price: float = 100.0) -> Position:
    return Position(
        asset_id=aid,
        ticker=f"T{aid}",
        asset_class="equity",
        tier="leaders",
        qty=qty,
        entry_date=date(2024, 6, 10),
        entry_price=entry_price,
        entry_atr=2.0,
        peak_price=entry_price,
    )


# ---------------------------------------------------------------- 1. _derive dedup
def test_derive_dedups_duplicate_asset_key_keeping_latest_date():
    """Catch-up bars sharing the same (asset_id, key) across different dates must not crash
    .pivot() and must keep the bar with the latest ``date``."""
    sess = date(2024, 6, 12)
    # Intentionally out-of-order dates sharing key=2024-06-12 for asset 1
    bars = pd.DataFrame(
        {
            "asset_id": [1, 1, 1, 2],
            "date": pd.to_datetime(["2024-06-12", "2024-06-10", "2024-06-11", "2024-06-12"]),
            "key": pd.to_datetime(["2024-06-12", "2024-06-12", "2024-06-12", "2024-06-12"]),
            "close": [120.0, 100.0, 110.0, 50.0],
            "volume": [200.0, 50.0, 100.0, 300.0],
            "open": [119.0, 99.0, 109.0, 49.0],
            "vwap": [120.0, 100.0, 110.0, 50.0],
            "asset_class": ["equity", "equity", "equity", "equity"],
        }
    )
    b = _make_builder(session=sess, bars=bars)
    # Latest date (2024-06-12) has close=120.0, not 110.0 or 100.0
    assert b.px.loc[pd.Timestamp("2024-06-12"), 1] == pytest.approx(120.0)
    assert b.px.loc[pd.Timestamp("2024-06-12"), 2] == pytest.approx(50.0)
    # Original self.bars is preserved for fills()
    assert len(b.bars) == 4


# ---------------------------------------------------------------- 2. Book.nav safety
def test_book_nav_and_weights_guard_non_finite_and_missing_prices(caplog):
    book = Book(
        cash=1000.0,
        positions={
            1: _pos(1, qty=10.0, entry_price=50.0),  # NaN price -> fallback 50.0 (mv=500)
            2: _pos(2, qty=4.0, entry_price=25.0),  # +inf price -> fallback 25.0 (mv=100)
            3: _pos(3, qty=2.0, entry_price=30.0),  # missing key -> fallback 30.0 (mv=60)
            4: _pos(4, qty=5.0, entry_price=float("nan")),  # NaN price & NaN entry -> 0.0
            5: _pos(5, qty=3.0, entry_price=10.0),  # valid finite price 20.0 (mv=60)
        },
    )
    prices = pd.Series({1: float("nan"), 2: float("inf"), 4: float("-inf"), 5: 20.0})
    with caplog.at_level(logging.WARNING):
        nav = book.nav(prices)
        weights = book.weights(prices)

    assert math.isfinite(nav)
    assert nav == pytest.approx(1000.0 + 500.0 + 100.0 + 60.0 + 0.0 + 60.0)
    assert all(math.isfinite(v) for v in weights)
    assert weights[1] == pytest.approx(500.0 / nav)
    assert weights[4] == pytest.approx(0.0)
    assert weights[5] == pytest.approx(60.0 / nav)
    assert "non_finite_mark_price" in caplog.text
    assert "non_finite_mark_and_entry_price" in caplog.text


def test_book_nav_non_finite_price_never_disables_drawdown_breaker():
    """A single NaN price must not poison Book.nav() to NaN and skip RISK_BREAKER_DD20."""
    book = Book(
        cash=100.0,
        positions={
            1: _pos(1, qty=10.0, entry_price=50.0),  # NaN -> fallback 50.0 (mv=500)
            2: _pos(2, qty=10.0, entry_price=50.0),  # crashed to 10.0 (mv=100)
        },
        peak_nav=1000.0,  # current nav = 100 + 500 + 100 = 700 -> 30% drawdown >= 20%
        prev_nav=1000.0,
    )
    cands = pd.DataFrame(
        {"price": [float("nan"), 10.0]},
        index=pd.Index([1, 2], name="asset_id"),
    )
    inp = EngineInput(
        asof=datetime(2024, 6, 12, 22, 0, tzinfo=UTC),
        session=date(2024, 6, 12),
        is_monday_cycle=False,
        book=book,
        candidates=cands,
        regime=Regime("goldilocks", 0.1, 0.0),
        returns=pd.DataFrame(),
        state=EngineState(),
    )
    dec = breakers.check_breakers(inp, CFG.rules)
    assert dec.stops_only is True
    assert Reason.RISK_BREAKER_DD20 in dec.reasons


# ---------------------------------------------------------------- 3. Wired contracts
def test_pure_helpers_news_votes_and_barriers():
    # news_shock_percentiles + latest_news_events
    shock = pd.DataFrame(
        {
            1: [0.0, 2.0, 0.0],
            2: [0.0, 0.5, 0.0],
            3: [0.0, 0.0, 0.0],
        },
        index=pd.to_datetime(["2024-06-10", "2024-06-11", "2024-06-12"]),
    )
    pct = news_shock_percentiles(shock)
    assert np.isnan(pct.loc[pd.Timestamp("2024-06-10"), 1])
    assert np.isnan(pct.loc[pd.Timestamp("2024-06-11"), 3])  # zero shock is ignored
    assert pct.loc[pd.Timestamp("2024-06-11"), 1] == pytest.approx(1.0)
    assert pct.loc[pd.Timestamp("2024-06-11"), 2] == pytest.approx(2.0 / 3.0)

    nsp, cda = latest_news_events(pct, pd.Timestamp("2024-06-12"), [1, 2, 3])
    assert nsp[1] == pytest.approx(1.0) and cda[1] == pytest.approx(1.0)
    assert nsp[2] == pytest.approx(2.0 / 3.0) and cda[2] == pytest.approx(1.0)
    assert np.isnan(nsp[3]) and np.isnan(cda[3])

    # summarize_votes
    t1 = datetime(2024, 6, 12, 22, 0, tzinfo=UTC)
    vdf = pd.DataFrame(
        [
            (t1, "equity", "mlp", 0.70, 0.15),
            (t1, "equity", "cnn1", 0.50, 0.25),
            (t1, "crypto", "mlp", 0.60, 0.20),
        ],
        columns=["asof", "market", "model", "p_up", "p_down"],
    )
    vs = summarize_votes(vdf)
    eq = vs.loc[(pd.Timestamp("2024-06-12"), "equity")]
    assert eq["p_up"] == pytest.approx(0.60)
    assert eq["p_down"] == pytest.approx(0.20)
    assert eq["p_up_std"] == pytest.approx(pd.Series([0.70, 0.50]).std())
    cr = vs.loc[(pd.Timestamp("2024-06-12"), "crypto")]
    assert cr["p_up"] == pytest.approx(0.60)
    assert np.isnan(cr["p_up_std"])  # single model -> NaN std

    # label_barriers
    ac = pd.Series(["equity", "crypto"], index=[1, 3])
    sig = pd.Series([0.25, 0.60], index=[1, 3])
    bar = label_barriers(ac, sig, CFG)
    lc = CFG.labels
    assert bar[1] == pytest.approx(
        0.25 * lc.barrier_mult["equity"] * math.sqrt(lc.horizon["equity"] / 252.0)
    )
    assert bar[3] == pytest.approx(
        0.60 * lc.barrier_mult["crypto"] * math.sqrt(lc.horizon["crypto"] / 365.0)
    )


def test_build_populates_wired_contracts_and_respects_defaults():
    sess = date(2024, 6, 12)
    t_prev = datetime(2024, 6, 11, 22, 0, tzinfo=UTC)
    t_now = datetime(2024, 6, 12, 22, 0, tzinfo=UTC)
    conn = _FakeConn(
        news_rows=[
            (t_prev, 1, 3.0),
            (t_prev, 2, 0.0),
            (t_now, 1, 0.0),
        ],
        vote_rows=[
            (t_now, "equity", "mlp", 0.80, 0.10),
            (t_now, "equity", "cnn1", 0.40, 0.30),
        ],
    )
    b = _make_builder(conn=conn, session=sess, live=False)
    scores = pd.DataFrame({"s": [1.0, 0.5, 0.2], "c": [0.7, 0.6, 0.55]}, index=[1, 2, 3])
    inp = b.build(sess, Book(cash=1e4), EngineState(), frozenset(), scores)
    c = inp.candidates

    assert c.loc[1, "p_up"] == pytest.approx(0.60)
    assert c.loc[1, "p_down"] == pytest.approx(0.20)
    assert c.loc[1, "p_up_std"] == pytest.approx(pd.Series([0.80, 0.40]).std())
    assert np.isnan(c.loc[3, "p_up"])  # no crypto votes
    assert c.loc[1, "upper_barrier"] > 0 and c.loc[1, "lower_barrier"] == pytest.approx(
        c.loc[1, "upper_barrier"]
    )
    assert c.loc[1, "news_shock_pct"] == pytest.approx(1.0)
    assert c.loc[1, "catalyst_days_ago"] == pytest.approx(1.0)
    assert np.isnan(c.loc[2, "news_shock_pct"])
    assert np.isnan(c.loc[2, "catalyst_days_ago"])

    # Scores DataFrame overrides DB-derived values when provided
    scores_override = scores.assign(
        p_up_std=[0.05, 0.05, 0.05], news_shock_pct=[0.99, np.nan, np.nan]
    )
    inp2 = b.build(sess, Book(cash=1e4), EngineState(), frozenset(), scores_override)
    assert inp2.candidates.loc[1, "p_up_std"] == pytest.approx(0.05)
    assert inp2.candidates.loc[1, "news_shock_pct"] == pytest.approx(0.99)

    # Absent DB data -> safe NaN defaults (disagreement_scale stays 1.0)
    b_empty = _make_builder(conn=_FakeConn(), session=sess, live=False)
    inp_empty = b_empty.build(sess, Book(cash=1e4), EngineState(), frozenset(), scores)
    ce = inp_empty.candidates
    for col in ("p_up_std", "p_up", "p_down", "news_shock_pct", "catalyst_days_ago"):
        assert ce[col].isna().all(), col
    assert (breakers.disagreement_scale(ce, CFG.rules) == 1.0).all()


# ---------------------------------------------------------------- 4. Lazy & live refresh
def test_lazy_and_live_refresh_sees_rows_written_after_init():
    sess = date(2024, 6, 12)
    t_now = datetime(2024, 6, 12, 22, 0, tzinfo=UTC)
    conn = _FakeConn()

    # Live builder: __init__ does not query news/votes; slots.run_chain() writes rows afterwards
    b_live = _make_builder(conn=conn, session=sess, live=True)
    assert conn.news_queries == 0 and conn.vote_queries == 0

    # Simulate slots.run_chain() writing llm_news + model_votes after InputBuilder.__init__()
    conn.news_rows.extend([(t_now, 1, 2.5), (t_now, 2, 0.0)])
    conn.vote_rows.extend(
        [(t_now, "equity", "mlp", 0.75, 0.15), (t_now, "equity", "cnn1", 0.55, 0.25)]
    )

    scores = pd.DataFrame({"s": [1.0, 0.5, 0.2], "c": [0.7, 0.6, 0.55]}, index=[1, 2, 3])
    inp = b_live.build(sess, Book(cash=1e4), EngineState(), frozenset(), scores)
    assert conn.news_queries == 1 and conn.vote_queries == 1
    assert inp.candidates.loc[1, "news_shock_pct"] == pytest.approx(1.0)
    assert inp.candidates.loc[1, "catalyst_days_ago"] == pytest.approx(0.0)
    assert inp.candidates.loc[1, "p_up"] == pytest.approx(0.65)

    # Backtest builder (live=False): loads lazily ONCE on first build(), zero queries on 2nd build()
    conn_bt = _FakeConn(news_rows=[(t_now, 1, 2.5)], vote_rows=[(t_now, "equity", "mlp", 0.7, 0.2)])
    b_bt = _make_builder(conn=conn_bt, session=sess, live=False)
    assert conn_bt.news_queries == 0 and conn_bt.vote_queries == 0
    b_bt.build(sess, Book(cash=1e4), EngineState(), frozenset(), scores)
    b_bt.build(sess, Book(cash=1e4), EngineState(), frozenset(), scores)
    assert conn_bt.news_queries == 1 and conn_bt.vote_queries == 1

    # Explicit refresh_news() reloads on demand
    conn_bt.news_rows.append((t_now, 2, 5.0))
    b_bt.refresh_news()
    assert conn_bt.news_queries == 2
    inp_refreshed = b_bt.build(sess, Book(cash=1e4), EngineState(), frozenset(), scores)
    assert inp_refreshed.candidates.loc[2, "news_shock_pct"] == pytest.approx(1.0)
    assert inp_refreshed.candidates.loc[1, "news_shock_pct"] == pytest.approx(0.5)


def test_refresh_votes_filters_by_kind_live_vs_oof():
    sess = date(2024, 6, 12)
    conn_live = _FakeConn()
    b_live = _make_builder(conn=conn_live, session=sess, live=True)
    b_live.refresh_votes()
    assert len(conn_live.vote_queries_log) == 1
    sql_live, params_live = conn_live.vote_queries_log[0]
    assert "AND kind = %s" in sql_live
    assert params_live[-1] == "live"

    conn_oof = _FakeConn()
    b_oof = _make_builder(conn=conn_oof, session=sess, live=False)
    b_oof.refresh_votes()
    assert len(conn_oof.vote_queries_log) == 1
    sql_oof, params_oof = conn_oof.vote_queries_log[0]
    assert "AND kind = %s" in sql_oof
    assert params_oof[-1] == "oof"
