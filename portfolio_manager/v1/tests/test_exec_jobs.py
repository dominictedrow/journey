"""Executor jobs (Phase 6 step 3b): exec_preopen / place / fills / sweep, missed_job.

DB tests run against a throwaway database and the in-memory FakeBroker. The session is Tue
2026-03-03 (EST, UTC-5); the Saturday is 2026-03-07.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal

import pytest
from psycopg.types.json import Jsonb
from tests.fakes_broker import FakeBroker

from qt.common import alerts
from qt.common.calendar import TradingCalendar
from qt.db.conn import connect as db_connect
from qt.execution import book as bk
from qt.execution import cycle
from qt.execution.broker import BrokerReject
from qt.rules.types import EngineState, Position

SESSION = date(2026, 3, 3)
PRE = datetime(2026, 3, 3, 14, 0, tzinfo=UTC)  # 09:00 ET
PLACE = datetime(2026, 3, 3, 14, 45, tzinfo=UTC)  # 09:45
MID = datetime(2026, 3, 3, 15, 0, tzinfo=UTC)  # 10:00, XNYS open
SWEEP = datetime(2026, 3, 3, 20, 30, tzinfo=UTC)  # 15:30
CLOSED = datetime(2026, 3, 3, 22, 0, tzinfo=UTC)  # 17:00, after the close
SAT = datetime(2026, 3, 7, 15, 0, tzinfo=UTC)
NOSLEEP = lambda s: None  # noqa: E731


class Env:
    def __init__(self, settings, db, conn):
        self.settings, self.conn, self.db = settings, conn, db
        self.broker = FakeBroker()
        self.ids: dict[str, int] = {}

    def connect(self):
        return db_connect(self.settings, "primary", self.db)

    def run(self, job, now, **kw):
        return job(self.settings, self.connect, self.broker, now=now, **kw)

    def asset(self, ticker, cls="equity", bid=None, ask=None):
        aid = self.conn.execute(
            "INSERT INTO assets (ticker, asset_class) VALUES (%s, %s) RETURNING asset_id",
            (ticker, cls),
        ).fetchone()[0]  # fmt: skip
        self.ids[ticker] = aid
        if bid is not None:
            self.broker.quotes[ticker] = {"bid": Decimal(bid), "ask": Decimal(ask or bid)}
        return aid

    def hold(self, ticker, tier="standards", qty="10", entry=100.0, atr=2.0, cls="equity"):
        """A held position in the DB and at the broker (marked at the entry price)."""
        aid = self.ids[ticker]
        p = Position(aid, ticker, cls, tier, float(qty), date(2026, 3, 2), entry, atr, entry)
        bk.save_positions(self.conn, {**bk.load_positions(self.conn), aid: p},
                          {aid: Decimal(qty)}, "seed", "seed")  # fmt: skip
        self.broker.position_list.append(
            {"symbol": ticker.replace("/", ""), "qty": qty, "avg_entry_price": str(entry),
             "market_value": str(Decimal(qty) * Decimal(str(entry)))}
        )  # fmt: skip
        return aid

    def marks(self, **px):
        """engine_state with the run's mark snapshot: px = {ticker: (close, atr)}."""
        m = {"session": "2026-03-02", "stress": 0.1,
             "px": {str(self.ids[t]): list(v) for t, v in px.items()}}  # fmt: skip
        bk.save_state(self.conn, date(2026, 3, 2), "seed", EngineState(), frozenset(), m)

    def propose(self, ticker, side, notional, tier="standards", target_w=0.05, priority=5,
                created="2026-03-02T23:30:00+00:00", reason="ENTRY_TIER"):  # fmt: skip
        return self.conn.execute(
            "INSERT INTO proposed_orders (run_id, asset_id, side, target_w, delta_notional, tier, "
            "reason_code, rule_checks, created_at) VALUES ('seed', %s, %s, %s, %s, %s, %s, %s, %s)"
            " RETURNING proposed_id",
            (self.ids[ticker], side, target_w, Decimal(notional), tier, reason,
             Jsonb({"ticker": ticker, "priority": priority, "current_weight": 0.0}), created),
        ).fetchone()[0]  # fmt: skip

    def q(self, sql, *a):
        return self.conn.execute(sql, a).fetchall()

    def live(self, **want):
        return [o for o in self.broker.open_orders() if all(o[k] == v for k, v in want.items())]


@pytest.fixture
def env(settings, db, db_conn):
    return Env(settings, db, db_conn)


@pytest.fixture
def alerted(monkeypatch):
    got = []
    monkeypatch.setattr(alerts, "alert", lambda sev, ev, t, b="": got.append((sev, ev)) or True)
    monkeypatch.setattr(cycle, "_ALERTED", set())
    return got


# ------------------------------------------------------------------------------ non-session days
def test_non_session_day_skips_without_db(settings):
    def boom():
        raise AssertionError("DB touched on a non-session day")

    b = FakeBroker()
    for job in (cycle.exec_preopen, cycle.exec_place, cycle.exec_fills, cycle.exec_sweep):
        assert job(settings, boom, b, now=SAT) == "skipped"
    cal = TradingCalendar(settings.config.calendar)
    assert cycle.missed_job(boom, cal, "exec_place", SAT) is False


@pytest.mark.db
def test_exec_fills_outside_market_hours_skips(env):
    assert env.run(cycle.exec_fills, CLOSED) == "skipped"
    assert env.q("SELECT 1 FROM runs") == []


# ------------------------------------------------------------------------------ exec_preopen
def _stops(env, **kw):
    return env.live(type="stop", side="sell", **kw)


@pytest.mark.db
def test_preopen_arms_one_day_stop_per_unprotected_position(env, alerted):
    for t in ("AAA", "BBB"):
        env.asset(t, bid="100")
    env.asset("SPY", "etf", bid="500")
    env.asset("BTC/USD", "crypto")
    a, b = env.hold("AAA"), env.hold("BBB", "satellites")
    env.hold("SPY", "anchors", entry=500.0, cls="etf")
    env.hold("BTC/USD", "crypto_core", cls="crypto")
    assert env.run(cycle.exec_preopen, PRE) == "ok"
    live = _stops(env)
    assert sorted(o["symbol"] for o in live) == ["AAA", "BBB"]  # none for anchors / crypto core
    assert {o["time_in_force"] for o in live} == {"day"}
    assert sorted(o["stop_price"] for o in live) == ["95.00", "96.00"]  # 100-2.5*2, 100-2.0*2
    assert {r[0] for r in env.q("SELECT kind FROM orders")} == {"stop"}
    armed = env.q("SELECT asset_id, stop_price FROM positions WHERE stop_price IS NOT NULL")
    assert dict(armed) == {
        a: Decimal("95.00"), b: Decimal("96.00")}  # fmt: skip
    ids = [o["id"] for o in live]
    assert env.run(cycle.exec_preopen, PRE) == "ok"  # keep logic: no cancel, no duplicate
    assert [o["id"] for o in _stops(env)] == ids
    assert len(env.broker.order_list) == 2 and env.q("SELECT count(*) FROM orders") == [(2,)]
    assert alerted == []


@pytest.mark.db
def test_stop_at_or_above_bid_goes_out_as_gap_exit(env, alerted):
    env.asset("AAA", bid="94", ask="94.2")  # stop 95.00 >= bid
    env.hold("AAA")
    assert env.run(cycle.exec_preopen, PRE) == "ok"
    (o,) = env.broker.order_list
    assert o["client_order_id"].startswith("qt-gap-") and o["type"] == "limit"
    assert (o["side"], Decimal(o["qty"]), o["limit_price"]) == ("sell", 10, "93.91")  # bid*0.999 up
    assert env.q("SELECT kind FROM orders") == [("exit",)]
    assert env.run(cycle.exec_preopen, PRE) == "ok"  # the exit is pending: no stop on top of it
    assert len(env.broker.order_list) == 1


@pytest.mark.db
def test_stop_reject_leaves_unarmed_and_alerts_once(env, alerted):
    env.asset("AAA", bid="100")
    env.hold("AAA")
    env.broker.reject_next = BrokerReject(403, "no good")
    assert env.run(cycle.exec_preopen, PRE) == "ok"
    assert env.broker.order_list == []
    ((status, kind, reason),) = env.q("SELECT status, kind, reject_reason FROM orders")
    assert (status, kind, reason) == ("rejected", "stop", "no good")
    assert env.q("SELECT stop_price FROM positions") == [(None,)]
    assert alerted == [("critical", "stop_unarmed")]


@pytest.mark.db
def test_stops_rearmed_with_no_proposals(env, alerted):
    """Stale feed => rules wrote nothing; the pre-open job still protects the book."""
    env.asset("AAA", bid="100")
    env.hold("AAA")
    env.marks(AAA=(100.0, 2.0))
    assert env.q("SELECT 1 FROM proposed_orders") == []
    assert env.run(cycle.exec_preopen, PRE) == "ok"
    assert len(_stops(env, symbol="AAA")) == 1


@pytest.mark.db
def test_stop_cancelled_earlier_today_is_rearmed_with_next_suffix(env, alerted):
    _place_setup(env)
    aid = env.ids["AAA"]
    env.propose("AAA", "sell", "1000", target_w=0.0, reason="EXIT_SIGNAL")
    env.run(cycle.exec_preopen, PRE)
    env.broker.reject_next = BrokerReject(403, "nope")  # the 09:45 sell dies after the stop is gone
    assert env.run(cycle.exec_place, PLACE, sleep=NOSLEEP) == "ok"
    (stop,) = _stops(env)
    assert stop["client_order_id"] == f"qt-stop-{aid}-20260303-1"
    assert alerted == []


@pytest.mark.db
def test_submit_treats_dead_order_behind_reused_id_as_failure(env):
    aid = env.asset("AAA")
    env.broker.submit(symbol="AAA", side="sell", qty=Decimal(1), type="stop", tif="day",
                      stop_price=Decimal(9), client_order_id="qt-stop-1-20260303-0")  # fmt: skip
    env.broker.order_list[0]["status"] = "canceled"
    out = cycle._submit(env.conn, env.broker, asset_id=aid, proposed_id=None, kind="stop",
                        decision=None, arrival=None, run_id="r", symbol="AAA", side="sell",
                        qty=Decimal(1), type="stop", tif="day", stop_price=Decimal(9),
                        client_order_id="qt-stop-1-20260303-0")  # fmt: skip
    assert out is None and env.q("SELECT 1 FROM orders") == []


@pytest.mark.db
def test_crypto_stop_triggered_unfilled_becomes_gtc_gap_exit(env, alerted):
    env.asset("BTC/USD", "crypto", bid="100", ask="100.1")
    env.broker.assets["BTC/USD"] = {"symbol": "BTC/USD", "price_increment": "0.01"}
    env.hold("BTC/USD", "crypto_risk", qty="0.5", entry=100.0, atr=5.0, cls="crypto")
    env.run(cycle.exec_preopen, PRE)
    (sl,) = env.live(type="stop_limit")
    assert (sl["stop_price"], sl["time_in_force"]) == ("85.00", "gtc")
    env.broker.quotes["BTC/USD"] = {"bid": Decimal("80"), "ask": Decimal("80.1")}  # gapped through
    assert env.run(cycle.exec_fills, MID) == "ok"
    assert sl["status"] == "canceled" and env.live(type="stop_limit") == []
    (g,) = env.live()
    assert g["client_order_id"].startswith("qt-gap-") and g["client_order_id"].endswith("-1")
    assert (g["type"], g["side"], g["time_in_force"], g["limit_price"]) == (
        "limit", "sell", "gtc", "79.92")  # fmt: skip


class AsyncCancelBroker(FakeBroker):
    """Alpaca-like: a cancel completes one poll later and the qty stays reserved until then."""

    def cancel(self, order_id):
        for o in self.order_list:
            if o["id"] == order_id:
                o["closing"] = True

    def open_orders(self):
        live = super().open_orders()
        for o in live:
            if o.get("closing"):
                o["status"] = "canceled"  # visible this poll, gone on the next
        return live

    def submit(self, **kw):
        if any(o.get("closing") and o["status"] in ("new", "accepted") for o in self.order_list):
            raise BrokerReject(403, "insufficient qty available")
        return super().submit(**kw)


@pytest.mark.db
def test_moved_stop_waits_for_async_cancel_before_resubmit(env, alerted):
    env.broker = AsyncCancelBroker()
    env.asset("AAA", bid="100")
    env.hold("AAA")
    assert env.run(cycle.exec_preopen, PRE) == "ok"
    env.broker.position_list[0]["qty"] = "8"  # qty changed: the stop must be replaced
    assert env.run(cycle.exec_preopen, PRE) == "ok"
    (stop,) = _stops(env)
    assert Decimal(stop["qty"]) == 8 and alerted == []


# ------------------------------------------------------------------------------ exec_place
def _place_setup(env):
    env.asset("AAA", bid="99.9", ask="100.1")
    env.asset("BBB", bid="49.9", ask="50.1")
    env.hold("AAA")
    env.marks(AAA=(100.0, 2.0), BBB=(50.0, 1.0))


@pytest.mark.db
def test_place_sells_first_cancels_stop_and_is_idempotent(env, alerted):
    _place_setup(env)
    buy = env.propose("BBB", "buy", "5000")
    sell = env.propose("AAA", "sell", "1000", target_w=0.0, reason="EXIT_SIGNAL")
    assert env.run(cycle.exec_preopen, PRE) == "ok"
    (stop,) = _stops(env)
    assert env.run(cycle.exec_place, PLACE, sleep=NOSLEEP) == "ok"
    sell_o, buy_o = env.broker.order_list[1:]  # [0] is the AAA stop
    assert (sell_o["side"], sell_o["symbol"], Decimal(sell_o["qty"]), sell_o["limit_price"]) == (
        "sell", "AAA", 10, "100.50")  # fmt: skip
    assert (buy_o["side"], buy_o["symbol"], buy_o["limit_price"]) == ("buy", "BBB", "49.75")
    assert stop["status"] == "canceled" and _stops(env) == []  # freed before the sell
    assert (sell_o["client_order_id"], buy_o["client_order_id"]) == (
        f"qt-{sell}-exit-0", f"qt-{buy}-entry-0")  # fmt: skip
    assert dict(env.q("SELECT proposed_id, status FROM proposed_orders")) == {
        buy: "submitted", sell: "submitted"}  # fmt: skip
    assert env.q("SELECT kind, status, decision_price FROM orders ORDER BY order_id")[1:] == [
        ("exit", "accepted", Decimal("100")), ("entry", "accepted", Decimal("50"))]  # fmt: skip
    # a crash after the submit: the proposals look unsent again; each client id still goes once
    env.conn.execute("UPDATE proposed_orders SET status = 'proposed'")
    assert env.run(cycle.exec_place, PLACE, sleep=NOSLEEP) == "ok"
    cids = [o["client_order_id"] for o in env.broker.order_list]
    assert len(cids) == len(set(cids)) == 3
    assert env.q("SELECT count(*) FROM orders WHERE kind <> 'stop'") == [(2,)]


@pytest.mark.db
def test_place_rejects_unpriceable_and_skips_stale_proposals(env, alerted):
    _place_setup(env)
    env.asset("CCC")  # no quote
    tiny = env.propose("BBB", "buy", "0.5")  # under the $1 minimum
    big = env.propose("BBB", "buy", "20000")  # over 10% of NAV
    noq = env.propose("CCC", "buy", "1000")
    old = env.propose("BBB", "buy", "5000", created="2026-02-27T23:30:00+00:00")  # Fri < Mon
    assert env.run(cycle.exec_place, PLACE, sleep=NOSLEEP) == "ok"
    st = dict(env.q("SELECT proposed_id, status FROM proposed_orders"))
    assert st == {tiny: "rejected", big: "rejected", noq: "rejected", old: "skipped"}
    assert env.q("SELECT kind FROM orders") == [("stop",)]  # only the held name's stop
    why = dict(env.q("SELECT proposed_id, rule_checks->>'exec' FROM proposed_orders"))
    assert "BLOCK" in why[tiny] and "BLOCK" in why[big] and why[noq] == "no price/ATR/quote"


@pytest.mark.db
def test_place_rejects_bad_quotes_and_unheld_sells_then_continues(env, alerted):
    _place_setup(env)
    env.asset("ZERO", bid="0", ask="0")
    env.asset("XED", bid="51", ask="50")
    env.asset("OLDQ", bid="49.9", ask="50.1")
    env.broker.quotes["OLDQ"]["t"] = datetime(2026, 3, 3, 14, 0, tzinfo=UTC)  # 45 min old
    env.marks(AAA=(100.0, 2.0), BBB=(50.0, 1.0), ZERO=(50.0, 1.0), XED=(50.0, 1.0),
              OLDQ=(50.0, 1.0))  # fmt: skip
    bad = [env.propose(t, "buy", "1000") for t in ("ZERO", "XED", "OLDQ")]
    short = env.propose("BBB", "sell", "1000", target_w=0.0, reason="EXIT_SIGNAL")  # not held
    good = env.propose("BBB", "buy", "5000")
    assert env.run(cycle.exec_place, PLACE, sleep=NOSLEEP) == "ok"
    st = dict(env.q("SELECT proposed_id, status FROM proposed_orders"))
    assert [st[i] for i in (*bad, short)] == ["rejected"] * 4 and st[good] == "submitted"
    why = dict(env.q("SELECT proposed_id, rule_checks->>'exec' FROM proposed_orders"))
    assert why[short].startswith("BLOCK_SANITY") and "bad quote" in why[bad[0]]
    assert [o["side"] for o in env.broker.order_list if o["symbol"] == "BBB"] == ["buy"]


@pytest.mark.db
def test_place_broker_reject_marks_proposal_rejected(env, alerted):
    _place_setup(env)
    pid = env.propose("BBB", "buy", "5000")
    env.broker.reject_next = BrokerReject(403, "insufficient buying power")
    assert env.run(cycle.exec_place, PLACE, sleep=NOSLEEP) == "ok"
    assert env.q("SELECT status FROM proposed_orders WHERE proposed_id = %s", pid) == [
        ("rejected",)]
    assert env.q("SELECT status, reject_reason FROM orders WHERE kind = 'entry'") == [
        ("rejected", "insufficient buying power")]  # fmt: skip


# ------------------------------------------------------------------------------ fills
@pytest.mark.db
def test_fill_opens_position_books_once_and_arms_stop(env, alerted):
    env.asset("BBB", bid="49.9", ask="50.1")
    env.marks(BBB=(50.0, 1.0))
    pid = env.propose("BBB", "buy", "5000", tier="standards")
    assert env.run(cycle.exec_place, PLACE, sleep=NOSLEEP) == "ok"
    (o,) = env.broker.order_list
    env.broker.fill(o["id"], o["qty"], "49.70", ts=datetime(2026, 3, 3, 14, 50, tzinfo=UTC))
    assert env.run(cycle.exec_fills, MID) == "ok"
    aid = env.ids["BBB"]
    row = env.q("SELECT tier, qty, entry_price, peak_price, entry_atr, entry_date "
                "FROM positions WHERE asset_id = %s", aid)  # fmt: skip
    assert row == [("standards", Decimal(o["qty"]), Decimal("49.70"), Decimal("49.70"),
                    Decimal("1"), SESSION)]  # fmt: skip
    assert env.q("SELECT qty, price, side FROM fills") == [
        (Decimal(o["qty"]), Decimal("49.70"), "buy")]  # fmt: skip
    st, fq, avg, bps = env.q("SELECT status, filled_qty, avg_fill, slippage_bps FROM orders "
                             "WHERE proposed_id = %s", pid)[0]  # fmt: skip
    assert (st, fq, avg) == ("filled", Decimal(o["qty"]), Decimal("49.70"))
    assert bps == pytest.approx(-60.0)  # bought 0.30 under the 50.00 decision price
    (stop,) = _stops(env, symbol="BBB")
    assert (Decimal(stop["qty"]), stop["stop_price"]) == (Decimal(o["qty"]), "47.20")  # 49.70-2.5
    assert env.run(cycle.exec_fills, MID) == "ok"  # same activity re-polled: a no-op
    assert env.q("SELECT count(*) FROM fills") == [(1,)]
    assert env.q("SELECT count(*) FROM risk_events WHERE type = 'position_change'") == [(1,)]
    assert len(_stops(env)) == 1


@pytest.mark.db
def test_partial_fill_then_rest_averages_entry(env, alerted):
    env.asset("BBB", bid="49.9", ask="50.1")
    env.marks(BBB=(50.0, 1.0))
    env.propose("BBB", "buy", "5000")
    env.run(cycle.exec_place, PLACE, sleep=NOSLEEP)
    (o,) = env.broker.order_list
    env.broker.fill(o["id"], "40", "49.50", ts=datetime(2026, 3, 3, 14, 50, tzinfo=UTC))
    env.run(cycle.exec_fills, MID)
    assert env.q("SELECT status, filled_qty FROM orders") == [("partially_filled", Decimal("40"))]
    rest = Decimal(o["qty"]) - 40
    env.broker.fill(o["id"], rest, "49.70", ts=datetime(2026, 3, 3, 15, 5, tzinfo=UTC))
    env.run(cycle.exec_fills, datetime(2026, 3, 3, 15, 10, tzinfo=UTC))
    qty, ep = env.q("SELECT qty, entry_price FROM positions")[0]
    assert qty == Decimal(o["qty"])
    avg = (Decimal("49.50") * 40 + Decimal("49.70") * rest) / qty
    assert float(ep) == pytest.approx(float(avg))
    assert env.q("SELECT count(*) FROM fills") == [(2,)]


# ------------------------------------------------------------------------------ exec_sweep
@pytest.mark.db
def test_sweep_cancels_entries_converts_exits_spares_stops_and_upserts_nav(env, alerted):
    _place_setup(env)
    env.asset("DDD", bid="100", ask="100.2")
    env.hold("DDD")
    env.marks(AAA=(100.0, 2.0), BBB=(50.0, 1.0), DDD=(100.0, 2.0))
    buy = env.propose("BBB", "buy", "5000")
    sell = env.propose("AAA", "sell", "1000", target_w=0.0, reason="EXIT_SIGNAL")
    env.run(cycle.exec_preopen, PRE)
    env.run(cycle.exec_place, PLACE, sleep=NOSLEEP)
    (ddd_stop,) = _stops(env, symbol="DDD")
    env.broker.quotes["AAA"] = {"bid": Decimal("99.0"), "ask": Decimal("99.2")}
    assert env.run(cycle.exec_sweep, SWEEP, sleep=NOSLEEP) == "ok"
    by = {o["client_order_id"]: o for o in env.broker.order_list}
    assert by[f"qt-{buy}-entry-0"]["status"] == "canceled"  # entries are never chased
    assert by[f"qt-{sell}-exit-0"]["status"] == "canceled"
    sw = by[f"qt-{sell}-sweep-0"]  # the unfilled exit became a marketable limit
    assert (sw["side"], Decimal(sw["qty"]), sw["type"], sw["time_in_force"], sw["limit_price"]) == (
        "sell", 10, "limit", "day", "98.91")  # fmt: skip
    assert ddd_stop["status"] == "accepted" and _stops(env, symbol="DDD") == [ddd_stop]
    assert _stops(env, symbol="AAA") == []  # the sweep order owns the qty
    assert dict(env.q("SELECT client_order_id, status FROM orders WHERE kind <> 'stop'")) == {
        f"qt-{buy}-entry-0": "canceled", f"qt-{sell}-exit-0": "canceled",
        f"qt-{sell}-sweep-0": "accepted"}  # fmt: skip
    ((nav, cash, sleeves, mode),) = env.q("SELECT nav, cash, sleeve_weights, mode "
                                          "FROM portfolio_daily WHERE date = %s", SESSION)
    assert (nav, cash, mode) == (Decimal("100000"), Decimal("100000"), EngineState().mode.value)
    assert sleeves == pytest.approx({"standards": 0.02})
    env.broker.equity = "101000"
    assert env.run(cycle.exec_sweep, SWEEP, sleep=NOSLEEP) == "ok"  # re-run: upsert, not a 2nd row
    assert env.q("SELECT nav FROM portfolio_daily") == [(Decimal("101000"),)]
    assert env.q("SELECT count(*) FROM orders WHERE kind = 'sweep'") == [(1,)]


@pytest.mark.db
def test_sweep_gap_exit_without_proposal_and_old_crypto_orders(env, alerted):
    env.asset("AAA", bid="94", ask="94.2")
    env.hold("AAA")
    env.asset("BTC/USD", "crypto", bid="100", ask="100.1")
    env.run(cycle.exec_preopen, PRE)  # AAA gaps: qt-gap exit, no proposed_id
    (gap,) = env.live(symbol="AAA")
    aid = env.ids["BTC/USD"]
    for n, when in (("old", "2026-03-02T10:00:00+00:00"), ("new", "2026-03-03T18:00:00+00:00")):
        o = env.broker.submit(symbol="BTC/USD", side="buy", qty=Decimal(1), type="limit",
                              tif="gtc", limit_price=Decimal(90),
                              client_order_id=f"qt-9-{n}-0")  # fmt: skip
        o["submitted_at"] = when
        cycle._submit(env.conn, env.broker, asset_id=aid, proposed_id=None, kind="entry",
                      decision=None, arrival=None, run_id="r", symbol="BTC/USD", side="buy",
                      qty=Decimal(1), type="limit", tif="gtc", limit_price=Decimal(90),
                      client_order_id=f"qt-9-{n}-0")  # fmt: skip
    assert env.run(cycle.exec_sweep, SWEEP, sleep=NOSLEEP) == "ok"
    by = {o["client_order_id"]: o["status"] for o in env.broker.order_list}
    assert by[gap["client_order_id"]] == "canceled"
    assert by[gap["client_order_id"] + "-sweep"] == "accepted"
    assert by["qt-9-old-0"] == "canceled" and by["qt-9-new-0"] == "accepted"


# ------------------------------------------------------------------------------ missed_job
@pytest.mark.db
def test_missed_job(env, alerted):
    cal = TradingCalendar(env.settings.config.calendar)

    def missed(stage="exec_place"):
        return cycle.missed_job(env.connect, cal, stage, MID)

    def run(rid, stage, status, at):
        env.conn.execute(
            "INSERT INTO runs (run_id, stage, profile, config_hash, git_sha, started_at, status) "
            "VALUES (%s, %s, 'dev', 'h', 'g', %s, %s)", (rid, stage, at, status))  # fmt: skip

    assert missed() is True and alerted == [("critical", "exec_missed")]
    run("r1", "exec_place", "ok", "2026-03-02T14:45:00+00:00")  # yesterday does not count
    run("r2", "exec_place", "failed", "2026-03-03T14:45:00+00:00")
    run("r3", "exec_sweep", "ok", "2026-03-03T14:45:00+00:00")  # another stage
    assert missed() is True
    run("r4", "exec_place", "ok", "2026-03-03T14:46:00+00:00")
    alerted.clear()
    assert missed() is False and alerted == []
    assert missed("exec_preopen") is True
