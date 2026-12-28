"""Wave 2 execution safety tests: halt guards, whole-share stops, verify_mode, NaN fallback,
market_transformer contract parity, cancel timeouts, quote guards, and batch order refresh."""

from __future__ import annotations

import logging
import math
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import httpx
import pandas as pd
import pytest
from tests.fakes_broker import FakeBroker
from tests.test_exec_jobs import NOSLEEP, PLACE, PRE, SAT, SESSION, SWEEP, Env, alerted  # noqa: F401
from tests.test_exec_pricing import po as make_po
from tests.test_exec_pricing import run as run_price

from qt.collect.http import HttpClient
from qt.common.calendar import TradingCalendar
from qt.execution import book as bk
from qt.execution import cycle
from qt.execution.broker import BrokerReject, PaperBroker
from qt.execution.crypto import exec_crypto
from qt.execution.stops import rearm_plan
from qt.go_live.state import record_halt
from qt.models import registry
from qt.rules.types import EngineInput, EngineState, Position, Regime


@pytest.fixture
def env(settings, db, db_conn):
    return Env(settings, db, db_conn)


# ------------------------------------------------------------------ 1. verify_mode / verify_paper
def test_paper_broker_verify_mode_accepts_paper_and_dev_rejects_live(settings):
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"account_number": "PA12345"})

    http = HttpClient(
        settings.config.collect.http,
        transport=httpx.MockTransport(handler),
        sleep=lambda _: None,
        rng=lambda: 0.0,
    )
    b = PaperBroker(http, settings.config.collect.alpaca, "PKTEST", "secret")
    assert b.verify_mode("paper")["account_number"] == "PA12345"
    assert b.verify_mode("dev")["account_number"] == "PA12345"
    with pytest.raises(RuntimeError, match="live"):
        b.verify_mode("live")
    with pytest.raises(ValueError, match="unsupported"):
        b.verify_mode("bogus")


def test_verify_broker_helper_prefers_verify_mode_and_falls_back_to_verify_paper(settings):
    seen: list[str] = []

    class ModeBroker:
        def verify_mode(self, expected: str) -> dict:
            seen.append(expected)
            return {"mode": expected}

    assert cycle._verify_broker(ModeBroker(), settings) == {"mode": "paper"}
    assert seen == ["paper"]

    live_settings = replace(settings, profile="live")
    assert cycle._verify_broker(ModeBroker(), live_settings) == {"mode": "live"}
    assert seen == ["paper", "live"]

    # Legacy FakeBroker only implements verify_paper()
    fb = FakeBroker()
    assert cycle._verify_broker(fb, settings)["account_number"] == "PA0000001"
    with pytest.raises(RuntimeError, match="verify_mode"):
        cycle._verify_broker(fb, live_settings)


# ------------------------------------------------------------------ 2. is_halted preserves stops
@pytest.mark.db
def test_halted_preserves_protective_stops_across_all_exec_jobs(env, alerted):  # noqa: F811
    env.asset("AAA", bid="99.9", ask="100.1")
    env.asset("BTC/USD", "crypto", bid="100", ask="100.1")
    env.broker.assets["BTC/USD"] = {"symbol": "BTC/USD", "price_increment": "0.01"}
    env.hold("AAA", qty="10", entry=100.0, atr=2.0)
    env.hold("BTC/USD", "crypto_risk", qty="0.5", entry=100.0, atr=5.0, cls="crypto")
    env.marks(AAA=(100.0, 2.0), **{"BTC/USD": (100.0, 5.0)})

    # Arm protective stops while NOT halted
    assert env.run(cycle.exec_preopen, PRE) == "ok"
    stops_before = [o["id"] for o in env.broker.open_orders()]
    assert len(stops_before) == 2

    # Propose a sell on AAA (would normally cancel AAA's stop) and halt the system
    env.propose("AAA", "sell", "1000", target_w=0.0, reason="EXIT_SIGNAL")
    record_halt(env.conn, reason="manual_test_halt", profile="dev")

    # arm_stops returns [] without cancelling stops
    pos = bk.load_positions(env.conn)
    qty = {a: q for a, (_, q) in bk.load_exact(env.conn).items()}
    assert cycle.arm_stops(
        env.conn, env.broker, env.settings.config, SESSION, pos, qty, {}, "r-halt", now=PLACE
    ) == []
    assert [o["id"] for o in env.broker.open_orders()] == stops_before

    # exec_place returns "halted" without cancelling stops or submitting orders
    assert env.run(cycle.exec_place, PLACE, sleep=NOSLEEP) == "halted"
    assert [o["id"] for o in env.broker.open_orders()] == stops_before
    assert len(env.broker.order_list) == 2

    # exec_sweep returns "halted" without cancelling stops
    assert env.run(cycle.exec_sweep, SWEEP, sleep=NOSLEEP) == "halted"
    assert [o["id"] for o in env.broker.open_orders()] == stops_before

    # exec_crypto returns "halted" without touching crypto stops or open orders
    assert env.run(exec_crypto, SAT, sleep=NOSLEEP) == "halted"
    assert [o["id"] for o in env.broker.open_orders()] == stops_before


# ------------------------------------------------------------------ 3. whole-share equity stops
def test_equity_stops_floor_to_whole_shares_and_skip_subshare(settings, caplog):
    cfg = settings.config
    whole_exec = cfg.execution.model_copy(update={"fractional_equities": False})
    eq_frac = Position(1, "AAA", "equity", "standards", 10.75, date(2026, 1, 5), 100.0, 2.0, 100.0)
    eq_sub = Position(2, "BBB", "equity", "standards", 0.65, date(2026, 1, 5), 100.0, 2.0, 100.0)
    btc = Position(3, "BTC/USD", "crypto", "crypto_risk", 0.25, date(2026, 1, 5), 100.0, 5.0, 100.0)
    positions = {1: eq_frac, 2: eq_sub, 3: btc}
    qty = {1: Decimal("10.75"), 2: Decimal("0.65"), 3: Decimal("0.25")}
    syms = {1: "AAA", 2: "BBB", 3: "BTC/USD"}
    with caplog.at_level(logging.WARNING, logger="qt.execution.stops"):
        plan = rearm_plan(
            positions, qty, syms, [], {}, cfg.rules, whole_exec, {}, SESSION,
            increments={3: Decimal("0.01")},
        )
    by_aid = {s.asset_id: s for s in plan.submits}
    assert by_aid[1].qty == Decimal("10")  # floored to integer
    assert 2 not in by_aid and 2 in plan.unprotected  # sub-share skipped
    assert any("equity_stop_skipped_subshare" in r.message for r in caplog.records)
    assert by_aid[3].qty == Decimal("0.25")  # crypto stays fractional

    # Under fractional_equities=True (Option A $1k NAV), whole shares still get a broker stop
    # while fractional tails & sub-share positions are covered via plan.polled with 0 unprotected.
    frac_exec = cfg.execution.model_copy(update={"fractional_equities": True})
    fplan = rearm_plan(
        positions, qty, syms, [], {}, cfg.rules, frac_exec, {}, SESSION,
        increments={3: Decimal("0.01")},
    )
    f_sub = {s.asset_id: s for s in fplan.submits}
    f_poll = {p.asset_id: p for p in fplan.polled}
    assert f_sub[1].qty == Decimal("10")
    assert f_poll[1].qty == Decimal("0.75")
    assert 2 not in f_sub and f_poll[2].qty == Decimal("0.65")
    assert fplan.unprotected == []


def test_pricing_equity_whole_shares_and_mt_exception_logged(caplog):
    def boom():
        raise RuntimeError("mt exploded")

    with caplog.at_level(logging.WARNING, logger="qt.execution.pricing"):
        res = run_price(make_po(notional=1050.0), limit_price_fn=boom)
    assert res.qty == Decimal("10")  # 1050 / 99.50 = 10.5527... -> floored to 10
    assert res.limit_price == Decimal("99.50")  # fell back to q70 entry_limit
    assert any("limit_price_fn_failed" in r.message for r in caplog.records)


# ------------------------------------------------------------------ 4. market_transformer kwargs
@pytest.mark.db
def test_exec_place_passes_prior_close_and_context_kwargs_to_market_transformer(
    env, alerted, monkeypatch  # noqa: F811
):
    env.asset("BTC/USD", "crypto", bid="102.0", ask="102.2")
    env.broker.assets["BTC/USD"] = {
        "symbol": "BTC/USD",
        "price_increment": "0.01",
        "min_trade_increment": "0.0001",
    }
    env.marks(**{"BTC/USD": (100.0, 2.5)})
    env.propose("BTC/USD", "buy", "1000", tier="crypto_risk")

    captured: list[dict] = []

    def fake_mt(conn, settings, asset_id, side, ref_price, **kw):
        captured.append({"asset_id": asset_id, "side": side, "ref_price": ref_price, **kw})
        return 99.50

    import qt.models.market_transformer.job as mt_job

    monkeypatch.setattr(mt_job, "limit_price_for_order", fake_mt)
    assert env.run(cycle.exec_place, PLACE, sleep=NOSLEEP) == "ok"
    assert len(captured) == 1
    call = captured[0]
    assert call["ref_price"] == pytest.approx(100.0)  # prior_close, NOT mid_last (102.1)
    assert call["asset_class"] == "crypto"
    assert call["notional"] == pytest.approx(1000.0)
    assert call["atr"] == pytest.approx(2.5)
    assert call["quote"]["bid"] == Decimal("102.0")
    assert call["quote"]["ask"] == Decimal("102.2")
    assert call["asof"] == PLACE


# ------------------------------------------------------------------ 5. NaN held px & skip baseline
@pytest.mark.db
def test_decide_guards_nan_held_price_and_skips_baseline_for_real_meta(
    env, monkeypatch, tmp_path
):
    monkeypatch.setattr(registry, "MODELS_DIR", tmp_path)
    aid_unk = env.asset("UNK", bid="110", ask="110.2")
    aid_std = env.asset("STD", bid="55", ask="55.2")
    env.hold("UNK", tier="unknown", qty="10", entry=100.0, atr=2.0)
    env.hold("STD", tier="standards", qty="20", entry=50.0, atr=1.0)
    # Broker reports current_price for UNK; STD has no current_price -> falls back to entry_price
    env.broker.position_list[0]["current_price"] = "112.5"

    # Activate a real (non-stub) meta model so baseline.load_panel MUST be skipped
    registry.register(env.conn, "real_meta", 1, "meta", {}, {}, root=tmp_path)
    registry.activate(env.conn, "meta", "real_meta", 1)

    def fail_baseline(*a, **k):
        raise AssertionError("baseline.load_panel/fit_live_c must not run when real meta is active")

    monkeypatch.setattr(cycle.baseline, "load_panel", fail_baseline)
    monkeypatch.setattr(cycle.baseline, "fit_live_c", fail_baseline)

    # Fake InputBuilder whose px has NaN for both held positions
    d = pd.Timestamp(SESSION)
    nan_px = pd.DataFrame({aid_unk: [math.nan], aid_std: [math.nan]}, index=[d])
    atr_pct = pd.DataFrame({aid_unk: [0.02], aid_std: [0.02]}, index=[d])

    class FakeBuilder:
        def __init__(self, conn, cfg, start, end, *, live=False):
            self.px = nan_px
            self.feat = {"atr_14_pct": atr_pct}

        def _t(self, s):
            return pd.Timestamp(s, tz="America/New_York") + pd.Timedelta(hours=18, minutes=30)

        def build(self, session, book, state, bought, scores):
            cands = pd.DataFrame(
                {"price": [math.nan], "ticker": ["STD"], "asset_class": ["equity"]},
                index=pd.Index([aid_std], name="asset_id"),
            )
            return EngineInput(
                asof=datetime(2026, 3, 3, 23, 30, tzinfo=UTC),
                session=session,
                is_monday_cycle=False,
                book=book,
                candidates=cands,
                regime=Regime("goldilocks", 0.1, 0.1),
                returns=pd.DataFrame(),
                state=state,
                stale_feeds=(),
                bought_this_session=bought,
            )

    monkeypatch.setattr(cycle, "InputBuilder", FakeBuilder)
    monkeypatch.setattr(
        cycle,
        "_slot_scores",
        lambda conn, settings, run_id, t, scores, rerun: (
            pd.DataFrame(
                {"s": [0.5], "c": [0.8]},
                index=pd.Index([aid_std], name="asset_id", dtype="int64"),
            ),
            (),
        ),
    )
    monkeypatch.setattr(cycle, "run_cycle", lambda inp, rc: None)

    pre = {
        "state": bk.state_to_json(EngineState()),
        "bought": [],
        "last": None,
        "pos": {
            str(a): bk._pos_json(p, q) for a, (p, q) in bk.load_exact(env.conn).items()
        },
    }
    cal = TradingCalendar(env.settings.config.calendar)
    inp, _, _, _, _, px, _, _, _, _ = cycle._decide(
        env.conn, env.settings, cal, SESSION, PLACE, "run-1", env.broker, pre
    )
    assert math.isfinite(inp.book.cash)
    # cash = 100000 + 10 * 112.5 (broker current_price fallback for unknown tier)
    assert inp.book.cash == pytest.approx(101125.0)
    assert px.loc[aid_unk] == pytest.approx(112.5)
    assert px.loc[aid_std] == pytest.approx(50.0)  # entry_price fallback
    assert inp.candidates.at[aid_std, "price"] == pytest.approx(50.0)


# ------------------------------------------------------------------ 6. cancel timeout & quote guard
class StuckCancelBroker(FakeBroker):
    """Cancel never completes: orders remain open forever."""

    def cancel(self, order_id: str) -> None:
        return None


@pytest.mark.db
def test_cancel_timeout_blocks_duplicate_submit_in_place_stops_and_sweep(env, alerted):  # noqa: F811
    env.broker = StuckCancelBroker()
    env.asset("AAA", bid="99.9", ask="100.1")
    env.hold("AAA", qty="10", entry=100.0, atr=2.0)
    env.marks(AAA=(100.0, 2.0))

    # Arm initial stop
    assert env.run(cycle.exec_preopen, PRE) == "ok"
    assert len(env.broker.open_orders()) == 1

    # 1) exec_place: stop cancel times out -> proposal rejected, no duplicate order submitted
    pid = env.propose("AAA", "sell", "1000", target_w=0.0, reason="EXIT_SIGNAL")
    assert env.run(cycle.exec_place, PLACE, sleep=NOSLEEP) == "ok"
    assert env.q("SELECT status, rule_checks->>'exec' FROM proposed_orders WHERE proposed_id = %s",
                 pid) == [("rejected", "stop cancel did not confirm")]
    assert len(env.broker.order_list) == 1

    # 2) arm_stops: qty changes -> stop needs replace, cancel times out -> no duplicate stop
    env.broker.position_list[0]["qty"] = "8"
    assert env.run(cycle.exec_preopen, PRE) == "ok"
    assert len(env.broker.order_list) == 1
    assert ("critical", "stop_unarmed:AAA") in alerted

    # 3) exec_sweep: stuck exit order -> cancel times out -> no duplicate sweep sell submitted
    aid = env.ids["AAA"]
    o = env.broker.submit(
        symbol="AAA", side="sell", qty=Decimal("8"), type="limit", tif="day",
        limit_price=Decimal("101"), client_order_id="qt-99-exit-0",
    )
    cycle._submit(
        env.conn, env.broker, asset_id=aid, proposed_id=None, kind="exit",
        decision=Decimal("100"), arrival=Decimal("100"), run_id="r", symbol="AAA",
        side="sell", qty=Decimal("8"), type="limit", tif="day", limit_price=Decimal("101"),
        client_order_id="qt-99-exit-0",
    )
    before = len(env.broker.order_list)
    assert env.run(cycle.exec_sweep, SWEEP, sleep=NOSLEEP) == "ok"
    assert len(env.broker.order_list) == before
    assert o["status"] == "accepted"


@pytest.mark.db
def test_arm_stops_stale_quote_does_not_gap_and_rejected_gap_alerts(env, alerted):  # noqa: F811
    env.asset("AAA", bid="90", ask="90.2")
    # Stale quote (1 hour old > max_quote_age_sec=120): must NOT trigger a gap exit
    env.broker.quotes["AAA"]["t"] = PLACE - timedelta(hours=1)
    env.hold("AAA", qty="10", entry=100.0, atr=2.0)

    pos = bk.load_positions(env.conn)
    qty = {a: q for a, (_, q) in bk.load_exact(env.conn).items()}
    unarmed = cycle.arm_stops(
        env.conn, env.broker, env.settings.config, SESSION, pos, qty, {}, "r-stale", now=PLACE
    )
    assert unarmed == []
    (o,) = env.broker.order_list
    assert o["type"] == "stop" and o["client_order_id"].startswith("qt-stop-")

    # Now fresh gapped quote + broker rejects the gap exit -> asset reported as unarmed
    env.broker.order_list.clear()
    env.broker.quotes["AAA"]["t"] = PLACE - timedelta(seconds=5)
    env.broker.reject_next = BrokerReject(403, "rejected gap")
    unarmed = cycle.arm_stops(
        env.conn, env.broker, env.settings.config, SESSION, pos, qty, {}, "r-gap", now=PLACE
    )
    assert unarmed == [env.ids["AAA"]]
    assert ("critical", "stop_unarmed:AAA") in alerted


@pytest.mark.db
def test_refresh_orders_uses_batch_orders_instead_of_n_plus_1(env):
    aid = env.asset("AAA", bid="100", ask="100.2")
    for i in range(3):
        cycle._submit(
            env.conn, env.broker, asset_id=aid, proposed_id=None, kind="entry",
            decision=Decimal("100"), arrival=Decimal("100"), run_id="r", symbol="AAA",
            side="buy", qty=Decimal("1"), type="limit", tif="day", limit_price=Decimal("99"),
            client_order_id=f"qt-batch-{i}",
        )
    by_cid_calls = 0
    orig = env.broker.order_by_client_id

    def count_by_cid(cid: str):
        nonlocal by_cid_calls
        by_cid_calls += 1
        return orig(cid)

    env.broker.order_by_client_id = count_by_cid  # type: ignore[method-assign]
    cycle._refresh_orders(env.conn, env.broker)
    assert by_cid_calls == 0  # resolved via single broker.orders() batch call


def test_critical_alert_events_include_discriminators_and_do_not_coalesce(settings, monkeypatch):
    from contextlib import contextmanager

    from qt.common import alerts
    from qt.common.alerts import Alerter

    delivered: list[tuple[str, str, str]] = []
    cfg = settings.config.app.alerts.model_copy(update={"enabled": True})
    alerter = Alerter(
        cfg,
        "topic-x",
        http_post=lambda url, json, timeout: httpx.Response(200),
        os_notify=lambda t, b: True,
        sink=lambda sev, ev, title, body, ok: delivered.append((sev, ev, title)),
        clock=lambda: 1000.0,
    )
    monkeypatch.setattr(alerts, "_alerter", alerter)

    # 1) missed_job: distinct stages must not coalesce
    class _NoneResult:
        def fetchone(self):
            return None

    class _FakeConn:
        def execute(self, sql, params=()):
            return _NoneResult()

    @contextmanager
    def fake_connect():
        yield _FakeConn()

    cal = TradingCalendar(settings.config.calendar)
    assert cycle.missed_job(fake_connect, cal, "exec_preopen", PLACE) is True
    assert cycle.missed_job(fake_connect, cal, "exec_place", PLACE) is True
    assert [ev for _, ev, _ in delivered] == [
        "exec_missed:exec_preopen",
        "exec_missed:exec_place",
    ]

    # 2) arm_stops: distinct unarmed symbols must not coalesce
    delivered.clear()
    cycle._ALERTED.clear()
    monkeypatch.setattr(cycle, "is_halted", lambda conn: False)

    class _StopConn:
        def execute(self, sql, params=()):
            if "FROM assets" in sql:
                return [(1, "AAA"), (2, "BBB")]
            return []

        def commit(self):
            pass

    broker = FakeBroker()
    broker.quotes["AAA"] = {"bid": Decimal("99.9"), "ask": Decimal("100.1"), "t": PLACE}
    broker.quotes["BBB"] = {"bid": Decimal("49.9"), "ask": Decimal("50.1"), "t": PLACE}

    def always_reject(**kw):
        raise BrokerReject(403, "rejected")

    broker.submit = always_reject  # type: ignore[method-assign]
    pos = {
        1: Position(1, "AAA", "equity", "standards", 10.0, date(2026, 1, 5), 100.0, 2.0, 100.0),
        2: Position(2, "BBB", "equity", "standards", 10.0, date(2026, 1, 5), 50.0, 1.0, 50.0),
    }
    qty = {1: Decimal("10"), 2: Decimal("10")}
    unarmed = cycle.arm_stops(
        _StopConn(), broker, settings.config, SESSION, pos, qty, {}, "r-unarmed", now=PLACE
    )
    assert unarmed == [1, 2]
    assert [ev for _, ev, _ in delivered] == ["stop_unarmed:AAA", "stop_unarmed:BBB"]
