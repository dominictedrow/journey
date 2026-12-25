"""Pre-open stress re-run (D-067): pos_from_json, the stored 18:30 snapshot, preopen_rerun.

The real ``_decide`` needs a built feature store (InputBuilder, baseline panel), which no
fixture here provides, so it is replaced by a fake that follows the real contract: same return
tuple, honours ``stress=``, mode = risk_off above ``enter_stress_score`` else normal. The real
``_save_decision`` / ``write_proposals`` / ``bk.save_state`` / ``preopen_rerun`` run for real.
"""

from __future__ import annotations

import math
from datetime import UTC, date, datetime
from decimal import Decimal

import pandas as pd
import pytest
from tests.test_exec_jobs import Env

from qt.common import alerts
from qt.common.calendar import TradingCalendar
from qt.execution import book as bk
from qt.execution import cycle, live_stress
from qt.rules.reasons import Reason
from qt.rules.types import CycleResult, EngineState, Mode, Position, ProposedOrder, Regime

SESSION = date(2026, 3, 3)
PREV = date(2026, 3, 2)
AT = datetime(2026, 3, 2, 23, 30, tzinfo=UTC)  # 18:30 ET Mon
PRE = datetime(2026, 3, 3, 14, 0, tzinfo=UTC)  # 09:00 ET Tue
THEN = 0.5


@pytest.fixture
def env(settings, db, db_conn):
    return Env(settings, db, db_conn)


@pytest.fixture
def alerted(monkeypatch):
    got = []
    monkeypatch.setattr(alerts, "alert", lambda sev, ev, t, b="": got.append((sev, ev)) or True)
    return got


def test_pos_from_json_round_trip_incl_nan_atr():
    for atr in (2.5, float("nan")):
        p = Position(7, "AAA", "equity", "standards", 12.5, date(2026, 2, 20), 101.25, atr,
                     110.0, 3, 5, True, 2)  # fmt: skip
        q = bk.pos_from_json(bk._pos_json(p, Decimal("12.5")))
        if math.isnan(atr):
            assert math.isnan(q.entry_atr)
            q = Position(**{**q.__dict__, "entry_atr": 0.0})
            p = Position(**{**p.__dict__, "entry_atr": 0.0})
        assert q == p


def _fake_decide(enter, stale=()):
    """Stand-in for cycle._decide: one buy proposal in normal mode, none in risk_off."""

    def fake(conn, settings, cal, session, now, run_id, broker, pre, stress=None):
        s = THEN if stress is None else stress
        mode = Mode.RISK_OFF if s > enter else Mode.NORMAL
        orders = [] if mode is Mode.RISK_OFF else [ProposedOrder(
            asset_id=pre["aid"], ticker="AAA", side="buy", current_weight=0.0, target_weight=0.05,
            notional=5000.0, reason=Reason.ENTRY_CORE, priority=5, c=0.7)]  # fmt: skip
        res = CycleResult(orders, [], mode, pd.Series(dtype=float),
                          EngineState(mode=mode, mode_since=session), {}, {"tiers": {}})
        inp = type("I", (), {"regime": Regime(None, 0.0, s)})()
        return (inp, res, {}, {}, {}, pd.Series(dtype=float), {}, tuple(stale), None,
                frozenset())  # fmt: skip

    return fake


def _seed_1830(env, monkeypatch, enter, stale=()):
    """Run the real _save_decision for the 18:30 decision; returns (marks, proposals_before)."""
    aid = env.asset("AAA", bid="50", ask="50.1")
    pre = {"state": bk.state_to_json(EngineState()), "bought": [], "last": None, "pos": {},
           "aid": aid}  # fmt: skip
    monkeypatch.setattr(cycle, "_decide", _fake_decide(enter, stale))
    cal = TradingCalendar(env.settings.config.calendar)
    inp, res, *rest = cycle._decide(env.conn, env.settings, cal, PREV, AT, "run-1830", None, pre)
    synced, qty, unknown, px, atr, _stale, _diff, bought = rest
    cycle._save_decision(env.conn, PREV, AT, "run-1830", pre, inp, res, synced, qty, unknown,
                         px, atr, bought)  # fmt: skip
    return bk.load_marks(env.conn)


def _snap(env):
    return (env.q("SELECT run_id, asset_id, side, status FROM proposed_orders ORDER BY 1, 2"),
            env.q("SELECT run_id, session, state->>'mode' FROM engine_state ORDER BY id"),
            env.q("SELECT count(*) FROM positions"))  # fmt: skip


def _rerun(env, marks, monkeypatch, live=None, vix=(30.0, PRE), now=PRE):
    monkeypatch.setattr(live_stress, "fetch_live_vix", lambda *a, **k: vix)
    monkeypatch.setattr(live_stress, "live_stress_score", lambda *a, **k: live)
    cal = TradingCalendar(env.settings.config.calendar)
    return cycle.preopen_rerun(env.conn, env.settings, cal, SESSION, now, "run-pre", env.broker,
                               marks, object())  # fmt: skip


@pytest.fixture
def enter(settings):
    return settings.config.rules.modes.risk_off.enter_stress_score


@pytest.mark.db
def test_marks_carry_snapshot_and_redecide_matches(env, monkeypatch, enter):
    marks = _seed_1830(env, monkeypatch, enter)
    assert {"pre", "mode", "at", "session", "stress"} <= set(marks)
    assert (marks["session"], marks["mode"], marks["stress"]) == ("2026-03-02", "normal", THEN)
    assert datetime.fromisoformat(marks["at"]) == AT
    # re-deciding from the stored snapshot with stress=None reproduces the 18:30 decision
    cal = TradingCalendar(env.settings.config.calendar)
    _, res, *_ = cycle._decide(env.conn, env.settings, cal, PREV, PRE, "x", None, marks["pre"])
    assert res.mode.value == marks["mode"]
    state, _, _ = bk.load_state(env.conn)
    assert res.state == state  # counters not double-counted (fake: contract check only)
    (prop,) = env.q("SELECT asset_id, side, delta_notional FROM proposed_orders")
    assert [(o.asset_id, o.side, Decimal(str(o.notional))) for o in res.orders] == [tuple(prop)]


@pytest.mark.db
def test_same_mode_changes_nothing(env, monkeypatch, alerted, enter):
    marks = _seed_1830(env, monkeypatch, enter)
    before = _snap(env)
    assert _rerun(env, marks, monkeypatch, live=THEN) == "same_mode"
    assert _snap(env) == before and alerted == []


@pytest.mark.db
def test_big_stress_reruns_supersedes_and_alerts(env, monkeypatch, alerted, enter):
    marks = _seed_1830(env, monkeypatch, enter)
    assert _rerun(env, marks, monkeypatch, live=10.0) == "rerun"
    rows = env.q("SELECT run_id, status FROM proposed_orders ORDER BY proposed_id")
    assert rows == [("run-1830", "superseded")]  # risk_off proposes nothing new
    latest = env.q("SELECT run_id, session, state->>'mode', state->'_marks'->>'stress' "
                   "FROM engine_state ORDER BY session DESC, id DESC LIMIT 1")
    assert latest == [("run-pre", PREV, "risk_off", "10.0")]
    assert bk.load_marks(env.conn)["pre"] == marks["pre"]  # snapshot survives for a later re-run
    assert alerted == [("critical", "stress_rerun")]


@pytest.mark.db
def test_rerun_back_to_normal_writes_new_proposals(env, monkeypatch, alerted, enter):
    marks = _seed_1830(env, monkeypatch, enter=0.1)  # THEN=0.5 > 0.1 -> 18:30 was risk_off
    assert marks["mode"] == "risk_off"
    assert _rerun(env, marks, monkeypatch, live=0.0) == "rerun"
    assert env.q("SELECT run_id, status FROM proposed_orders ORDER BY proposed_id") == [
        ("run-pre", "proposed")]  # fmt: skip


@pytest.mark.db
def test_guard_returns(env, monkeypatch, alerted, enter):
    marks = _seed_1830(env, monkeypatch, enter)
    before = _snap(env)
    assert _rerun(env, marks, monkeypatch, vix=None) == "no_vix"
    assert alerted == [("warn", "preopen_vix_missing")]
    assert _rerun(env, marks, monkeypatch, live=float("nan")) == "no_stress"
    assert _rerun(env, {k: v for k, v in marks.items() if k != "pre"}, monkeypatch,
                  live=10.0) == "no_snapshot"  # fmt: skip
    assert _rerun(env, {**marks, "session": "2026-02-27"}, monkeypatch, live=10.0) == "no_snapshot"
    env.conn.execute(
        "INSERT INTO fills (alpaca_activity_id, ts, side, qty, price) "
        "VALUES ('f1', %s, 'buy', 1, 10)", (datetime(2026, 3, 3, 2, 0, tzinfo=UTC),))  # fmt: skip
    assert _rerun(env, marks, monkeypatch, live=10.0) == "fills_since"
    assert _snap(env) == before


@pytest.mark.db
def test_stale_feeds_discard_rerun(env, monkeypatch, alerted, enter):
    marks = _seed_1830(env, monkeypatch, enter, stale=("features",))
    before = _snap(env)
    assert _rerun(env, marks, monkeypatch, live=10.0) == "same_mode"
    assert _snap(env) == before


@pytest.mark.db
def test_late_rerun_past_the_open_changes_nothing(env, monkeypatch, alerted, enter):
    marks = _seed_1830(env, monkeypatch, enter)
    before = _snap(env)
    late = datetime(2026, 3, 3, 15, 0, tzinfo=UTC)  # 10:00 ET, exec_place may have run
    assert _rerun(env, marks, monkeypatch, live=enter + 1, now=late) == "too_late"
    assert _snap(env) == before
