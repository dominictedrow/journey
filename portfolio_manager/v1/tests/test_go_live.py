"""Tests for Phase 11: Go-Live Gate, Broker-Agnostic Live Switch & CLI Kill Switch (D-091)."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from pydantic import SecretStr

from qt.common import config
from qt.execution import cycle as exec_cycle
from qt.execution.broker import (
    _LIVE_BROKERS,
    Broker,
    PaperBroker,
    register_live_broker,
)
from qt.go_live.gate import (
    compute_weekly_stats,
    evaluate_gate,
    format_markdown,
    write_report,
)
from qt.go_live.kill import resume_trading, trigger_kill_switch
from qt.go_live.state import (
    KILL_RESUMED,
    KILL_TRIGGERED,
    halt_status,
    is_halted,
    live_status,
    record_halt,
    record_live_disable,
    record_live_enable,
    record_resume,
)
from qt.go_live.switch import (
    LiveSwitchError,
    confirmation_phrase,
    enable_live_interactive,
    make_broker,
    validate_live_credentials,
)


# ---------------------------------------------------------------- fake DB & broker helpers
class _FakeCursor:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[tuple[Any, ...]]:
        return list(self._rows)


class _FakeConn:
    """In-memory stand-in for psycopg.Connection covering risk_events, portfolio_daily, etc."""

    def __init__(self) -> None:
        self.risk_events: list[dict[str, Any]] = []
        self.portfolio_daily: list[tuple[date, float]] = []
        self.spy_prices: list[tuple[date, float]] = []
        self.meta_metrics: dict[str, Any] = {}
        self.ic_rows: list[tuple[date, float, float]] = []
        self.orders: list[tuple[Any, ...]] = []
        self.commits = 0

    def commit(self) -> None:
        self.commits += 1

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> _FakeCursor:
        q = " ".join(sql.split()).lower()
        if q.startswith("insert into risk_events"):
            eid = len(self.risk_events) + 1
            ev_type, details = params[0], params[1]
            d = details.obj if hasattr(details, "obj") else dict(details)
            self.risk_events.append(
                {"id": eid, "ts": datetime.now(UTC), "type": ev_type, "details": d}
            )
            return _FakeCursor([(eid,)])
        if "from risk_events where type in" in q:
            wanted = {params[0], params[1]}
            hits = [e for e in self.risk_events if e["type"] in wanted]
            if not hits:
                return _FakeCursor([])
            last = hits[-1]
            return _FakeCursor([(last["id"], last["ts"], last["type"], last["details"])])
        if "select count(*) from risk_events" in q:
            return _FakeCursor([(len(self.risk_events),)])
        if "from portfolio_daily" in q:
            asof = params[0]
            rows = [(d, nav) for d, nav in self.portfolio_daily if d <= asof]
            return _FakeCursor(rows)
        if "select asset_id from assets" in q:
            return _FakeCursor([(999,)] if self.spy_prices else [])
        if "from raw_prices" in q:
            _, start, asof = params
            rows = [(d, px) for d, px in self.spy_prices if start <= d <= asof]
            return _FakeCursor(rows)
        if "from model_activation" in q:
            return _FakeCursor([(self.meta_metrics,)] if self.meta_metrics else [])
        if "from meta_scores" in q:
            start, asof = params
            rows = [(d, s, y) for d, s, y in self.ic_rows if start <= d <= asof]
            return _FakeCursor(rows)
        if "from runs" in q:
            return _FakeCursor([(120, 0, 0)])
        if q.startswith("insert into orders"):
            self.orders.append(params)
            return _FakeCursor([])
        raise AssertionError(f"unexpected SQL in _FakeConn: {sql}")


class _MockLiveBroker:
    """Third-party (non-Alpaca) broker stub implementing the Broker protocol."""

    def __init__(
        self,
        positions: list[dict[str, Any]] | None = None,
        open_orders: list[dict[str, Any]] | None = None,
    ) -> None:
        self._positions = list(positions or [])
        self._open = list(open_orders or [])
        self.submitted: list[dict[str, Any]] = []
        self.canceled: list[str] = []
        self.verified_mode: str | None = None

    def verify_mode(self, expected: str) -> dict[str, Any]:
        self.verified_mode = expected
        return {"account_number": "EXT-LIVE-001", "mode": expected}

    def account(self) -> dict[str, Any]:
        return {"equity": "10000.00", "cash": "10000.00"}

    def positions(self) -> list[dict[str, Any]]:
        return list(self._positions)

    def asset(self, symbol: str) -> dict[str, Any]:
        return {"symbol": symbol}

    def open_orders(self) -> list[dict[str, Any]]:
        return list(self._open)

    def orders(self, after: datetime | None, status: str = "all") -> list[dict[str, Any]]:
        return []

    def order_by_client_id(self, cid: str) -> dict[str, Any] | None:
        return None

    def submit(
        self,
        *,
        symbol: str,
        side: str,
        qty: Decimal,
        type: str,
        tif: str,
        limit_price: Decimal | None = None,
        stop_price: Decimal | None = None,
        client_order_id: str,
    ) -> dict[str, Any]:
        o = {
            "id": f"ext-{len(self.submitted) + 1}",
            "symbol": symbol,
            "side": side,
            "qty": str(qty),
            "type": type,
            "time_in_force": tif,
            "limit_price": str(limit_price) if limit_price is not None else None,
            "stop_price": str(stop_price) if stop_price is not None else None,
            "status": "accepted",
            "client_order_id": client_order_id,
        }
        self.submitted.append(o)
        return o

    def cancel(self, order_id: str) -> None:
        self.canceled.append(order_id)
        self._open = [o for o in self._open if str(o["id"]) != order_id]

    def cancel_all(self) -> int:
        n = len(self._open)
        for o in list(self._open):
            self.cancel(str(o["id"]))
        return n

    def cancel_all_for(self, symbol: str) -> int:
        return 0

    def fills(self, after: datetime, page_token: str | None = None) -> list[dict[str, Any]]:
        return []

    def latest_quotes(self, symbols: list[str]) -> dict[str, dict[str, Any]]:
        return {}


def _settings_with(
    *,
    profile: str = "paper",
    enabled: bool = False,
    broker: str = "unconfigured",
    live_key: str | None = None,
    live_secret: str | None = None,
    paper_key: str | None = "PKTEST123",
) -> config.Settings:
    s = config.load(profile="paper")
    gl = s.config.go_live.model_copy(update={"enabled": enabled, "broker": broker})
    cfg = s.config.model_copy(update={"go_live": gl})
    sec = s.secrets.model_copy(
        update={
            "alpaca_api_key_id": SecretStr(paper_key) if paper_key else None,
            "live_broker_api_key": SecretStr(live_key) if live_key else None,
            "live_broker_api_secret": SecretStr(live_secret) if live_secret else None,
        }
    )
    return replace(s, profile=profile, config=cfg, secrets=sec)


# ---------------------------------------------------------------- 1. Config
def test_go_live_config_defaults_and_live_profile_overlay() -> None:
    s_paper = config.load(profile="paper")
    assert s_paper.config.go_live.enabled is False
    assert s_paper.config.go_live.initial_capital_usd == 1000.0
    assert s_paper.config.go_live.gate.min_paper_days == 90
    assert s_paper.config.go_live.gate.max_dd_ratio == 1.5
    assert s_paper.config.go_live.gate.max_ic_se == 1.0

    s_live = config.load(profile="live")
    assert s_live.profile == "live"
    assert s_live.config.go_live.enabled is False  # still hard-off until Dom flips it


# ---------------------------------------------------------------- 2. Weekly & SPY resilience math
def test_spy_down_week_resilience_strong_badge() -> None:
    dates = pd.bdate_range("2026-09-01", periods=70)
    # Portfolio climbs steadily (+15%) while SPY falls (-10%)
    nav = pd.Series(np.linspace(10_000, 11_500, len(dates)), index=dates)
    spy = pd.Series(np.linspace(500, 450, len(dates)), index=dates)
    stats = compute_weekly_stats(nav, spy, trailing_weeks=4, down_market_alpha_strong_bps=200.0)
    assert stats["cum_return"] > 0.14
    assert stats["mean_weekly_return"] > 0.0
    assert stats["trailing_weekly_return"] > 0.0
    assert stats["positive_week_frac"] == 1.0
    sc = stats["spy_comparison"]
    assert sc["spy_down_weeks"] >= 10
    assert sc["port_return_in_spy_down_weeks"] > 0.0
    assert sc["down_week_excess_return"] > 0.20
    assert sc["downside_resilience_badge"] == "STRONG"


def test_evaluate_gate_pass_and_weekly_bleed_fail(tmp_path: Path) -> None:
    s = _settings_with()
    dates = pd.bdate_range("2026-09-01", periods=70)  # ~98 calendar days, 70 sessions
    conn = _FakeConn()
    nav_vals = np.linspace(10_000, 11_200, len(dates))
    conn.portfolio_daily = [
        (d.date(), float(v)) for d, v in zip(dates, nav_vals, strict=False)
    ]
    conn.spy_prices = [
        (d.date(), float(v)) for d, v in zip(dates, np.linspace(500, 480, len(dates)), strict=False)
    ]
    conn.meta_metrics = {"spearman_ic": 0.04, "worst_dd": 0.10}
    # Strong positive realized rank IC across sessions
    rng = np.random.default_rng(7)
    for d in dates[:30]:
        x = rng.normal(size=12)
        y = x + rng.normal(scale=0.5, size=12)
        for xi, yi in zip(x, y, strict=False):
            conn.ic_rows.append((d.date(), float(xi), float(yi)))

    rep = evaluate_gate(conn, s, asof=dates[-1].date())
    assert rep.passed is True
    assert all(c.passed for c in rep.checks)
    assert rep.spy_comparison["downside_resilience_badge"] == "STRONG"

    md_p, js_p = write_report(rep, tmp_path)
    assert md_p.exists() and js_p.exists()
    assert "PASS" in format_markdown(rep)

    # Now simulate a trailing 4-week bleed (losing on a weekly basis at end of 3 months)
    nav_bleed = np.concatenate([np.linspace(10_000, 12_000, 45), np.linspace(12_000, 10_800, 25)])
    conn.portfolio_daily = [(d.date(), float(v)) for d, v in zip(dates, nav_bleed, strict=False)]
    rep_bleed = evaluate_gate(conn, s, asof=dates[-1].date())
    assert rep_bleed.passed is False
    bleed_check = next(c for c in rep_bleed.checks if c.name == "no_weekly_bleed")
    assert bleed_check.passed is False


def test_evaluate_gate_fails_short_window_and_excess_drawdown() -> None:
    s = _settings_with()
    dates = pd.bdate_range("2026-11-01", periods=25)  # too short (<90d)
    conn = _FakeConn()
    # 30% drawdown vs 1.5 * 10% = 15% limit
    nav = np.concatenate([np.linspace(10_000, 11_000, 10), np.linspace(11_000, 7_700, 15)])
    conn.portfolio_daily = [(d.date(), float(v)) for d, v in zip(dates, nav, strict=False)]
    conn.meta_metrics = {"spearman_ic": 0.05, "worst_dd": 0.10}
    rep = evaluate_gate(conn, s, asof=dates[-1].date())
    assert rep.passed is False
    by_name = {c.name: c.passed for c in rep.checks}
    assert by_name["paper_duration"] is False
    assert by_name["drawdown_bound"] is False


# ---------------------------------------------------------------- 3. Broker-agnostic live switch
def test_broker_protocol_and_live_switch_guards() -> None:
    mock = _MockLiveBroker()
    assert isinstance(mock, Broker)
    assert isinstance(PaperBroker.__new__(PaperBroker), Broker)

    conn = _FakeConn()
    # Guard 1: go_live.enabled is False
    s_off = _settings_with(
        profile="live", enabled=False, broker="mock_ext", live_key="EXT123", live_secret="SEC"
    )
    with pytest.raises(LiveSwitchError, match="go_live.enabled is false"):
        make_broker(s_off, None, conn=conn)  # type: ignore[arg-type]

    # Guard 2: missing live credentials
    s_nokey = _settings_with(profile="live", enabled=True, broker="mock_ext")
    with pytest.raises(LiveSwitchError, match="LIVE_BROKER_API_KEY"):
        validate_live_credentials(s_nokey)

    # Guard 3: paper PK key accidentally placed in LIVE_BROKER_API_KEY
    s_pk = _settings_with(
        profile="live", enabled=True, broker="mock_ext", live_key="PKACCIDENT", live_secret="SEC"
    )
    with pytest.raises(LiveSwitchError, match="starts with 'PK'"):
        validate_live_credentials(s_pk)

    # Guard 4: live_enabled not recorded in DB
    s_ok = _settings_with(
        profile="live", enabled=True, broker="mock_ext", live_key="LIVE_KEY_99", live_secret="SEC"
    )
    with pytest.raises(LiveSwitchError, match="no active live_enabled"):
        make_broker(s_ok, None, conn=conn)  # type: ignore[arg-type]

    # Record live_enabled in DB and register a non-Alpaca live broker adapter
    record_live_enable(conn, broker="mock_ext", capital_usd=10000.0, gate_passed=True)
    assert live_status(conn).enabled is True
    register_live_broker("mock_ext", lambda _s, _h: mock)
    try:
        b = make_broker(s_ok, None, conn=conn)  # type: ignore[arg-type]
        assert b is mock
        assert mock.verified_mode == "live"

        # Guard 5: kill switch halts live broker creation too
        record_halt(conn, reason="test_halt", profile="live")
        with pytest.raises(LiveSwitchError, match="HALTED"):
            make_broker(s_ok, None, conn=conn)  # type: ignore[arg-type]
        record_resume(conn, reason="test_resume", profile="live")

        # Disable reverts DB state
        record_live_disable(conn)
        assert live_status(conn).enabled is False
    finally:
        _LIVE_BROKERS.pop("mock_ext", None)


def test_enable_live_interactive_requires_exact_phrase() -> None:
    s = _settings_with(
        profile="live", enabled=True, broker="mock_ext", live_key="LIVE_KEY_99", live_secret="SEC"
    )
    conn = _FakeConn()
    # Gate fails (empty DB) -> refuses without --override-gate
    with pytest.raises(LiveSwitchError, match="go-live gate FAILED"):
        enable_live_interactive(
            conn, s, prompt_fn=lambda _: confirmation_phrase(s.config.go_live.initial_capital_usd)
        )

    # Wrong phrase -> refuses even with override
    with pytest.raises(LiveSwitchError, match="confirmation phrase"):
        enable_live_interactive(
            conn, s, override_gate=True, override_reason="manual test", prompt_fn=lambda _: "WRONG"
        )

    # Exact phrase with override -> records live_enabled
    eid = enable_live_interactive(
        conn,
        s,
        override_gate=True,
        override_reason="manual test",
        prompt_fn=lambda _: confirmation_phrase(s.config.go_live.initial_capital_usd),
    )
    assert eid >= 1
    assert live_status(conn).enabled is True
    assert live_status(conn).overridden is True


# ---------------------------------------------------------------- 4. Kill switch & execution guard
def test_kill_switch_cancel_flatten_resume_and_submit_guard(monkeypatch) -> None:
    s = _settings_with(profile="paper")
    conn = _FakeConn()
    monkeypatch.setattr("qt.go_live.kill.alerts.alert", lambda *a, **k: None)

    broker = _MockLiveBroker(
        positions=[{"symbol": "AAPL", "qty": "5"}, {"symbol": "BTC/USD", "qty": "0.1"}],
        open_orders=[{"id": "ord-1", "symbol": "MSFT"}, {"id": "ord-2", "symbol": "NVDA"}],
    )

    # Default kill switch: cancels open orders, does NOT flatten positions
    res = trigger_kill_switch(conn, s, broker=broker, reason="panic_test")
    assert res["halted"] is True
    assert res["canceled_orders"] == 2
    assert res["flattened_positions"] == 0
    assert len(broker.submitted) == 0
    assert is_halted(conn) is True
    assert halt_status(conn).reason == "panic_test"

    # While halted, execution._submit submits ZERO orders
    out = exec_cycle._submit(
        conn,
        broker,
        asset_id=1,
        proposed_id=10,
        kind="entry",
        decision=Decimal("100"),
        arrival=Decimal("100"),
        run_id="r1",
        symbol="AAPL",
        side="buy",
        qty=Decimal("1"),
        type="limit",
        tif="day",
        limit_price=Decimal("100"),
        client_order_id="qt-10-entry-0",
    )
    assert out is None
    assert len(broker.submitted) == 0

    # Lightweight resume clears halt and allows _submit again
    res_r = resume_trading(conn, s, reason="dom_ready")
    assert res_r["halted"] is False
    assert is_halted(conn) is False
    out2 = exec_cycle._submit(
        conn,
        broker,
        asset_id=1,
        proposed_id=11,
        kind="entry",
        decision=Decimal("100"),
        arrival=Decimal("100"),
        run_id="r2",
        symbol="AAPL",
        side="buy",
        qty=Decimal("1"),
        type="limit",
        tif="day",
        limit_price=Decimal("100"),
        client_order_id="qt-11-entry-0",
    )
    assert out2 is not None
    assert len(broker.submitted) == 1

    # Kill switch with --flatten submits closing market orders for every open position
    broker.submitted.clear()
    res_f = trigger_kill_switch(conn, s, broker=broker, reason="flatten_test", flatten=True)
    assert res_f["flattened_positions"] == 2
    assert {o["symbol"] for o in broker.submitted} == {"AAPL", "BTC/USD"}
    assert all(o["side"] == "sell" and o["type"] == "market" for o in broker.submitted)
    assert {e["type"] for e in conn.risk_events} >= {KILL_TRIGGERED, KILL_RESUMED}
