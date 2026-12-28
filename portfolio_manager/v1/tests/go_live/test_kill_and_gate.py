"""Targeted unit tests for Wave 2 go-live kill switch & gate hardening."""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Any

import numpy as np
import pytest

from qt.common import config
from qt.execution.broker import BrokerReject
from qt.go_live.gate import _load_ic_and_backtest, _load_spy, _source_priority_order_sql
from qt.go_live.kill import trigger_kill_switch


# ---------------------------------------------------------------- helpers
class _Cursor:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[tuple[Any, ...]]:
        return list(self._rows)


class _HaltConn:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []
        self.commits = 0

    def commit(self) -> None:
        self.commits += 1

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> _Cursor:
        q = " ".join(sql.split()).lower()
        if q.startswith("insert into risk_events"):
            eid = len(self.events) + 1
            d = params[1].obj if hasattr(params[1], "obj") else dict(params[1])
            self.events.append((params[0], d))
            return _Cursor([(eid,)])
        raise AssertionError(f"unexpected SQL: {sql}")


class _RecordingKillBroker:
    """Stub broker supporting async cancel settlement and per-symbol submit failures."""

    def __init__(
        self,
        *,
        positions: list[dict[str, Any]],
        open_orders: list[dict[str, Any]] | None = None,
        polls_until_clear: int = 0,
        fail_symbols: set[str] | None = None,
    ) -> None:
        self._positions = list(positions)
        self._open = list(open_orders or [])
        self._polls_remaining = polls_until_clear
        self._fail_symbols = set(fail_symbols or ())
        self.cancel_all_calls = 0
        self.open_orders_polls = 0
        self.submitted: list[dict[str, Any]] = []

    def verify_mode(self, expected: str) -> dict[str, Any]:
        return {"account_number": "PA0000001", "mode": expected}

    def account(self) -> dict[str, Any]:
        return {"equity": "10000.00", "cash": "10000.00"}

    def positions(self) -> list[dict[str, Any]]:
        return list(self._positions)

    def asset(self, symbol: str) -> dict[str, Any]:
        return {"symbol": symbol}

    def open_orders(self) -> list[dict[str, Any]]:
        self.open_orders_polls += 1
        if self._polls_remaining > 0:
            self._polls_remaining -= 1
            return list(self._open)
        self._open.clear()
        return []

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
        if self._open:
            raise BrokerReject(403, "insufficient qty available (locked by open order)")
        if symbol in self._fail_symbols:
            raise BrokerReject(422, f"rejected {symbol}")
        order = {
            "id": f"ord-{len(self.submitted) + 1}",
            "symbol": symbol,
            "side": side,
            "qty": str(qty),
            "type": type,
            "time_in_force": tif,
            "client_order_id": client_order_id,
        }
        self.submitted.append(order)
        return order

    def cancel(self, order_id: str) -> None:
        self._open = [o for o in self._open if o["id"] != order_id]

    def cancel_all(self) -> int:
        self.cancel_all_calls += 1
        n = len(self._open)
        if self._polls_remaining == 0:
            self._open.clear()
        return n

    def cancel_all_for(self, symbol: str) -> int:
        return 0

    def fills(self, after: datetime, page_token: str | None = None) -> list[dict[str, Any]]:
        return []

    def latest_quotes(self, symbols: list[str]) -> dict[str, dict[str, Any]]:
        return {}


# ---------------------------------------------------------------- kill.py tests
def test_kill_flatten_crypto_asset_class_without_slash_uses_gtc(monkeypatch) -> None:
    s = config.load(profile="paper")
    conn = _HaltConn()
    monkeypatch.setattr("qt.go_live.kill.alerts.alert", lambda *a, **k: None)

    broker = _RecordingKillBroker(
        positions=[
            {"symbol": "BTCUSD", "asset_class": "crypto", "qty": "0.25"},
            {"symbol": "ETH/USD", "qty": "1.5"},
            {"symbol": "AAPL", "asset_class": "us_equity", "qty": "10"},
            {"symbol": "SHORT", "asset_class": "us_equity", "qty": "-3"},
        ]
    )

    res = trigger_kill_switch(conn, s, broker=broker, flatten=True, sleep=lambda _: None)
    assert res["flattened_positions"] == 4
    assert res["failed_symbols"] == []
    assert res["errors"] == []

    by_sym = {o["symbol"]: o for o in broker.submitted}
    assert by_sym["BTCUSD"]["time_in_force"] == "gtc"
    assert by_sym["BTCUSD"]["side"] == "sell"
    assert by_sym["ETH/USD"]["time_in_force"] == "gtc"
    assert by_sym["AAPL"]["time_in_force"] == "day"
    assert by_sym["SHORT"]["time_in_force"] == "day"
    assert by_sym["SHORT"]["side"] == "buy"


def test_kill_flatten_waits_for_cancel_all_settlement(monkeypatch) -> None:
    s = config.load(profile="paper")
    conn = _HaltConn()
    monkeypatch.setattr("qt.go_live.kill.alerts.alert", lambda *a, **k: None)

    slept: list[float] = []
    broker = _RecordingKillBroker(
        positions=[{"symbol": "AAPL", "asset_class": "us_equity", "qty": "5"}],
        open_orders=[{"id": "stop-1", "symbol": "AAPL"}],
        polls_until_clear=2,  # open on poll 1 and poll 2, cleared on poll 3
    )

    res = trigger_kill_switch(conn, s, broker=broker, flatten=True, sleep=slept.append)
    assert res["canceled_orders"] == 1
    assert res["flattened_positions"] == 1
    assert res["failed_symbols"] == []
    assert res["errors"] == []
    assert broker.open_orders_polls == 3
    assert len(slept) == 2


def test_kill_flatten_isolates_per_position_failures_and_reports_failed_symbols(
    monkeypatch,
) -> None:
    s = config.load(profile="paper")
    conn = _HaltConn()
    sent_alerts: list[tuple[Any, ...]] = []
    monkeypatch.setattr("qt.go_live.kill.alerts.alert", lambda *a, **k: sent_alerts.append(a))

    broker = _RecordingKillBroker(
        positions=[
            {"symbol": "AAPL", "asset_class": "us_equity", "qty": "5"},
            {"symbol": "BADSYM", "asset_class": "us_equity", "qty": "2"},
            {"symbol": "BTCUSD", "asset_class": "crypto", "qty": "0.1"},
        ],
        fail_symbols={"BADSYM"},
    )

    res = trigger_kill_switch(conn, s, broker=broker, flatten=True, sleep=lambda _: None)
    assert res["halted"] is True
    assert res["flattened_positions"] == 2
    assert res["failed_symbols"] == ["BADSYM"]
    assert len(res["errors"]) == 1 and "BADSYM" in res["errors"][0]
    assert {o["symbol"] for o in broker.submitted} == {"AAPL", "BTCUSD"}
    assert any("failed_symbols=BADSYM" in str(a[3]) for a in sent_alerts)


# ---------------------------------------------------------------- gate.py tests
class _SpyCaptureConn:
    def __init__(self, rows: list[tuple[date, float]]) -> None:
        self._rows = rows
        self.queries: list[tuple[str, tuple[Any, ...]]] = []

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> _Cursor:
        self.queries.append((sql, params))
        q = " ".join(sql.split()).lower()
        if "from assets" in q:
            return _Cursor([(42,)])
        if "from raw_prices" in q:
            assert len(params) == 3  # keeps (aid, start, asof) 3-tuple contract
            return _Cursor(self._rows)
        raise AssertionError(f"unexpected SQL: {sql}")


def test_load_spy_filters_1d_and_deduplicates_by_source_priority() -> None:
    conn = _SpyCaptureConn(
        rows=[(date(2026, 9, 1), 500.0), (date(2026, 9, 2), 502.5)]
    )
    series = _load_spy(
        conn,
        "SPY",
        date(2026, 9, 1),
        date(2026, 9, 2),
        source_priority=["alpaca", "yfinance"],
    )
    assert len(series) == 2
    assert float(series.iloc[0]) == 500.0

    raw_sql, raw_params = conn.queries[1]
    norm_sql = " ".join(raw_sql.split())
    assert "timeframe = '1d'" in norm_sql
    assert "DISTINCT ON (date(ts AT TIME ZONE 'America/New_York'))" in norm_sql
    assert (
        "array_position(ARRAY['alpaca', 'yfinance']::text[], source) ASC NULLS LAST, ts DESC"
        in norm_sql
    )
    assert raw_params == (42, date(2026, 9, 1), date(2026, 9, 2))


def test_source_priority_order_sql_rejects_unsafe_source_names() -> None:
    with pytest.raises(ValueError, match="invalid source name"):
        _source_priority_order_sql(["alpaca", "bad'; DROP TABLE raw_prices;--"])


class _IcCaptureConn:
    def __init__(
        self,
        *,
        activation_row: tuple[Any, ...] | None,
        ic_rows: list[tuple[date, float, float]],
    ) -> None:
        self._activation_row = activation_row
        self._ic_rows = ic_rows
        self.queries: list[tuple[str, tuple[Any, ...]]] = []

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> _Cursor:
        self.queries.append((sql, params))
        q = " ".join(sql.split()).lower()
        if "from model_activation" in q:
            return _Cursor([self._activation_row] if self._activation_row is not None else [])
        if "from meta_scores" in q:
            return _Cursor(self._ic_rows)
        raise AssertionError(f"unexpected SQL: {sql}")


def test_load_ic_and_backtest_filters_triple_barrier_active_model_and_latest_run() -> None:
    s = config.load(profile="paper")
    rng = np.random.default_rng(11)
    ic_rows: list[tuple[date, float, float]] = []
    for day in (date(2026, 9, 1), date(2026, 9, 2), date(2026, 9, 3)):
        x = rng.normal(size=10)
        y = x + rng.normal(scale=0.25, size=10)
        for xi, yi in zip(x, y, strict=True):
            ic_rows.append((day, float(xi), float(yi)))

    conn = _IcCaptureConn(
        activation_row=({"spearman_ic": 0.06, "worst_dd": 0.12}, "meta_lgbm", 3),
        ic_rows=ic_rows,
    )
    mean_ic, se_ic, bt_ic, bt_dd = _load_ic_and_backtest(
        conn, date(2026, 9, 1), date(2026, 9, 3), s.config.go_live
    )

    assert mean_ic is not None and mean_ic > 0.5
    assert se_ic is not None and se_ic >= 0.0
    assert bt_ic == pytest.approx(0.06)
    assert bt_dd == pytest.approx(0.12)

    meta_sql, meta_params = conn.queries[1]
    norm = " ".join(meta_sql.split())
    assert "l.label_name = 'triple_barrier'" in norm
    assert (
        "l.version = (SELECT max(version) FROM labels WHERE label_name = 'triple_barrier')"
        in norm
    )
    assert "WHERE m.model = %s AND m.version = %s" in norm
    assert "DISTINCT ON (date(m.asof AT TIME ZONE 'America/New_York'), m.asset_id)" in norm
    assert "ORDER BY d ASC, m.asset_id ASC, m.asof DESC, m.run_id DESC" in norm
    assert meta_params == ("meta_lgbm", 3, date(2026, 9, 1), date(2026, 9, 3))


def test_load_ic_and_backtest_without_active_model_falls_back_cleanly() -> None:
    s = config.load(profile="paper")
    conn = _IcCaptureConn(activation_row=None, ic_rows=[])

    mean_ic, se_ic, bt_ic, bt_dd = _load_ic_and_backtest(
        conn, date(2026, 9, 1), date(2026, 9, 3), s.config.go_live
    )
    assert (mean_ic, se_ic, bt_ic) == (None, None, None)
    assert bt_dd == pytest.approx(s.config.go_live.gate.default_backtest_worst_dd)

    meta_sql, meta_params = conn.queries[1]
    norm = " ".join(meta_sql.split())
    assert "l.label_name = 'triple_barrier'" in norm
    assert "m.model = %s" not in norm
    assert meta_params == (date(2026, 9, 1), date(2026, 9, 3))
