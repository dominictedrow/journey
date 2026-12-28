"""Unit and mocked-broker test suite for Task S3 (src/live/orders.py)."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from src.live.orders import (
    ALPACA_PAPER_BASE_URL,
    AlpacaPaperClient,
    BrokerConnectionError,
    BrokerRejectError,
    OpenTradeLedger,
    OrderExecutor,
    OrderIntent,
    PaperLockError,
    build_entry_order_payload,
    compute_day14_deadline,
    is_crypto_symbol,
    load_order_rules,
    make_client_order_id,
    normalize_symbol,
    round_price_for_role,
    validate_paper_account,
    validate_paper_key_id,
    validate_paper_url,
)


class FakeBroker:
    """In-memory mock broker tracking call sequence for cancel-before-close assertions."""

    def __init__(
        self,
        *,
        account_number: str = "PA3TEST001",
        equity: str = "100000.00",
        assets: dict[str, dict[str, Any]] | None = None,
        positions: list[dict[str, Any]] | None = None,
        open_orders: list[dict[str, Any]] | None = None,
        cancel_effect: str = "immediate",  # "immediate" | "delayed" | "stuck" | "fill_position_on_cancel"
        submit_error: Exception | None = None,
    ) -> None:
        self.account = {"account_number": account_number, "equity": equity, "status": "ACTIVE"}
        self.assets = assets or {}
        self.positions = [dict(p) for p in (positions or [])]
        self.open_orders = [dict(o) for o in (open_orders or [])]
        self.orders_by_cid: dict[str, dict[str, Any]] = {}
        self.submitted_payloads: list[dict[str, Any]] = []
        self.canceled_ids: list[str] = []
        self.events: list[str] = []
        self.cancel_effect = cancel_effect
        self.submit_error = submit_error
        self._cancel_poll_counts: dict[str, int] = {}
        self._next_id = 1

    def get_account(self) -> dict[str, Any]:
        return dict(self.account)

    def get_positions(self) -> list[dict[str, Any]]:
        return [dict(p) for p in self.positions]

    def get_asset(self, symbol: str) -> dict[str, Any]:
        key = symbol.strip().upper()
        if key in self.assets:
            return dict(self.assets[key])
        return {
            "symbol": key,
            "class": "crypto" if "/" in key else "us_equity",
            "tradable": True,
            "status": "active",
            "shortable": True,
            "easy_to_borrow": True,
        }

    def get_open_orders(self) -> list[dict[str, Any]]:
        if self.cancel_effect == "delayed":
            remaining: list[dict[str, Any]] = []
            for o in self.open_orders:
                oid = str(o["id"])
                if oid in self._cancel_poll_counts:
                    self._cancel_poll_counts[oid] += 1
                    if self._cancel_poll_counts[oid] >= 3:
                        continue
                copy_o = dict(o)
                if "legs" in o and isinstance(o["legs"], list):
                    kept_legs: list[dict[str, Any]] = []
                    for leg in o["legs"]:
                        lid = str(leg["id"])
                        if lid in self._cancel_poll_counts:
                            self._cancel_poll_counts[lid] += 1
                            if self._cancel_poll_counts[lid] >= 3:
                                continue
                        kept_legs.append(dict(leg))
                    copy_o["legs"] = kept_legs
                    if not kept_legs and str(o.get("status", "")).lower() in ("filled", "closed"):
                        continue
                remaining.append(copy_o)
            self.open_orders = remaining
            return [dict(o) for o in self.open_orders]
        return [dict(o) for o in self.open_orders]

    def get_order(self, order_id: str) -> dict[str, Any] | None:
        for o in self.orders_by_cid.values():
            if str(o.get("id")) == order_id:
                return dict(o)
        for o in self.open_orders:
            if str(o.get("id")) == order_id:
                return dict(o)
        return None

    def get_order_by_client_id(self, client_order_id: str) -> dict[str, Any] | None:
        found = self.orders_by_cid.get(client_order_id)
        return dict(found) if found is not None else None

    def submit_order(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.events.append(f"submit:{payload['symbol']}:{payload['side']}:{payload['type']}")
        if self.submit_error is not None:
            raise self.submit_error
        cid = str(payload["client_order_id"])
        if cid in self.orders_by_cid:
            return dict(self.orders_by_cid[cid])
        oid = f"ord-{self._next_id}"
        self._next_id += 1
        order = {**payload, "id": oid, "status": "new"}
        self.submitted_payloads.append(dict(payload))
        self.orders_by_cid[cid] = order
        self.open_orders.append(dict(order))
        return dict(order)

    def cancel_order(self, order_id: str) -> bool:
        self.events.append(f"cancel:{order_id}")
        self.canceled_ids.append(order_id)
        if self.cancel_effect == "stuck":
            return True
        if self.cancel_effect == "delayed":
            self._cancel_poll_counts.setdefault(order_id, 0)
            return True
        # Remove top-level or nested leg
        new_open: list[dict[str, Any]] = []
        for o in self.open_orders:
            if str(o.get("id")) == order_id:
                continue
            if "legs" in o and isinstance(o["legs"], list):
                kept_legs = [leg for leg in o["legs"] if str(leg.get("id")) != order_id]
                copy_o = dict(o)
                copy_o["legs"] = kept_legs
                if kept_legs or str(o.get("status", "")).lower() not in ("filled", "closed"):
                    new_open.append(copy_o)
            else:
                new_open.append(o)
        self.open_orders = new_open
        if self.cancel_effect == "fill_position_on_cancel":
            # Simulate a racing TP/SL leg filling right before cancel took effect.
            self.positions = []
        return True


def _executor(broker: FakeBroker, tmp_path: Path) -> OrderExecutor:
    return OrderExecutor(
        broker,
        ledger_path=tmp_path / "open_trades.json",
        sleep_fn=lambda _s: None,
        cancel_wait_attempts=5,
        cancel_wait_seconds=0.0,
    )


# ---------------------------------------------------------------------- Hard paper lock
def test_paper_lock_url_and_keys() -> None:
    assert ALPACA_PAPER_BASE_URL == "https://paper-api.alpaca.markets"
    assert validate_paper_url("https://paper-api.alpaca.markets/") == ALPACA_PAPER_BASE_URL

    for bad_url in (
        "",
        "https://api.alpaca.markets",
        "https://api.alpaca.markets/v2/account",
        "https://api.alpaca.markets/?fake=paper-",
        "http://paper-api.alpaca.markets",
        "https://evil.example.com/paper-api.alpaca.markets",
        "https://user:pass@paper-api.alpaca.markets",
        "https://paper-api.alpaca.markets:8443",
    ):
        with pytest.raises(PaperLockError):
            validate_paper_url(bad_url)

    for bad_key in ("", "   ", "AK1234567890", "pk1234567890", "LIVEKEY"):
        with pytest.raises(PaperLockError) as exc_info:
            validate_paper_key_id(bad_key)
        if bad_key.strip():
            assert bad_key.strip() not in str(exc_info.value)

    assert validate_paper_key_id("PKTEST123") == "PKTEST123"
    assert validate_paper_account({"account_number": "PA3ABC"})["account_number"] == "PA3ABC"

    for bad_acct in ({}, {"account_number": ""}, {"account_number": "LA999"}, {"account_number": "123456"}):
        with pytest.raises(PaperLockError):
            validate_paper_account(bad_acct)


def test_client_rejects_live_inputs_and_redacts_secrets() -> None:
    with pytest.raises(PaperLockError):
        AlpacaPaperClient("AKLIVEKEY123", "supersecret")
    with pytest.raises(PaperLockError):
        AlpacaPaperClient("PKPAPER123", "supersecret", base_url="https://api.alpaca.markets")
    with pytest.raises(PaperLockError):
        AlpacaPaperClient("PKPAPER123", "")

    client = AlpacaPaperClient("PKPAPERSECRETKEY", "TOPSECRETVALUE")
    try:
        rendered = repr(client)
        assert "PKPAPERSECRETKEY" not in rendered
        assert "TOPSECRETVALUE" not in rendered
        assert "redacted" in rendered
    finally:
        client.close()


def test_client_from_env_rejects_live_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APCA_API_BASE_URL", "https://api.alpaca.markets")
    monkeypatch.setenv("ALPACA_API_KEY_ID", "PKTEST123")
    monkeypatch.setenv("ALPACA_API_SECRET_KEY", "SECRET123")
    with pytest.raises(PaperLockError):
        AlpacaPaperClient.from_env()


def test_load_order_rules_blocks_live_config(tmp_path: Path) -> None:
    bad_cfg = tmp_path / "rules.yaml"
    bad_cfg.write_text(
        yaml.safe_dump(
            {
                "broker": {
                    "mode": "paper_only",
                    "live_trading_enabled": True,
                    "alpaca_paper_base_url": ALPACA_PAPER_BASE_URL,
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(PaperLockError):
        load_order_rules(bad_cfg)


def test_executor_rejects_non_pa_account(tmp_path: Path) -> None:
    broker = FakeBroker(account_number="LA999999")
    ex = _executor(broker, tmp_path)
    intent = OrderIntent(
        symbol="AAPL",
        side="buy",
        qty=10,
        entry_price="150.00",
        take_profit="160.00",
        stop_loss="145.00",
    )
    with pytest.raises(PaperLockError):
        ex.open_position(intent)
    with pytest.raises(PaperLockError):
        ex.close_position_day14("AAPL")
    with pytest.raises(PaperLockError):
        ex.close_due_positions()
    assert broker.submitted_payloads == []


# ---------------------------------------------------------------------- Rounding & Day-14 calendar
def test_decimal_rounding_and_symbol_helpers() -> None:
    assert round_price_for_role("100.129", "buy_limit", "us_equity") == Decimal("100.12")
    assert round_price_for_role("100.121", "sell_limit", "us_equity") == Decimal("100.13")
    assert round_price_for_role("95.121", "sell_stop", "us_equity") == Decimal("95.13")
    assert round_price_for_role("105.129", "buy_stop", "us_equity") == Decimal("105.12")
    assert round_price_for_role("0.45678", "buy_limit", "us_equity") == Decimal("0.4567")
    assert round_price_for_role("95123.459", "buy_limit", "crypto", "0.05") == Decimal("95123.45")

    assert normalize_symbol("btc/usd") == "BTCUSD"
    assert is_crypto_symbol("BTC/USD") is True
    assert is_crypto_symbol("USD") is False  # equity ETF ticker must not be treated as crypto
    assert is_crypto_symbol("BTCUSD", {"class": "crypto"}) is True


def test_day14_deadline_holidays_weekends_and_early_close() -> None:
    # MLK Day 2025-01-20 (Monday) -> rolls back to Friday 2025-01-17 close (21:00 UTC)
    mlk_entry = datetime(2025, 1, 6, 15, 0, tzinfo=UTC)
    assert compute_day14_deadline(mlk_entry, asset_class="us_equity") == datetime(
        2025, 1, 17, 21, 0, tzinfo=UTC
    )

    # Sunday 2027-01-10 -> rolls back to Friday 2027-01-08 close (21:00 UTC)
    sun_entry = datetime(2026, 12, 27, 16, 0, tzinfo=UTC)
    assert compute_day14_deadline(sun_entry, asset_class="us_equity") == datetime(
        2027, 1, 8, 21, 0, tzinfo=UTC
    )

    # Christmas Day 2025-12-25 (Thursday) -> rolls back to Wed 2025-12-24 13:00 ET early close (18:00 UTC)
    xmas_entry = datetime(2025, 12, 11, 15, 0, tzinfo=UTC)
    assert compute_day14_deadline(xmas_entry, asset_class="us_equity") == datetime(
        2025, 12, 24, 18, 0, tzinfo=UTC
    )

    # July 4, 2026 (Saturday; observed Fri July 3) -> rolls back to Thu 2026-07-02 close (20:00 UTC EDT)
    july_entry = datetime(2026, 6, 20, 15, 0, tzinfo=UTC)
    assert compute_day14_deadline(july_entry, asset_class="us_equity") == datetime(
        2026, 7, 2, 20, 0, tzinfo=UTC
    )

    # Crypto closes on exact Day-14 UTC even on Saturday
    crypto_entry = datetime(2025, 1, 4, 14, 30, tzinfo=UTC)
    assert compute_day14_deadline(crypto_entry, asset_class="crypto") == datetime(
        2025, 1, 18, 14, 30, tzinfo=UTC
    )

    with pytest.raises(ValueError):
        compute_day14_deadline(datetime(2025, 1, 4, 14, 30), asset_class="us_equity")


# ---------------------------------------------------------------------- Long stock lifecycle
def test_long_stock_open_bracket_and_close_cancels_leftovers_first(tmp_path: Path) -> None:
    broker = FakeBroker()
    ex = _executor(broker, tmp_path)
    entry_ts = datetime(2026, 12, 28, 15, 0, tzinfo=UTC)

    res = ex.open_position(
        OrderIntent(
            symbol="AAPL",
            side="buy",
            notional_usd="1505.00",
            entry_price="150.129",  # rounds DOWN -> 150.12
            take_profit="160.121",  # rounds UP -> 160.13
            stop_loss="145.121",  # rounds UP -> 145.13
            entry_time_utc=entry_ts,
            run_id="run-001",
        )
    )
    assert res.status == "submitted"
    assert res.qty == Decimal("10")
    assert res.entry_price == Decimal("150.12")
    assert res.take_profit == Decimal("160.13")
    assert res.stop_loss == Decimal("145.13")
    assert res.needs_watcher_exit is False

    payload = broker.submitted_payloads[0]
    assert payload["order_class"] == "bracket"
    assert payload["side"] == "buy"
    assert payload["type"] == "limit"
    assert payload["time_in_force"] == "gtc"
    assert payload["qty"] == "10"
    assert payload["limit_price"] == "150.12"
    assert payload["take_profit"] == {"limit_price": "160.13"}
    assert payload["stop_loss"] == {"stop_price": "145.13"}
    assert payload["client_order_id"] == res.client_order_id

    # Simulate restart by instantiating fresh OrderExecutor from persisted ledger
    broker.positions = [{"symbol": "AAPL", "side": "long", "qty": "10", "asset_class": "us_equity"}]
    broker.open_orders = [
        {"id": "tp-leg-1", "symbol": "AAPL", "side": "sell", "type": "limit", "status": "held"},
        {"id": "sl-leg-1", "symbol": "AAPL", "side": "sell", "type": "stop", "status": "new"},
    ]
    broker.events.clear()

    restarted_ex = _executor(broker, tmp_path)
    due_before = restarted_ex.close_due_positions(now_utc=datetime(2027, 1, 10, 12, 0, tzinfo=UTC))
    assert due_before == []

    # 2026-12-28 + 14 days = 2027-01-11 (Monday XNYS session, close 21:00 UTC)
    due = restarted_ex.close_due_positions(now_utc=datetime(2027, 1, 11, 21, 0, tzinfo=UTC))
    assert len(due) == 1
    close_res = due[0]
    assert close_res.status == "closing"
    assert close_res.side == "sell"
    assert close_res.qty == Decimal("10")
    assert set(close_res.canceled_order_ids) == {"tp-leg-1", "sl-leg-1"}

    # Strict ordering: BOTH leftover exits canceled BEFORE closing order submitted
    submit_idx = next(i for i, e in enumerate(broker.events) if e.startswith("submit:AAPL:sell:"))
    assert broker.events.index("cancel:tp-leg-1") < submit_idx
    assert broker.events.index("cancel:sl-leg-1") < submit_idx


def test_close_guards_against_stuck_cancel_and_fill_race(tmp_path: Path) -> None:
    # Case 1: leftover order refuses to cancel -> refuse to submit closing order
    stuck_broker = FakeBroker(
        positions=[{"symbol": "MSFT", "side": "long", "qty": "5", "asset_class": "us_equity"}],
        open_orders=[{"id": "sl-stuck", "symbol": "MSFT", "side": "sell", "type": "stop", "status": "new"}],
        cancel_effect="stuck",
    )
    ex_stuck = _executor(stuck_broker, tmp_path)
    res_stuck = ex_stuck.close_position_day14("MSFT")
    assert res_stuck.status == "cancel_failed"
    assert stuck_broker.submitted_payloads == []

    # Case 2: TP/SL leg fills while canceling -> return already_flat, no closing sell submitted
    race_broker = FakeBroker(
        positions=[{"symbol": "NVDA", "side": "long", "qty": "3", "asset_class": "us_equity"}],
        open_orders=[{"id": "tp-race", "symbol": "NVDA", "side": "sell", "type": "limit", "status": "new"}],
        cancel_effect="fill_position_on_cancel",
    )
    ex_race = _executor(race_broker, tmp_path)
    res_race = ex_race.close_position_day14("NVDA")
    assert res_race.status == "already_flat"
    assert res_race.canceled_order_ids == ("tp-race",)
    assert race_broker.submitted_payloads == []

    # Case 3: delayed async cancel clears on 3rd poll, nested leg extracted
    delayed_broker = FakeBroker(
        positions=[{"symbol": "AMD", "side": "long", "qty": "8", "asset_class": "us_equity"}],
        open_orders=[
            {
                "id": "parent-1",
                "symbol": "AMD",
                "side": "buy",
                "status": "filled",
                "legs": [{"id": "child-sl", "symbol": "AMD", "side": "sell", "status": "new"}],
            }
        ],
        cancel_effect="delayed",
    )
    ex_delayed = _executor(delayed_broker, tmp_path)
    res_delayed = ex_delayed.close_position_day14("AMD")
    assert res_delayed.status == "closing"
    assert "child-sl" in res_delayed.canceled_order_ids


def test_close_recovers_in_flight_closing_order_on_restart(tmp_path: Path) -> None:
    broker = FakeBroker(
        positions=[{"symbol": "AAPL", "side": "long", "qty": "10", "asset_class": "us_equity"}],
        open_orders=[],
    )
    ex = _executor(broker, tmp_path)
    ledger = ex.ledger
    from src.live.orders import TradeLedgerEntry

    ledger.upsert(
        TradeLedgerEntry(
            normalized_symbol="AAPL",
            symbol="AAPL",
            asset_class="us_equity",
            side="buy",
            qty="10",
            entry_price="150.00",
            take_profit="160.00",
            stop_loss="145.00",
            entry_time_utc="2026-12-01T15:00:00+00:00",
            day14_deadline_utc="2026-12-15T21:00:00+00:00",
            client_order_id="open-1",
            status="closing",
            close_order_id="close-ord-99",
            close_client_order_id="pm2-close-aapl-sell-1",
            close_reason="day14_exit",
        )
    )
    broker.open_orders = [
        {
            "id": "close-ord-99",
            "symbol": "AAPL",
            "side": "sell",
            "qty": "10",
            "type": "market",
            "status": "accepted",
            "client_order_id": "pm2-close-aapl-sell-1",
        }
    ]
    res = ex.close_position_day14("AAPL")
    assert res.status == "closing"
    assert res.recovered_existing is True
    assert broker.canceled_ids == []
    assert broker.submitted_payloads == []


# ---------------------------------------------------------------------- Short stock lifecycle & guards
def test_short_stock_open_close_and_rule_rejections(tmp_path: Path) -> None:
    broker = FakeBroker(equity="100000.00")
    ex = _executor(broker, tmp_path)

    # Exact 3% cap ($3,000 on $100,000 equity) passes
    res = ex.open_position(
        OrderIntent(
            symbol="TSLA",
            side="sell",
            qty=10,
            entry_price="299.991",  # rounds UP -> 300.00
            take_profit="279.999",  # rounds DOWN -> 279.99
            stop_loss="310.009",  # rounds DOWN -> 310.00
            entry_time_utc=datetime(2026, 12, 28, 15, 0, tzinfo=UTC),
        )
    )
    assert res.status == "submitted"
    assert res.entry_price == Decimal("300.00")
    assert res.take_profit == Decimal("279.99")
    assert res.stop_loss == Decimal("310.00")
    payload = broker.submitted_payloads[0]
    assert payload["order_class"] == "bracket"
    assert payload["side"] == "sell"
    assert payload["take_profit"] == {"limit_price": "279.99"}
    assert payload["stop_loss"] == {"stop_price": "310.00"}

    # Close short position (Alpaca returns negative qty & side='short')
    broker.positions = [{"symbol": "TSLA", "side": "short", "qty": "-10", "asset_class": "us_equity"}]
    broker.open_orders = [
        {"id": "short-tp", "symbol": "TSLA", "side": "buy", "type": "limit", "status": "held"},
        {"id": "short-sl", "symbol": "TSLA", "side": "buy", "type": "stop", "status": "new"},
    ]
    broker.events.clear()
    close_res = ex.close_position_day14("TSLA")
    assert close_res.status == "closing"
    assert close_res.side == "buy"
    assert close_res.qty == Decimal("10")
    submit_idx = next(i for i, e in enumerate(broker.events) if e.startswith("submit:TSLA:buy:"))
    assert broker.events.index("cancel:short-tp") < submit_idx
    assert broker.events.index("cancel:short-sl") < submit_idx

    # Reject < $2,000 equity
    low_eq_broker = FakeBroker(equity="1999.99")
    res_low = _executor(low_eq_broker, tmp_path / "low").open_position(
        OrderIntent("SPY", "sell", qty=1, entry_price="50.00", take_profit="45.00", stop_loss="55.00")
    )
    assert res_low.status == "rejected"
    assert res_low.reason == "short_equity_below_minimum"
    assert low_eq_broker.submitted_payloads == []

    # Reject non-ETB
    no_etb_broker = FakeBroker(
        equity="100000.00",
        assets={"GME": {"symbol": "GME", "class": "us_equity", "tradable": True, "shortable": True, "easy_to_borrow": False}},
    )
    res_etb = _executor(no_etb_broker, tmp_path / "etb").open_position(
        OrderIntent("GME", "sell", qty=10, entry_price="25.00", take_profit="20.00", stop_loss="28.00")
    )
    assert res_etb.status == "rejected"
    assert res_etb.reason == "asset_not_easy_to_borrow"

    # Reject non-shortable
    no_short_broker = FakeBroker(
        equity="100000.00",
        assets={"XYZ": {"symbol": "XYZ", "class": "us_equity", "tradable": True, "shortable": False, "easy_to_borrow": False}},
    )
    res_ns = _executor(no_short_broker, tmp_path / "ns").open_position(
        OrderIntent("XYZ", "sell", qty=10, entry_price="25.00", take_profit="20.00", stop_loss="28.00")
    )
    assert res_ns.status == "rejected"
    assert res_ns.reason == "asset_not_shortable"

    # Reject non-tradable
    no_tradable_broker = FakeBroker(
        equity="100000.00",
        assets={"HALT": {"symbol": "HALT", "class": "us_equity", "tradable": False, "shortable": True, "easy_to_borrow": True}},
    )
    res_nt = _executor(no_tradable_broker, tmp_path / "nt").open_position(
        OrderIntent("HALT", "sell", qty=10, entry_price="25.00", take_profit="20.00", stop_loss="28.00")
    )
    assert res_nt.status == "rejected"
    assert res_nt.reason == "asset_not_tradable"

    # Reject > 3% cap ($3,010 on $100,000 equity)
    cap_broker = FakeBroker(equity="100000.00")
    res_cap = _executor(cap_broker, tmp_path / "cap").open_position(
        OrderIntent("META", "sell", qty=10, entry_price="301.00", take_profit="280.00", stop_loss="315.00")
    )
    assert res_cap.status == "rejected"
    assert res_cap.reason == "short_cap_exceeded"
    assert cap_broker.submitted_payloads == []


# ---------------------------------------------------------------------- Crypto & other guards
def test_crypto_short_rejected_and_long_entry_close_work(tmp_path: Path) -> None:
    broker = FakeBroker(
        assets={
            "BTC/USD": {
                "symbol": "BTC/USD",
                "class": "crypto",
                "tradable": True,
                "status": "active",
                "shortable": False,
                "easy_to_borrow": False,
                "price_increment": "0.01",
                "min_trade_increment": "0.0001",
                "min_order_size": "0.0001",
            },
            "ETHUSD": {
                "symbol": "ETHUSD",
                "class": "crypto",
                "tradable": True,
                "status": "active",
                "shortable": False,
            },
        }
    )
    ex = _executor(broker, tmp_path)

    # Bearish crypto short rejected immediately
    res_short = ex.open_position(
        OrderIntent("BTC/USD", "sell", qty="0.1", entry_price="90000", take_profit="80000", stop_loss="95000")
    )
    assert res_short.status == "rejected"
    assert res_short.reason == "crypto_short_forbidden"
    assert broker.submitted_payloads == []

    # Crypto short without slash caught via asset metadata
    res_short_noslash = ex.open_position(
        OrderIntent("ETHUSD", "sell", qty="1", entry_price="3000", take_profit="2500", stop_loss="3200")
    )
    assert res_short_noslash.status == "rejected"
    assert res_short_noslash.reason == "crypto_short_forbidden"

    # Payload builder hard-raises ValueError for crypto shorts
    with pytest.raises(ValueError, match="Crypto short"):
        build_entry_order_payload(
            symbol="BTC/USD",
            side="sell",
            asset_class="crypto",
            qty=Decimal("0.1"),
            entry_price=Decimal("90000"),
            take_profit=Decimal("80000"),
            stop_loss=Decimal("95000"),
            client_order_id="cid-bad-crypto-short",
        )

    # Crypto long submits simple GTC limit entry (no bracket) & flags watcher exit
    res_long = ex.open_position(
        OrderIntent(
            "BTC/USD",
            "buy",
            qty="0.05678",  # rounds DOWN -> 0.0567
            entry_price="90000.009",
            take_profit="98000.001",
            stop_loss="86000.001",
            entry_time_utc=datetime(2026, 12, 27, 12, 0, tzinfo=UTC),
        )
    )
    assert res_long.status == "submitted"
    assert res_long.asset_class == "crypto"
    assert res_long.qty == Decimal("0.0567")
    assert res_long.needs_watcher_exit is True
    assert "order_class" not in broker.submitted_payloads[0]
    assert broker.submitted_payloads[0]["time_in_force"] == "gtc"

    # Close crypto long (Alpaca returns BTCUSD without slash in /v2/positions)
    broker.positions = [{"symbol": "BTCUSD", "side": "long", "qty": "0.0567", "asset_class": "crypto"}]
    broker.open_orders = [
        {"id": "crypto-sl-1", "symbol": "BTC/USD", "side": "sell", "type": "stop_limit", "status": "new"}
    ]
    broker.events.clear()
    close_res = ex.close_position_day14("BTC/USD")
    assert close_res.status == "closing"
    assert close_res.symbol == "BTC/USD"
    assert close_res.side == "sell"
    assert close_res.canceled_order_ids == ("crypto-sl-1",)
    assert broker.submitted_payloads[-1]["time_in_force"] == "gtc"
    assert broker.submitted_payloads[-1]["symbol"] == "BTC/USD"


def test_repeat_pick_disagreement_alt_lock_and_bad_bracket(tmp_path: Path) -> None:
    broker = FakeBroker(
        positions=[{"symbol": "BTCUSD", "side": "long", "qty": "0.1", "asset_class": "crypto"}],
        open_orders=[{"id": "open-msft", "symbol": "MSFT", "side": "buy", "status": "new"}],
    )
    ex = _executor(broker, tmp_path)

    # Repeat pick across normalized BTC/USD vs BTCUSD
    r1 = ex.open_position(
        OrderIntent("BTC/USD", "buy", qty="0.05", entry_price="90000", take_profit="99000", stop_loss="85000")
    )
    assert r1.status == "skipped" and r1.reason == "already_held"

    # Pending entry guard
    r2 = ex.open_position(
        OrderIntent("MSFT", "buy", qty=5, entry_price="400", take_profit="420", stop_loss="390")
    )
    assert r2.status == "skipped" and r2.reason == "pending_entry_exists"

    # Disagreement guard
    r3 = ex.open_position(
        OrderIntent(
            "AAPL",
            "buy",
            qty=5,
            entry_price="200",
            take_profit="215",
            stop_loss="190",
            ranker_direction="bullish",
            o1_direction="bearish",
        )
    )
    assert r3.status == "skipped" and r3.reason == "ranker_o1_disagreement"

    # Alt coin unlock guard
    r4 = ex.open_position(
        OrderIntent(
            "AVAX/USD",
            "buy",
            qty=10,
            entry_price="30",
            take_profit="36",
            stop_loss="27",
            is_alt_coin=True,
            crypto_risk_unlocked=False,
        )
    )
    assert r4.status == "skipped" and r4.reason == "alt_coin_locked"

    # Invalid bracket geometry (TP <= entry for long)
    r5 = ex.open_position(
        OrderIntent("AAPL", "buy", qty=5, entry_price="200", take_profit="200", stop_loss="190")
    )
    assert r5.status == "rejected" and "invalid_bracket_levels" in r5.reason
    assert broker.submitted_payloads == []


# ---------------------------------------------------------------------- HTTP transport & recovery
def test_http_client_idempotent_recovery_on_timeout_500_and_422(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    cid = make_client_order_id("open", "AAPL", "buy", tag="run1", fingerprint_parts=(10, "150.00"))
    state = {"post_calls": 0, "lookup_calls": 0, "mode": "timeout_then_found"}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "paper-api.alpaca.markets"
        assert request.headers["APCA-API-KEY-ID"] == "PKTESTKEY99"
        if request.url.path == "/v2/orders" and request.method == "POST":
            state["post_calls"] += 1
            if state["mode"] == "timeout_then_found":
                raise httpx.ReadTimeout("simulated drop")
            if state["mode"] == "500_then_retry":
                if state["post_calls"] == 1:
                    return httpx.Response(500, text="server error")
                return httpx.Response(200, json={"id": "ord-retry-ok", "client_order_id": cid, "status": "new"})
            if state["mode"] == "422_dup":
                return httpx.Response(422, json={"code": 40010001, "message": "client_order_id must be unique"})
            return httpx.Response(403, text="insufficient buying power")
        if request.url.path == "/v2/orders:by_client_order_id":
            state["lookup_calls"] += 1
            if state["mode"] == "timeout_then_found":
                return httpx.Response(200, json={"id": "ord-recovered-1", "client_order_id": cid, "status": "new"})
            if state["mode"] == "500_then_retry":
                return httpx.Response(404, json={"message": "not found"})
            if state["mode"] == "422_dup":
                return httpx.Response(200, json={"id": "ord-dup-1", "client_order_id": cid, "status": "accepted"})
        if request.url.path == "/v2/orders" and request.method == "GET":
            assert request.url.params.get("nested") == "false"
            return httpx.Response(200, json=[])
        if request.url.path.startswith("/v2/orders/") and request.method == "DELETE":
            return httpx.Response(422, text="order already canceled")
        return httpx.Response(404, text="not found")

    transport = httpx.MockTransport(handler)
    http_client = httpx.Client(transport=transport, follow_redirects=False)
    client = AlpacaPaperClient(
        "PKTESTKEY99",
        "VERYSECRETTOKEN88",
        http_client=http_client,
        max_retries=2,
        sleep_fn=lambda _s: None,
    )
    payload = {"symbol": "AAPL", "qty": "10", "side": "buy", "type": "limit", "time_in_force": "gtc", "client_order_id": cid}

    # 1. Timeout recovered via by_client_order_id without duplicate POST
    out1 = client.submit_order(payload)
    assert out1["id"] == "ord-recovered-1"
    assert state["post_calls"] == 1

    # 2. HTTP 500 -> lookup 404 -> retry POST with same client_order_id -> succeeds
    state.update({"post_calls": 0, "lookup_calls": 0, "mode": "500_then_retry"})
    out2 = client.submit_order(payload)
    assert out2["id"] == "ord-retry-ok"
    assert state["post_calls"] == 2

    # 3. HTTP 422 duplicate client_order_id -> recovered
    state.update({"post_calls": 0, "lookup_calls": 0, "mode": "422_dup"})
    out3 = client.submit_order(payload)
    assert out3["id"] == "ord-dup-1"
    assert state["post_calls"] == 1

    # 4. Non-retryable 403 -> BrokerRejectError without leaking secret
    state.update({"post_calls": 0, "lookup_calls": 0, "mode": "reject_403"})
    with pytest.raises(BrokerRejectError) as rej:
        client.submit_order(payload)
    assert rej.value.status == 403
    assert "VERYSECRETTOKEN88" not in str(rej.value)
    assert "PKTESTKEY99" not in str(rej.value)

    # 5. Crypto bracket rejected at REST client boundary too
    with pytest.raises(ValueError, match="order_class"):
        client.submit_order(
            {
                "symbol": "BTC/USD",
                "qty": "0.1",
                "side": "buy",
                "type": "limit",
                "order_class": "bracket",
                "client_order_id": "bad-crypto-bracket",
            }
        )

    # 6. get_open_orders requests nested=false; cancel treats 422 as already terminal
    assert client.get_open_orders() == []
    assert client.cancel_order("already-done-id") is True

    # 7. Keys never appeared in logs
    log_text = caplog.text
    assert "PKTESTKEY99" not in log_text
    assert "VERYSECRETTOKEN88" not in log_text
    http_client.close()


def test_ledger_reconcile_recovers_after_connection_drop(tmp_path: Path) -> None:
    broker = FakeBroker(submit_error=BrokerConnectionError("simulated network drop"))
    ledger_path = tmp_path / "open_trades.json"
    ex = OrderExecutor(broker, ledger_path=ledger_path, sleep_fn=lambda _s: None)

    res = ex.open_position(
        OrderIntent(
            symbol="GOOGL",
            side="buy",
            qty=4,
            entry_price="180.00",
            take_profit="195.00",
            stop_loss="172.00",
            entry_time_utc=datetime(2026, 12, 28, 15, 0, tzinfo=UTC),
            run_id="drop-run",
        )
    )
    assert res.status == "error"
    assert res.client_order_id is not None

    # Ledger persisted "submitting" record with Day-14 deadline before broker failure
    reloaded = OpenTradeLedger(ledger_path)
    entry = reloaded.get("GOOGL")
    assert entry is not None and entry.status == "submitting"
    assert json.loads(ledger_path.read_text(encoding="utf-8"))["trades"]["GOOGL"]["day14_deadline_utc"]

    # Later reconnect discovers order was actually accepted by broker
    broker.submit_error = None
    broker.orders_by_cid[res.client_order_id] = {
        "id": "ord-after-drop",
        "client_order_id": res.client_order_id,
        "symbol": "GOOGL",
        "status": "accepted",
    }
    transitions = ex.reconcile_ledger()
    assert transitions["GOOGL"] == "submitted"
    assert ex.ledger.get("GOOGL").order_id == "ord-after-drop"  # type: ignore[union-attr]


def test_subshare_fractional_equity_buy_uses_day_limit_and_watcher_exit(tmp_path: Path) -> None:
    broker = FakeBroker(equity="1000.00")
    ledger_path = tmp_path / "open_trades.json"
    ex = OrderExecutor(broker, ledger_path=ledger_path, sleep_fn=lambda _s: None)

    # $45 buy of $300 stock on $1,000 account -> 0.15 fractional DAY limit, needs_watcher_exit=True
    res = ex.open_position(
        OrderIntent(
            symbol="BKNG",
            side="buy",
            notional_usd="45.00",
            entry_price="300.00",
            take_profit="320.00",
            stop_loss="290.00",
            entry_time_utc=datetime(2026, 12, 28, 15, 0, tzinfo=UTC),
            run_id="frac-1k",
        )
    )
    assert res.status == "submitted"
    assert res.qty == Decimal("0.150000000")
    assert res.needs_watcher_exit is True
    sent = broker.submitted_payloads[-1]
    assert "order_class" not in sent
    assert sent["time_in_force"] == "day"
    assert sent["type"] == "limit"

    # >= 1 whole share ($250 on $100 stock -> 2 shares) still uses native whole-share OCO bracket!
    res_whole = ex.open_position(
        OrderIntent(
            symbol="DIS",
            side="buy",
            notional_usd="250.00",
            entry_price="100.00",
            take_profit="108.00",
            stop_loss="95.00",
            entry_time_utc=datetime(2026, 12, 28, 15, 0, tzinfo=UTC),
            run_id="whole-1k",
        )
    )
    assert res_whole.status == "submitted"
    assert res_whole.qty == Decimal("2")
    assert res_whole.needs_watcher_exit is False
    assert broker.submitted_payloads[-1]["order_class"] == "bracket"
