"""Comprehensive tests for Wave 1 Task S4: 24/7 Alpaca paper crypto exit watcher."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from src.live.watcher import (
    ALPACA_DATA_BASE_URL,
    ALPACA_PAPER_BASE_URL,
    AlpacaPaperCryptoClient,
    BrokerConnectionError,
    CryptoExitWatcher,
    PaperLockError,
    WatchedCryptoPosition,
    WatcherConfig,
    compute_stop_limit_prices,
    normalize_symbol,
    validate_paper_account,
    validate_paper_key_id,
    validate_paper_url,
)

T0 = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
DAY14 = T0 + timedelta(days=14)


def _btc_position(
    *,
    qty: str = "0.50",
    entry: str = "100000.00",
    tp: str = "108000.00",
    sl: str = "95000.00",
    opened_at: datetime = T0,
    day14: datetime = DAY14,
) -> WatchedCryptoPosition:
    return WatchedCryptoPosition(
        symbol="BTC/USD",
        qty=Decimal(qty),
        entry_price=Decimal(entry),
        take_profit_price=Decimal(tp),
        stop_loss_price=Decimal(sl),
        opened_at_utc=opened_at,
        day14_exit_utc=day14,
    )


class FakeCryptoBroker:
    """In-memory Alpaca paper crypto broker fake with call-order log and fault injection."""

    def __init__(
        self,
        *,
        account_number: str = "PA3TEST001",
        positions: list[dict[str, Any]] | None = None,
        quotes: dict[str, dict[str, Any]] | None = None,
        price_increment: str = "0.01",
        min_trade_increment: str = "0.00000001",
    ) -> None:
        self.account_number = account_number
        self.positions: dict[str, dict[str, Any]] = {}
        for p in positions or []:
            self.positions[normalize_symbol(str(p["symbol"]))] = dict(p)
        self.orders: dict[str, dict[str, Any]] = {}
        self.quotes: dict[str, dict[str, Any]] = {
            normalize_symbol(k): dict(v) for k, v in (quotes or {}).items()
        }
        self.price_increment = price_increment
        self.min_trade_increment = min_trade_increment
        self.call_log: list[str] = []
        self.submitted_payloads: list[dict[str, Any]] = []
        self.canceled_ids: list[str] = []
        self._seq = 0

        # Fault & race hooks
        self.fault_queues: dict[str, list[Exception]] = {}
        self.cancel_pending_polls: dict[str, int] = {}
        self.on_cancel_hook: Any = None
        self.fill_exit_on_submit: bool = True
        self.always_keep_cancel_open: bool = False

    def _maybe_fail(self, method: str) -> None:
        q = self.fault_queues.get(method)
        if q:
            raise q.pop(0)

    def _next_id(self, prefix: str = "ord") -> str:
        self._seq += 1
        return f"{prefix}-{self._seq}"

    def set_bid(self, symbol: str, bid: str | Decimal, ask: str | Decimal | None = None) -> None:
        b = str(bid)
        a = str(ask if ask is not None else Decimal(b) + Decimal("10.00"))
        self.quotes[normalize_symbol(symbol)] = {"symbol": symbol, "bid": b, "ask": a}

    def get_account(self) -> dict[str, Any]:
        self.call_log.append("get_account")
        self._maybe_fail("get_account")
        return {"account_number": self.account_number, "status": "ACTIVE", "equity": "10000.00"}

    def get_positions(self) -> list[dict[str, Any]]:
        self.call_log.append("get_positions")
        self._maybe_fail("get_positions")
        return [dict(p) for p in self.positions.values() if Decimal(str(p["qty"])) != 0]

    def get_open_orders(self) -> list[dict[str, Any]]:
        self.call_log.append("get_open_orders")
        self._maybe_fail("get_open_orders")
        terminal = {"filled", "canceled", "expired", "rejected", "stopped", "replaced"}
        return [dict(o) for o in self.orders.values() if str(o["status"]).lower() not in terminal]

    def get_order(self, order_id: str) -> dict[str, Any] | None:
        self.call_log.append(f"get_order:{order_id}")
        self._maybe_fail("get_order")
        order = self.orders.get(order_id)
        if order is None:
            return None
        if order["status"] == "pending_cancel" and not self.always_keep_cancel_open:
            rem = self.cancel_pending_polls.get(order_id, 0)
            if rem > 0:
                self.cancel_pending_polls[order_id] = rem - 1
            else:
                order["status"] = "canceled"
        return dict(order)

    def get_order_by_client_id(self, client_order_id: str) -> dict[str, Any] | None:
        self.call_log.append(f"get_order_by_client_id:{client_order_id}")
        self._maybe_fail("get_order_by_client_id")
        for order in self.orders.values():
            if order.get("client_order_id") == client_order_id:
                return dict(order)
        return None

    def get_asset(self, symbol: str) -> dict[str, Any]:
        self.call_log.append(f"get_asset:{symbol}")
        self._maybe_fail("get_asset")
        return {
            "symbol": symbol,
            "class": "crypto",
            "tradable": True,
            "status": "active",
            "price_increment": self.price_increment,
            "min_trade_increment": self.min_trade_increment,
        }

    def get_latest_quotes(self, symbols: Sequence[str]) -> dict[str, dict[str, Any]]:
        self.call_log.append("get_latest_quotes")
        self._maybe_fail("get_latest_quotes")
        out: dict[str, dict[str, Any]] = {}
        for s in symbols:
            norm = normalize_symbol(s)
            if norm in self.quotes:
                out[norm] = dict(self.quotes[norm])
        return out

    def submit_order(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.call_log.append(f"submit_order:{payload['type']}:{payload['side']}:{payload['qty']}")
        self._maybe_fail("submit_order")
        cid = payload["client_order_id"]
        for existing in self.orders.values():
            if existing.get("client_order_id") == cid:
                return dict(existing)

        prefix = "stop" if payload["type"] == "stop_limit" else "exit"
        oid = self._next_id(prefix)
        record: dict[str, Any] = {
            "id": oid,
            "client_order_id": cid,
            "symbol": payload["symbol"],
            "qty": str(payload["qty"]),
            "side": payload["side"],
            "type": payload["type"],
            "time_in_force": payload.get("time_in_force", "gtc"),
            "status": "new",
            "filled_qty": "0",
            "filled_avg_price": None,
        }
        if "stop_price" in payload:
            record["stop_price"] = str(payload["stop_price"])
        if "limit_price" in payload:
            record["limit_price"] = str(payload["limit_price"])

        if payload["type"] in ("market", "limit") and self.fill_exit_on_submit:
            norm = normalize_symbol(payload["symbol"])
            pos = self.positions.get(norm)
            if pos is not None:
                sell_qty = Decimal(str(payload["qty"]))
                cur_qty = Decimal(str(pos["qty"]))
                rem = cur_qty - sell_qty
                if rem <= 0:
                    self.positions.pop(norm, None)
                else:
                    pos["qty"] = format(rem, "f")
            q = self.quotes.get(norm)
            fill_px = str(q["bid"]) if q else str(payload.get("limit_price") or "100000.00")
            record["status"] = "filled"
            record["filled_qty"] = str(payload["qty"])
            record["filled_avg_price"] = fill_px

        self.orders[oid] = record
        self.submitted_payloads.append(dict(payload))
        return dict(record)

    def cancel_order(self, order_id: str) -> bool:
        self.call_log.append(f"cancel_order:{order_id}")
        self._maybe_fail("cancel_order")
        self.canceled_ids.append(order_id)
        order = self.orders.get(order_id)
        if order is None:
            return True
        if self.on_cancel_hook is not None:
            self.on_cancel_hook(order, self)
            return True
        if self.always_keep_cancel_open or self.cancel_pending_polls.get(order_id, 0) > 0:
            order["status"] = "pending_cancel"
            return True
        if order["status"] not in ("filled", "canceled", "expired", "rejected"):
            order["status"] = "canceled"
        return True


def _make_watcher(
    broker: FakeCryptoBroker,
    state_path: Path,
    *,
    sleeps: list[float] | None = None,
    **cfg_kwargs: Any,
) -> CryptoExitWatcher:
    recorded = sleeps if sleeps is not None else []
    defaults: dict[str, Any] = {
        "cancel_poll_interval_seconds": 0.01,
        "backoff_base_seconds": 0.5,
        "backoff_max_seconds": 4.0,
        "poll_interval_seconds": 0.01,
    }
    defaults.update(cfg_kwargs)
    return CryptoExitWatcher(
        broker,
        config=WatcherConfig(**defaults),
        state_path=state_path,
        sleep_fn=recorded.append,
    )


# ---------------------------------------------------------------------------
# 1. Hard paper lock tests
# ---------------------------------------------------------------------------


def test_hard_paper_lock_url_key_and_account(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert ALPACA_PAPER_BASE_URL == "https://paper-api.alpaca.markets"
    assert validate_paper_url(ALPACA_PAPER_BASE_URL) == "https://paper-api.alpaca.markets"

    for bad_url in (
        "",
        "https://api.alpaca.markets",
        "https://api.alpaca.markets/v2/orders",
        "http://paper-api.alpaca.markets",
        "https://paper-api.alpaca.markets:8443",
        "https://user:pass@paper-api.alpaca.markets",
        "https://evil.example.com",
    ):
        with pytest.raises(PaperLockError):
            validate_paper_url(bad_url)

    live_key = "AK1234567890LIVEKEY"
    with pytest.raises(PaperLockError) as exc_info:
        validate_paper_key_id(live_key)
    assert live_key not in str(exc_info.value)  # Never echo API keys

    for bad_key in ("", "pklowercase", "XXINVALID"):
        with pytest.raises(PaperLockError):
            validate_paper_key_id(bad_key)

    assert validate_paper_key_id("PKTESTKEY123") == "PKTESTKEY123"

    for bad_acct in ({"account_number": "LA123456"}, {"account_number": "123456"}, {}):
        with pytest.raises(PaperLockError):
            validate_paper_account(bad_acct)

    # Client construction rejects live URL and live key, and redacts repr.
    with pytest.raises(PaperLockError):
        AlpacaPaperCryptoClient("PKTEST", "SECRET", base_url="https://api.alpaca.markets")
    with pytest.raises(PaperLockError):
        AlpacaPaperCryptoClient("AKLIVE", "SECRET")
    with pytest.raises(PaperLockError):
        AlpacaPaperCryptoClient("PKTEST", "SECRET", data_url="https://api.alpaca.markets")

    client = AlpacaPaperCryptoClient("PKSECRETKEY", "SUPERSECRET")
    try:
        assert "PKSECRETKEY" not in repr(client)
        assert "SUPERSECRET" not in repr(client)
    finally:
        client.close()

    # Env override to live URL must be rejected.
    monkeypatch.setenv("APCA_API_BASE_URL", "https://api.alpaca.markets")
    with pytest.raises(PaperLockError):
        AlpacaPaperCryptoClient.from_env()

    # Watcher refuses non-PA broker account returned by get_account().
    bad_broker = FakeCryptoBroker(account_number="LA999999")
    watcher = _make_watcher(bad_broker, tmp_path / "state.json")
    watcher.register_position(_btc_position(), now_utc=T0)
    with pytest.raises(PaperLockError):
        watcher.step(now_utc=T0 + timedelta(minutes=1))

    # Tampered rules.yaml enabling live trading or crypto shorts must be rejected.
    tampered_rules = tmp_path / "rules.yaml"
    tampered_rules.write_text(
        yaml.safe_dump(
            {
                "broker": {"mode": "paper_only", "live_trading_enabled": True},
                "direction": {"crypto_allow_short": False},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(PaperLockError):
        CryptoExitWatcher(FakeCryptoBroker(), state_path=tmp_path / "s2.json", rules_path=tampered_rules)

    short_rules = tmp_path / "rules_short.yaml"
    short_rules.write_text(
        yaml.safe_dump(
            {
                "broker": {"mode": "paper_only", "live_trading_enabled": False},
                "direction": {"crypto_allow_short": True},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(PaperLockError):
        CryptoExitWatcher(FakeCryptoBroker(), state_path=tmp_path / "s3.json", rules_path=short_rules)


def test_http_client_mock_transport_and_safety() -> None:
    seen: list[tuple[str, str]] = []
    submitted_once = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal submitted_once
        seen.append((request.method, str(request.url)))
        path = request.url.path
        if request.url.host == "data.alpaca.markets":
            assert path == "/v1beta3/crypto/us/latest/quotes"
            assert request.method == "GET"
            return httpx.Response(
                200,
                json={"quotes": {"BTC/USD": {"bp": 101000.5, "ap": 101010.0, "t": T0.isoformat()}}},
            )
        assert request.url.host == "paper-api.alpaca.markets"
        if path == "/v2/account":
            return httpx.Response(200, json={"account_number": "PA123456", "equity": "10000"})
        if path == "/v2/positions":
            return httpx.Response(200, json=[{"symbol": "BTCUSD", "qty": "0.5", "side": "long"}])
        if path == "/v2/orders" and request.method == "GET":
            return httpx.Response(200, json=[])
        if path == "/v2/orders" and request.method == "POST":
            if not submitted_once:
                submitted_once = True
                return httpx.Response(422, text='{"message":"client_order_id must be unique"}')
            return httpx.Response(200, json={"id": "ord-1", "status": "new"})
        if path == "/v2/orders:by_client_order_id":
            cid = request.url.params["client_order_id"]
            return httpx.Response(200, json={"id": "ord-dup", "client_order_id": cid, "status": "new"})
        if path == "/v2/orders/ord-filled" and request.method == "DELETE":
            return httpx.Response(422, text='{"message":"order already filled"}')
        if path == "/v2/orders/redir":
            return httpx.Response(302, headers={"Location": "https://api.alpaca.markets/v2/orders"})
        return httpx.Response(404)

    http = httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=False)
    with AlpacaPaperCryptoClient("PKTEST123", "SEC123", http_client=http) as client:
        assert client.get_account()["account_number"] == "PA123456"
        assert client.get_positions()[0]["symbol"] == "BTCUSD"
        quotes = client.get_latest_quotes(["BTC/USD"])
        assert quotes["BTCUSD"]["bid"] == 101000.5
        assert f"{ALPACA_DATA_BASE_URL}/v1beta3/crypto/us/latest/quotes" in seen[2][1]

        # Reject bracket / oto / oco and buy side on crypto watcher client.
        with pytest.raises(ValueError):
            client.submit_order(
                {"symbol": "BTCUSD", "side": "sell", "order_class": "bracket", "client_order_id": "c1"}
            )
        with pytest.raises(ValueError):
            client.submit_order({"symbol": "BTC/USD", "side": "buy", "client_order_id": "c2"})

        # 422 duplicate client_order_id recovers existing order cleanly.
        recovered = client.submit_order(
            {"symbol": "BTC/USD", "side": "sell", "type": "limit", "client_order_id": "pm2-exit-dup"}
        )
        assert recovered["id"] == "ord-dup"

        # 422 already terminal on cancel returns True so watcher verifies fill race.
        assert client.cancel_order("ord-filled") is True

        # HTTP redirects are unconditionally blocked by PaperLockError.
        with pytest.raises(PaperLockError):
            client.get_order("redir")


# ---------------------------------------------------------------------------
# 2. Protective stop-limit arming & symbol/qty reconciliation
# ---------------------------------------------------------------------------


def test_arms_protective_stop_limit_immediately_and_avoids_churn(tmp_path: Path) -> None:
    # Note Alpaca quirk: /v2/positions reports slashless "BTCUSD" with slightly lower qty (fees).
    broker = FakeCryptoBroker(
        positions=[{"symbol": "BTCUSD", "qty": "0.49850000", "side": "long"}],
        quotes={"BTC/USD": {"bid": "101000.00", "ask": "101010.00"}},
    )
    state_path = tmp_path / "live" / "crypto_watcher_state.json"
    watcher = _make_watcher(broker, state_path, stop_limit_buffer_pct=Decimal("0.0075"))
    watcher.register_position(_btc_position(qty="0.50", sl="95000.123"), now_utc=T0)

    res = watcher.step(now_utc=T0 + timedelta(seconds=5))
    assert res.status == "ok"
    assert res.events[0].action == "stop_armed"

    assert len(broker.submitted_payloads) == 1
    payload = broker.submitted_payloads[0]
    assert payload["symbol"] == "BTC/USD"
    assert payload["side"] == "sell"
    assert payload["type"] == "stop_limit"
    assert payload["time_in_force"] == "gtc"
    assert payload["qty"] == "0.49850000"  # Reconciled against live broker balance!
    assert "order_class" not in payload

    expected_stop, expected_lim = compute_stop_limit_prices(
        Decimal("95000.123"), Decimal("0.0075"), Decimal("0.01")
    )
    assert Decimal(payload["stop_price"]) == expected_stop
    assert Decimal(payload["limit_price"]) == expected_lim
    assert expected_lim < expected_stop

    # State file is valid JSON with no leftover .tmp files.
    assert state_path.is_file()
    assert not list(state_path.parent.glob("*.tmp"))
    saved = json.loads(state_path.read_text(encoding="utf-8"))
    assert saved["positions"]["BTCUSD"]["stop_order_id"] == res.events[0].order_id

    # Second tick with matching stop active -> ZERO extra submits or cancels.
    res2 = watcher.step(now_utc=T0 + timedelta(seconds=10))
    assert res2.events[0].action == "stop_active"
    assert len(broker.submitted_payloads) == 1
    assert len(broker.canceled_ids) == 0


def test_adopts_orphan_stop_order_after_crash_before_state_flush(tmp_path: Path) -> None:
    broker = FakeCryptoBroker(
        positions=[{"symbol": "BTCUSD", "qty": "0.50", "side": "long"}],
        quotes={"BTC/USD": {"bid": "101000.00", "ask": "101010.00"}},
    )
    broker.orders["stop-existing"] = {
        "id": "stop-existing",
        "client_order_id": "pm2-stop-BTCUSD-sell-1-protect-abc",
        "symbol": "BTC/USD",
        "qty": "0.50",
        "filled_qty": "0",
        "side": "sell",
        "type": "stop_limit",
        "status": "new",
        "stop_price": "95000.00",
        "limit_price": "94287.50",
    }
    watcher = _make_watcher(broker, tmp_path / "state.json")
    watcher.register_position(_btc_position(qty="0.50", sl="95000.00"), now_utc=T0)

    res = watcher.step(now_utc=T0 + timedelta(seconds=5))
    assert res.events[0].action == "stop_active"
    assert res.events[0].order_id == "stop-existing"
    assert len(broker.submitted_payloads) == 0  # Adopted existing stop; no duplicate!


# ---------------------------------------------------------------------------
# 3. Take-profit strict cancel-before-sell ordering & async pending_cancel
# ---------------------------------------------------------------------------


def test_take_profit_cancels_stop_strictly_before_submitting_sell(tmp_path: Path) -> None:
    broker = FakeCryptoBroker(
        positions=[{"symbol": "BTCUSD", "qty": "0.50", "side": "long"}],
        quotes={"BTC/USD": {"bid": "101000.00", "ask": "101010.00"}},
    )
    watcher = _make_watcher(broker, tmp_path / "state.json")
    watcher.register_position(_btc_position(qty="0.50", tp="108000.00", sl="95000.00"), now_utc=T0)

    arm_res = watcher.step(now_utc=T0 + timedelta(seconds=5))
    stop_id = arm_res.events[0].order_id
    assert stop_id is not None

    # Simulate async Alpaca cancellation: pending_cancel for 2 polls before confirming canceled.
    broker.cancel_pending_polls[stop_id] = 2
    broker.call_log.clear()
    broker.set_bid("BTC/USD", "108500.00")

    tp_res = watcher.step(now_utc=T0 + timedelta(seconds=30))
    assert tp_res.events[0].action == "exited"
    assert tp_res.events[0].reason == "take_profit"
    assert tp_res.events[0].canceled_order_ids == (stop_id,)

    # Strict call-order assertion: cancel -> confirm terminal via get_order -> verify pos -> submit sell.
    cancel_idx = broker.call_log.index(f"cancel_order:{stop_id}")
    order_checks = [i for i, c in enumerate(broker.call_log) if c == f"get_order:{stop_id}"]
    sell_idx = next(i for i, c in enumerate(broker.call_log) if c.startswith("submit_order:limit:sell:"))
    pos_after_confirm = next(
        i for i, c in enumerate(broker.call_log) if i > max(order_checks) and c == "get_positions"
    )
    assert len(order_checks) == 3  # 2 pending_cancel polls + 1 canceled confirmation
    assert cancel_idx < order_checks[0] < max(order_checks) < pos_after_confirm < sell_idx

    sell_payload = broker.submitted_payloads[-1]
    assert sell_payload["qty"] == "0.50000000"
    assert sell_payload["side"] == "sell"
    assert Decimal(sell_payload["limit_price"]) < Decimal("108500.00")
    assert watcher.positions["BTCUSD"].status == "closed"
    assert watcher.positions["BTCUSD"].exit_reason == "take_profit"


def test_take_profit_does_not_sell_if_cancel_stuck_pending(tmp_path: Path) -> None:
    broker = FakeCryptoBroker(
        positions=[{"symbol": "BTCUSD", "qty": "0.50", "side": "long"}],
        quotes={"BTC/USD": {"bid": "101000.00", "ask": "101010.00"}},
    )
    watcher = _make_watcher(broker, tmp_path / "state.json", cancel_poll_attempts=3)
    watcher.register_position(_btc_position(qty="0.50", tp="108000.00", sl="95000.00"), now_utc=T0)
    watcher.step(now_utc=T0 + timedelta(seconds=5))

    broker.always_keep_cancel_open = True
    broker.set_bid("BTC/USD", "108500.00")
    res = watcher.step(now_utc=T0 + timedelta(seconds=10))
    assert res.events[0].action == "cancel_pending"
    assert len(broker.submitted_payloads) == 1  # Only the original stop_limit; ZERO exit sells!
    assert watcher.positions["BTCUSD"].status == "exiting"


# ---------------------------------------------------------------------------
# 4. Fill race condition & partial fill race (zero duplicate sells!)
# ---------------------------------------------------------------------------


def test_fill_race_on_take_profit_prevents_double_sell(tmp_path: Path) -> None:
    broker = FakeCryptoBroker(
        positions=[{"symbol": "BTCUSD", "qty": "0.50", "side": "long"}],
        quotes={"BTC/USD": {"bid": "101000.00", "ask": "101010.00"}},
    )
    watcher = _make_watcher(broker, tmp_path / "state.json")
    watcher.register_position(_btc_position(qty="0.50", tp="108000.00", sl="95000.00"), now_utc=T0)
    arm_res = watcher.step(now_utc=T0 + timedelta(seconds=5))
    assert arm_res.events[0].action == "stop_armed"

    # Simulate race: stop-limit fills right as watcher issues cancel_order.
    def race_fill(order: dict[str, Any], b: FakeCryptoBroker) -> None:
        order["status"] = "filled"
        order["filled_qty"] = "0.50"
        order["filled_avg_price"] = "94900.00"
        b.positions.pop("BTCUSD", None)

    broker.on_cancel_hook = race_fill
    broker.set_bid("BTC/USD", "108500.00")

    res = watcher.step(now_utc=T0 + timedelta(seconds=10))
    assert res.events[0].action == "closed_fill_race"
    assert res.events[0].reason == "take_profit_stop_filled_race"
    assert len(broker.submitted_payloads) == 1  # ZERO duplicate sell orders!
    closed = watcher.positions["BTCUSD"]
    assert closed.status == "closed"
    assert closed.exit_reason == "take_profit_stop_filled_race"
    assert closed.close_price == Decimal("94900.00")
    assert closed.filled_exit_qty == Decimal("0.50")


def test_partial_fill_race_sells_exact_remaining_qty_only(tmp_path: Path) -> None:
    broker = FakeCryptoBroker(
        positions=[{"symbol": "BTCUSD", "qty": "1.00", "side": "long"}],
        quotes={"BTC/USD": {"bid": "101000.00", "ask": "101010.00"}},
    )
    watcher = _make_watcher(broker, tmp_path / "state.json")
    watcher.register_position(_btc_position(qty="1.00", tp="108000.00", sl="95000.00"), now_utc=T0)
    watcher.step(now_utc=T0 + timedelta(seconds=5))

    # Stop partially fills 0.40 before cancel completes -> 0.60 remains.
    def partial_race(order: dict[str, Any], b: FakeCryptoBroker) -> None:
        order["status"] = "canceled"
        order["filled_qty"] = "0.40"
        order["filled_avg_price"] = "95000.00"
        b.positions["BTCUSD"]["qty"] = "0.60"

    broker.on_cancel_hook = partial_race
    broker.set_bid("BTC/USD", "108500.00")

    res = watcher.step(now_utc=T0 + timedelta(seconds=10))
    assert res.events[0].action == "exited"
    assert Decimal(broker.submitted_payloads[-1]["qty"]) == Decimal("0.60")
    assert watcher.positions["BTCUSD"].status == "closed"


# ---------------------------------------------------------------------------
# 5. Fast drop past stop-limit limit price (grace window + aggressive exit)
# ---------------------------------------------------------------------------


def test_fast_drop_past_stop_limit_cancels_and_fires_fallback_after_grace(tmp_path: Path) -> None:
    broker = FakeCryptoBroker(
        positions=[{"symbol": "BTCUSD", "qty": "0.50", "side": "long"}],
        quotes={"BTC/USD": {"bid": "101000.00", "ask": "101010.00"}},
    )
    state_path = tmp_path / "state.json"
    watcher = _make_watcher(
        broker,
        state_path,
        stop_grace_seconds=15.0,
        fallback_limit_buffer_pct=Decimal("0.02"),
        fallback_order_type="marketable_limit",
    )
    watcher.register_position(_btc_position(qty="0.50", tp="108000.00", sl="95000.00"), now_utc=T0)
    stop_id = watcher.step(now_utc=T0 + timedelta(seconds=5)).events[0].order_id
    assert stop_id is not None

    # Flash crash gaps right past both stop_price (95000) and limit_price (~94287.50).
    broker.set_bid("BTC/USD", "91000.00", "91050.00")
    t_drop = T0 + timedelta(seconds=20)
    r1 = watcher.step(now_utc=t_drop)
    assert r1.events[0].action == "stop_grace_wait"
    assert len(broker.canceled_ids) == 0

    # Restart watcher mid-grace-window: elapsed timer MUST persist!
    watcher_restarted = _make_watcher(
        broker,
        state_path,
        stop_grace_seconds=15.0,
        fallback_limit_buffer_pct=Decimal("0.02"),
        fallback_order_type="marketable_limit",
    )
    r2 = watcher_restarted.step(now_utc=t_drop + timedelta(seconds=10))
    assert r2.events[0].action == "stop_grace_wait"
    assert len(broker.canceled_ids) == 0

    # After 16s (> 15s grace), cancel stale stop-limit and send aggressive marketable sell.
    broker.call_log.clear()
    r3 = watcher_restarted.step(now_utc=t_drop + timedelta(seconds=16))
    assert r3.events[0].action == "exited"
    assert r3.events[0].reason == "stop_fallback_exit"
    assert broker.call_log.index(f"cancel_order:{stop_id}") < next(
        i for i, c in enumerate(broker.call_log) if c.startswith("submit_order:limit:sell:")
    )
    fb_payload = broker.submitted_payloads[-1]
    assert fb_payload["type"] == "limit"
    assert Decimal(fb_payload["limit_price"]) == Decimal("89180.00")  # 91000 * 0.98
    assert watcher_restarted.positions["BTCUSD"].exit_reason == "stop_fallback_exit"


def test_unarmed_position_already_below_stop_exits_immediately(tmp_path: Path) -> None:
    broker = FakeCryptoBroker(
        positions=[{"symbol": "BTCUSD", "qty": "0.50", "side": "long"}],
        quotes={"BTC/USD": {"bid": "92000.00", "ask": "92050.00"}},
    )
    watcher = _make_watcher(broker, tmp_path / "state.json", fallback_order_type="market")
    watcher.register_position(_btc_position(qty="0.50", tp="108000.00", sl="95000.00"), now_utc=T0)

    res = watcher.step(now_utc=T0 + timedelta(seconds=5))
    assert res.events[0].action == "exited"
    assert res.events[0].reason == "stop_fallback_exit"
    assert len(broker.submitted_payloads) == 1  # Never armed a useless crossed stop_limit!
    assert broker.submitted_payloads[0]["type"] == "market"


def test_grace_timer_clears_when_price_recovers(tmp_path: Path) -> None:
    broker = FakeCryptoBroker(
        positions=[{"symbol": "BTCUSD", "qty": "0.50", "side": "long"}],
        quotes={"BTC/USD": {"bid": "101000.00", "ask": "101010.00"}},
    )
    watcher = _make_watcher(broker, tmp_path / "state.json", stop_grace_seconds=15.0)
    watcher.register_position(_btc_position(qty="0.50", sl="95000.00"), now_utc=T0)
    watcher.step(now_utc=T0 + timedelta(seconds=5))

    broker.set_bid("BTC/USD", "94500.00")
    r1 = watcher.step(now_utc=T0 + timedelta(seconds=10))
    assert r1.events[0].action == "stop_grace_wait"
    assert watcher.positions["BTCUSD"].stop_triggered_at_utc is not None

    broker.set_bid("BTC/USD", "96000.00")
    r2 = watcher.step(now_utc=T0 + timedelta(seconds=15))
    assert r2.events[0].action == "stop_active"
    assert watcher.positions["BTCUSD"].stop_triggered_at_utc is None


# ---------------------------------------------------------------------------
# 6. Day-14 calendar exit (cancel stop first + fill race guard)
# ---------------------------------------------------------------------------


def test_day14_exit_cancels_stop_first_then_closes(tmp_path: Path) -> None:
    broker = FakeCryptoBroker(
        positions=[{"symbol": "BTCUSD", "qty": "0.50", "side": "long"}],
        quotes={"BTC/USD": {"bid": "101000.00", "ask": "101010.00"}},
    )
    watcher = _make_watcher(broker, tmp_path / "state.json", fallback_order_type="market")
    watcher.register_position(_btc_position(qty="0.50", tp="108000.00", sl="95000.00"), now_utc=T0)
    stop_id = watcher.step(now_utc=T0 + timedelta(seconds=5)).events[0].order_id
    assert stop_id is not None

    # 1 second before Day-14 deadline -> keep stop armed.
    r_before = watcher.step(now_utc=DAY14 - timedelta(seconds=1))
    assert r_before.events[0].action == "stop_active"

    # At Day-14 deadline -> cancel protective stop FIRST, then close.
    broker.call_log.clear()
    r_due = watcher.step(now_utc=DAY14)
    assert r_due.events[0].action == "exited"
    assert r_due.events[0].reason == "day14_exit"
    assert r_due.events[0].canceled_order_ids == (stop_id,)

    cancel_idx = broker.call_log.index(f"cancel_order:{stop_id}")
    confirm_idx = broker.call_log.index(f"get_order:{stop_id}")
    sell_idx = next(i for i, c in enumerate(broker.call_log) if c.startswith("submit_order:market:sell:"))
    assert cancel_idx < confirm_idx < sell_idx
    assert watcher.positions["BTCUSD"].status == "closed"
    assert watcher.positions["BTCUSD"].exit_reason == "day14_exit"


def test_day14_exit_handles_stop_fill_race(tmp_path: Path) -> None:
    broker = FakeCryptoBroker(
        positions=[{"symbol": "BTCUSD", "qty": "0.50", "side": "long"}],
        quotes={"BTC/USD": {"bid": "101000.00", "ask": "101010.00"}},
    )
    watcher = _make_watcher(broker, tmp_path / "state.json")
    watcher.register_position(_btc_position(qty="0.50"), now_utc=T0)
    watcher.step(now_utc=T0 + timedelta(seconds=5))

    def fill_on_cancel(order: dict[str, Any], b: FakeCryptoBroker) -> None:
        order["status"] = "filled"
        order["filled_qty"] = "0.50"
        order["filled_avg_price"] = "95010.00"
        b.positions.pop("BTCUSD", None)

    broker.on_cancel_hook = fill_on_cancel
    res = watcher.step(now_utc=DAY14 + timedelta(seconds=1))
    assert res.events[0].action == "closed_fill_race"
    assert res.events[0].reason == "day14_stop_filled_race"
    assert len(broker.submitted_payloads) == 1  # Zero duplicate sell!


# ---------------------------------------------------------------------------
# 7. Full crash / restart test (Watcher A -> crash -> Watcher B -> TP exit)
# ---------------------------------------------------------------------------


def test_full_restart_loads_persisted_state_and_exits_cleanly(tmp_path: Path) -> None:
    state_path = tmp_path / "crypto_watcher_state.json"
    broker = FakeCryptoBroker(
        positions=[{"symbol": "BTCUSD", "qty": "0.50", "side": "long"}],
        quotes={"BTC/USD": {"bid": "101000.00", "ask": "101010.00"}},
    )

    # Watcher A arms protective stop-limit and persists state atomically.
    watcher_a = _make_watcher(broker, state_path)
    watcher_a.register_position(_btc_position(qty="0.50", tp="108000.00", sl="95000.00"), now_utc=T0)
    arm_res = watcher_a.step(now_utc=T0 + timedelta(seconds=5))
    stop_id = arm_res.events[0].order_id
    assert stop_id is not None
    assert len(broker.submitted_payloads) == 1

    # Simulate abrupt process crash (drop watcher_a completely).
    del watcher_a

    # Price rallies past take-profit while process was down!
    broker.set_bid("BTC/USD", "109000.00")
    broker.call_log.clear()

    # Fresh Watcher B restarts from persisted JSON state + queries same broker.
    watcher_b = _make_watcher(broker, state_path)
    assert watcher_b.positions["BTCUSD"].stop_order_id == stop_id

    tp_res = watcher_b.step(now_utc=T0 + timedelta(hours=2))
    assert tp_res.events[0].action == "exited"
    assert tp_res.events[0].reason == "take_profit"
    assert tp_res.events[0].canceled_order_ids == (stop_id,)
    assert broker.call_log.index(f"cancel_order:{stop_id}") < next(
        i for i, c in enumerate(broker.call_log) if c.startswith("submit_order:limit:sell:")
    )
    assert len(broker.submitted_payloads) == 2  # Exactly 1 stop + 1 TP sell, zero duplicates!

    # Fresh Watcher C after close sees idle and submits zero orders.
    watcher_c = _make_watcher(broker, state_path)
    assert watcher_c.positions["BTCUSD"].status == "closed"
    idle_res = watcher_c.step(now_utc=T0 + timedelta(hours=3))
    assert idle_res.status == "idle"
    assert len(broker.submitted_payloads) == 2


def test_restart_reconciles_in_flight_exit_without_duplicate_sell(tmp_path: Path) -> None:
    state_path = tmp_path / "crypto_watcher_state.json"
    broker = FakeCryptoBroker(
        positions=[{"symbol": "BTCUSD", "qty": "0.50", "side": "long"}],
        quotes={"BTC/USD": {"bid": "101000.00", "ask": "101010.00"}},
    )
    broker.fill_exit_on_submit = False

    watcher_a = _make_watcher(broker, state_path)
    watcher_a.register_position(_btc_position(qty="0.50", tp="108000.00", sl="95000.00"), now_utc=T0)
    watcher_a.step(now_utc=T0 + timedelta(seconds=5))

    broker.set_bid("BTC/USD", "109000.00")
    sub_res = watcher_a.step(now_utc=T0 + timedelta(seconds=10))
    assert sub_res.events[0].action == "exit_submitted"
    exit_oid = sub_res.events[0].order_id
    assert exit_oid is not None
    del watcher_a

    # Exit fills while watcher is down.
    broker.orders[exit_oid]["status"] = "filled"
    broker.orders[exit_oid]["filled_qty"] = "0.50"
    broker.orders[exit_oid]["filled_avg_price"] = "108950.00"
    broker.positions.pop("BTCUSD", None)

    watcher_b = _make_watcher(broker, state_path)
    done_res = watcher_b.step(now_utc=T0 + timedelta(seconds=20))
    assert done_res.events[0].action == "exited"
    assert done_res.events[0].price == Decimal("108950.00")
    assert len(broker.submitted_payloads) == 2  # Zero duplicate exit sells!


# ---------------------------------------------------------------------------
# 8. Lost-connection & exponential backoff recovery test
# ---------------------------------------------------------------------------


def test_lost_connection_recovers_with_exponential_backoff_on_poll_and_cancel(tmp_path: Path) -> None:
    broker = FakeCryptoBroker(
        positions=[{"symbol": "BTCUSD", "qty": "0.50", "side": "long"}],
        quotes={"BTC/USD": {"bid": "101000.00", "ask": "101010.00"}},
    )
    sleeps: list[float] = []
    watcher = _make_watcher(
        broker,
        tmp_path / "state.json",
        sleeps=sleeps,
        max_call_retries=4,
        backoff_base_seconds=0.5,
        backoff_max_seconds=8.0,
        cancel_poll_interval_seconds=0.0,
    )
    watcher.register_position(_btc_position(qty="0.50", tp="108000.00", sl="95000.00"), now_utc=T0)
    stop_id = watcher.step(now_utc=T0 + timedelta(seconds=5)).events[0].order_id
    assert stop_id is not None

    # Inject 3 consecutive ConnectionError outages during polling AND 3 consecutive 503s during cancel!
    broker.fault_queues["get_latest_quotes"] = [
        ConnectionError("dns down"),
        ConnectionError("socket reset"),
        ConnectionError("network unreachable"),
    ]
    broker.fault_queues["cancel_order"] = [
        BrokerConnectionError("HTTP 503 Service Unavailable"),
        BrokerConnectionError("HTTP 503 Service Unavailable"),
        BrokerConnectionError("HTTP 503 Service Unavailable"),
    ]
    broker.set_bid("BTC/USD", "108800.00")
    sleeps.clear()
    broker.call_log.clear()

    res = watcher.step(now_utc=T0 + timedelta(seconds=30))
    assert res.status == "ok"
    assert res.events[0].action == "exited"
    assert res.events[0].reason == "take_profit"
    assert res.events[0].canceled_order_ids == (stop_id,)

    # Verify exact exponential backoff sequence for both 3-outage bursts: [0.5, 1.0, 2.0, 0.5, 1.0, 2.0].
    assert sleeps == [0.5, 1.0, 2.0, 0.5, 1.0, 2.0]
    assert broker.call_log.index(f"cancel_order:{stop_id}") < next(
        i for i, c in enumerate(broker.call_log) if c.startswith("submit_order:limit:sell:")
    )


def test_run_forever_survives_prolonged_outage_then_recovers(tmp_path: Path) -> None:
    broker = FakeCryptoBroker(
        positions=[{"symbol": "BTCUSD", "qty": "0.50", "side": "long"}],
        quotes={"BTC/USD": {"bid": "101000.00", "ask": "101010.00"}},
    )
    sleeps: list[float] = []
    watcher = _make_watcher(
        broker,
        tmp_path / "state.json",
        sleeps=sleeps,
        max_call_retries=1,
        backoff_base_seconds=0.5,
        backoff_max_seconds=4.0,
        poll_interval_seconds=0.25,
    )
    watcher.register_position(_btc_position(qty="0.50", tp="108000.00", sl="95000.00"), now_utc=T0)
    watcher.step(now_utc=T0 + timedelta(seconds=5))

    # Prolonged outage spanning 2 full cycles (4 failed get_positions calls), then recovery at TP.
    broker.fault_queues["get_positions"] = [
        ConnectionError("drop 1"),
        ConnectionError("drop 2"),
        ConnectionError("drop 3"),
        ConnectionError("drop 4"),
    ]
    broker.set_bid("BTC/USD", "108500.00")

    results = watcher.run_forever(max_cycles=3, clock=lambda: T0 + timedelta(minutes=1))
    assert [r.status for r in results] == ["retrying", "retrying", "ok"]
    assert results[0].retry_delay_seconds == 0.5
    assert results[1].retry_delay_seconds == 1.0
    assert results[2].events[0].action == "exited"


# ---------------------------------------------------------------------------
# 9. Trade ledger sync & validation edge cases
# ---------------------------------------------------------------------------


def test_sync_from_trade_ledger_imports_crypto_only(tmp_path: Path) -> None:
    ledger_path = tmp_path / "open_trades.json"
    ledger_path.write_text(
        json.dumps(
            {
                "version": 1,
                "trades": {
                    "AAPL": {
                        "normalized_symbol": "AAPL",
                        "symbol": "AAPL",
                        "asset_class": "us_equity",
                        "side": "buy",
                        "qty": "5",
                        "entry_price": "200.00",
                        "take_profit": "215.00",
                        "stop_loss": "192.00",
                        "entry_time_utc": T0.isoformat(),
                        "day14_deadline_utc": DAY14.isoformat(),
                        "client_order_id": "pm2-open-aapl",
                        "status": "open",
                        "needs_watcher_exit": False,
                    },
                    "ETHUSD": {
                        "normalized_symbol": "ETHUSD",
                        "symbol": "ETH/USD",
                        "asset_class": "crypto",
                        "side": "buy",
                        "qty": "1.25",
                        "entry_price": "3200.00",
                        "take_profit": "3600.00",
                        "stop_loss": "2950.00",
                        "entry_time_utc": T0.isoformat(),
                        "day14_deadline_utc": DAY14.isoformat(),
                        "client_order_id": "pm2-open-eth",
                        "status": "submitted",
                        "needs_watcher_exit": True,
                    },
                    "SOLUSD": {
                        "normalized_symbol": "SOLUSD",
                        "symbol": "SOL/USD",
                        "asset_class": "crypto",
                        "side": "buy",
                        "qty": "10",
                        "entry_price": "200.00",
                        "take_profit": "230.00",
                        "stop_loss": "185.00",
                        "entry_time_utc": T0.isoformat(),
                        "day14_deadline_utc": DAY14.isoformat(),
                        "client_order_id": "pm2-open-sol",
                        "status": "submitted",
                        "needs_watcher_exit": True,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    # ETH/USD is filled at broker (imports immediately); SOL/USD is still resting unfilled (deferred).
    broker = FakeCryptoBroker(positions=[{"symbol": "ETHUSD", "qty": "1.25", "side": "long"}])
    watcher = _make_watcher(broker, tmp_path / "watcher_state.json")
    added = watcher.sync_from_trade_ledger(ledger_path, now_utc=T0)
    assert added == ["ETH/USD"]
    assert "AAPL" not in watcher.positions
    assert "ETHUSD" in watcher.positions
    assert "SOLUSD" not in watcher.positions
    # Idempotent re-sync does not duplicate or reset.
    assert watcher.sync_from_trade_ledger(ledger_path, now_utc=T0) == []


def test_fractional_equity_watcher_polls_tp_and_sl_with_day_tif(tmp_path: Path) -> None:
    rth_t0 = datetime(2026, 12, 28, 15, 0, tzinfo=UTC)  # Monday 10:00 ET (XNYS open)
    rth_day14 = datetime(2027, 1, 11, 21, 0, tzinfo=UTC)
    ledger_path = tmp_path / "open_trades.json"
    ledger_path.write_text(
        json.dumps(
            {
                "version": 1,
                "trades": {
                    "BKNG": {
                        "normalized_symbol": "BKNG",
                        "symbol": "BKNG",
                        "asset_class": "us_equity",
                        "side": "buy",
                        "qty": "0.150000000",
                        "entry_price": "300.00",
                        "take_profit": "315.00",
                        "stop_loss": "290.00",
                        "entry_time_utc": rth_t0.isoformat(),
                        "day14_deadline_utc": rth_day14.isoformat(),
                        "client_order_id": "pm2-open-bkng",
                        "status": "open",
                        "needs_watcher_exit": True,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    broker = FakeCryptoBroker(
        positions=[{"symbol": "BKNG", "qty": "0.150000000", "side": "long"}],
        quotes={"BKNG": {"bid": "302.00", "ask": "302.20"}},
    )
    watcher = _make_watcher(broker, tmp_path / "watcher_state.json")
    assert watcher.sync_from_trade_ledger(ledger_path, now_utc=rth_t0) == ["BKNG"]

    # Normal RTH poll between SL (290) and TP (315) -> polled_stop_active, zero fractional stop_limit sent!
    res_hold = watcher.step(now_utc=rth_t0 + timedelta(minutes=5))
    assert res_hold.events[0].action == "polled_stop_active"
    assert broker.get_open_orders() == []

    # Bid drops below stop_loss (290.00) -> submits fractional sell with time_in_force="day"!
    broker.set_bid("BKNG", "289.20")
    res_sl = watcher.step(now_utc=rth_t0 + timedelta(minutes=10))
    assert res_sl.events[0].action == "exited"
    assert res_sl.events[0].reason == "stop_fallback_exit"
    assert watcher.positions["BKNG"].status == "closed"


def test_position_validation_rejects_bad_geometry_and_naive_timestamps() -> None:
    with pytest.raises(ValueError):
        WatchedCryptoPosition(
            symbol="BTC/USD",
            qty=Decimal("-0.5"),  # No crypto shorts!
            entry_price=Decimal("100000"),
            take_profit_price=Decimal("108000"),
            stop_loss_price=Decimal("95000"),
            opened_at_utc=T0,
            day14_exit_utc=DAY14,
        )
    with pytest.raises(ValueError):
        WatchedCryptoPosition(
            symbol="BTC/USD",
            qty=Decimal("0.5"),
            entry_price=Decimal("100000"),
            take_profit_price=Decimal("94000"),  # TP <= SL!
            stop_loss_price=Decimal("95000"),
            opened_at_utc=T0,
            day14_exit_utc=DAY14,
        )
    with pytest.raises(ValueError):
        WatchedCryptoPosition(
            symbol="BTC/USD",
            qty=Decimal("0.5"),
            entry_price=Decimal("100000"),
            take_profit_price=Decimal("108000"),
            stop_loss_price=Decimal("95000"),
            opened_at_utc=datetime(2026, 12, 1, 12, 0),  # Naive timestamp!
            day14_exit_utc=DAY14,
        )
