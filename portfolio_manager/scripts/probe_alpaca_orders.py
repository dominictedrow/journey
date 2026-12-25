"""Alpaca PAPER order probe (06 build plan step 0, D-063 / D-067). Paper only: PaperBroker
hard-codes the paper URL, needs a PK key and refuses a non-PA account.

    python scripts/probe_alpaca_orders.py market    # Mon 11-30, market hours
    python scripts/probe_alpaca_orders.py preopen   # Tue 12-01, ~09:00 ET (before the open)
    python scripts/probe_alpaca_orders.py cleanup   # Tue after 09:30 ET: flatten the probe
    python scripts/probe_alpaca_orders.py crypto    # the BTC steps alone (any time, 24/7)

Each step records what Alpaca answered; a reject is a result, never a crash. Only orders with a
``probe-`` client id and the quantities the probe itself bought are ever touched.
Results append to docs/research/alpaca_order_probe.md; state (for Tue) in data/probe/state.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from decimal import ROUND_DOWN, ROUND_UP, Decimal
from pathlib import Path
from typing import Any

from qt.collect.http import HttpClient, HttpError
from qt.common import config
from qt.common.calendar import TradingCalendar
from qt.common.paths import repo_path
from qt.execution.broker import BrokerReject, PaperBroker

EQ, BTC = "SPY", "BTC/USD"
REPORT = Path("docs") / "research" / "alpaca_order_probe.md"
STATE = Path("data") / "probe" / "state.json"
CENT, Q4 = Decimal("0.01"), Decimal("0.0001")
BTC_USD = Decimal(15)  # probe 11-30: a 0.0001 BTC buy hit the $10 minimum


def raw_order(b, body: dict) -> dict:
    """POST an order body PaperBroker.submit can't express (bracket, a deliberate duplicate)."""
    return b.http.post(b._t("/v2/orders"), json=body, headers=b._h).json()


class Probe:
    def __init__(self, b, sleep=time.sleep, stamp: str | None = None) -> None:
        self.b, self.sleep = b, sleep
        self.stamp = stamp or datetime.now(UTC).strftime("%m%d%H%M%S")
        self.rows: list[tuple[str, str, str]] = []

    def cid(self, name: str) -> str:
        return f"probe-{name}-{self.stamp}"

    def record(self, step: str, result: str, detail: Any = "") -> None:
        self.rows.append((step, result, str(detail).replace("\n", " ").replace("|", "/")[:300]))
        print(f"[{step}] {result} {detail}")

    def attempt(self, step: str, fn) -> dict | None:
        try:
            o = fn()
        except (BrokerReject, HttpError) as e:
            self.record(step, f"REJECTED {e.status}", e.body)
            return None
        self.record(step, f"accepted ({o.get('status')})",
                     {k: o.get(k) for k in ("id", "qty", "type", "time_in_force", "order_class")})
        return o

    def submit(self, step: str, name: str, **kw) -> dict | None:
        return self.attempt(step, lambda: self.b.submit(client_order_id=self.cid(name), **kw))

    def wait(self, o: dict | None, want=("filled",), tries: int = 30) -> dict | None:
        """Poll an order until its status is in ``want`` (or final); None if it never got there."""
        for _ in range(tries):
            cur = self.b.order_by_client_id(o["client_order_id"]) if o else None
            if cur is None:
                return None
            if cur["status"] in want:
                return cur
            if cur["status"] in ("canceled", "rejected", "expired"):
                return None
            self.sleep(1)
        return None

    def quote(self, sym: str) -> tuple[Decimal, Decimal]:
        q = self.b.latest_quotes([sym])[sym]
        return q["bid"], q["ask"]

    def held(self, sym: str) -> Decimal:
        want = sym.replace("/", "")  # Alpaca lists crypto positions as BTCUSD
        p = next((p for p in self.b.positions() if p["symbol"].replace("/", "") == want), None)
        return Decimal(p["qty"]) if p else Decimal(0)

    def cancel_open_probe_orders(self) -> None:
        mine = [o for o in self.b.open_orders()
                if str(o.get("client_order_id", "")).startswith("probe-")]
        for o in mine:
            self.b.cancel(o["id"])
        self.record("cancel_probe_orders", f"{len(mine)} cancelled")


def cents(x: Decimal) -> Decimal:
    return x.quantize(CENT, rounding=ROUND_DOWN)


def buy_spy_5(p: Probe, name: str) -> Decimal:
    _, ask = p.quote(EQ)
    qty = (Decimal(5) / ask).quantize(Q4, rounding=ROUND_DOWN)
    o = p.wait(p.submit(f"{name}: $5 fractional market buy", name, symbol=EQ, side="buy",
                        qty=qty, type="market", tif="day"))  # fmt: skip
    got = Decimal(o["filled_qty"]) if o else Decimal(0)
    p.record(f"{name}: filled", "yes" if o else "NO", got)
    return got


def run_market(p: Probe, state: dict) -> None:
    acct = p.b.verify_paper()
    p.record("account_number", "PA prefix ok", f"{str(acct['account_number'])[:2]}... "
             f"({len(str(acct['account_number']))} chars)")  # fmt: skip
    bid, _ = p.quote(EQ)

    # a fractional limit, far from the market so it rests; then a duplicate client id on it
    lim = p.submit("fractional DAY limit buy", "fraclim", symbol=EQ, side="buy",
                   qty=Decimal("0.01"), type="limit", tif="day",
                   limit_price=cents(bid * Decimal("0.5")))  # fmt: skip
    p.attempt("duplicate client_order_id (raw POST)", lambda: raw_order(p.b, {
        "symbol": EQ, "side": "buy", "qty": "0.01", "type": "limit", "time_in_force": "day",
        "limit_price": str(cents(bid * Decimal("0.5"))), "client_order_id": p.cid("fraclim")}))
    if lim:
        p.b.cancel(lim["id"])

    qty = buy_spy_5(p, "spy1")
    if qty <= 0:
        p.record("STOP", "the fractional buy did not fill; nothing else is meaningful")
        return
    stop = p.submit("fractional DAY stop sell (market hours)", "stop1", symbol=EQ, side="sell",
                    qty=qty, type="stop", tif="day", stop_price=cents(bid * Decimal("0.9")))
    if stop:
        p.sleep(3)
        cur = p.b.order_by_client_id(stop["client_order_id"])
        p.record("fractional stop after 3 s", cur["status"] if cur else "not found")

    # D-067: a buy on a held name while its sell stop rests (wash-trade rule), plain and bracket
    p.submit("plain limit buy on held name, stop resting", "washbuy", symbol=EQ, side="buy",
             qty=Decimal("0.01"), type="limit", tif="day",
             limit_price=cents(bid * Decimal("0.5")))  # fmt: skip
    br = p.attempt("bracket buy (1 share) on held name, stop resting", lambda: raw_order(p.b, {
        "symbol": EQ, "side": "buy", "qty": "1", "type": "limit", "time_in_force": "day",
        "limit_price": str(cents(bid * Decimal("0.5"))), "order_class": "bracket",
        "take_profit": {"limit_price": str(cents(bid * Decimal("0.6")))},
        "stop_loss": {"stop_price": str(cents(bid * Decimal("0.45")))},
        "client_order_id": p.cid("bracket")}))
    if br:
        p.b.cancel(br["id"])

    # cancel-then-sell timing: a sell sent right after the cancel, then after it completes
    if stop:
        t0 = time.monotonic()
        p.b.cancel(stop["id"])
        sell = p.submit("market sell sent right after the stop cancel", "sellnow", symbol=EQ,
                        side="sell", qty=qty, type="market", tif="day")  # fmt: skip
        done = p.wait(stop, want=("canceled",))
        p.record("stop cancel completed after", f"{(time.monotonic() - t0) * 1000:.0f} ms",
                 done["status"] if done else "not seen as canceled")  # fmt: skip
        if sell is None:
            sell = p.submit("market sell after the cancel completed", "sellafter", symbol=EQ,
                            side="sell", qty=qty, type="market", tif="day")  # fmt: skip
        p.record("spy1 sold", "yes" if p.wait(sell) else "NO")

    run_crypto(p)
    state["spy_qty"] = str(buy_spy_5(p, "spy2"))  # held overnight for the pre-open stop
    p.cancel_open_probe_orders()


def run_crypto(p: Probe) -> None:
    # crypto: a GTC stop_limit on a tiny BTC position (Alpaca takes its fee out of the BTC)
    _, ca = p.quote(BTC)
    qty = (BTC_USD / ca).quantize(Q4, rounding=ROUND_UP)  # Alpaca: crypto orders >= $10 notional
    btc = p.wait(p.submit(f"{qty} BTC market buy", "btcbuy", symbol=BTC, side="buy", qty=qty,
                          type="market", tif="gtc"))  # fmt: skip
    have = p.held(BTC)
    p.record("BTC position after fee", str(have), "filled" if btc else "buy not filled")
    if have > 0:
        cb, _ = p.quote(BTC)
        sl = p.submit("crypto GTC stop_limit sell", "btcstop", symbol=BTC, side="sell", qty=have,
                      type="stop_limit", tif="gtc", stop_price=cents(cb * Decimal("0.8")),
                      limit_price=cents(cb * Decimal("0.79")))  # fmt: skip
        if sl:
            p.b.cancel(sl["id"])
            p.wait(sl, want=("canceled",))
        out = p.wait(p.submit("BTC market sell (flatten)", "btcsell", symbol=BTC, side="sell",
                              qty=have, type="market", tif="gtc"))  # fmt: skip
        p.record("BTC flattened", "yes" if out else "NO", p.held(BTC))


def run_preopen(p: Probe, state: dict, cal: TradingCalendar) -> None:
    p.b.verify_paper()
    now = datetime.now(UTC)
    p.record("market open now?", str(cal.is_open_at(now)), now.isoformat())
    qty = Decimal(state.get("spy_qty", "0"))
    if qty <= 0:
        p.record("STOP", "no probe SPY held (run `market` first)")
        return
    bid, ask = p.quote(EQ)
    ref = bid if bid > 0 else ask
    stop = p.submit("fractional DAY stop sell, pre-open", "stop2", symbol=EQ, side="sell",
                    qty=qty, type="stop", tif="day", stop_price=cents(ref * Decimal("0.9")))
    if stop:
        p.sleep(5)
        cur = p.b.order_by_client_id(stop["client_order_id"])
        p.record("pre-open stop after 5 s", cur["status"] if cur else "not found")
        p.record("NOTE", "leave it; check its status after 09:30, then run `cleanup`")


def run_cleanup(p: Probe, state: dict) -> None:
    p.b.verify_paper()
    p.cancel_open_probe_orders()
    p.sleep(2)
    qty = min(Decimal(state.get("spy_qty", "0")), p.held(EQ))
    if qty > 0:
        o = p.wait(p.submit("sell the probe's SPY", "flat", symbol=EQ, side="sell", qty=qty,
                            type="market", tif="day"))  # fmt: skip
        p.record("SPY flattened", "yes" if o else "NO (market closed?)")
        if o:
            state["spy_qty"] = "0"
    else:
        p.record("SPY flattened", "nothing to sell")


def write_report(p: Probe, mode: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", encoding="utf-8", newline="\n") as f:
        if new:
            f.write("# Alpaca paper order probe (06 build plan step 0)\n\n"
                    "Raw results, appended by `scripts/probe_alpaca_orders.py`.\n")
        f.write(f"\n## `{mode}` · {datetime.now(UTC):%Y-%m-%d %H:%M} UTC\n\n"
                "| Step | Result | Detail |\n|---|---|---|\n")
        f.writelines(f"| {s} | {r} | {d} |\n" for s, r, d in p.rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["market", "preopen", "cleanup", "crypto"])
    mode = ap.parse_args().mode
    settings = config.load(profile="paper")
    state_path = repo_path(STATE)
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    with HttpClient(settings.config.collect.http) as http:
        p = Probe(PaperBroker.from_settings(settings, http))
        try:
            if mode == "market":
                run_market(p, state)
            elif mode == "crypto":
                p.b.verify_paper()
                run_crypto(p)
            elif mode == "preopen":
                run_preopen(p, state, TradingCalendar(settings.config.calendar))
            else:
                run_cleanup(p, state)
        except Exception as e:  # noqa: BLE001 - keep what was learned, then fail loudly
            p.record("CRASH", type(e).__name__, e)
            raise
        finally:
            write_report(p, mode, repo_path(REPORT))
            state_path.parent.mkdir(parents=True, exist_ok=True)
            state_path.write_text(json.dumps(state), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
