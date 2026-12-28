"""Live smoke test (06 spec §11 item 10): a $1 fractional SPY buy, its DAY stop, the cancel, then a
sell, on the Alpaca PAPER account. Run by hand in market hours while the scheduler runs:

    QT_LIVE_SMOKE=1 python -m pytest tests/test_live_smoke.py -s
    (PowerShell: $env:QT_LIVE_SMOKE='1'; python -m pytest tests/test_live_smoke.py -s)

The executor runs beside it, so the test keeps out of its way:
- client ids start with ``smoke-``, which the executor never treats as its own
  (``_cid_kind`` is None);
- it skips if SPY is already held or has open orders (those would be the executor's);
- it starts right after an ``exec_fills`` run, and only between 10:00 and 15:15 ET, so the
  ~20 s hold doesn't overlap a reconcile (which would adopt the SPY as an unknown position)
  or the 09:45/15:30 jobs.
"""

from __future__ import annotations

import os
import time
from datetime import UTC, datetime, timedelta
from decimal import ROUND_DOWN, ROUND_UP, Decimal

import pytest

from qt.collect.http import HttpClient
from qt.common import config
from qt.common.calendar import ET, TradingCalendar
from qt.db.conn import connect
from qt.execution.broker import PaperBroker

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.environ.get("QT_LIVE_SMOKE") != "1", reason="set QT_LIVE_SMOKE=1"),
]

SYM, NOTIONAL = "SPY", Decimal("1")


def _poll(fn, secs: float, every: float = 1.0):
    end = time.monotonic() + secs
    while time.monotonic() < end:
        if (v := fn()) is not None:
            return v
        time.sleep(every)
    return None


def _held(b: PaperBroker) -> Decimal:
    return sum((Decimal(p["qty"]) for p in b.positions() if p["symbol"] == SYM), Decimal(0))


def _after_fills_run(settings) -> bool:
    """True right after a fresh ok ``exec_fills`` run: the next one is ~5 min away."""
    with connect(settings) as c:
        r = c.execute("SELECT finished_at FROM runs WHERE stage = 'exec_fills' AND status = 'ok' "
                      "ORDER BY started_at DESC LIMIT 1").fetchone()  # fmt: skip
    return bool(r and r[0] and datetime.now(UTC) - r[0] < timedelta(seconds=30))


def test_live_smoke():
    s = config.load(profile="paper")
    now = datetime.now(UTC)
    cal = TradingCalendar(s.config.calendar)
    et = now.astimezone(ET)
    if not (cal.is_open_at(now) and et.replace(hour=10, minute=0) <= et
            and et <= et.replace(hour=15, minute=15)):  # fmt: skip
        pytest.skip("run between 10:00 and 15:15 ET on a session")

    with HttpClient(s.config.collect.http) as http:
        b = PaperBroker.connect_checked(s, http)  # PK key + PA account, or it raises
        if _held(b) or any(o["symbol"] == SYM for o in b.open_orders()):
            pytest.skip(f"the executor holds or trades {SYM}; the smoke test stays out")
        assert _poll(lambda: True if _after_fills_run(s) else None, 330, 2), \
            "no exec_fills run seen in 5.5 min: is the scheduler running?"  # fmt: skip

        tag = f"smoke-{now:%Y%m%d%H%M%S}"
        ask = b.latest_quotes([SYM])[SYM]["ask"]
        qty = (NOTIONAL / ask).quantize(Decimal("0.000001"), ROUND_UP)  # >= $1, Alpaca's minimum
        buy = b.submit(symbol=SYM, side="buy", qty=qty, type="market", tif="day",
                       client_order_id=f"{tag}-buy")  # fmt: skip
        filled = _poll(lambda: (o := b.order_by_client_id(buy["client_order_id"]))
                       and o["status"] == "filled" and o or None, 30)  # fmt: skip
        assert filled, "buy didn't fill in 30 s"
        got = Decimal(filled["filled_qty"])
        try:
            stop_px = (Decimal(filled["filled_avg_price"]) * Decimal("0.9")).quantize(
                Decimal("0.01"), ROUND_DOWN)  # fmt: skip
            stop = b.submit(symbol=SYM, side="sell", qty=got, type="stop", tif="day",
                            stop_price=stop_px, client_order_id=f"{tag}-stop")  # fmt: skip
            assert stop["status"] in ("new", "accepted", "pending_new"), stop["status"]
            b.cancel(stop["id"])
            gone = _poll(lambda: (o := b.order_by_client_id(stop["client_order_id"]))
                         and o["status"] == "canceled" and o or None, 15)  # fmt: skip
            assert gone, "stop cancel didn't complete in 15 s"
        finally:  # always flatten, so the executor never sees the SPY
            b.cancel_all_for(SYM)
            time.sleep(2)
            q = _held(b)
            if q > 0:
                sell = b.submit(symbol=SYM, side="sell", qty=q, type="market", tif="day",
                                client_order_id=f"{tag}-sell")  # fmt: skip
                _poll(lambda: (o := b.order_by_client_id(sell["client_order_id"]))
                      and o["status"] == "filled" and o or None, 30)  # fmt: skip
        assert _held(b) == 0, f"{SYM} still held after the smoke test: flatten by hand"
