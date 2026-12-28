"""exec_crypto (D-067): the 24/7 crypto checker while XNYS is closed. Saturday 2026-03-07,
Sunday 2026-03-08 (the DST switch day, 15:00 UTC is still a closed Sunday)."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

import pytest
from tests.test_exec_jobs import MID, NOSLEEP, SAT, Env, alerted  # noqa: F401

from qt.common.calendar import TradingCalendar
from qt.execution import cycle
from qt.execution.crypto import crypto_watchdog, exec_crypto

SUN = datetime(2026, 3, 8, 15, 0, tzinfo=UTC)


@pytest.fixture
def env(settings, db, db_conn):
    return Env(settings, db, db_conn)


@pytest.mark.db
def test_saturday_arms_crypto_stop_only(env, alerted):  # noqa: F811
    env.asset("BTC/USD", "crypto", bid="100", ask="100.1")
    env.asset("AAA", bid="100")
    env.broker.assets["BTC/USD"] = {"symbol": "BTC/USD", "price_increment": "0.01"}
    env.hold("BTC/USD", "crypto_risk", qty="0.5", atr=5.0, cls="crypto")
    env.hold("AAA")
    assert env.run(exec_crypto, SAT, sleep=NOSLEEP) == "ok"
    (sl,) = env.live(type="stop_limit")
    assert sl["symbol"] == "BTC/USD"
    assert env.live(symbol="AAA") == []


@pytest.mark.db
def test_skipped_while_open(env):
    assert env.run(exec_crypto, MID) == "skipped"
    assert env.q("SELECT 1 FROM runs") == []


@pytest.mark.db
def test_old_crypto_entry_cancelled_on_sunday(env, alerted):  # noqa: F811
    aid = env.asset("BTC/USD", "crypto", bid="100", ask="100.1")
    for n, when in (("old", "2026-03-07T10:00:00+00:00"), ("new", "2026-03-08T14:00:00+00:00")):
        o = env.broker.submit(symbol="BTC/USD", side="buy", qty=Decimal(1), type="limit",
                              tif="gtc", limit_price=Decimal(90),
                              client_order_id=f"qt-9-{n}-0")  # fmt: skip
        o["submitted_at"] = when
        cycle._submit(env.conn, env.broker, asset_id=aid, proposed_id=None, kind="entry",
                      decision=None, arrival=None, run_id="r", symbol="BTC/USD", side="buy",
                      qty=Decimal(1), type="limit", tif="gtc", limit_price=Decimal(90),
                      client_order_id=f"qt-9-{n}-0")  # fmt: skip
    assert env.run(exec_crypto, SUN, sleep=NOSLEEP) == "ok"
    by = {o["client_order_id"]: o["status"] for o in env.broker.order_list}
    assert by["qt-9-old-0"] == "canceled" and by["qt-9-new-0"] == "accepted"


@pytest.mark.db
def test_crypto_watchdog(env, alerted):  # noqa: F811
    cal = TradingCalendar(env.settings.config.calendar)
    assert crypto_watchdog(env.connect, cal, 20, MID) is False  # open: nothing to watch
    assert crypto_watchdog(env.connect, cal, 20, SAT) is True
    assert alerted == [("critical", "exec_crypto_missed")]
    env.conn.execute(
        "INSERT INTO runs (run_id, stage, profile, config_hash, git_sha, started_at, status) "
        "VALUES ('r1', 'exec_crypto', 'dev', 'h', 'g', '2026-03-07T14:50:00+00:00', 'ok')")
    assert crypto_watchdog(env.connect, cal, 20, SAT) is False
    assert crypto_watchdog(env.connect, cal, 5, SAT) is True  # last ok is 10 min old


@pytest.mark.db
def test_not_paper_sends_nothing(env):
    env.asset("BTC/USD", "crypto", bid="100", ask="100.1")
    env.hold("BTC/USD", "crypto_risk", qty="0.5", atr=5.0, cls="crypto")
    env.broker.account_number = "LIVE1"
    with pytest.raises(RuntimeError, match="PA"):
        env.run(exec_crypto, SAT, sleep=NOSLEEP)
    assert env.broker.order_list == []


@pytest.mark.db
def test_crypto_watchdog_quiet_right_after_close(env, alerted):  # noqa: F811
    cal = TradingCalendar(env.settings.config.calendar)
    close = datetime(2026, 3, 6, 21, 0, tzinfo=UTC)  # Fri 16:00 ET, no exec_crypto run yet
    assert crypto_watchdog(env.connect, cal, 20, close.replace(minute=5)) is False
    assert alerted == []
    assert crypto_watchdog(env.connect, cal, 20, close.replace(minute=25)) is True
