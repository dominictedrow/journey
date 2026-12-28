"""Phase 11 CLI Kill Switch & Lightweight Resume (component doc 11 section 5, D-091).

CLI:
    python -m qt.go_live.kill [--reason "..."] [--flatten] [--no-cancel]
    python -m qt.go_live.kill --resume [--reason "..."]
    python -m qt.go_live.kill --status
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
import uuid
from collections.abc import Callable
from decimal import Decimal
from typing import Any

import psycopg

from qt.common import alerts
from qt.common.config import Settings
from qt.execution.broker import Broker
from qt.go_live.state import halt_status, record_halt, record_resume

log = logging.getLogger("qt.go_live.kill")


def _is_crypto_position(pos: dict[str, Any]) -> bool:
    """Detect crypto positions via Alpaca's asset_class or legacy slash symbol fallback."""
    if str(pos.get("asset_class") or "").lower() == "crypto":
        return True
    return "/" in str(pos.get("symbol") or "")


def _await_cancel_all(
    broker: Broker,
    *,
    tries: int,
    pause: float,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Wait (bounded) for canceled orders to leave open_orders() so locked qty is released."""
    remaining: list[dict[str, Any]] = []
    attempts = max(1, tries)
    for attempt in range(attempts):
        remaining = broker.open_orders()
        if not remaining:
            return True
        if attempt + 1 < attempts:
            sleep(pause)
    log.warning(
        "kill_switch_cancel_not_settled",
        extra={"remaining_open_orders": len(remaining)},
    )
    return False


def trigger_kill_switch(
    conn: psycopg.Connection,
    settings: Settings,
    broker: Broker | None = None,
    *,
    reason: str = "manual_cli_halt",
    cancel_open: bool | None = None,
    flatten: bool | None = None,
    run_id: str | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Persist HALT immediately, then optionally cancel open orders and flatten positions."""
    ks = settings.config.go_live.kill_switch
    ec = settings.config.execution
    do_cancel = ks.default_cancel_open if cancel_open is None else cancel_open
    do_flatten = ks.default_flatten if flatten is None else flatten

    # 1. Persist halt FIRST so concurrent jobs stop before any broker network call returns.
    eid = record_halt(
        conn,
        reason=reason,
        profile=settings.profile,
        canceled=0,
        flattened=0,
        run_id=run_id,
    )
    conn.commit()

    canceled = 0
    flattened = 0
    failed_symbols: list[str] = []
    errors: list[str] = []

    if broker is not None and do_cancel:
        try:
            canceled = int(broker.cancel_all())
        except Exception as e:
            errors.append(f"cancel_all failed: {e}")
            log.exception("kill_switch_cancel_failed")

    if broker is not None and do_flatten:
        if do_cancel and canceled > 0:
            try:
                _await_cancel_all(
                    broker,
                    tries=ec.cancel_wait_tries,
                    pause=ec.cancel_wait_pause_sec,
                    sleep=sleep,
                )
            except Exception as e:
                errors.append(f"cancel settlement check failed: {e}")
                log.exception("kill_switch_cancel_wait_failed")

        try:
            positions = broker.positions()
        except Exception as e:
            errors.append(f"flatten positions() failed: {e}")
            log.exception("kill_switch_positions_failed")
            positions = []

        for pos in positions:
            sym = str(pos.get("symbol", "<unknown>"))
            try:
                qty_raw = Decimal(str(pos.get("qty", "0")))
                if qty_raw == 0:
                    continue
                side = "sell" if qty_raw > 0 else "buy"
                tif = "gtc" if _is_crypto_position(pos) else "day"
                cid = f"qt-kill-{uuid.uuid4().hex[:12]}"
                broker.submit(
                    symbol=sym,
                    side=side,
                    qty=abs(qty_raw),
                    type="market",
                    tif=tif,
                    client_order_id=cid,
                )
                flattened += 1
            except Exception as e:
                failed_symbols.append(sym)
                errors.append(f"flatten {sym} failed: {e}")
                log.exception("kill_switch_flatten_position_failed", extra={"symbol": sym})

    if canceled or flattened:
        eid = record_halt(
            conn,
            reason=reason,
            profile=settings.profile,
            canceled=canceled,
            flattened=flattened,
            run_id=run_id,
        )
        conn.commit()

    alert_body = (
        f"profile={settings.profile} reason={reason} canceled={canceled} flattened={flattened}"
    )
    if failed_symbols:
        alert_body += f" failed_symbols={','.join(failed_symbols)}"
    alerts.alert("critical", "kill_switch", "Kill switch HALTED trading", alert_body)
    return {
        "halted": True,
        "event_id": eid,
        "reason": reason,
        "canceled_orders": canceled,
        "flattened_positions": flattened,
        "failed_symbols": failed_symbols,
        "errors": errors,
    }


def resume_trading(
    conn: psycopg.Connection,
    settings: Settings,
    *,
    reason: str = "manual_cli_resume",
    run_id: str | None = None,
) -> dict[str, Any]:
    """Lightweight Dom-controlled resume: clears halted state in ``risk_events``."""
    eid = record_resume(conn, reason=reason, profile=settings.profile, run_id=run_id)
    conn.commit()
    log.info(
        "kill_switch_resumed",
        extra={"event_id": eid, "reason": reason, "profile": settings.profile},
    )
    return {"halted": False, "event_id": eid, "reason": reason}


def main(argv: list[str] | None = None) -> int:
    from qt.collect.http import HttpClient
    from qt.common import config
    from qt.db import conn as dbconn
    from qt.go_live.switch import make_broker

    ap = argparse.ArgumentParser(prog="python -m qt.go_live.kill")
    ap.add_argument("--profile", default="paper")
    ap.add_argument("--reason", default=None)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--flatten", action="store_true")
    ap.add_argument("--no-cancel", action="store_true")
    a = ap.parse_args(argv)

    settings = config.load(profile=a.profile)
    with dbconn.connect(settings) as conn:
        if a.status:
            hs = halt_status(conn)
            print(f"halted={hs.halted} reason={hs.reason!r} at={hs.at} event_id={hs.event_id}")
            return 0
        if a.resume:
            res = resume_trading(conn, settings, reason=a.reason or "manual_cli_resume")
            print(f"RESUMED trading (event_id={res['event_id']}, reason={res['reason']!r})")
            return 0

        broker = None
        broker_err: str | None = None
        need_broker = not a.no_cancel or a.flatten
        http_ctx = HttpClient(settings.config.collect.http) if need_broker else None
        try:
            if http_ctx is not None:
                try:
                    broker = make_broker(settings, http_ctx, conn=conn, allow_halted=True)
                except Exception as e:
                    broker_err = f"broker_unavailable: {e}"
                    print(
                        f"WARNING: broker unavailable ({e}); persisting DB halt anyway",
                        file=sys.stderr,
                    )
            res = trigger_kill_switch(
                conn,
                settings,
                broker=broker,
                reason=a.reason or "manual_cli_halt",
                cancel_open=not a.no_cancel,
                flatten=a.flatten,
            )
            if broker_err is not None:
                res["errors"].append(broker_err)
        finally:
            if http_ctx is not None:
                http_ctx.close()
        print(
            f"HALTED trading (event_id={res['event_id']}, canceled={res['canceled_orders']}, "
            f"flattened={res['flattened_positions']}, reason={res['reason']!r})"
        )
        if res["failed_symbols"]:
            print(
                f"FAILED to flatten symbols: {', '.join(res['failed_symbols'])}",
                file=sys.stderr,
            )
        return 0 if not res["errors"] else 1


if __name__ == "__main__":
    sys.exit(main())
