"""Broker-agnostic live-trading switch & factory (component doc 11 section 4, D-091).

Paper trading remains the hard default. Live trading requires ALL of:
1. ``settings.profile == 'live'``
2. ``settings.config.go_live.enabled == True``
3. Separate live credentials in ``.env`` (``LIVE_BROKER_API_KEY`` / ``LIVE_BROKER_API_SECRET``),
   distinct from any Alpaca paper ``PK`` key
4. Interactive activation recorded in ``risk_events`` (``live_enabled``)
5. System is not halted (``not is_halted(conn)``)
6. A registered broker adapter matching ``settings.config.go_live.broker``

CLI:
    python -m qt.go_live.switch --status
    python -m qt.go_live.switch --enable [--override-gate --reason "..."]
    python -m qt.go_live.switch --disable [--reason "..."]
"""

from __future__ import annotations

import argparse
import sys

import psycopg

from qt.collect.http import HttpClient
from qt.common.config import Settings
from qt.execution.broker import (
    _LIVE_BROKERS,
    Broker,
    PaperBroker,
    registered_live_brokers,
)
from qt.go_live.gate import evaluate_gate, format_markdown
from qt.go_live.state import (
    is_halted,
    live_status,
    record_live_disable,
    record_live_enable,
)


class LiveSwitchError(RuntimeError):
    """Raised when live-mode guards refuse to construct a live broker."""


def validate_live_credentials(settings: Settings) -> None:
    s = settings.secrets
    if not s.has("live_broker_api_key") or not s.has("live_broker_api_secret"):
        raise LiveSwitchError(
            "LIVE_BROKER_API_KEY and LIVE_BROKER_API_SECRET must be set in .env for live trading"
        )
    live_key = s.live_broker_api_key.get_secret_value()  # type: ignore[union-attr]
    if live_key.startswith("PK"):
        raise LiveSwitchError(
            "LIVE_BROKER_API_KEY starts with 'PK' (paper key); refusing live mode"
        )
    if s.has("alpaca_api_key_id") and live_key == s.alpaca_api_key_id.get_secret_value():  # type: ignore[union-attr]
        raise LiveSwitchError(
            "LIVE_BROKER_API_KEY matches paper ALPACA_API_KEY_ID; refusing live mode"
        )


def make_broker(
    settings: Settings,
    http: HttpClient,
    conn: psycopg.Connection | None = None,
    *,
    allow_halted: bool = False,
) -> Broker:
    """Return the active Broker for ``settings.profile`` (paper by default, guarded for live)."""
    if settings.profile != "live":
        return PaperBroker.connect_checked(settings, http)

    gl = settings.config.go_live
    if not gl.enabled:
        raise LiveSwitchError("refusing live mode: go_live.enabled is false in config")

    validate_live_credentials(settings)

    if conn is None:
        raise LiveSwitchError(
            "refusing live mode: DB connection required to verify activation & halt state"
        )
    if not allow_halted and is_halted(conn):
        raise LiveSwitchError("refusing live mode: kill switch is currently HALTED")
    ls = live_status(conn)
    if not ls.enabled:
        raise LiveSwitchError(
            "refusing live mode: no active live_enabled confirmation in DB; "
            "run `python -m qt.go_live.switch --enable`"
        )

    factory = _LIVE_BROKERS.get(gl.broker)
    if factory is None:
        avail = ", ".join(registered_live_brokers()) or "(none registered)"
        raise LiveSwitchError(
            f"live broker adapter {gl.broker!r} is not registered (available: {avail})"
        )

    broker = factory(settings, http)
    broker.verify_mode("live")
    return broker


def confirmation_phrase(capital_usd: float) -> str:
    return f"ENABLE LIVE {int(round(capital_usd))}"


def enable_live_interactive(
    conn: psycopg.Connection,
    settings: Settings,
    *,
    override_gate: bool = False,
    override_reason: str | None = None,
    prompt_fn=input,
) -> int:
    """Run gate check, validate live credentials, prompt Dom to confirm, and log activation."""
    gl = settings.config.go_live
    validate_live_credentials(settings)
    report = evaluate_gate(conn, settings)
    print(format_markdown(report))

    if not report.passed:
        if not override_gate or not override_reason:
            raise LiveSwitchError(
                "go-live gate FAILED; pass --override-gate --reason '...' "
                "only if intentionally overriding"
            )

    expected = confirmation_phrase(gl.initial_capital_usd)
    typed = prompt_fn(f"Type '{expected}' to confirm enabling live trading ({gl.broker}): ").strip()
    if typed != expected:
        raise LiveSwitchError("confirmation phrase did not match; live trading NOT enabled")

    eid = record_live_enable(
        conn,
        broker=gl.broker,
        capital_usd=gl.initial_capital_usd,
        gate_passed=report.passed,
        override_reason=override_reason if not report.passed else None,
    )
    conn.commit()
    return eid


def main(argv: list[str] | None = None) -> int:
    from qt.common import config
    from qt.db import conn as dbconn

    ap = argparse.ArgumentParser(prog="python -m qt.go_live.switch")
    ap.add_argument("--profile", default="paper")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--status", action="store_true")
    g.add_argument("--enable", action="store_true")
    g.add_argument("--disable", action="store_true")
    ap.add_argument("--override-gate", action="store_true")
    ap.add_argument("--reason", default=None)
    a = ap.parse_args(argv)

    settings = config.load(profile=a.profile)
    with dbconn.connect(settings) as conn:
        if a.status:
            ls = live_status(conn)
            hs = is_halted(conn)
            gl = settings.config.go_live
            print(
                f"profile={settings.profile} config.go_live.enabled={gl.enabled} "
                f"broker={gl.broker} db_live_enabled={ls.enabled} halted={hs}"
            )
            return 0
        if a.disable:
            eid = record_live_disable(conn, reason=a.reason or "manual_cli_disable")
            conn.commit()
            print(f"live trading DISABLED (risk_events.id={eid})")
            return 0
        if not sys.stdin.isatty():
            print("ERROR: --enable requires an interactive terminal (TTY)", file=sys.stderr)
            return 2
        try:
            eid = enable_live_interactive(
                conn,
                settings,
                override_gate=a.override_gate,
                override_reason=a.reason,
            )
        except LiveSwitchError as e:
            print(f"REFUSED: {e}", file=sys.stderr)
            return 1
        print(f"live trading ENABLED (risk_events.id={eid})")
        return 0


if __name__ == "__main__":
    sys.exit(main())
