"""Subprocess CLI runner for ``rules_daily`` (18:30 ET live decision).

Invoked by :meth:`qt.orchestrator.jobs.JobRunner.exec` via ``_run_build`` so that
PyTorch, CUDA, and model weights loaded during the ~3-minute rules cycle are
100% reclaimed by the OS on process exit rather than staying resident in the
long-running scheduler process.

    QT_PROFILE=paper python -m qt.orchestrator.run_rules_daily
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime


def main(argv: list[str] | None = None) -> int:
    from qt.collect.http import HttpClient
    from qt.common import alerts, config
    from qt.common import logging as qtlog
    from qt.db import conn as dbconn
    from qt.execution import cycle
    from qt.go_live.switch import make_broker

    ap = argparse.ArgumentParser(prog="python -m qt.orchestrator.run_rules_daily")
    ap.add_argument(
        "--profile",
        choices=config.PROFILES,
        default=None,
        help="config profile (default: QT_PROFILE env, then the default profile)",
    )
    ap.add_argument(
        "--now",
        type=datetime.fromisoformat,
        default=None,
        help="optional ISO-8601 timestamp override for the decision run",
    )
    args = ap.parse_args(argv)

    settings = config.load(profile=args.profile)
    connect = lambda: dbconn.connect(settings)  # noqa: E731
    qtlog.setup(settings, connect=connect)
    http = HttpClient(settings.config.collect.http)
    try:
        with connect() as conn:
            broker = make_broker(settings, http, conn)
        status = cycle.run_rules_daily(settings, connect, broker, now=args.now)
        print(f"rules_daily: {status}")
        return 0
    finally:
        http.close()
        a = alerts.get()
        if a is not None:
            a.flush()


if __name__ == "__main__":
    sys.exit(main())
