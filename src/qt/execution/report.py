"""Weekly slippage report (Phase 6 step 4a, spec section 7): ``reports/slippage/YYYY-Www.md``."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from qt.common import alerts
from qt.common.calendar import ET
from qt.common.config import Settings
from qt.common.paths import repo_path
from qt.common.reports import _table
from qt.common.runs import run_context


def _stats(v: list[float]) -> tuple[str, str]:
    return (f"{np.mean(v):.1f}", f"{np.percentile(v, 90):.1f}") if v else ("", "")


def write_slippage_report(settings: Settings, connect: Callable[[], Any], week_end: date) -> Path:
    """Write the report for the ISO week ending ``week_end`` (a Sunday); alert on high slippage."""
    cfg = settings.config.execution.report
    costs = settings.config.validation.costs_bps_per_side
    start = datetime.combine(week_end - timedelta(days=6), time(), ET)
    end = datetime.combine(week_end + timedelta(days=1), time(), ET)
    with connect() as conn:
        orders = conn.execute(
            """SELECT a.asset_class, o.kind, o.filled_at IS NOT NULL, o.slippage_bps,
                      o.slippage_arrival_bps, a.ticker, o.order_id
               FROM orders o JOIN assets a USING (asset_id)
               WHERE o.alpaca_id IS NOT NULL AND o.submitted_at >= %s AND o.submitted_at < %s
               ORDER BY o.order_id""",
            (start, end),
        ).fetchall()  # fmt: skip
        stop_hits = conn.execute(
            "SELECT count(*) FROM proposed_orders WHERE reason_code IN ('STOP_HARD', 'STOP_TRAIL') "
            "AND created_at >= %s AND created_at < %s",
            (start, end),
        ).fetchone()[0]  # fmt: skip
        recon = [r[0] for r in conn.execute(
            "SELECT ts FROM risk_events WHERE type = 'reconcile_diff' AND ts >= %s AND ts < %s "
            "ORDER BY ts", (start, end)).fetchall()]  # fmt: skip

    groups: dict[tuple[str, str], list[Any]] = defaultdict(list)
    for r in orders:
        groups[(r[0], r[1])].append(r)
    rows = []
    for (cls, kind), g in sorted(groups.items()):
        filled = [r for r in g if r[2]]
        dec = [float(r[3]) for r in filled if r[3] is not None]
        arr = [float(r[4]) for r in filled if r[4] is not None]
        rows.append((cls, kind, len(g), f"{len(filled) / len(g):.0%}", *_stats(dec), *_stats(arr),
                     costs.get(cls, "")))  # fmt: skip
    ent = [r for r in orders if r[1] == "entry"]
    nent = sum(1 for r in ent if r[2])
    ent_rate = f"{nent / len(ent):.0%} ({len(ent)} entries)" if ent else "n/a"
    worst = sorted((r for r in orders if r[2] and r[3] is not None), key=lambda r: -float(r[3]))
    stops_filled = sum(1 for r in orders if r[1] == "stop" and r[2])
    iso = week_end.isocalendar()
    nfills = sum(1 for r in orders if r[2])

    out = [f"# Slippage report {iso.year}-W{iso.week:02d} (week ending {week_end})", ""]
    if not nfills:
        out += ["No fills this week.", ""]
    out += [
        "## By asset class and order kind (bps; positive = worse than the reference)", "",
        _table(["class", "kind", "orders", "fill rate", "mean vs decision", "p90 vs decision",
                "mean vs arrival", "p90 vs arrival", "modeled cost/side"], rows), "",
        f"## Worst {cfg.worst_n} fills (vs decision)", "",
        _table(["ticker", "kind", "class", "bps vs decision"],
               [(r[5], r[1], r[0], f"{float(r[3]):.1f}") for r in worst[: cfg.worst_n]]), "",
        "## Entries and stops", "",
        f"- Entry fill rate: {ent_rate} (target ~70%)",
        f"- Stop orders filled: {stops_filled}; close-based stop hits (STOP_HARD/STOP_TRAIL "
        f"proposals): {stop_hits}",
        "", "_Close-based hits are counted from proposed_orders, not matched to the fills._", "",
        "## Reconcile diffs", "",
        f"{len(recon)} reconcile_diff event(s)",
        *(f"- {t.astimezone(ET):%Y-%m-%d %H:%M} ET" for t in recon), "",
    ]  # fmt: skip
    d = repo_path(cfg.dir)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{iso.year}-W{iso.week:02d}.md"
    path.write_text("\n".join(out), encoding="utf-8", newline="\n")

    by_cls: dict[str, list[float]] = defaultdict(list)
    for r in orders:
        if r[2] and r[3] is not None:
            by_cls[r[0]].append(float(r[3]))
    for cls, v in sorted(by_cls.items()):
        excess = float(np.mean(v)) - float(costs.get(cls, 0))
        if len(v) >= cfg.min_fills and excess > cfg.slippage_alert_bps:
            alerts.alert("warn", "slippage_high", f"High slippage: {cls}",
                         f"{iso.year}-W{iso.week:02d}: mean {np.mean(v):.1f} bps vs decision over "
                         f"{len(v)} fills, {excess:.1f} bps above the modeled cost")  # fmt: skip
    return path


def slippage_weekly(
    settings: Settings, connect: Callable[[], Any], now: datetime | None = None
) -> str:
    """Sunday 18:00 ET job: report on the week ending today (ET)."""
    now = now or datetime.now(ET)
    with run_context("slippage_weekly", settings, connect) as run:
        write_slippage_report(settings, connect, now.astimezone(ET).date())
        return run.status
