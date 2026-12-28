"""Phase 11 Go-Live Gate & Scorecard (component doc 11 section 3, D-091).

Evaluates the paper-trading run against:
1. 3-month paper window (calendar days & trading sessions).
2. Realized max drawdown <= max_dd_ratio * backtest_worst_dd (1.5x default).
3. Realized rank IC within max_ic_se (1.0 SE) of backtest OOS IC.
4. No weekly losing trend (positive cumulative return, non-negative mean & trailing weekly return,
   and weekly win rate >= threshold).
5. S&P 500 (SPY) downside-resilience scorecard (excess return overall and during SPY down weeks).

CLI:
    python -m qt.go_live.gate [--asof YYYY-MM-DD] [--write-report]
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psycopg

from qt.common.config import GoLiveCfg, Settings
from qt.common.paths import repo_path


@dataclass(frozen=True)
class GateCheck:
    name: str
    passed: bool
    observed: float | None
    threshold: float | None
    detail: str


@dataclass(frozen=True)
class GateReport:
    asof: date
    passed: bool
    checks: tuple[GateCheck, ...]
    spy_comparison: dict[str, Any]
    target_pacing: dict[str, float | None]
    ops_summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "asof": self.asof.isoformat(),
            "passed": self.passed,
            "checks": [asdict(c) for c in self.checks],
            "spy_comparison": self.spy_comparison,
            "target_pacing": self.target_pacing,
            "ops_summary": self.ops_summary,
        }


def _weekly_returns(series: pd.Series) -> pd.Series:
    """Weekly close-to-close percentage returns (Friday week-ending) from dated NAV/price."""
    if series.empty or len(series) < 2:
        return pd.Series(dtype=float)
    s = series.sort_index().dropna()
    if len(s) < 2:
        return pd.Series(dtype=float)
    idx = pd.DatetimeIndex(s.index)
    w = pd.Series(s.to_numpy(dtype=float), index=idx).resample("W-FRI").last().dropna()
    if len(w) < 2:
        return pd.Series(dtype=float)
    return w.pct_change().dropna()


def compute_weekly_stats(
    nav: pd.Series,
    spy: pd.Series | None,
    *,
    trailing_weeks: int = 4,
    down_market_alpha_strong_bps: float = 200.0,
) -> dict[str, Any]:
    """Pure computation of cumulative, weekly, and SPY down-week resilience metrics."""
    s = nav.sort_index().dropna()
    if len(s) < 2:
        return {
            "cum_return": None,
            "max_dd": None,
            "n_weeks": 0,
            "mean_weekly_return": None,
            "trailing_weekly_return": None,
            "positive_week_frac": None,
            "spy_comparison": {
                "spy_cum_return": None,
                "excess_return_vs_spy": None,
                "spy_down_weeks": 0,
                "port_return_in_spy_down_weeks": None,
                "down_week_excess_return": None,
                "down_week_win_rate": None,
                "down_capture_ratio": None,
                "downside_resilience_badge": "INSUFFICIENT_DATA",
            },
        }

    vals = s.to_numpy(dtype=float)
    cum_ret = float(vals[-1] / vals[0] - 1.0) if vals[0] > 0 else 0.0
    peaks = np.maximum.accumulate(vals)
    dd = float(np.max(np.where(peaks > 0, 1.0 - vals / peaks, 0.0)))

    w_port = _weekly_returns(s)
    n_weeks = int(len(w_port))
    mean_w = float(w_port.mean()) if n_weeks > 0 else None
    pos_frac = float((w_port > 0).mean()) if n_weeks > 0 else None
    if n_weeks > 0:
        tail = w_port.iloc[-min(trailing_weeks, n_weeks) :]
        trailing_ret = float(np.prod(1.0 + tail.to_numpy()) - 1.0)
    else:
        trailing_ret = None

    spy_cmp: dict[str, Any] = {
        "spy_cum_return": None,
        "excess_return_vs_spy": None,
        "spy_down_weeks": 0,
        "port_return_in_spy_down_weeks": None,
        "down_week_excess_return": None,
        "down_week_win_rate": None,
        "down_capture_ratio": None,
        "downside_resilience_badge": "NO_SPY_DATA",
    }

    if spy is not None and not spy.empty:
        spy_s = spy.sort_index().dropna()
        spy_aligned = spy_s.loc[(spy_s.index >= s.index[0]) & (spy_s.index <= s.index[-1])]
        if len(spy_aligned) >= 2 and float(spy_aligned.iloc[0]) > 0:
            spy_cum = float(spy_aligned.iloc[-1] / spy_aligned.iloc[0] - 1.0)
            spy_cmp["spy_cum_return"] = spy_cum
            spy_cmp["excess_return_vs_spy"] = cum_ret - spy_cum

        w_spy = _weekly_returns(spy_s)
        joined = pd.concat({"port": w_port, "spy": w_spy}, axis=1).dropna()
        down = joined[joined["spy"] < 0]
        n_down = int(len(down))
        spy_cmp["spy_down_weeks"] = n_down
        if n_down > 0:
            port_down_cum = float(np.prod(1.0 + down["port"].to_numpy()) - 1.0)
            spy_down_cum = float(np.prod(1.0 + down["spy"].to_numpy()) - 1.0)
            down_excess = port_down_cum - spy_down_cum
            down_win = float((down["port"] > down["spy"]).mean())
            down_cap = float(port_down_cum / spy_down_cum) if spy_down_cum != 0 else None
            strong_thr = down_market_alpha_strong_bps / 10_000.0
            if port_down_cum >= 0.0 and down_excess >= strong_thr:
                badge = "STRONG"
            elif down_excess > 0.0:
                badge = "POSITIVE_ALPHA"
            else:
                badge = "LAGGING"
            spy_cmp.update(
                {
                    "port_return_in_spy_down_weeks": port_down_cum,
                    "down_week_excess_return": down_excess,
                    "down_week_win_rate": down_win,
                    "down_capture_ratio": down_cap,
                    "downside_resilience_badge": badge,
                }
            )
        else:
            spy_cmp["downside_resilience_badge"] = "NO_SPY_DOWN_WEEKS"

    return {
        "cum_return": cum_ret,
        "max_dd": dd,
        "n_weeks": n_weeks,
        "mean_weekly_return": mean_w,
        "trailing_weekly_return": trailing_ret,
        "positive_week_frac": pos_frac,
        "spy_comparison": spy_cmp,
    }


def _load_nav(
    conn: psycopg.Connection, asof: date, epoch_start: date | None = None
) -> pd.Series:
    if epoch_start is not None and asof >= epoch_start:
        rows = conn.execute(
            "SELECT date, nav FROM portfolio_daily WHERE date <= %s AND date >= %s "
            "ORDER BY date ASC",
            (asof, epoch_start),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT date, nav FROM portfolio_daily WHERE date <= %s ORDER BY date ASC",
            (asof,),
        ).fetchall()
    if not rows:
        return pd.Series(dtype=float)
    return pd.Series(
        [float(r[1]) for r in rows],
        index=pd.DatetimeIndex([pd.Timestamp(r[0]) for r in rows]),
        name="nav",
    )


_SAFE_SOURCE_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


def _source_priority_order_sql(source_priority: Sequence[str] | None) -> str:
    if not source_priority:
        return ""
    literals: list[str] = []
    for src in source_priority:
        if not _SAFE_SOURCE_RE.fullmatch(src):
            raise ValueError(f"invalid source name in source_priority: {src!r}")
        literals.append(f"'{src}'")
    return f"array_position(ARRAY[{', '.join(literals)}]::text[], source) ASC NULLS LAST, "


def _load_spy(
    conn: psycopg.Connection,
    symbol: str,
    start: date,
    asof: date,
    source_priority: Sequence[str] | None = None,
) -> pd.Series:
    row = conn.execute(
        "SELECT asset_id FROM assets WHERE ticker = %s ORDER BY asset_id LIMIT 1",
        (symbol,),
    ).fetchone()
    if row is None:
        return pd.Series(dtype=float)
    aid = int(row[0])
    prio_sql = _source_priority_order_sql(source_priority)
    rows = conn.execute(
        "SELECT DISTINCT ON (date(ts AT TIME ZONE 'America/New_York')) "
        "date(ts AT TIME ZONE 'America/New_York') AS d, close "
        "FROM raw_prices WHERE asset_id = %s "
        "AND timeframe = '1d' "
        "AND date(ts AT TIME ZONE 'America/New_York') BETWEEN %s AND %s "
        f"ORDER BY d ASC, {prio_sql}ts DESC",
        (aid, start, asof),
    ).fetchall()
    if not rows:
        return pd.Series(dtype=float)
    return pd.Series(
        [float(r[1]) for r in rows],
        index=pd.DatetimeIndex([pd.Timestamp(r[0]) for r in rows]),
        name=symbol,
    )


def _load_ic_and_backtest(
    conn: psycopg.Connection, start: date, asof: date, cfg: GoLiveCfg
) -> tuple[float | None, float | None, float | None, float]:
    """Return ``(realized_ic, realized_se, backtest_ic, backtest_worst_dd)``."""
    reg = conn.execute(
        "SELECT r.metrics, a.name, a.version FROM model_activation a "
        "JOIN model_registry r USING (name, version) "
        "WHERE a.slot = 'meta' ORDER BY a.id DESC LIMIT 1"
    ).fetchone()
    metrics = dict(reg[0] or {}) if reg and reg[0] else {}
    active_model = str(reg[1]) if reg and len(reg) >= 3 and reg[1] is not None else None
    active_version = int(reg[2]) if reg and len(reg) >= 3 and reg[2] is not None else None

    bt_ic = metrics.get("spearman_ic")
    if bt_ic is None:
        bt_ic = metrics.get("oos_ic")
    bt_ic_f = float(bt_ic) if bt_ic is not None and math.isfinite(float(bt_ic)) else None
    bt_dd = metrics.get("worst_dd", metrics.get("max_drawdown"))
    bt_dd_f = (
        float(bt_dd)
        if bt_dd is not None and math.isfinite(float(bt_dd)) and float(bt_dd) > 0
        else float(cfg.gate.default_backtest_worst_dd)
    )

    label_join = (
        "JOIN labels l ON l.asset_id = m.asset_id AND l.decision_at = m.asof "
        "AND l.label_name = 'triple_barrier' "
        "AND l.version = (SELECT max(version) FROM labels WHERE label_name = 'triple_barrier') "
    )
    if active_model is not None and active_version is not None:
        rows = conn.execute(
            "SELECT DISTINCT ON (date(m.asof AT TIME ZONE 'America/New_York'), m.asset_id) "
            "date(m.asof AT TIME ZONE 'America/New_York') AS d, m.score, l.meta_target "
            "FROM meta_scores m "
            f"{label_join}"
            "WHERE m.model = %s AND m.version = %s "
            "AND date(m.asof AT TIME ZONE 'America/New_York') BETWEEN %s AND %s "
            "ORDER BY d ASC, m.asset_id ASC, m.asof DESC, m.run_id DESC",
            (active_model, active_version, start, asof),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT DISTINCT ON (date(m.asof AT TIME ZONE 'America/New_York'), m.asset_id) "
            "date(m.asof AT TIME ZONE 'America/New_York') AS d, m.score, l.meta_target "
            "FROM meta_scores m "
            f"{label_join}"
            "WHERE date(m.asof AT TIME ZONE 'America/New_York') BETWEEN %s AND %s "
            "ORDER BY d ASC, m.asset_id ASC, m.asof DESC, m.run_id DESC",
            (start, asof),
        ).fetchall()
    if not rows:
        return None, None, bt_ic_f, bt_dd_f

    df = pd.DataFrame(rows, columns=["d", "score", "target"]).dropna()
    daily_ics: list[float] = []
    for _, grp in df.groupby("d"):
        if len(grp) >= 5 and grp["score"].nunique() > 1 and grp["target"].nunique() > 1:
            c = float(grp["score"].corr(grp["target"], method="spearman"))
            if math.isfinite(c):
                daily_ics.append(c)
    if len(daily_ics) < 2:
        return (daily_ics[0] if daily_ics else None), None, bt_ic_f, bt_dd_f
    arr = np.asarray(daily_ics, dtype=float)
    mean_ic = float(arr.mean())
    se_ic = float(arr.std(ddof=1) / math.sqrt(len(arr)))
    return mean_ic, se_ic, bt_ic_f, bt_dd_f


def _load_ops(conn: psycopg.Connection, start: date, asof: date) -> dict[str, Any]:
    row = conn.execute(
        "SELECT COUNT(*) FILTER (WHERE status = 'ok') AS ok_runs, "
        "COUNT(*) FILTER (WHERE status = 'failed') AS failed_runs, "
        "COUNT(*) FILTER (WHERE status = 'stale_inputs') AS stale_runs "
        "FROM runs WHERE stage IN ('rules_daily', 'exec_place', 'exec_sweep', 'exec_crypto') "
        "AND date(started_at AT TIME ZONE 'America/New_York') BETWEEN %s AND %s",
        (start, asof),
    ).fetchone()
    re_cnt = conn.execute(
        "SELECT COUNT(*) FROM risk_events "
        "WHERE date(ts AT TIME ZONE 'America/New_York') BETWEEN %s AND %s",
        (start, asof),
    ).fetchone()[0]
    return {
        "exec_ok_runs": int(row[0] or 0),
        "exec_failed_runs": int(row[1] or 0),
        "exec_stale_runs": int(row[2] or 0),
        "risk_events": int(re_cnt or 0),
    }


def evaluate_gate(
    conn: psycopg.Connection,
    settings: Settings,
    asof: date | None = None,
) -> GateReport:
    """Evaluate all Phase 11 go-live criteria against the paper-trading DB history."""
    gl = settings.config.go_live
    g = gl.gate
    asof = asof or date.today()
    nav = _load_nav(conn, asof, epoch_start=settings.config.rules.epoch_start)
    n_sessions = int(len(nav))
    cal_days = int((nav.index[-1] - nav.index[0]).days) if n_sessions >= 2 else 0
    start_d = nav.index[0].date() if n_sessions >= 1 else asof

    spy = (
        _load_spy(
            conn,
            g.benchmark_symbol,
            start_d,
            asof,
            source_priority=settings.config.features.bars.source_priority,
        )
        if n_sessions >= 2
        else pd.Series(dtype=float)
    )
    stats = compute_weekly_stats(
        nav,
        spy,
        trailing_weeks=g.trailing_weeks,
        down_market_alpha_strong_bps=g.down_market_alpha_strong_bps,
    )
    realized_ic, realized_se, bt_ic, bt_dd = _load_ic_and_backtest(conn, start_d, asof, gl)
    ops = _load_ops(conn, start_d, asof)

    checks: list[GateCheck] = []

    # 1. 3-month paper window
    dur_ok = cal_days >= g.min_paper_days and n_sessions >= g.min_trading_days
    checks.append(
        GateCheck(
            name="paper_duration",
            passed=dur_ok,
            observed=float(cal_days),
            threshold=float(g.min_paper_days),
            detail=(
                f"{cal_days} calendar days / {n_sessions} sessions "
                f"(need >={g.min_paper_days}d & >={g.min_trading_days} sessions)"
            ),
        )
    )

    # 2. Drawdown < 1.5x backtest worst
    dd_obs = stats["max_dd"]
    dd_lim = g.max_dd_ratio * bt_dd
    dd_ok = dd_obs is not None and dd_obs <= dd_lim
    checks.append(
        GateCheck(
            name="drawdown_bound",
            passed=dd_ok,
            observed=dd_obs,
            threshold=dd_lim,
            detail=(
                f"realized DD {dd_obs:.2%} <= {g.max_dd_ratio:.1f}x "
                f"backtest worst ({bt_dd:.2%} -> {dd_lim:.2%})"
                if dd_obs is not None
                else "insufficient NAV history"
            ),
        )
    )

    # 3. IC within 1 SE of backtest IC
    if bt_ic is None:
        ic_ok = realized_ic is not None and realized_ic >= 0.0
        ic_thr = 0.0
        ic_detail = (
            f"realized IC {realized_ic:+.4f} (no backtest IC logged on active meta; require >= 0)"
            if realized_ic is not None
            else "no realized paper IC rows yet"
        )
    elif realized_ic is None or realized_se is None:
        ic_ok = False
        ic_thr = bt_ic
        ic_detail = f"insufficient realized IC rows vs backtest IC {bt_ic:+.4f}"
    else:
        ic_thr = bt_ic - g.max_ic_se * realized_se
        ic_ok = realized_ic >= ic_thr
        ic_detail = (
            f"realized IC {realized_ic:+.4f} vs floor {ic_thr:+.4f} "
            f"(bt {bt_ic:+.4f} - {g.max_ic_se:.1f}*SE {realized_se:.4f})"
        )
    checks.append(
        GateCheck(
            name="ic_consistency",
            passed=ic_ok,
            observed=realized_ic,
            threshold=ic_thr,
            detail=ic_detail,
        )
    )

    # 4. No weekly losing trend (Q4)
    cum_ret = stats["cum_return"]
    mean_w = stats["mean_weekly_return"]
    trail_w = stats["trailing_weekly_return"]
    pos_frac = stats["positive_week_frac"]
    weekly_ok = (
        cum_ret is not None
        and cum_ret > g.min_cum_return
        and mean_w is not None
        and mean_w >= g.min_mean_weekly_return
        and trail_w is not None
        and trail_w >= 0.0
        and pos_frac is not None
        and pos_frac >= g.min_positive_week_frac
    )
    checks.append(
        GateCheck(
            name="no_weekly_bleed",
            passed=weekly_ok,
            observed=mean_w,
            threshold=g.min_mean_weekly_return,
            detail=(
                f"cum={cum_ret:+.2%}, mean_wk={mean_w:+.2%}, "
                f"trailing_{g.trailing_weeks}wk={trail_w:+.2%}, pos_wks={pos_frac:.0%}"
                if cum_ret is not None
                and mean_w is not None
                and trail_w is not None
                and pos_frac is not None
                else "insufficient weekly NAV history"
            ),
        )
    )

    # Target pacing (Q1 informational)
    ann_pace = (
        ((1.0 + cum_ret) ** (365.0 / cal_days) - 1.0)
        if cum_ret is not None and cal_days >= 14
        else None
    )
    two_mo_pace = (
        ((1.0 + cum_ret) ** (60.0 / cal_days) - 1.0)
        if cum_ret is not None and cal_days >= 14
        else None
    )
    pacing = {
        "annualized_pace": ann_pace,
        "hands_off_annual_target": gl.targets.hands_off_annual_return,
        "two_month_pace": two_mo_pace,
        "aggressive_two_month_target": gl.targets.aggressive_two_month_return,
    }

    return GateReport(
        asof=asof,
        passed=all(c.passed for c in checks),
        checks=tuple(checks),
        spy_comparison=stats["spy_comparison"],
        target_pacing=pacing,
        ops_summary=ops,
    )


def format_markdown(report: GateReport) -> str:
    verdict = "PASS" if report.passed else "FAIL"
    lines = [
        f"# Go-Live Gate Report ({report.asof.isoformat()}) — **{verdict}**",
        "",
        "## Hard Gate Checks",
        "| Check | Status | Detail |",
        "|---|---|---|",
    ]
    for c in report.checks:
        lines.append(f"| `{c.name}` | {'PASS' if c.passed else 'FAIL'} | {c.detail} |")
    sc = report.spy_comparison
    tp = report.target_pacing
    ops = report.ops_summary
    port_down = _fmt_pct(sc.get("port_return_in_spy_down_weeks"))
    ann_p = _fmt_pct(tp.get("annualized_pace"))
    ann_t = _fmt_pct(tp.get("hands_off_annual_target"))
    mo2_p = _fmt_pct(tp.get("two_month_pace"))
    mo2_t = _fmt_pct(tp.get("aggressive_two_month_target"))
    lines += [
        "",
        "## S&P 500 (SPY) Downside Resilience (Q4)",
        f"- **Badge:** `{sc.get('downside_resilience_badge')}`",
        f"- **SPY Cumulative Return:** {_fmt_pct(sc.get('spy_cum_return'))}",
        f"- **Excess Return vs SPY:** {_fmt_pct(sc.get('excess_return_vs_spy'))}",
        f"- **SPY Down Weeks:** {sc.get('spy_down_weeks', 0)}",
        f"- **Portfolio Return in SPY Down Weeks:** {port_down}",
        f"- **Down-Week Excess Return:** {_fmt_pct(sc.get('down_week_excess_return'))}",
        f"- **Down-Week Win Rate:** {_fmt_pct(sc.get('down_week_win_rate'))}",
        "",
        "## Target Pacing (Informational, Q1)",
        f"- **Annualized Pace:** {ann_p} (hands-off ref: {ann_t})",
        f"- **2-Month Pace:** {mo2_p} (aggressive ref: {mo2_t})",
        "",
        "## Operational Summary",
        (
            f"- Exec runs OK / Failed / Stale: `{ops['exec_ok_runs']}` / "
            f"`{ops['exec_failed_runs']}` / `{ops['exec_stale_runs']}`"
        ),
        f"- Risk events logged: `{ops['risk_events']}`",
        "",
    ]
    return "\n".join(lines)


def _fmt_pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v:+.2%}"


def write_report(report: GateReport, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = report.asof.isoformat()
    md_path = out_dir / f"{stem}.md"
    json_path = out_dir / f"{stem}.json"
    md_path.write_text(format_markdown(report), encoding="utf-8")
    json_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return md_path, json_path


def main(argv: list[str] | None = None) -> int:
    from qt.common import config
    from qt.db import conn as dbconn

    ap = argparse.ArgumentParser(prog="python -m qt.go_live.gate")
    ap.add_argument("--profile", default="paper")
    ap.add_argument("--asof", type=date.fromisoformat, default=None)
    ap.add_argument("--write-report", action="store_true")
    a = ap.parse_args(argv)

    settings = config.load(profile=a.profile)
    with dbconn.connect(settings) as conn:
        report = evaluate_gate(conn, settings, asof=a.asof)
    print(format_markdown(report))
    if a.write_report:
        md_p, js_p = write_report(report, repo_path(settings.config.go_live.gate.report_dir))
        print(f"wrote: {md_p} and {js_p}")
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
