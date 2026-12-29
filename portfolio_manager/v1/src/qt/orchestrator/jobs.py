"""Scheduler job functions (component doc section 7). Thin: they call collectors under run_context.

``JOB_COLLECTORS`` maps each scheduled job to the collectors it runs. Build steps 3-5 append to
it as each collector lands; a job with no collectors yet logs ``job_no_collectors`` and returns.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from qt.collect.aliases import AliasesCollector
from qt.collect.assets import AlpacaAssetsCollector, CryptoAssetsCollector
from qt.collect.bars import BarsCryptoCollector, BarsEquityCollector, SuccessorBarsCollector
from qt.collect.base import Collector, Connect, Outcome, alert_stale, freshness, run_all
from qt.collect.calendars import CpiCalendarCollector, FomcCalendarCollector
from qt.collect.congress import CongressCollector
from qt.collect.corp_actions import CorpActionsCollector
from qt.collect.crypto_derivs import CryptoOiCollector, FundingCollector
from qt.collect.crypto_l2 import CryptoL2Collector
from qt.collect.crypto_structure import CoingeckoCollector, DefillamaCollector
from qt.collect.earnings import EarningsCollector
from qt.collect.edgar import EdgarFactsCollector
from qt.collect.edgar_8k import Edgar8kCollector
from qt.collect.fed import FedRssCollector
from qt.collect.fred import FredCollector, HyArchiveCollector
from qt.collect.http import HttpClient
from qt.collect.membership import MembershipCollector
from qt.collect.news.collector import NewsCollector
from qt.collect.pit import parse_hhmm
from qt.collect.polymarket import PolymarketCollector
from qt.collect.sosovalue import SosovalueCollector
from qt.collect.yfin import YfinanceCollector
from qt.common.calendar import ET, TradingCalendar
from qt.common.config import Settings
from qt.common.paths import MONOREPO_ROOT, repo_path
from qt.common.reports import write_daily_summary
from qt.orchestrator.controls import is_component_enabled

log = logging.getLogger("qt.orchestrator")

JOB_COLLECTORS: dict[str, Callable[[], list[Collector]]] = {
    "news_loop": lambda: [NewsCollector()],
    "fed_rss": lambda: [FedRssCollector()],
    "crypto_l2": lambda: [CryptoL2Collector()],
    "stock_daily": lambda: [
        AlpacaAssetsCollector(), BarsEquityCollector(), SuccessorBarsCollector(),
        CorpActionsCollector(),
        YfinanceCollector(), FredCollector(), HyArchiveCollector(),
    ],
    "crypto_daily": lambda: [
        CryptoAssetsCollector(), BarsCryptoCollector(), FundingCollector(), CryptoOiCollector(),
        CoingeckoCollector(), DefillamaCollector(), SosovalueCollector(),
    ],
    "congress_daily": lambda: [CongressCollector(), PolymarketCollector()],
    "earnings_daily": lambda: [EarningsCollector()],
    # aliases fills assets.cik, which edgar_facts and edgar_8k read
    "weekly": lambda: [MembershipCollector(), AliasesCollector(), EdgarFactsCollector(),
                       Edgar8kCollector(), FomcCalendarCollector(), CpiCalendarCollector()],
}  # fmt: skip


def known_collectors() -> list[str]:
    return [c.name for make in JOB_COLLECTORS.values() for c in make()]


_EQUITY_EXEC_LOCK = threading.Lock()  # equity exec jobs share equity positions and stops
_CRYPTO_EXEC_LOCK = threading.Lock()  # crypto exec jobs run independently of equity/rules_daily
_BROKER_LOCK = threading.Lock()  # guards lazy broker construction / live-mode re-check
_DAY_TRADER_LOCK = threading.Lock()  # guards isolated day_trader RTH child process lifecycle
_EXEC_LOCK = _EQUITY_EXEC_LOCK  # backwards-compatible alias

_STRIPPED_DAY_TRADER_ENV_KEYS: frozenset[str] = frozenset({
    "ALPACA_API_KEY_ID",
    "ALPACA_API_SECRET_KEY",
    "ALPACA_SECRET_KEY",
    "ALPACA_PAPER",
    "ALPACA_BASE_URL",
    "APCA_API_KEY_ID",
    "APCA_API_SECRET_KEY",
    "APCA_API_BASE_URL",
    "QT_PROFILE",
    "QT_HOME",
})


def build_isolated_day_trader_env(base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Build a sanitized environment for ``day_trader`` so ``v1`` Alpaca keys never leak across."""
    src = os.environ if base_env is None else base_env
    env = {
        k: v
        for k, v in src.items()
        if k.upper() not in _STRIPPED_DAY_TRADER_ENV_KEYS
        and not k.upper().startswith(("ALPACA_", "APCA_"))
    }
    env["PYTHONUNBUFFERED"] = "1"
    return env


def is_day_trader_rth_window(
    cal: TradingCalendar,
    now: datetime,
    warmup_start_et: str,
    shutdown_after_close_min: int,
) -> bool:
    """Return True when ``now`` falls inside ``[warmup_start_et, session_close + shutdown]``."""
    now_et = now.astimezone(ET)
    d = now_et.date()
    if not cal.is_session(d):
        return False
    warmup_t = parse_hhmm(warmup_start_et)
    start_utc = datetime(
        d.year, d.month, d.day, warmup_t.hour, warmup_t.minute, warmup_t.second, tzinfo=ET
    ).astimezone(UTC)
    end_utc = cal.session_close(d) + timedelta(minutes=shutdown_after_close_min)
    return start_utc <= now.astimezone(UTC) <= end_utc


@dataclass
class JobRunner:
    settings: Settings
    connect: Connect
    http: HttpClient
    cal: TradingCalendar
    _stale: set[str] = field(default_factory=set)  # feeds already alerted as stale
    _broker: object = None  # Broker, built on the first exec job via make_broker
    _dt_proc: Any = field(default=None, repr=False)
    _dt_log_handle: Any = field(default=None, repr=False)

    def _is_enabled(self, component: str) -> bool:
        try:
            with self.connect() as conn:
                if not is_component_enabled(conn, component):
                    log.info("job_skipped_maintenance", extra={"component": component})
                    return False
        except Exception:
            log.debug("controls_check_failed", extra={"component": component}, exc_info=True)
        return True

    def run_job(self, job: str) -> list[Outcome]:
        if not self._is_enabled(job):
            return []
        collectors = JOB_COLLECTORS[job]()
        if not collectors:
            log.info("job_no_collectors", extra={"job": job})
            return []
        outs = run_all(
            collectors, settings=self.settings, connect=self.connect, http=self.http, cal=self.cal
        )
        log.info("job_done", extra={"job": job, "status": {o.collector: o.status for o in outs}})
        return outs

    def run_session_job(self, job: str, now: datetime | None = None) -> list[Outcome]:
        """Run ``job`` only on XNYS sessions (earnings_daily)."""
        today = (now or datetime.now(UTC)).astimezone(ET).date()
        if not self.cal.is_session(today):
            log.info("job_skipped_non_session", extra={"job": job, "date": today.isoformat()})
            return []
        return self.run_job(job)

    # ------------------------------------------------------------ ops jobs
    def check_freshness(self, now: datetime | None = None) -> list[str]:
        """Alert each feed once when it turns stale; it re-arms after the feed recovers.

        A collector that has never run (no ``collector_state`` row) isn't alerted here: until
        the scheduler has run it once, "never" is expected, and the daily summary shows it.
        """
        now = now or datetime.now(UTC)
        with self.connect() as conn:
            report = freshness(
                conn, self.settings.config.collect.freshness, known_collectors(), now, self.cal
            )
        stale_now = {f.collector for f in report if f.stale and f.last_status is not None}
        newly = [f for f in report if f.collector in stale_now - self._stale]
        for name in self._stale - stale_now:
            log.info("feed_fresh_again", extra={"collector": name})
        self._stale = stale_now
        return alert_stale(newly)

    def daily_summary(self, now: datetime | None = None) -> Path:
        now = now or datetime.now(UTC)
        d = now.astimezone(ET).date()
        sched = self.settings.config.collect.schedule
        with self.connect() as conn:
            report = freshness(
                conn, self.settings.config.collect.freshness, known_collectors(), now, self.cal
            )
        rows = [
            (
                f.collector,
                "yes" if f.critical else "no",
                f"{f.last_ok_at:%Y-%m-%d %H:%M}" if f.last_ok_at else "never",
                f"{f.age_hours:.1f}" if f.age_hours is not None else "",
                f"{f.max_hours:g}",
                f.last_status or "",
                "**STALE**" if f.stale else "",
            )
            for f in report
        ]
        gaps = heartbeat_gaps(repo_path(sched.run_dir), d, sched.heartbeat_gap_min)
        return write_daily_summary(
            d, self.settings, connect=self.connect, freshness=rows, heartbeat_gaps=gaps
        )

    # ------------------------------------------------------------ feature jobs (Phase 3)
    def stale_gate_feeds(self, now: datetime | None = None) -> list[str]:
        """Gate feeds of ``features_daily`` that are stale now (never-run counts as stale)."""
        now = now or datetime.now(UTC)
        gate = self.settings.config.features.build.gate_feeds
        with self.connect() as conn:
            report = freshness(conn, self.settings.config.collect.freshness, gate, now, self.cal)
        return sorted(f.collector for f in report if f.stale)

    def features_daily(self, now: datetime | None = None) -> str:
        """18:00 ET every day: the feature build for today's decision time, unless a gate feed is
        stale (then the run is recorded as ``stale_inputs`` and alerts). Returns the status."""
        if not self._is_enabled("features_daily"):
            return "skipped_maintenance"
        from qt.common import alerts
        from qt.common.runs import run_context

        stale = self.stale_gate_feeds(now)
        if stale:
            with run_context("features", self.settings, self.connect) as run:
                run.status, run.note = "stale_inputs", "stale: " + ", ".join(stale)
            alerts.alert("warn", "features_stale_inputs", "features_daily skipped: stale inputs",
                         ", ".join(stale))  # fmt: skip
            log.warning("features_stale_inputs", extra={"feeds": stale})
            return "stale_inputs"
        return self._run_build(["--daily"], "features_daily")

    def hmm_refit(self) -> str:
        """First Sunday of the month: fit the new monthly HMM (and any missed ones)."""
        if not self._is_enabled("hmm_refit"):
            return "skipped_maintenance"
        return self._run_build(["--refit-hmm"], "hmm_refit")

    def labels_daily(self) -> str:
        """After features_daily: label rows whose horizon closed in the lookback window."""
        if not self._is_enabled("labels_daily"):
            return "skipped_maintenance"
        return self._run_build(["--daily"], "labels_daily", module="qt.labels.build")

    def _run_build(self, args: list[str], job: str, module: str = "qt.features.build") -> str:
        """Run ``python -m <module>`` in a subprocess: the build loads the full history
        (~1-2 GB), which shouldn't stay resident in the long-running scheduler."""
        import subprocess
        import sys

        from qt.common.paths import REPO_ROOT

        timeout = self.settings.config.features.build.job_timeout_min * 60
        env = {**os.environ, "QT_PROFILE": self.settings.profile}
        p = subprocess.run([sys.executable, "-m", module, *args], cwd=REPO_ROOT,
                           env=env, timeout=timeout, capture_output=True, text=True)  # fmt: skip
        if p.returncode != 0:
            err = RuntimeError(f"{job} failed ({p.returncode}): {p.stderr[-2000:]}")
            err._qt_run_logged = True  # type: ignore[attr-defined]  # child ran run_context()
            raise err
        log.info("job_done", extra={"job": job, "out": p.stdout[-500:]})
        return "ok"

    # ------------------------------------------------------------ executor jobs (Phase 6)
    def exec(self, job: str, now: datetime | None = None) -> str:
        """Run one execution cycle job (``rules_daily`` or ``exec_*``) with the active broker."""
        if not self._is_enabled(job):
            return "skipped_maintenance"
        if job == "rules_daily":
            # Subprocess-isolated so PyTorch/CUDA/model weights are 100% reclaimed on exit,
            # and without holding exec locks so exec_crypto / exec_fills are never starved.
            args = ["--now", now.isoformat()] if now is not None else []
            return self._run_build(args, "rules_daily", module="qt.orchestrator.run_rules_daily")
        from qt.execution import cycle

        if job == "exec_crypto":
            from qt.execution.crypto import exec_crypto as fn

            lock = _CRYPTO_EXEC_LOCK
        else:
            fn = getattr(cycle, job)
            lock = _EQUITY_EXEC_LOCK
        with lock:  # domain-scoped: equity exec and crypto exec never starve each other
            broker = self._ensure_broker()
            status = fn(self.settings, self.connect, broker, now)
        log.info("job_done", extra={"job": job, "status": status})
        return status

    def _ensure_broker(self) -> object:
        with _BROKER_LOCK:
            if self._broker is None:
                from qt.go_live.switch import make_broker

                with self.connect() as conn:
                    self._broker = make_broker(self.settings, self.http, conn)
            elif self.settings.profile == "live":
                from qt.go_live.state import live_status
                from qt.go_live.switch import LiveSwitchError

                with self.connect() as conn:
                    if not live_status(conn).enabled:
                        self._broker = None
                        raise LiveSwitchError(
                            "refusing live mode: no active live_enabled confirmation in DB; "
                            "run `python -m qt.go_live.switch --enable`"
                        )
            return self._broker

    def slippage_weekly(self, now: datetime | None = None) -> str:
        from qt.execution.report import slippage_weekly

        return slippage_weekly(self.settings, self.connect, now)

    def watchdog(self, job: str, now: datetime | None = None) -> bool:
        """Late/missed-cycle check for ``job`` (alerts critical); True when it was missed."""
        from qt.execution.cycle import missed_job

        return missed_job(self.connect, self.cal, job, now)

    def crypto_watchdog(self, now: datetime | None = None) -> bool:
        from qt.execution.crypto import crypto_watchdog

        return crypto_watchdog(self.connect, self.cal,
                               self.settings.config.execution.crypto_watchdog_min, now)

    def backup(self) -> bool:
        if not self._is_enabled("backup"):
            return False
        from qt.db.backup import backup_job

        return backup_job(self.settings, self.connect)

    # ------------------------------------------------------------ day_trader RTH supervisor
    def _close_dt_log_locked(self) -> None:
        fh = self._dt_log_handle
        self._dt_log_handle = None
        if fh is not None:
            try:
                fh.close()
            except Exception:
                log.debug("day_trader_log_close_failed", exc_info=True)

    def _stop_day_trader_locked(self) -> str:
        proc = self._dt_proc
        if proc is None:
            self._close_dt_log_locked()
            return "not_running"
        pid = getattr(proc, "pid", None)
        if proc.poll() is None:
            timeout_s = self.settings.config.collect.day_trader_rth.stop_timeout_s
            proc.terminate()
            try:
                proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                log.warning(
                    "day_trader_kill_after_timeout",
                    extra={"pid": pid, "timeout_s": timeout_s},
                )
                proc.kill()
                try:
                    proc.wait(timeout=5)
                except Exception:
                    log.debug("day_trader_wait_after_kill_failed", exc_info=True)
        returncode = proc.poll()
        self._dt_proc = None
        self._close_dt_log_locked()
        log.info("day_trader_stopped", extra={"pid": pid, "returncode": returncode})
        return "stopped"

    def stop_day_trader(self) -> str:
        """Terminate any active ``day_trader`` child subprocess cleanly."""
        with _DAY_TRADER_LOCK:
            return self._stop_day_trader_locked()

    def day_trader_rth(self, now: datetime | None = None) -> str:
        """Supervise the isolated ``day_trader`` RTH worker subprocess (never raises)."""
        try:
            dt_cfg = self.settings.config.collect.day_trader_rth
            if not dt_cfg.enabled:
                self.stop_day_trader()
                return "disabled_config"
            if not self._is_enabled("day_trader"):
                self.stop_day_trader()
                return "skipped_maintenance"
            now = now or datetime.now(UTC)
            with _DAY_TRADER_LOCK:
                if self._dt_proc is not None:
                    rc = self._dt_proc.poll()
                    if rc is not None:
                        pid = getattr(self._dt_proc, "pid", None)
                        emit = log.warning if rc != 0 else log.info
                        emit("day_trader_exited", extra={"pid": pid, "returncode": rc})
                        self._dt_proc = None
                        self._close_dt_log_locked()
                if not is_day_trader_rth_window(
                    self.cal, now, dt_cfg.warmup_start_et, dt_cfg.shutdown_after_close_min
                ):
                    if self._dt_proc is not None:
                        self._stop_day_trader_locked()
                        return "stopped_post_rth"
                    return "outside_rth"
                if self._dt_proc is not None and self._dt_proc.poll() is None:
                    return "already_running"
                dt_dir = MONOREPO_ROOT / "day_trader"
                script_path = dt_dir / "scripts" / "run_live_paper.py"
                if not script_path.exists():
                    log.warning("day_trader_missing_script", extra={"path": str(script_path)})
                    return "missing_script"
                log_dir = dt_dir / "logs"
                log_dir.mkdir(parents=True, exist_ok=True)
                log_path = log_dir / f"live_rth_{now.astimezone(ET):%Y%m%d}.log"
                log_fh = log_path.open("a", encoding="utf-8")
                try:
                    proc = subprocess.Popen(
                        [
                            sys.executable,
                            "scripts/run_live_paper.py",
                            "--live-rth",
                            "--device",
                            dt_cfg.device,
                            "--checkpoint-dir",
                            dt_cfg.checkpoint_dir,
                        ],
                        cwd=dt_dir,
                        env=build_isolated_day_trader_env(),
                        stdout=log_fh,
                        stderr=subprocess.STDOUT,
                    )
                except Exception:
                    log_fh.close()
                    raise
                self._dt_proc = proc
                self._dt_log_handle = log_fh
                log.info(
                    "day_trader_spawned",
                    extra={"pid": proc.pid, "cwd": str(dt_dir), "log": str(log_path)},
                )
                return "spawned"
        except Exception:
            log.exception("day_trader_supervisor_error")
            return "error_isolated"


# ---------------------------------------------------------------- heartbeat
def _hb_log(run_dir: Path, d: date) -> Path:
    return run_dir / f"heartbeat_{d:%Y%m%d}.jsonl"


def heartbeat(
    run_dir: Path,
    now: datetime | None = None,
    retention_days: int | None = None,
) -> Path:
    """Write ``heartbeat.json`` (atomic replace) and append to the ET-day heartbeat log.

    When ``retention_days`` is set, prunes ``heartbeat_YYYYMMDD.jsonl`` files older than that
    on rollover (when today's log file is first created), best-effort.
    """
    now = now or datetime.now(UTC)
    run_dir.mkdir(parents=True, exist_ok=True)
    rec = {"ts": now.astimezone(UTC).isoformat(), "pid": os.getpid()}
    p = run_dir / "heartbeat.json"
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rec), encoding="utf-8")
    tmp.replace(p)
    today = now.astimezone(ET).date()
    day_log = _hb_log(run_dir, today)
    rollover = not day_log.exists()
    with day_log.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    if rollover and retention_days is not None:
        prune_heartbeats(run_dir, today, retention_days)
    return p


def prune_heartbeats(run_dir: Path, today: date, retention_days: int) -> int:
    """Delete ``heartbeat_YYYYMMDD.jsonl`` files older than ``retention_days`` (best-effort)."""
    cutoff = today - timedelta(days=retention_days)
    removed = 0
    for path in run_dir.glob("heartbeat_*.jsonl"):
        try:
            d = datetime.strptime(path.stem[len("heartbeat_") :], "%Y%m%d").date()
        except ValueError:
            continue
        if d < cutoff:
            try:
                path.unlink(missing_ok=True)
                removed += 1
            except OSError:
                log.warning("heartbeat_prune_failed", extra={"path": str(path)})
    return removed


def heartbeat_gaps(run_dir: Path, d: date, max_gap_min: int) -> list[tuple[str, str, int]]:
    """Gaps longer than ``max_gap_min`` between heartbeats on ET day ``d`` (incl. the day before's
    last beat, so a gap across midnight is seen)."""
    beats: list[datetime] = []
    for day in (d - timedelta(days=1), d):
        p = _hb_log(run_dir, day)
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    beats.append(datetime.fromisoformat(json.loads(line)["ts"]))
    beats.sort()
    day_start = datetime(d.year, d.month, d.day, tzinfo=ET).astimezone(UTC)
    out = []
    for a, b in zip(beats, beats[1:], strict=False):
        if b < day_start:
            continue
        mins = (b - a).total_seconds() / 60
        if mins > max_gap_min:
            out.append((f"{a:%Y-%m-%d %H:%M}", f"{b:%Y-%m-%d %H:%M}", round(mins)))
    return out
