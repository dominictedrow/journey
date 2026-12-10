"""Health, DB schema/access monitor, logs, model runs, and live pipeline DAG routes."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Query, Request

from qt.common.config import SLOT_NAMES
from qt.common.paths import REPO_ROOT, repo_path, visible_files
from qt.dashboard.db import get_state, to_float, to_iso
from qt.orchestrator import controls

router = APIRouter(tags=["health"])

# Expected core tables & required columns for schema compatibility / drift check.
EXPECTED_SCHEMA: dict[str, tuple[str, ...]] = {
    "assets": ("asset_id", "ticker", "asset_class", "gics_sector"),
    "raw_prices": ("asset_id", "timeframe", "ts", "close", "released_at"),
    "raw_macro": ("series_id", "period", "value", "vintage", "released_at"),
    "raw_fundamentals": ("asset_id", "metric", "value", "released_at"),
    "raw_events": ("source", "kind", "event_ts", "released_at"),
    "raw_polymarket_ticks": ("yes_token_id", "ts", "prob", "released_at"),
    "raw_crypto_l2": ("asset_id", "ts", "bids", "asks", "spread_bps", "imbalance"),
    "articles": ("article_id", "url_hash", "source", "released_at"),
    "features": ("asof", "asset_id", "feature_name", "value"),
    "labels": ("decision_at", "asset_id", "label_name", "label"),
    "regime": ("asof", "quadrant", "hmm_calm", "hmm_normal", "hmm_stress"),
    "model_registry": ("name", "version", "slot", "metrics"),
    "model_activation": ("slot", "name", "version", "created_at"),
    "model_votes": ("kind", "asof", "model", "version", "p_up", "p_flat", "p_down", "vote"),
    "meta_scores": ("asset_id", "asof", "score", "conviction", "market_risk"),
    "portfolio_daily": ("date", "nav", "cash", "drawdown"),
    "positions": ("asset_id", "ticker", "qty", "avg_cost", "tier"),
    "orders": ("order_id", "asset_id", "side", "qty", "status"),
    "runs": ("run_id", "stage", "started_at", "status"),
    "collector_state": ("collector", "last_ok_at", "last_status"),
    "alerts_log": ("ts", "severity", "event", "title"),
    "backup_log": ("ts", "status", "dump_bytes"),
    "pipeline_controls": ("component", "enabled", "updated_at"),
    "pipeline_commands": ("id", "command", "issued_at"),
}


_LOG_TAIL_READ_BYTES = 524_288  # 512 KB tail cap per file


def _read_recent_logs(log_dir: Path, limit: int, level: str | None = None) -> list[dict[str, Any]]:
    if not log_dir.exists():
        return []
    files = sorted(log_dir.glob("qt_*.jsonl"), reverse=True)[:3]
    entries: list[dict[str, Any]] = []
    wanted = level.upper() if level else None
    for path in files:
        try:
            size = path.stat().st_size
            start = max(0, size - _LOG_TAIL_READ_BYTES)
            with path.open("rb") as fh:
                fh.seek(start)
                raw = fh.read()
        except OSError:
            continue
        if start > 0:
            first_nl = raw.find(b"\n")
            if first_nl != -1:
                raw = raw[first_nl + 1 :]
        lines = raw.decode("utf-8", errors="replace").splitlines()
        for line in reversed(lines):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if wanted and str(rec.get("level", "")).upper() != wanted:
                continue
            entries.append(rec)
            if len(entries) >= limit:
                return entries
    return entries


def _read_heartbeat(run_dir: Path) -> dict[str, Any]:
    hb_path = run_dir / "heartbeat.json"
    if not hb_path.exists():
        return {"alive": False, "ts": None, "pid": None, "age_s": None}
    try:
        data = json.loads(hb_path.read_text(encoding="utf-8"))
        ts = datetime.fromisoformat(data["ts"])
        age_s = max(0.0, (datetime.now(UTC) - ts.astimezone(UTC)).total_seconds())
        return {
            "alive": age_s < 300,
            "ts": data["ts"],
            "pid": data.get("pid"),
            "age_s": round(age_s, 1),
        }
    except Exception:
        return {"alive": False, "ts": None, "pid": None, "age_s": None}


def _schema_drift(conn: Any) -> dict[str, Any]:
    """Check that every expected table/column exists and all SQL migrations are applied."""
    migrations_dir = REPO_ROOT / "src" / "qt" / "db" / "migrations"
    disk_files = (
        [p.name for p in visible_files(migrations_dir, "*.sql")]
        if migrations_dir.exists()
        else []
    )

    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT table_name, column_name
            FROM information_schema.columns
            WHERE table_schema = 'public'
            """
        )
        present: dict[str, set[str]] = {}
        for tbl, col in cur.fetchall():
            present.setdefault(tbl, set()).add(col)

        applied: set[str] = set()
        if "schema_migrations" in present:
            cur.execute("SELECT filename FROM schema_migrations ORDER BY version")
            applied = {r[0] for r in cur.fetchall()}

    missing_tables = []
    missing_columns = []
    for tbl, cols in EXPECTED_SCHEMA.items():
        if tbl not in present:
            missing_tables.append(tbl)
        else:
            for c in cols:
                if c not in present[tbl]:
                    missing_columns.append(f"{tbl}.{c}")

    unapplied = [f for f in disk_files if f not in applied]
    compatible = not missing_tables and not missing_columns and not unapplied
    return {
        "compatible": compatible,
        "applied_migrations": len(applied),
        "total_migrations": len(disk_files),
        "unapplied_migrations": unapplied,
        "missing_tables": missing_tables,
        "missing_columns": missing_columns,
        "summary": (
            "Schema healthy — all tables, columns, and migrations match."
            if compatible
            else f"Schema drift detected: {len(missing_tables)} missing tables, "
            f"{len(missing_columns)} missing columns, {len(unapplied)} unapplied migrations."
        ),
    }


@router.get("/api/health/summary")
def health_summary(request: Request) -> dict:
    """Plain-English system health verdict designed for at-a-glance clarity."""
    st = get_state(request)
    run_dir = repo_path(st.settings.config.collect.schedule.run_dir)
    hb = _read_heartbeat(run_dir)

    issues: list[dict[str, str]] = []
    db_ok = True
    failed_runs = 0
    critical_alerts = 0
    failed_collectors = 0
    schema_ok = True
    paused_all = False

    try:
        with st.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT count(*) FROM runs
                    WHERE started_at >= now() - interval '24 hours' AND status = 'failed'
                    """
                )
                failed_runs = int(cur.fetchone()[0])

                cur.execute(
                    """
                    SELECT count(*) FROM alerts_log
                    WHERE ts >= now() - interval '24 hours' AND severity = 'critical'
                    """
                )
                critical_alerts = int(cur.fetchone()[0])

                cur.execute(
                    """
                    SELECT count(*) FROM collector_state
                    WHERE last_status IS NOT NULL AND last_status <> 'ok'
                    """
                )
                failed_collectors = int(cur.fetchone()[0])

            drift = _schema_drift(conn)
            schema_ok = drift["compatible"]
            ctrls = controls.list_controls(conn)
            paused_all = any(c.component == "__all__" and not c.enabled for c in ctrls)
    except Exception as exc:
        db_ok = False
        issues.append({"severity": "critical", "message": f"Database unreachable: {exc}"})

    if not hb["alive"]:
        issues.append(
            {
                "severity": "warn",
                "message": (
                    "The pipeline scheduler heartbeat is stale or stopped — "
                    "scheduled jobs are not currently firing."
                ),
            }
        )
    if paused_all:
        issues.append(
            {
                "severity": "warn",
                "message": "All pipeline components are currently paused for maintenance.",
            }
        )
    if not schema_ok:
        issues.append(
            {
                "severity": "critical",
                "message": (
                    "Database schema drift detected — "
                    "run migrations before collecting new data."
                ),
            }
        )
    if critical_alerts > 0:
        issues.append(
            {
                "severity": "critical",
                "message": f"{critical_alerts} critical alert(s) fired in the last 24 hours.",
            }
        )
    if failed_runs > 0:
        issues.append(
            {
                "severity": "warn",
                "message": f"{failed_runs} pipeline run(s) failed in the last 24 hours.",
            }
        )
    if failed_collectors > 0:
        issues.append(
            {
                "severity": "warn",
                "message": (
                    f"{failed_collectors} data collector(s) reported an error "
                    "on their latest run."
                ),
            }
        )

    if any(i["severity"] == "critical" for i in issues):
        status = "ACTION_NEEDED"
        headline = "Something needs your attention"
    elif issues:
        status = "WARNING"
        headline = "Running with minor warnings"
    else:
        status = "ALL_GOOD"
        headline = "All systems running smoothly — no action needed"

    return {
        "status": status,
        "headline": headline,
        "db_ok": db_ok,
        "schema_ok": schema_ok,
        "scheduler": hb,
        "paused_all": paused_all,
        "counts": {
            "failed_runs_24h": failed_runs,
            "critical_alerts_24h": critical_alerts,
            "failed_collectors": failed_collectors,
        },
        "issues": issues,
        "checked_at": datetime.now(UTC).isoformat(),
    }


@router.get("/api/health/logs")
def health_logs(
    request: Request,
    limit: int = Query(default=200, ge=10, le=2000),
    level: str | None = Query(default=None),
) -> dict:
    st = get_state(request)
    log_dir = repo_path(st.settings.config.app.logging.dir)
    entries = _read_recent_logs(log_dir, limit=limit, level=level)

    critical_alerts: list[dict[str, Any]] = []
    try:
        with st.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, ts, severity, event, title, body, run_id
                    FROM alerts_log
                    WHERE severity IN ('critical', 'warn')
                    ORDER BY ts DESC
                    LIMIT 25
                    """
                )
                for aid, ts, sev, ev, title, body, run_id in cur.fetchall():
                    critical_alerts.append(
                        {
                            "id": int(aid),
                            "ts": to_iso(ts),
                            "severity": sev,
                            "event": ev,
                            "title": title,
                            "body": body,
                            "run_id": str(run_id) if run_id else None,
                        }
                    )
    except Exception:
        pass

    return {"logs": entries, "alerts": critical_alerts}


@router.get("/api/health/db")
def health_db(request: Request) -> dict:
    """DB health tiles, schema compatibility check, and recent DB table access & success."""
    st = get_state(request)
    with st.connect() as conn:
        drift = _schema_drift(conn)
        with conn.cursor() as cur:
            cur.execute("SELECT pg_database_size(current_database()), current_database()")
            db_bytes, db_name = cur.fetchone()

            cur.execute(
                """
                SELECT count(*) FILTER (WHERE state = 'active') AS active,
                       count(*) AS total
                FROM pg_stat_activity
                WHERE datname = current_database()
                """
            )
            active_conns, total_conns = cur.fetchone()

            cur.execute(
                """
                SELECT ts, status, dump_bytes, error
                FROM backup_log
                ORDER BY ts DESC
                LIMIT 1
                """
            )
            bkp = cur.fetchone()

            # Table read/write access stats from pg_stat_user_tables
            cur.execute(
                """
                SELECT relname,
                       n_live_tup,
                       seq_scan + COALESCE(idx_scan, 0) AS total_reads,
                       n_tup_ins + n_tup_upd + n_tup_del AS total_writes,
                       last_autovacuum
                FROM pg_stat_user_tables
                ORDER BY (seq_scan + COALESCE(idx_scan, 0) + n_tup_ins + n_tup_upd) DESC
                LIMIT 18
                """
            )
            table_stats = [
                {
                    "table": r[0],
                    "live_rows": int(r[1] or 0),
                    "reads": int(r[2] or 0),
                    "writes": int(r[3] or 0),
                    "last_maintenance": to_iso(r[4]),
                }
                for r in cur.fetchall()
            ]

            # Recent DB access operations (collectors + pipeline runs) with success status
            cur.execute(
                """
                SELECT collector, last_attempt_at, last_ok_at, last_status,
                       rows_last_run, last_error
                FROM collector_state
                ORDER BY last_attempt_at DESC NULLS LAST
                LIMIT 25
                """
            )
            access_events = [
                {
                    "source": r[0],
                    "kind": "collector_write",
                    "ts": to_iso(r[1] or r[2]),
                    "status": r[3] or "never",
                    "ok": (r[3] == "ok"),
                    "rows": int(r[4] or 0),
                    "error": r[5],
                }
                for r in cur.fetchall()
            ]

            cur.execute(
                """
                SELECT stage, started_at, finished_at, status, error
                FROM runs
                ORDER BY started_at DESC
                LIMIT 15
                """
            )
            for stage, started, finished, status, err in cur.fetchall():
                access_events.append(
                    {
                        "source": stage,
                        "kind": "pipeline_stage",
                        "ts": to_iso(finished or started),
                        "status": status,
                        "ok": status == "ok",
                        "rows": None,
                        "error": err,
                    }
                )
            access_events.sort(key=lambda x: x["ts"] or "", reverse=True)

    return {
        "database": db_name,
        "connected": True,
        "size_mb": round(to_float(db_bytes) / (1024 * 1024), 2),
        "active_connections": int(active_conns or 0),
        "total_connections": int(total_conns or 0),
        "last_backup": (
            {
                "ts": to_iso(bkp[0]),
                "status": bkp[1],
                "size_mb": round(to_float(bkp[2]) / (1024 * 1024), 2),
                "error": bkp[3],
            }
            if bkp
            else None
        ),
        "schema": drift,
        "tables": table_stats,
        "recent_access": access_events[:30],
    }


@router.get("/api/health/models")
def health_models(request: Request) -> dict:
    """Status of all 9 model slots: active version, live vs stub, latest run/metrics."""
    st = get_state(request)
    slots_cfg = st.settings.config.models.slots
    with st.connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT DISTINCT ON (slot) slot, name, version, created_at, note
                FROM model_activation
                ORDER BY slot, id DESC
                """
            )
            activations = {
                r[0]: {"name": r[1], "version": r[2], "activated_at": to_iso(r[3]), "note": r[4]}
                for r in cur.fetchall()
            }

            cur.execute(
                """
                SELECT DISTINCT ON (slot) slot, name, version, created_at, metrics
                FROM model_registry
                ORDER BY slot, created_at DESC
                """
            )
            latest_reg = {
                r[0]: {
                    "name": r[1],
                    "version": r[2],
                    "trained_at": to_iso(r[3]),
                    "metrics": r[4] or {},
                }
                for r in cur.fetchall()
            }

            cur.execute(
                """
                SELECT model, kind, max(created_at), count(*)
                FROM model_votes
                GROUP BY model, kind
                """
            )
            vote_stats: dict[str, dict[str, Any]] = {}
            for m, kind, ts, cnt in cur.fetchall():
                vote_stats.setdefault(m, {})[kind] = {"last_at": to_iso(ts), "count": int(cnt)}

        ctrls = {c.component: c.enabled for c in controls.list_controls(conn)}

    out = []
    for slot_name in SLOT_NAMES:
        act = activations.get(slot_name)
        reg = latest_reg.get(slot_name)
        enabled = ctrls.get(f"model:{slot_name}", True) and ctrls.get("__all__", True)
        raw_act_name = act["name"] if (act and act["name"] is not None) else None
        act_name = str(raw_act_name).lower() if raw_act_name else ""
        is_live = (
            bool(act_name)
            and not act_name.startswith("stub_")
            and not act_name.endswith("_stub")
        )
        model_key = raw_act_name if raw_act_name else (reg["name"] if reg else slot_name)
        vinfo = vote_stats.get(model_key, {})
        out.append(
            {
                "slot": slot_name,
                "active_name": raw_act_name or "deactivated",
                "active_version": act["version"] if (act and raw_act_name) else None,
                "mode": "LIVE" if is_live else "OOF",
                "enabled": enabled,
                "latest_trained": reg,
                "votes": vinfo,
                "configured": slot_name in slots_cfg,
                "status": "paused" if not enabled else ("ok" if (raw_act_name or reg) else "idle"),
            }
        )
    return {"models": out}


@router.get("/api/pipeline/dag")
def pipeline_dag(request: Request) -> dict:
    """Live status of every node in the data-collector -> ML pipeline -> execution DAG."""
    st = get_state(request)
    with st.connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT collector, last_status, last_ok_at, last_attempt_at,
                       rows_last_run, last_error
                FROM collector_state
                """
            )
            col_state = {
                r[0]: {
                    "status": r[1],
                    "last_ok_at": to_iso(r[2]),
                    "last_attempt_at": to_iso(r[3]),
                    "rows": int(r[4] or 0),
                    "error": r[5],
                }
                for r in cur.fetchall()
            }

            cur.execute(
                """
                SELECT DISTINCT ON (stage) stage, status, started_at, finished_at, error
                FROM runs
                ORDER BY stage, started_at DESC
                """
            )
            run_state = {
                r[0]: {
                    "status": r[1],
                    "started_at": to_iso(r[2]),
                    "finished_at": to_iso(r[3]),
                    "error": r[4],
                }
                for r in cur.fetchall()
            }

            cur.execute(
                """
                SELECT DISTINCT ON (slot) slot, name, version
                FROM model_activation
                ORDER BY slot, id DESC
                """
            )
            act_map = {
                r[0]: f"{r[1]}@{r[2]}"
                for r in cur.fetchall()
                if r[1] is not None
            }

        ctrls = {c.component: c.enabled for c in controls.list_controls(conn)}

    paused_all = not ctrls.get("__all__", True)

    def _norm_status(raw: str | None, enabled: bool) -> str:
        if paused_all or not enabled:
            return "paused"
        s = str(raw or "").lower()
        if s == "running":
            return "running"
        if s in ("ok", "success", "completed", "live"):
            return "ok"
        if s in ("failed", "error", "stale_inputs"):
            return "failed"
        return "idle"

    def _agg_collectors(names: list[str], job_id: str) -> dict[str, Any]:
        enabled = ctrls.get(job_id, True)
        statuses = [col_state.get(n, {}).get("status") for n in names]
        if paused_all or not enabled:
            st_val = "paused"
        elif any(s == "running" for s in statuses):
            st_val = "running"
        elif any(s and s != "ok" for s in statuses):
            st_val = "failed"
        elif any(s == "ok" for s in statuses):
            st_val = "ok"
        else:
            st_val = "idle"
        latest = max((col_state.get(n, {}).get("last_attempt_at") or "" for n in names), default="")
        rows = sum(col_state.get(n, {}).get("rows", 0) for n in names)
        return {
            "id": job_id,
            "status": st_val,
            "last_run": latest or None,
            "rows": rows,
        }

    # Build clean 4-column DAG: Collectors -> Feature/Label/Regime -> Models -> Execution
    nodes = [
        # Column 0: Collectors
        {
            **_agg_collectors(["alpaca_assets", "bars_equity", "yfinance", "fred"], "stock_daily"),
            "label": "Stock & Macro",
            "group": "collector",
            "col": 0,
            "row": 0,
        },
        {
            **_agg_collectors(["bars_crypto", "crypto_l2", "funding", "crypto_oi"], "crypto_daily"),
            "label": "Crypto + L2",
            "group": "collector",
            "col": 0,
            "row": 1,
        },
        {
            **_agg_collectors(["news", "fed_rss"], "news_loop"),
            "label": "News & Fed RSS",
            "group": "collector",
            "col": 0,
            "row": 2,
        },
        {
            **_agg_collectors(
                ["congress", "polymarket", "edgar_facts", "earnings"], "congress_daily"
            ),
            "label": "Alt & Filings",
            "group": "collector",
            "col": 0,
            "row": 3,
        },
        # Column 1: Data Engineering
        {
            "id": "features_daily",
            "label": "Feature Engine",
            "group": "pipeline",
            "col": 1,
            "row": 0.5,
            "status": _norm_status(
                run_state.get("features", {}).get("status"), ctrls.get("features_daily", True)
            ),
            "last_run": run_state.get("features", {}).get("finished_at")
            or run_state.get("features", {}).get("started_at"),
        },
        {
            "id": "labels_daily",
            "label": "Labels & Regime",
            "group": "pipeline",
            "col": 1,
            "row": 2.0,
            "status": _norm_status(
                run_state.get("labels", {}).get("status")
                or run_state.get("hmm_refit", {}).get("status"),
                ctrls.get("labels_daily", True),
            ),
            "last_run": run_state.get("labels", {}).get("finished_at")
            or run_state.get("labels", {}).get("started_at"),
        },
        # Column 2: ML Models
        {
            "id": "model:svm_llm",
            "label": "SVM + LLM News",
            "group": "model",
            "col": 2,
            "row": 0,
            "status": _norm_status(
                "ok" if ("svm" in act_map or "llm" in act_map) else "idle",
                ctrls.get("model:svm", True) and ctrls.get("model:llm", True),
            ),
            "detail": f"{act_map.get('svm', 'stub')} · {act_map.get('llm', 'stub')}",
        },
        {
            "id": "model:specialists",
            "label": "MLP / CNN / TF / Poly",
            "group": "model",
            "col": 2,
            "row": 1.5,
            "status": _norm_status(
                run_state.get("predict", {}).get("status")
                or (
                    "ok"
                    if any(
                        s in act_map
                        for s in ("mlp", "cnn1", "cnn2", "transformer", "polymarket")
                    )
                    else "idle"
                ),
                all(
                    ctrls.get(f"model:{s}", True)
                    for s in ("mlp", "cnn1", "cnn2", "transformer", "polymarket")
                ),
            ),
            "detail": "5 Specialists (OOF/Live)",
        },
        {
            "id": "model:meta",
            "label": "Meta + Mkt TF",
            "group": "model",
            "col": 2,
            "row": 3,
            "status": _norm_status(
                run_state.get("meta", {}).get("status")
                or (
                    "ok"
                    if ("meta" in act_map or "market_transformer" in act_map)
                    else "idle"
                ),
                ctrls.get("model:meta", True) and ctrls.get("model:market_transformer", True),
            ),
            "detail": "Ensemble + L2",
        },
        # Column 3: Execution
        {
            "id": "rules_daily",
            "label": "Rules & Sizing",
            "group": "execution",
            "col": 3,
            "row": 0.75,
            "status": _norm_status(
                run_state.get("rules_daily", {}).get("status"), ctrls.get("rules_daily", True)
            ),
            "last_run": run_state.get("rules_daily", {}).get("finished_at")
            or run_state.get("rules_daily", {}).get("started_at"),
        },
        {
            "id": "exec_place",
            "label": "Paper Executor",
            "group": "execution",
            "col": 3,
            "row": 2.25,
            "status": _norm_status(
                run_state.get("exec_place", {}).get("status")
                or run_state.get("exec_fills", {}).get("status")
                or run_state.get("exec_crypto", {}).get("status"),
                ctrls.get("exec_place", True),
            ),
            "last_run": run_state.get("exec_place", {}).get("finished_at")
            or run_state.get("exec_fills", {}).get("finished_at"),
        },
    ]

    edges = [
        {"source": "stock_daily", "target": "features_daily"},
        {"source": "crypto_daily", "target": "features_daily"},
        {"source": "congress_daily", "target": "features_daily"},
        {"source": "news_loop", "target": "model:svm_llm"},
        {"source": "features_daily", "target": "labels_daily"},
        {"source": "features_daily", "target": "model:specialists"},
        {"source": "labels_daily", "target": "model:specialists"},
        {"source": "model:svm_llm", "target": "model:meta"},
        {"source": "model:specialists", "target": "model:meta"},
        {"source": "model:meta", "target": "rules_daily"},
        {"source": "rules_daily", "target": "exec_place"},
    ]

    return {"nodes": nodes, "edges": edges, "updated_at": datetime.now(UTC).isoformat()}
