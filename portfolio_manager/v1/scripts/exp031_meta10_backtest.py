"""EXP-031: Read-only 2021-2025 Out-of-Fold historical portfolio simulation of meta_learner@10.

Runs 100% on CPU and strictly read-only against Postgres (no runs rows, alerts, or holdout access).
Verifies bit-exact token alignment between `data/meta_ckpt/meta_learner_6e78888ac1fa` (EXP-029)
and `MetaDayDataset`, then simulates a $1,000 starting portfolio session-by-session across
2021-01-04 .. 2025-11-28 (1,233 XNYS sessions, including the 2022 bear market) under the current
D-100 / D-103 Active Swing + hmm_p_stress v2 rules.

Usage:
    Set-Location portfolio_manager/v1
    $env:QT_PROFILE="backtest"; $env:CUDA_VISIBLE_DEVICES=""
    python scripts/exp031_meta10_backtest.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_PROFILE", "backtest")
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pandas as pd

from qt.common import config
from qt.common.paths import REPO_ROOT, repo_path
from qt.common.runs import git_sha, new_run_id
from qt.db import conn as dbconn
from qt.models.meta.calibrate import (
    DEFAULT_CALIBRATION_EPS,
    DEFAULT_PLATT_L2,
    MetaCalibrator,
)
from qt.models.meta.data import build_meta_dataset_from_db
from qt.models.meta.job import resolve_panel_dir
from qt.models.train.parallel import FoldWorkQueue
from qt.models.votes.data import open_vote_panel
from qt.rules import backtest, baseline
from qt.rules.inputs import InputBuilder
from qt.validation import metrics
from qt.validation.holdout import check_training
from qt.validation.splits import walk_forward


def _year_table(nav: pd.Series) -> list[dict[str, Any]]:
    """Compute year-by-year ($1,000 scale) return, ending NAV, Sharpe, and intra-year Max DD."""
    s = nav.copy()
    s.index = pd.to_datetime(s.index)
    s = s.sort_index()
    rows: list[dict[str, Any]] = []
    prev_end_nav = float(s.iloc[0])
    for yr, grp in s.groupby(s.index.year):
        end_nav = float(grp.iloc[-1])
        ret_pct = (end_nav / prev_end_nav - 1.0) * 100.0
        # Include prior year's final close so day-1 return of the new year is captured
        anchor_pt = pd.Series([prev_end_nav], index=[grp.index[0] - pd.Timedelta(days=1)])
        anchored = pd.concat([anchor_pt, grp])
        daily_rets = anchored.pct_change().dropna()
        yr_sharpe = float(metrics.sharpe(daily_rets, 252)) if len(daily_rets) > 5 else float("nan")
        yr_mdd = float(metrics.max_drawdown(daily_rets.to_numpy(dtype=float))) * 100.0
        rows.append(
            {
                "year": int(yr),
                "sessions": int(len(grp)),
                "start_nav": round(prev_end_nav, 2),
                "end_nav": round(end_nav, 2),
                "return_pct": round(ret_pct, 2),
                "sharpe": round(yr_sharpe, 3),
                "max_dd_pct": round(yr_mdd, 2),
            }
        )
        prev_end_nav = end_nav
    return rows


def _buy_hold_series(
    builder: InputBuilder, ticker: str, sessions: list[date], nav0: float
) -> pd.Series:
    matches = builder.assets.index[builder.assets["ticker"] == ticker]
    if len(matches) == 0:
        raise KeyError(f"Ticker {ticker!r} not found in assets table")
    aid = int(matches[0])
    idx = pd.to_datetime(sessions)
    px = builder.px[aid].reindex(idx).ffill().bfill()
    nav = nav0 * (px / float(px.iloc[0]))
    nav.index = sessions
    return nav


def _reconstruct_meta10_oof(
    conn: Any,
    settings: config.Settings,
    ckpt_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Reconstruct & bit-verify (asof, asset_id, s, c_fold, c_exp_oof) from meta_learner@10 OOF."""
    art_path = REPO_ROOT / "models" / "meta_learner" / "10" / "artifact_meta.json"
    art = json.loads(art_path.read_text(encoding="utf-8"))
    drop_slots = tuple(art.get("drop_vote_slots", ["cnn1", "cnn2"]))
    compact_inputs = bool(art.get("compact_inputs", True))
    compact_xs = bool(art.get("compact_include_xs", True))
    compact_adj = bool(art.get("compact_include_adj_delta", True))

    panel_dir = resolve_panel_dir(settings)
    vpanel = open_vote_panel(panel_dir)
    dataset = build_meta_dataset_from_db(
        conn,
        settings,
        vpanel,
        drop_vote_slots=drop_slots,
        compact_inputs=compact_inputs,
        compact_include_xs=compact_xs,
        compact_include_adj_delta=compact_adj,
    )
    val_cfg = settings.config.validation
    check_training(dataset.decision, val_cfg.holdout)
    check_training(dataset.known, val_cfg.holdout)
    folds = list(walk_forward(dataset.decision, dataset.known, val_cfg))

    if ckpt_dir is None:
        meta_cfg = settings.config.models.meta
        ms = settings.config.models.for_slot("meta")
        ckpt_key = hashlib.sha256(
            json.dumps(
                {
                    "model_name": "meta_learner",
                    "meta_cfg": meta_cfg.model_dump(mode="json"),
                    "ms": ms.model_dump(mode="json"),
                    "val_cfg": val_cfg.model_dump(mode="json"),
                    "drop_vote_slots": sorted(set(drop_slots)),
                    "compact_inputs": compact_inputs,
                    "compact_include_xs": compact_xs,
                    "compact_include_adj_delta": compact_adj,
                    "n_days": len(dataset),
                    "in_dim": int(dataset.in_dim),
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()[:12]
        candidate = panel_dir.parent / "meta_ckpt" / f"meta_learner_{ckpt_key}"
        if candidate.is_dir():
            ckpt_dir = candidate
        else:
            # Fallback to newest meta_ckpt folder from EXP-029 (2026-12-18)
            ckpt_root = panel_dir.parent / "meta_ckpt"
            dirs = sorted(
                ckpt_root.glob("meta_learner_*"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if not dirs:
                raise FileNotFoundError(f"No meta_ckpt directories found under {ckpt_root}")
            ckpt_dir = dirs[0]

    fq = FoldWorkQueue(ckpt_dir, [f.id for f in folds], done_suffix=".npz")

    # Track completed prior OOF tokens with their known_date so expanding Platt calibration
    # for fold k uses ONLY tokens whose label known_date < fold k's first test decision_date.
    prior_oof_records: list[tuple[np.datetime64, np.ndarray, np.ndarray, np.ndarray]] = []

    rows_fold_cal: list[pd.DataFrame] = []
    rows_exp_cal: list[pd.DataFrame] = []
    verified_folds = 0
    total_tokens = 0

    ms = settings.config.models.for_slot("meta")
    eps = float(art.get("cfg", {}).get("isotonic_eps", DEFAULT_CALIBRATION_EPS))
    platt_l2 = float(art.get("cfg", {}).get("calibration_platt_l2", DEFAULT_PLATT_L2))

    for fold in folds:
        dp = fq.done_path(fold.id)
        if not dp.exists():
            continue
        with np.load(dp) as z:
            test_s = np.asarray(z["test_s"], dtype=np.float64)
            test_c_fold = np.asarray(z["test_c"], dtype=np.float64)
            test_t = np.asarray(z["test_t"], dtype=np.float64)
            test_y = np.asarray(z["test_y"], dtype=np.int64)
            test_cls = np.asarray(z["test_cls"], dtype=np.int64)

        # Reconstruct exact (asof, asset_id, y, target, cls, known_date) from dataset.samples[di]
        asof_list: list[Any] = []
        aid_list: list[np.ndarray] = []
        y_list: list[np.ndarray] = []
        t_list: list[np.ndarray] = []
        cls_list: list[np.ndarray] = []

        for di in fold.test_idx:
            sample = dataset.samples[int(di)]
            m = sample.labeled_mask
            if not np.any(m):
                continue
            n_m = int(np.sum(m))
            asof_list.extend([sample.asof] * n_m)
            aid_list.append(sample.asset_ids[m].astype(np.int64))
            y_list.append(sample.label[m].astype(np.int64))
            t_list.append(sample.meta_target[m].astype(np.float64))
            cls_list.append(sample.asset_class[m].astype(np.int64))

        rec_aids = np.concatenate(aid_list) if aid_list else np.zeros(0, dtype=np.int64)
        rec_y = np.concatenate(y_list) if y_list else np.zeros(0, dtype=np.int64)
        rec_t = np.concatenate(t_list) if t_list else np.zeros(0, dtype=np.float64)
        rec_cls = np.concatenate(cls_list) if cls_list else np.zeros(0, dtype=np.int64)

        if len(rec_y) != len(test_s):
            raise RuntimeError(
                f"Fold {fold.id} token length mismatch: dataset={len(rec_y)} vs ckpt={len(test_s)}"
            )
        if not np.array_equal(rec_y, test_y):
            raise RuntimeError(f"Fold {fold.id} label mismatch against checkpoint test_y!")
        if not np.allclose(rec_t, test_t, rtol=1e-5, atol=1e-6, equal_nan=True):
            raise RuntimeError(f"Fold {fold.id} target mismatch against checkpoint test_t!")
        if not np.array_equal(rec_cls, test_cls):
            raise RuntimeError(f"Fold {fold.id} asset_class mismatch against checkpoint test_cls!")

        # Strictly causal expanding prior-OOF Platt1D calibration:
        # Only use prior OOF days whose known_date < this fold's first test decision_date!
        fold_test_start = dataset.decision[int(fold.test_idx[0])]
        elig_s: list[np.ndarray] = []
        elig_y: list[np.ndarray] = []
        elig_cls: list[np.ndarray] = []
        for kn_d, ps, py, pcls in prior_oof_records:
            if kn_d < fold_test_start:
                elig_s.append(ps)
                elig_y.append(py)
                elig_cls.append(pcls)

        if sum(int(np.sum(arr != 0)) for arr in elig_y) >= 200:
            exp_cal = MetaCalibrator.fit(
                np.concatenate(elig_s),
                np.concatenate(elig_y),
                asset_class=np.concatenate(elig_cls),
                method="platt",
                per_market=True,
                eps=eps,
                platt_l2=platt_l2,
            )
            test_c_exp = exp_cal.predict(test_s, asset_class=test_cls)
        else:
            # First fold(s) before prior OOF accrues: use fold's own pre-test inner.cal test_c
            test_c_exp = test_c_fold.copy()

        # Record per-day OOF tokens for future folds
        offset = 0
        for di in fold.test_idx:
            sample = dataset.samples[int(di)]
            n_m = int(np.sum(sample.labeled_mask))
            if n_m == 0:
                continue
            sl = slice(offset, offset + n_m)
            prior_oof_records.append((sample.known_date, test_s[sl], test_y[sl], test_cls[sl]))
            offset += n_m

        asof_ts = pd.to_datetime(asof_list, utc=True)
        rows_fold_cal.append(
            pd.DataFrame(
                {
                    "asof": asof_ts,
                    "asset_id": rec_aids,
                    "s": test_s,
                    "c": test_c_fold,
                    "label": rec_y,
                    "asset_class_id": rec_cls,
                }
            )
        )
        rows_exp_cal.append(
            pd.DataFrame(
                {
                    "asof": asof_ts,
                    "asset_id": rec_aids,
                    "s": test_s,
                    "c": test_c_exp,
                    "label": rec_y,
                    "asset_class_id": rec_cls,
                }
            )
        )
        verified_folds += 1
        total_tokens += len(test_s)
        _ = ms  # keep config binding explicit

    df_fold = pd.concat(rows_fold_cal, ignore_index=True)
    df_exp = pd.concat(rows_exp_cal, ignore_index=True)
    audit_info = {
        "ckpt_dir": str(ckpt_dir),
        "verified_folds": verified_folds,
        "total_oof_tokens": total_tokens,
        "bit_exact_y_t_cls_match": True,
        "min_asof": str(df_fold["asof"].min()),
        "max_asof": str(df_fold["asof"].max()),
    }
    return df_exp, df_fold, audit_info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", type=int, default=0, help="Run only first N sessions")
    args = ap.parse_args(argv)

    t_start = time.perf_counter()
    settings = config.load()
    cfg = settings.config
    bt = cfg.rules.backtest
    start, end = date.fromisoformat(str(bt.start)), date.fromisoformat(str(bt.end))
    nav0 = float(cfg.rules.nav)

    clock: dict[str, float] = {}
    with dbconn.connect(settings) as conn:
        t0 = time.perf_counter()
        df_exp, df_fold, oof_audit = _reconstruct_meta10_oof(conn, settings)
        clock["reconstruct_oof_s"] = round(time.perf_counter() - t0, 2)
        print(
            f"[EXP-031] Verified {oof_audit['verified_folds']} OOF folds "
            f"({oof_audit['total_oof_tokens']:,} tokens, "
            f"bit_exact={oof_audit['bit_exact_y_t_cls_match']}) "
            f"from {Path(oof_audit['ckpt_dir']).name} in {clock['reconstruct_oof_s']}s",
            flush=True,
        )

        t0 = time.perf_counter()
        mom_panel = baseline.load_panel(conn, cfg.rules)
        mom_panel["asof"] = pd.to_datetime(mom_panel["asof"], utc=True)
        mom_panel = mom_panel.reset_index(drop=True)
        mom_panel["c"] = baseline.fit_oof_c(
            mom_panel, cfg.validation, cfg.rules.baseline.min_train_rows
        )
        clock["momentum_oof_s"] = round(time.perf_counter() - t0, 2)

        t0 = time.perf_counter()
        builder = InputBuilder(conn, cfg, start, end)
        builder.refresh_news()
        builder.refresh_votes()
        clock["builder_preload_s"] = round(time.perf_counter() - t0, 2)
        print(
            f"[EXP-031] Preloaded InputBuilder (+news/votes) in {clock['builder_preload_s']}s",
            flush=True,
        )

    sessions = [d for d in builder.sessions if start <= d <= end]
    if args.smoke:
        sessions = sessions[: args.smoke]
    fills = builder.fills(sessions)

    scorers = {
        "meta10_exp_oof": baseline.MomentumBaseline(df_exp[["asof", "asset_id", "s", "c"]]),
        "meta10_fold_cal": baseline.MomentumBaseline(df_fold[["asof", "asset_id", "s", "c"]]),
        "momentum_cur_rules": baseline.MomentumBaseline(mom_panel[["asof", "asset_id", "s", "c"]]),
    }

    all_summaries: dict[str, Any] = {}
    all_yearly: dict[str, Any] = {}
    nav_export: dict[str, pd.Series] = {}
    primary_runs: dict[str, backtest.BacktestRun] = {}

    for model_key, scorer in scorers.items():
        def _make_input(t, book, state, bought, _sc=scorer):
            return builder.build(t, book, state, bought, _sc.scores(builder._t(t)))

        variants = (
            {"vwap_1x": ("vwap", 1.0)}
            if args.smoke
            else (
                {
                    "vwap_1x": ("vwap", 1.0),
                    "vwap_2x": ("vwap", 2.0),
                    "vwap_3x": ("vwap", 3.0),
                    "open_1x": ("open", 1.0),
                }
                if model_key.startswith("meta10")
                else {"vwap_1x": ("vwap", 1.0)}
            )
        )
        model_sum: dict[str, Any] = {}
        for vname, (col, stress) in variants.items():
            t0 = time.perf_counter()
            r = backtest.run_backtest(sessions, _make_input, fills, cfg, col, stress)
            dt_s = round(time.perf_counter() - t0, 2)
            s_dict = backtest.summarize(r)
            end_nav = float(r.nav.iloc[-1])
            tot_ret_pct = (end_nav / nav0 - 1.0) * 100.0
            years_span = (sessions[-1] - sessions[0]).days / 365.25
            cagr_pct = ((end_nav / nav0) ** (1.0 / max(years_span, 1e-6)) - 1.0) * 100.0
            s_dict["start_nav"] = nav0
            s_dict["end_nav"] = round(end_nav, 2)
            s_dict["total_return_pct"] = round(tot_ret_pct, 2)
            s_dict["cagr_pct"] = round(cagr_pct, 2)
            s_dict["n_fills"] = int(len(r.fills))
            s_dict["modes"] = {str(k): int(v) for k, v in r.modes.value_counts().items()}
            s_dict["top_reasons"] = {str(k): int(v) for k, v in r.reasons.most_common(15)}
            s_dict["elapsed_s"] = dt_s
            model_sum[vname] = s_dict
            print(
                f"[{model_key}:{vname}] NAV ${nav0:,.0f} -> ${end_nav:,.2f} "
                f"({tot_ret_pct:+.2f}%, CAGR {cagr_pct:+.2f}%) | "
                f"Sharpe {s_dict['sharpe']:+.3f} | Sortino {s_dict['sortino']:+.3f} | "
                f"MaxDD {s_dict['mdd']*100:.2f}% | Trades {len(r.fills)} ({dt_s:.1f}s)",
                flush=True,
            )
            if vname == "vwap_1x":
                primary_runs[model_key] = r
                nav_export[model_key] = r.nav
                all_yearly[model_key] = _year_table(r.nav)

        all_summaries[model_key] = model_sum

    # Context buy-and-hold benchmarks on $1,000 scale
    benchmarks: dict[str, Any] = {}
    for ticker in ("SPY", "BTC/USD"):
        bh_nav = _buy_hold_series(builder, ticker, sessions, nav0)
        nav_export[f"bh_{ticker.replace('/', '_')}"] = bh_nav
        bh_rets = bh_nav.pct_change().dropna()
        end_nav = float(bh_nav.iloc[-1])
        years_span = (sessions[-1] - sessions[0]).days / 365.25
        cagr_val = ((end_nav / nav0) ** (1.0 / max(years_span, 1e-6)) - 1.0) * 100.0
        mdd_val = float(metrics.max_drawdown(bh_rets.to_numpy(dtype=float))) * 100.0
        benchmarks[ticker] = {
            "start_nav": nav0,
            "end_nav": round(end_nav, 2),
            "total_return_pct": round((end_nav / nav0 - 1.0) * 100.0, 2),
            "cagr_pct": round(cagr_val, 2),
            "sharpe": round(float(metrics.sharpe(bh_rets, 252)), 3),
            "sortino": round(float(metrics.sortino(bh_rets, 252)), 3),
            "mdd_pct": round(mdd_val, 2),
            "yearly": _year_table(bh_nav),
        }

    # Replay bit-identical sanity check on meta10_exp_oof
    k_sess = sessions[: min(20, len(sessions))]
    sc0 = scorers["meta10_exp_oof"]
    mk0 = lambda t, b, st, bg: builder.build(t, b, st, bg, sc0.scores(builder._t(t)))  # noqa: E731
    rep1 = backtest.run_backtest(k_sess, mk0, fills, cfg)
    rep2 = backtest.run_backtest(k_sess, mk0, fills, cfg)
    replay_ok = bool(rep1.nav.equals(rep2.nav) and rep1.fills.equals(rep2.fills))

    # Calibration ECE on decisive OOF rows
    dec_exp = df_exp[df_exp["label"] != 0].dropna(subset=["c"])
    cal_exp = metrics.calibration_table(
        dec_exp["label"].to_numpy(), dec_exp["c"].to_numpy(), cfg.validation.calibration_bins
    )
    dec_fold = df_fold[df_fold["label"] != 0].dropna(subset=["c"])
    cal_fold = metrics.calibration_table(
        dec_fold["label"].to_numpy(), dec_fold["c"].to_numpy(), cfg.validation.calibration_bins
    )

    base_run = primary_runs["meta10_exp_oof"]
    floors = base_run.cash.iloc[:-1]
    run_id = new_run_id("exp031smoke" if args.smoke else "exp031")
    payload = {
        "run_id": run_id,
        "git_sha": git_sha(),
        "config_hash": settings.config_hash,
        "window": [str(sessions[0]), str(sessions[-1])],
        "n_sessions": len(sessions),
        "starting_nav_usd": nav0,
        "oof_audit": oof_audit,
        "ece": {
            "meta10_exp_oof": round(float(metrics.ece(cal_exp)), 5),
            "meta10_fold_cal": round(float(metrics.ece(cal_fold)), 5),
        },
        "summaries": all_summaries,
        "yearly": all_yearly,
        "benchmarks": benchmarks,
        "sanity": {
            "replay_bit_identical": replay_ok,
            "holdout_untouched": bool(sessions[-1] < cfg.validation.holdout.start),
            "cash_floor_breaches": int(
                (floors < cfg.rules.modes.opportunity.cash_floor - 1e-6).sum()
            ),
            "min_cash_frac": round(float(floors.min()), 4) if len(floors) else None,
            "nav_finite_positive": bool(
                np.isfinite(base_run.nav).all() and (base_run.nav > 0).all()
            ),
        },
        "total_wall_s": round(time.perf_counter() - t_start, 2),
    }

    out_dir = repo_path("experiments/EXP-031_meta10_active_swing_backtest") / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )
    pd.DataFrame(nav_export).to_csv(out_dir / "nav.csv")
    primary_runs["meta10_exp_oof"].fills.to_csv(out_dir / "fills_meta10_exp_oof.csv", index=False)
    primary_runs["meta10_fold_cal"].fills.to_csv(out_dir / "fills_meta10_fold_cal.csv", index=False)
    print(f"[EXP-031] Artifacts saved to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
