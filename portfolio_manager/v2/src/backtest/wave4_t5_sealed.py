"""Wave 4 T5: One-Shot Sealed Test Period Evaluation (2026-06-28 .. 2026-12-28).

Runs the frozen EXP-034 (commit 18a54ce, 13/21 KEEP + 8/21 live baseline adapters)
Portfolio Manager v2 system ONCE on the untouched 6-month sealed holdout with zero retuning:
  - Loads all 21 models once via `load_kept_or_baseline_models(..., device="cuda:0")`.
  - Runs `PortfolioPipelineRunner.run(...)` sequentially across twice-weekly XNYS decision
    timestamps (Monday & Thursday closes 20:00:01Z, matching the 2-14 calendar day swing hold)
    from 2026-06-29 through 2026-12-24 using real N2 market switches (no forced overrides).
  - Executes every emitted bracket OrderIntent strictly at the next daily bar open (> run_time)
    through the deterministic PortfolioSimulator (1x and 2x costs) at $1,000 paper capital
    (plus $100,000 institutional reference) and benchmarks against SPY and BTC/USD buy-and-hold.
  - Writes immutable reports to `portfolio_manager/v2/reports/W4_T5_sealed.{json,md}`.
"""

from __future__ import annotations

import datetime
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

V2_ROOT = Path(__file__).resolve().parents[2]
if str(V2_ROOT) not in sys.path:
    sys.path.insert(0, str(V2_ROOT))

from contracts.calendar import get_xnys  # noqa: E402
from contracts.schemas import ORDER_BOOK_COLUMNS, SCORES_COLUMNS, coerce_utc_timestamps  # noqa: E402
from contracts.validators import _to_utc_ts, validate_scores  # noqa: E402
from src.backtest.costs import CostModelConfig  # noqa: E402
from src.backtest.simulator import (  # noqa: E402
    PortfolioSimulator,
    SimulationResult,
    SimulatorConfig,
    TradeOrder,
    TradingRules,
)
from src.live.run import (  # noqa: E402
    EXECUTION_ORDER,
    PortfolioPipelineRunner,
    collect_wave3_keep_decisions,
    load_kept_or_baseline_models,
)

SEALED_START_UTC = "2026-06-28T00:00:00Z"
SEALED_END_UTC = "2026-12-28T23:59:59Z"
SERIES_LOOKBACK_START = "2025-04-01T00:00:00Z"
ARTICLES_LOOKBACK_START = "2026-05-15T00:00:00Z"

DATA_DIR = V2_ROOT / "data"
MODELS_DIR = V2_ROOT / "models"
REPORTS_DIR = V2_ROOT / "reports"
CONFIGS_DIR = V2_ROOT / "configs"


class _MemoizedN1Wrapper:
    """Deterministic per-article memoization wrapper around frozen N1NewsFilterModel.

    N1 scores each article independently from its own title/body text. Caching
    `article_id -> (relevance, missing_flag)` avoids re-encoding the same 30-day
    rolling window of articles across sequential sealed decision dates while
    producing bitwise-identical outputs.
    """

    model_id = "N1"

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.config = inner.config
        self.trained_through = getattr(inner, "trained_through", None)
        self._cache: dict[str, tuple[float, int]] = {}

    def predict(
        self,
        *,
        run_time: pd.Timestamp | str,
        score_inputs: dict[str, Any] | None = None,
        raw_inputs: dict[str, Any] | None = None,
        fold_id: str = "live",
        trained_through: pd.Timestamp | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        r_in = raw_inputs or {}
        art_df = r_in.get("articles")
        if not isinstance(art_df, pd.DataFrame) or art_df.empty or "article_id" not in art_df.columns:
            return self._inner.predict(
                run_time=run_time,
                score_inputs=score_inputs,
                raw_inputs=raw_inputs,
                fold_id=fold_id,
                trained_through=trained_through,
                **kwargs,
            )

        aids = art_df["article_id"].astype(str).tolist()
        unseen_mask = [a not in self._cache for a in aids]
        if any(unseen_mask):
            unseen_df = art_df.loc[unseen_mask].reset_index(drop=True)
            unseen_r_in = dict(r_in)
            unseen_r_in["articles"] = unseen_df
            scored_new = self._inner.predict(
                run_time=run_time,
                score_inputs=score_inputs,
                raw_inputs=unseen_r_in,
                fold_id=fold_id,
                trained_through=trained_through,
                **kwargs,
            )
            for r in scored_new[["asset_id", "value", "missing_flag"]].itertuples(index=False):
                self._cache[str(r.asset_id)] = (float(r.value), int(r.missing_flag))

        rt = _to_utc_ts(run_time)
        tt_raw = trained_through if trained_through is not None else self.trained_through
        tt = _to_utc_ts(tt_raw) if tt_raw is not None else rt
        is_live = str(fold_id).lower() == "live"
        seen_unique = list(dict.fromkeys(aids))
        rows = [
            {
                "run_time": rt,
                "model_id": "N1",
                "output_name": "relevance",
                "asset_id": aid,
                "value": np.float64(self._cache.get(aid, (0.0, 1))[0]),
                "missing_flag": np.int8(self._cache.get(aid, (0.0, 1))[1]),
                "fold_id": str(fold_id),
                "trained_through": tt,
            }
            for aid in seen_unique
        ]
        df = pd.DataFrame(rows, columns=list(SCORES_COLUMNS))
        df["value"] = df["value"].astype("float64")
        df["missing_flag"] = df["missing_flag"].astype("int8")
        df = coerce_utc_timestamps(df, ("run_time", "trained_through"))
        validate_scores(df, enforce_oof_gap=(not is_live), allow_live=is_live)
        return df


def _load_sealed_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load series (with lookback), articles (with lookback), order_book, and sealed daily bars."""
    con = duckdb.connect()
    con.execute("SET TimeZone='UTC'")

    series_df = con.execute(
        """
        SELECT * FROM read_parquet(?)
        WHERE known_time >= ? AND known_time <= ?
        """,
        [str(DATA_DIR / "clean" / "series.parquet"), SERIES_LOOKBACK_START, SEALED_END_UTC],
    ).df()
    for col in ("event_time", "known_time"):
        if col in series_df.columns:
            series_df[col] = pd.to_datetime(series_df[col], utc=True)

    articles_df = con.execute(
        """
        SELECT * FROM read_parquet(?)
        WHERE published_time >= ? AND published_time <= ?
        """,
        [str(DATA_DIR / "clean" / "articles.parquet"), ARTICLES_LOOKBACK_START, SEALED_END_UTC],
    ).df()
    for col in ("published_time", "ingested_time", "known_time"):
        if col in articles_df.columns:
            articles_df[col] = pd.to_datetime(articles_df[col], utc=True)

    ob_path = DATA_DIR / "clean" / "order_book.parquet"
    if ob_path.is_file():
        ob_df = con.execute(
            """
            SELECT * FROM read_parquet(?)
            WHERE time >= ? AND time <= ?
            """,
            [str(ob_path), SEALED_START_UTC, SEALED_END_UTC],
        ).df()
        if "time" in ob_df.columns:
            ob_df["time"] = pd.to_datetime(ob_df["time"], utc=True)
    else:
        ob_df = pd.DataFrame(columns=list(ORDER_BOOK_COLUMNS))
        ob_df["time"] = pd.to_datetime(ob_df["time"], utc=True)

    bars_raw = con.execute(
        """
        SELECT asset_id, event_time, known_time, field, value
        FROM read_parquet(?)
        WHERE field IN ('open_1d', 'high_1d', 'low_1d', 'close_1d')
          AND event_time >= '2026-06-01T00:00:00Z'
          AND event_time <= ?
        """,
        [str(DATA_DIR / "clean" / "series_daily.parquet"), SEALED_END_UTC],
    ).df()
    bars_raw["event_time"] = pd.to_datetime(bars_raw["event_time"], utc=True)
    bars_raw["known_time"] = pd.to_datetime(bars_raw["known_time"], utc=True)
    bars_raw = bars_raw.sort_values(["asset_id", "event_time", "known_time"]).drop_duplicates(
        subset=["asset_id", "event_time", "field"], keep="last"
    )
    bars = bars_raw.pivot(index=["asset_id", "event_time"], columns="field", values="value").reset_index()
    bars = bars.rename(
        columns={
            "event_time": "timestamp",
            "open_1d": "open",
            "high_1d": "high",
            "low_1d": "low",
            "close_1d": "close",
        }
    )
    for col in ("open", "high", "low", "close"):
        bars[col] = pd.to_numeric(bars[col], errors="coerce")
    bars = bars.dropna(subset=["open", "high", "low", "close"])
    bars = bars.loc[(bars["open"] > 0) & (bars["high"] > 0) & (bars["low"] > 0) & (bars["close"] > 0)].copy()
    bars["high"] = np.maximum.reduce([bars["high"], bars["open"], bars["close"], bars["low"]])
    bars["low"] = np.minimum.reduce([bars["low"], bars["open"], bars["close"], bars["high"]])
    bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True)
    bars = bars.sort_values(["timestamp", "asset_id"]).reset_index(drop=True)
    return series_df, articles_df, ob_df, bars


def _build_sealed_decision_schedule() -> list[pd.Timestamp]:
    """Twice-weekly XNYS trading closes (Mon & Thu 20:00:01Z) across 2026-06-28 .. 2026-12-24."""
    xnys = get_xnys()
    sessions = xnys.sessions_in_range("2026-06-29", "2026-12-24")
    rts: list[pd.Timestamp] = []
    # Pick 2 sessions per ISO week (first and fourth trading day of the week -> ~52 runs)
    by_week: dict[tuple[int, int], list[pd.Timestamp]] = {}
    for s in sessions:
        iso = s.isocalendar()
        by_week.setdefault((int(iso.year), int(iso.week)), []).append(s)
    for wk_key in sorted(by_week.keys()):
        wk_sessions = by_week[wk_key]
        picks = [wk_sessions[0]]
        if len(wk_sessions) >= 4:
            picks.append(wk_sessions[3])
        elif len(wk_sessions) >= 2:
            picks.append(wk_sessions[-1])
        for d in picks:
            rts.append(pd.Timestamp(year=d.year, month=d.month, day=d.day, hour=20, minute=0, second=1, tz="UTC"))
    return sorted(set(rts))


def _summarize_sim(res: SimulationResult) -> dict[str, Any]:
    m = res.metrics
    return {
        "initial_equity": round(m.initial_equity, 2),
        "final_equity": round(m.final_equity, 2),
        "total_return_pct": round(m.total_return * 100.0, 2),
        "sharpe": round(m.sharpe_ratio, 3),
        "sortino": round(m.sortino_ratio, 3),
        "max_drawdown_pct": round(m.max_drawdown * 100.0, 2),
        "total_trades": int(m.n_trades),
        "win_rate_pct": round(m.win_rate * 100.0, 1),
        "profit_factor": round(m.profit_factor, 3) if math.isfinite(m.profit_factor) else None,
        "total_costs_usd": round(m.total_costs, 2),
        "avg_hold_days": round(m.avg_hold_calendar_days, 2),
        "n_take_profit": int(m.n_take_profit),
        "n_stop_loss": int(m.n_stop_loss),
        "n_day14_exit": int(m.n_day14_exit),
        "n_end_of_data": int(m.n_end_of_data),
        "rejected_orders": int(m.n_rejected),
    }


def _buy_hold_benchmark(bars: pd.DataFrame, asset_id: str) -> dict[str, Any]:
    sub = bars.loc[
        (bars["asset_id"] == asset_id) & (bars["timestamp"] >= pd.Timestamp(SEALED_START_UTC))
    ].sort_values("timestamp")
    c = sub["close"].to_numpy(dtype=np.float64)
    if len(c) < 2:
        return {}
    tot_ret = (c[-1] / c[0]) - 1.0
    d_ret = np.diff(c) / c[:-1]
    ann = 365.0 if "/" in asset_id else 252.0
    std = float(np.std(d_ret, ddof=1)) if len(d_ret) > 1 else 0.0
    sharpe = float((np.mean(d_ret) / std) * math.sqrt(ann)) if std > 1e-12 else 0.0
    peak = np.maximum.accumulate(c)
    mdd = float(np.max((peak - c) / peak))
    return {
        "asset_id": asset_id,
        "start_close": round(float(c[0]), 4),
        "end_close": round(float(c[-1]), 4),
        "total_return_pct": round(tot_ret * 100.0, 2),
        "sharpe": round(sharpe, 3),
        "max_drawdown_pct": round(mdd * 100.0, 2),
    }


def _to_utc_ns(x: Any) -> np.ndarray:
    """Convert a datetime Series or Index to int64 UTC nanoseconds (pandas 3.x safe)."""
    return pd.DatetimeIndex(pd.to_datetime(x, utc=True)).as_unit("ns").asi8


def _ts_ns(ts: pd.Timestamp) -> int:
    """Convert a single Timestamp to int64 UTC nanoseconds (pandas 3.x safe)."""
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    else:
        t = t.tz_convert("UTC")
    return int(t.as_unit("ns").value)


def run_wave4_t5_sealed() -> dict[str, Any]:
    t0 = time.perf_counter()
    series_df, articles_df, ob_df, bars = _load_sealed_tables()
    schedule = _build_sealed_decision_schedule()

    decisions = collect_wave3_keep_decisions(REPORTS_DIR)
    models = load_kept_or_baseline_models(
        MODELS_DIR / "wave3",
        baselines_dir=MODELS_DIR / "wave3_baselines",
        reports_dir=REPORTS_DIR,
        device="cuda:0",
    )
    assert set(models.keys()) == set(EXECUTION_ORDER)
    models["N1"] = _MemoizedN1Wrapper(models["N1"])
    runner = PortfolioPipelineRunner(models=models, device="cuda:0")

    assets_cfg = yaml.safe_load((CONFIGS_DIR / "assets.yaml").read_text(encoding="utf-8"))
    eq_etb = list(assets_cfg.get("fat_caps", [])) + ["SPY", "QQQ", "XLK", "XLF"]

    # Pre-index next-bar lookup for strictly next-bar execution & 5d forward return IC
    next_bar_lookup: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for aid, grp in bars.groupby("asset_id", sort=False):
        g = grp.sort_values("timestamp")
        next_bar_lookup[str(aid)] = (
            _to_utc_ns(g["timestamp"]),
            g["open"].to_numpy(dtype=np.float64),
            g["close"].to_numpy(dtype=np.float64),
        )

    # Pre-sort series & articles for fast causal slicing per run_time
    series_df = series_df.sort_values("known_time").reset_index(drop=True)
    series_kt_ns = _to_utc_ns(series_df["known_time"])
    articles_df = articles_df.sort_values("published_time").reset_index(drop=True)
    art_pt_ns = _to_utc_ns(articles_df["published_time"])
    ob_empty = pd.DataFrame(columns=list(ORDER_BOOK_COLUMNS))
    ob_empty["time"] = pd.to_datetime(ob_empty["time"], utc=True)

    orders_1k: list[TradeOrder] = []
    orders_100k: list[TradeOrder] = []
    oid_1k = 0
    oid_100k = 0
    run_logs: list[dict[str, Any]] = []
    f1_ics: list[float] = []
    n2_eq_on_cnt = 0
    n2_cr_on_cnt = 0

    for idx, rt in enumerate(schedule, 1):
        t_r = time.perf_counter()
        rt_ns = _ts_ns(rt)
        s_end = int(np.searchsorted(series_kt_ns, rt_ns, side="right"))
        s_win = series_df.iloc[:s_end]

        art_start_ns = _ts_ns(rt - pd.Timedelta(days=35))
        a_lo = int(np.searchsorted(art_pt_ns, art_start_ns, side="left"))
        a_hi = int(np.searchsorted(art_pt_ns, rt_ns, side="right"))
        a_win = articles_df.iloc[a_lo:a_hi]

        res = runner.run(
            series_df=s_win,
            articles_df=a_win,
            order_book_df=ob_empty,
            run_time=rt,
            fold_id="live",
            force_market_switches=None,
            account_equity_usd=1_000.0,
            easy_to_borrow_assets=eq_etb,
            top_k=5,
            bottom_k=0,
            o3_n_paths=16,
            o3_ddim_steps=10,
            enforce_oof_gap=False,
        )
        if res.effective_market_switches.get("equities"):
            n2_eq_on_cnt += 1
        if res.effective_market_switches.get("crypto"):
            n2_cr_on_cnt += 1

        # Compute F1 sealed cross-sectional Spearman IC against realized 5-bar forward return
        f1_rows = res.scores_df.loc[
            (res.scores_df["model_id"] == "F1")
            & (res.scores_df["output_name"] == "rank_score")
            & (res.scores_df["missing_flag"] == 0)
        ]
        f1_preds = []
        f1_reals = []
        for r in f1_rows[["asset_id", "value"]].itertuples(index=False):
            arrs = next_bar_lookup.get(str(r.asset_id))
            if arrs is None:
                continue
            ts_ns, opens, closes = arrs
            b0 = int(np.searchsorted(ts_ns, rt_ns, side="right"))
            b5 = b0 + 4
            if b5 < len(closes) and opens[b0] > 0:
                f1_preds.append(float(r.value))
                f1_reals.append(float((closes[b5] / opens[b0]) - 1.0))
        run_ic = float(spearmanr(f1_preds, f1_reals).statistic) if len(f1_preds) >= 10 else float("nan")
        if math.isfinite(run_ic):
            f1_ics.append(run_ic)

        # Convert emitted OrderIntents to strictly next-bar TradeOrders
        for oi in res.order_intents:
            arrs = next_bar_lookup.get(oi.symbol)
            if arrs is None:
                continue
            ts_ns, opens, _ = arrs
            b0 = int(np.searchsorted(ts_ns, rt_ns, side="right"))
            if b0 >= len(ts_ns):
                continue
            entry_ts = pd.Timestamp(int(ts_ns[b0]), unit="ns", tz="UTC")
            entry_open = float(opens[b0])
            if not math.isfinite(entry_open) or entry_open <= 0:
                continue
            tp_dist = abs(oi.take_profit_price - oi.entry_price) / max(oi.entry_price, 1e-6)
            sl_dist = abs(oi.entry_price - oi.stop_loss_price) / max(oi.entry_price, 1e-6)
            tp_dist = float(np.clip(tp_dist, 0.005, 0.60))
            sl_dist = float(np.clip(sl_dist, 0.005, 0.35))
            if oi.side == "long":
                tp_px = entry_open * (1.0 + tp_dist)
                sl_px = entry_open * max(0.05, 1.0 - sl_dist)
            else:
                tp_px = entry_open * max(0.05, 1.0 - tp_dist)
                sl_px = entry_open * (1.0 + sl_dist)

            oid_1k += 1
            orders_1k.append(
                TradeOrder(
                    order_id=f"t5_1k_{oid_1k}",
                    asset_id=oi.symbol,
                    asset_class=oi.asset_class,
                    direction=oi.side,
                    entry_time=entry_ts,
                    take_profit=tp_px,
                    stop_loss=sl_px,
                    notional_usd=float(oi.target_dollars),
                    is_easy_to_borrow=True,
                    market_enabled=True,
                    ranker_direction=oi.side,
                    metadata={"decision_time": rt.isoformat(), "rank_score": oi.rank_score},
                )
            )
            oid_100k += 1
            orders_100k.append(
                TradeOrder(
                    order_id=f"t5_100k_{oid_100k}",
                    asset_id=oi.symbol,
                    asset_class=oi.asset_class,
                    direction=oi.side,
                    entry_time=entry_ts,
                    take_profit=tp_px,
                    stop_loss=sl_px,
                    notional_usd=float(oi.target_dollars * 100.0),
                    is_easy_to_borrow=True,
                    market_enabled=True,
                    ranker_direction=oi.side,
                    metadata={"decision_time": rt.isoformat(), "rank_score": oi.rank_score},
                )
            )

        run_logs.append(
            {
                "idx": idx,
                "run_time": rt.isoformat(),
                "n_models_emitted": res.to_summary_dict()["n_models_emitted"],
                "n2_raw_probs": res.n2_raw_probs,
                "n2_switches": res.effective_market_switches,
                "n_order_intents": len(res.order_intents),
                "f1_5d_spearman_ic": round(run_ic, 4) if math.isfinite(run_ic) else None,
                "elapsed_sec": round(time.perf_counter() - t_r, 2),
            }
        )
        print(
            f"[T5 {idx:02d}/{len(schedule)}] {rt.date()} | eq={res.effective_market_switches['equities']} "
            f"cr={res.effective_market_switches['crypto']} | intents={len(res.order_intents)} | "
            f"F1_IC={run_ic:+.4f} | {time.perf_counter() - t_r:.1f}s",
            flush=True,
        )

    # Simulate sealed window on bars >= SEALED_START_UTC
    sealed_bars = bars.loc[bars["timestamp"] >= pd.Timestamp(SEALED_START_UTC)].reset_index(drop=True)
    rules = TradingRules.from_yaml()

    def _sim(orders: list[TradeOrder], *, equity: float, cost_mult: float = 1.0) -> SimulationResult:
        cc = CostModelConfig(
            equity_half_spread_bps=2.0 * cost_mult,
            equity_slippage_bps=1.0 * cost_mult,
            crypto_half_spread_bps=10.0 * cost_mult,
            crypto_slippage_bps=5.0 * cost_mult,
            crypto_commission_bps=15.0 * cost_mult,
        )
        cfg = SimulatorConfig(
            initial_equity=equity,
            rules=rules,
            cost_config=cc,
            allow_fractional_shares=True,
            short_cap_mode="clip",
        )
        return PortfolioSimulator(cfg).run(orders, sealed_bars)

    sim_1k_1x = _sim(orders_1k, equity=1_000.0, cost_mult=1.0)
    sim_1k_2x = _sim(orders_1k, equity=1_000.0, cost_mult=2.0)
    sim_100k_1x = _sim(orders_100k, equity=100_000.0, cost_mult=1.0)

    spy_bh = _buy_hold_benchmark(sealed_bars, "SPY")
    btc_bh = _buy_hold_benchmark(sealed_bars, "BTC/USD")

    payload = {
        "report_id": "W4_T5_sealed",
        "experiment_id": "EXP-034",
        "frozen_git_commit": "18a54ce",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "sealed_window": {"start": SEALED_START_UTC, "end": SEALED_END_UTC},
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "n_decision_runs": len(schedule),
        "n_models_active": 21,
        "keep_models": sorted([m for m in EXECUTION_ORDER if decisions.get(m, "KEEP") != "FALLBACK_TO_BASELINE"]),
        "baseline_models": sorted([m for m in EXECUTION_ORDER if decisions.get(m, "KEEP") == "FALLBACK_TO_BASELINE"]),
        "n2_switch_summary": {
            "equities_on_runs": n2_eq_on_cnt,
            "crypto_on_runs": n2_cr_on_cnt,
            "total_runs": len(schedule),
        },
        "f1_sealed_5d_ic": {
            "mean_ic": round(float(np.mean(f1_ics)), 4) if f1_ics else None,
            "median_ic": round(float(np.median(f1_ics)), 4) if f1_ics else None,
            "pct_positive_runs": round(float(np.mean([x > 0 for x in f1_ics]) * 100.0), 1) if f1_ics else None,
            "n_runs_measured": len(f1_ics),
        },
        "paper_1k_1x_costs": _summarize_sim(sim_1k_1x),
        "paper_1k_2x_costs": _summarize_sim(sim_1k_2x),
        "institutional_100k_1x_costs": _summarize_sim(sim_100k_1x),
        "benchmarks": {"SPY": spy_bh, "BTC_USD": btc_bh},
        "runs": run_logs,
    }

    (REPORTS_DIR / "W4_T5_sealed.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    s1 = payload["paper_1k_1x_costs"]
    s2 = payload["paper_1k_2x_costs"]
    s100 = payload["institutional_100k_1x_costs"]
    md = [
        "# Wave 4 `T5` — One-Shot Sealed Test Period Evaluation (`2026-06-28 .. 2026-12-28`)",
        "",
        "- **Frozen Pre-`T5` Commit:** `18a54ce` (`EXP-034`, `13/21` `KEEP` + `8/21` live baseline adapters, zero retuning)",
        f"- **Sealed Window:** `{SEALED_START_UTC}` .. `{SEALED_END_UTC}` (`{len(schedule)}` twice-weekly XNYS runs, `{payload['elapsed_sec']}s` on `cuda:0`)",
        f"- **N2 Market Decider Activity:** Equities ON `{n2_eq_on_cnt}/{len(schedule)}` runs, Crypto ON `{n2_cr_on_cnt}/{len(schedule)}` runs",
        f"- **F1 Sealed 5-Day Cross-Sectional Rank IC:** Mean `{payload['f1_sealed_5d_ic']['mean_ic']}`, Median `{payload['f1_sealed_5d_ic']['median_ic']}` (`{payload['f1_sealed_5d_ic']['pct_positive_runs']}%` positive runs across `{len(f1_ics)}` runs)",
        "",
        "## Sealed Holdout Portfolio Performance (`2026-06-28 .. 2026-12-28`)",
        "",
        "| Portfolio | Start ($) | End ($) | Return (%) | Sharpe | Sortino | Max DD (%) | Trades | Win Rate (%) | Costs ($) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **PM v2 (`$1,000` Paper, `1x` costs)** | {s1['initial_equity']:.2f} | {s1['final_equity']:.2f} | **{s1['total_return_pct']:+.2f}%** | **{s1['sharpe']:.3f}** | {s1['sortino']:.3f} | {s1['max_drawdown_pct']:.2f}% | {s1['total_trades']} | {s1['win_rate_pct']:.1f}% | {s1['total_costs_usd']:.2f} |",
        f"| PM v2 (`$1,000` Paper, `2x` costs) | {s2['initial_equity']:.2f} | {s2['final_equity']:.2f} | {s2['total_return_pct']:+.2f}% | {s2['sharpe']:.3f} | {s2['sortino']:.3f} | {s2['max_drawdown_pct']:.2f}% | {s2['total_trades']} | {s2['win_rate_pct']:.1f}% | {s2['total_costs_usd']:.2f} |",
        f"| PM v2 (`$100,000` Reference, `1x` costs) | {s100['initial_equity']:.2f} | {s100['final_equity']:.2f} | {s100['total_return_pct']:+.2f}% | {s100['sharpe']:.3f} | {s100['sortino']:.3f} | {s100['max_drawdown_pct']:.2f}% | {s100['total_trades']} | {s100['win_rate_pct']:.1f}% | {s100['total_costs_usd']:.2f} |",
        f"| `SPY` Buy-and-Hold | — | — | {spy_bh.get('total_return_pct', 0.0):+.2f}% | {spy_bh.get('sharpe', 0.0):.3f} | — | {spy_bh.get('max_drawdown_pct', 0.0):.2f}% | — | — | — |",
        f"| `BTC/USD` Buy-and-Hold | — | — | {btc_bh.get('total_return_pct', 0.0):+.2f}% | {btc_bh.get('sharpe', 0.0):.3f} | — | {btc_bh.get('max_drawdown_pct', 0.0):.2f}% | — | — | — |",
        "",
        "## Exit Breakdown (`$1,000` Paper, `1x` Costs)",
        "",
        f"- Take-Profit exits: `{s1['n_take_profit']}` | Stop-Loss exits: `{s1['n_stop_loss']}` | Day-14 exits: `{s1['n_day14_exit']}` | End-of-Data: `{s1['n_end_of_data']}` | Avg Hold: `{s1['avg_hold_days']}d`",
        "",
    ]
    (REPORTS_DIR / "W4_T5_sealed.md").write_text("\n".join(md), encoding="utf-8")
    print("W4_T5_SEALED_COMPLETE", json.dumps({"paper_1k_1x": s1, "spy": spy_bh, "btc": btc_bh, "f1_ic": payload["f1_sealed_5d_ic"]}, indent=2))
    return payload


if __name__ == "__main__":
    run_wave4_t5_sealed()
