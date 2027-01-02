"""Wave 4 Pre-Sealed Evaluation Suite (T1, T2, T3, T4) for Portfolio Manager v2.

Strictly pre-sealed (< 2026-06-28T00:00:00Z): zero sealed rows are read or accessed.
Runs deterministic PortfolioSimulator backtests on EXP-034 OOF + baseline score tables:
  - T1: Yearly walk-forward backtest after costs (2022..2026-H1) at $1,000 & $100,000 vs SPY.
  - T2: Leak hunt (5-seed shuffled dates, +1d delayed inputs, +5d delayed inputs).
  - T3: Component / leave-one-out ablations (No-N2, F1-Momentum, O4-FixedVol, F2-SAC, O1-Kronos).
  - T4: Stress tests (2022 bear market, 2x/3x wide spreads & slippage, 25% missed fills, +25 bps SL gap).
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

V2_ROOT = Path(__file__).resolve().parents[2]
if str(V2_ROOT) not in sys.path:
    sys.path.insert(0, str(V2_ROOT))

from src.backtest.costs import CostModelConfig  # noqa: E402
from src.backtest.simulator import (  # noqa: E402
    PortfolioSimulator,
    SimulationResult,
    SimulatorConfig,
    TradeOrder,
    TradingRules,
)

SEALED_START_UTC = "2026-06-28T00:00:00Z"
SEALED_START_TS = pd.Timestamp(SEALED_START_UTC)
DATA_DIR = V2_ROOT / "data"
REPORTS_DIR = V2_ROOT / "reports"


def _load_presealed_daily_bars(start_utc: str = "2021-10-01T00:00:00Z") -> pd.DataFrame:
    """Load strictly pre-sealed daily OHLC bars from series_daily.parquet."""
    con = duckdb.connect()
    con.execute("SET TimeZone='UTC'")
    path = str(DATA_DIR / "clean" / "series_daily.parquet")
    df = con.execute(
        """
        SELECT asset_id, event_time, known_time, field, value
        FROM read_parquet(?)
        WHERE field IN ('open_1d', 'high_1d', 'low_1d', 'close_1d')
          AND known_time >= ?
          AND known_time < ?
          AND event_time < ?
        """,
        [path, start_utc, SEALED_START_UTC, SEALED_START_UTC],
    ).df()
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True)
    df["known_time"] = pd.to_datetime(df["known_time"], utc=True)
    assert (df["known_time"] < SEALED_START_TS).all(), "Sealed bar leaked!"
    assert (df["event_time"] < SEALED_START_TS).all(), "Sealed event_time leaked!"

    # Deduplicate (asset_id, event_time, field) keeping latest pre-sealed known_time
    df = df.sort_values(["asset_id", "event_time", "known_time"]).drop_duplicates(
        subset=["asset_id", "event_time", "field"], keep="last"
    )
    piv = df.pivot(index=["asset_id", "event_time"], columns="field", values="value").reset_index()
    piv = piv.rename(
        columns={
            "event_time": "timestamp",
            "open_1d": "open",
            "high_1d": "high",
            "low_1d": "low",
            "close_1d": "close",
        }
    )
    for col in ("open", "high", "low", "close"):
        piv[col] = pd.to_numeric(piv[col], errors="coerce")
    piv = piv.dropna(subset=["open", "high", "low", "close"])
    piv = piv.loc[
        (piv["open"] > 0) & (piv["high"] > 0) & (piv["low"] > 0) & (piv["close"] > 0)
    ].copy()
    # Ensure OHLC consistency
    piv["high"] = np.maximum.reduce([piv["high"], piv["open"], piv["close"], piv["low"]])
    piv["low"] = np.minimum.reduce([piv["low"], piv["open"], piv["close"], piv["high"]])
    piv["timestamp"] = pd.to_datetime(piv["timestamp"], utc=True)
    return piv.sort_values(["timestamp", "asset_id"]).reset_index(drop=True)


def _compute_causal_daily_vol(bars_df: pd.DataFrame, window: int = 20) -> dict[tuple[str, pd.Timestamp], float]:
    """Compute strictly causal trailing 20-day close-to-close daily vol keyed by (asset_id, date_utc)."""
    vol_map: dict[tuple[str, pd.Timestamp], float] = {}
    for aid, grp in bars_df.groupby("asset_id", sort=False):
        g = grp.sort_values("timestamp")
        c = g["close"].to_numpy(dtype=np.float64)
        ts_arr = g["timestamp"].dt.normalize().tolist()
        if len(c) < 5:
            continue
        lr = np.diff(np.log(c), prepend=np.log(c[0]))
        lr[0] = 0.0
        s = pd.Series(lr).rolling(window=window, min_periods=5).std(ddof=1).to_numpy(dtype=np.float64)
        for t, v in zip(ts_arr, s):
            if math.isfinite(v) and v > 0:
                vol_map[(str(aid), t)] = float(np.clip(v, 0.005, 0.12))
    return vol_map


def _load_oof_parquet(rel_path: str) -> pd.DataFrame:
    df = pd.read_parquet(DATA_DIR / "scores" / rel_path)
    df["run_time"] = pd.to_datetime(df["run_time"], utc=True)
    df["trained_through"] = pd.to_datetime(df["trained_through"], utc=True)
    assert (df["run_time"] < SEALED_START_TS).all(), f"Sealed leak in {rel_path}"
    assert (df["trained_through"] < SEALED_START_TS).all(), f"Sealed trained_through in {rel_path}"
    return df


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


def _build_next_bar_lookup(bars_df: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Return asset_id -> (ts_ns_sorted, open_arr, close_arr) for strictly next-bar execution."""
    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for aid, grp in bars_df.groupby("asset_id", sort=False):
        g = grp.sort_values("timestamp")
        out[str(aid)] = (
            _to_utc_ns(g["timestamp"]),
            g["open"].to_numpy(dtype=np.float64),
            g["close"].to_numpy(dtype=np.float64),
        )
    return out


def _prepare_daily_signals(
    *,
    f1_df: pd.DataFrame,
    n2_df: pd.DataFrame,
    o4_df: pd.DataFrame | None,
    o1_df: pd.DataFrame | None,
    f2_df: pd.DataFrame | None,
    start_date: str = "2022-01-01",
    end_date: str = "2026-06-27",
) -> dict[str, Any]:
    """Index daily decision snapshots strictly pre-sealed for fast deterministic order generation."""
    t_start = pd.Timestamp(start_date, tz="UTC")
    t_end = pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(hours=23, minutes=59, seconds=59)

    f1 = f1_df.loc[
        (f1_df["output_name"] == "rank_score")
        & (f1_df["missing_flag"] == 0)
        & (f1_df["run_time"] >= t_start)
        & (f1_df["run_time"] <= t_end)
    ].copy()
    f1["day"] = f1["run_time"].dt.normalize()
    # Pick one canonical decision timestamp per UTC day (latest run_time that day with >= 10 assets)
    rt_counts = f1.groupby(["day", "run_time"]).size().reset_index(name="n")
    rt_counts = rt_counts.loc[rt_counts["n"] >= 10].sort_values(["day", "run_time"])
    daily_rts = rt_counts.drop_duplicates(subset=["day"], keep="last")
    chosen_rts = set(daily_rts["run_time"].tolist())
    f1_daily = f1.loc[f1["run_time"].isin(chosen_rts)].copy()

    # N2 switches by day (as-of <= rt)
    n2_piv = (
        n2_df.loc[n2_df["missing_flag"] == 0]
        .pivot_table(index="run_time", columns="output_name", values="value", aggfunc="last")
        .sort_index()
    )
    n2_ns = _to_utc_ns(n2_piv.index)
    n2_eq = n2_piv["trade_equities_prob"].to_numpy(dtype=np.float64) if "trade_equities_prob" in n2_piv else np.ones(len(n2_piv))
    n2_cr = n2_piv["trade_crypto_prob"].to_numpy(dtype=np.float64) if "trade_crypto_prob" in n2_piv else np.ones(len(n2_piv))

    # O4 relative distances by (day, asset_id)
    o4_rel: dict[tuple[pd.Timestamp, str], tuple[float, float]] = {}
    if o4_df is not None and not o4_df.empty:
        o4_sub = o4_df.loc[(o4_df["run_time"] >= t_start) & (o4_df["run_time"] <= t_end)].copy()
        o4_sub["day"] = o4_sub["run_time"].dt.normalize()
        o4_piv = o4_sub.pivot_table(index=["day", "asset_id"], columns="output_name", values="value", aggfunc="last")
        for (day_k, aid_k), row in o4_piv.iterrows():
            ep = float(row.get("entry_price", np.nan))
            tp = float(row.get("take_profit_price", np.nan))
            sl = float(row.get("stop_loss_price", np.nan))
            if math.isfinite(ep) and ep > 0 and math.isfinite(tp) and math.isfinite(sl):
                tp_dist = abs(tp - ep) / ep
                sl_dist = abs(ep - sl) / ep
                if 0.005 <= tp_dist <= 0.60 and 0.005 <= sl_dist <= 0.35:
                    o4_rel[(day_k, str(aid_k))] = (tp_dist, sl_dist)

    # O1 direction by (day, asset_id) if requested
    o1_dir: dict[tuple[pd.Timestamp, str], str] = {}
    if o1_df is not None and not o1_df.empty:
        o1_sub = o1_df.loc[
            (o1_df["missing_flag"] == 0)
            & (o1_df["run_time"] >= t_start)
            & (o1_df["run_time"] <= t_end)
        ].copy()
        o1_sub["day"] = o1_sub["run_time"].dt.normalize()
        o1_piv = o1_sub.pivot_table(index=["day", "asset_id"], columns="output_name", values="value", aggfunc="last")
        for (day_k, aid_k), row in o1_piv.iterrows():
            pb = float(row.get("prob_bullish", 0.0))
            pr = float(row.get("prob_bearish", 0.0))
            pn = float(row.get("prob_neutral", 0.0))
            if pb > pr and pb >= pn:
                o1_dir[(day_k, str(aid_k))] = "long"
            elif pr > pb and pr >= pn:
                o1_dir[(day_k, str(aid_k))] = "short"
            else:
                o1_dir[(day_k, str(aid_k))] = "neutral"

    # F2 weight fraction by (day, asset_id) if requested
    f2_frac: dict[tuple[pd.Timestamp, str], float] = {}
    if f2_df is not None and not f2_df.empty:
        f2_sub = f2_df.loc[
            (f2_df["output_name"] == "target_dollars")
            & (f2_df["missing_flag"] == 0)
            & (f2_df["run_time"] >= t_start)
            & (f2_df["run_time"] <= t_end)
        ].copy()
        f2_sub["day"] = f2_sub["run_time"].dt.normalize()
        f2_sub = f2_sub.loc[f2_sub["asset_id"].astype(str).str.upper() != "CASH"]
        day_tot = f2_sub.groupby("day")["value"].transform(lambda s: np.abs(s).sum())
        f2_sub["frac"] = np.where(day_tot > 1e-6, np.abs(f2_sub["value"]) / day_tot, 0.0)
        for r in f2_sub[["day", "asset_id", "frac"]].itertuples(index=False):
            if r.frac > 0:
                f2_frac[(r.day, str(r.asset_id))] = float(np.clip(r.frac, 0.02, 0.35))

    grouped_f1 = [
        (rt, day_k, grp[["asset_id", "value"]].sort_values("value", ascending=False))
        for (day_k, rt), grp in f1_daily.groupby(["day", "run_time"], sort=True)
    ]
    return {
        "grouped_f1": grouped_f1,
        "n2_ns": n2_ns,
        "n2_eq": n2_eq,
        "n2_cr": n2_cr,
        "o4_rel": o4_rel,
        "o1_dir": o1_dir,
        "f2_frac": f2_frac,
    }


def _generate_orders(
    signals: dict[str, Any],
    next_bar_lookup: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    vol_map: dict[tuple[str, pd.Timestamp], float],
    *,
    initial_equity: float = 1_000.0,
    top_k: int = 10,
    bottom_k: int = 5,
    max_single_long_nav_frac: float = 0.08,
    cash_buffer_frac: float = 0.10,
    use_inverse_vol: bool = True,
    use_n2: bool = True,
    eq_threshold: float = 0.50,
    cr_threshold: float = 0.35,
    use_o4: bool = True,
    use_o1_filter: bool = False,
    use_f2_weights: bool = False,
    delay_bars: int = 0,
    shuffle_seed: int | None = None,
    drop_entry_prob: float = 0.0,
    drop_seed: int = 42,
    extra_sl_bps: float = 0.0,
) -> list[TradeOrder]:
    """Build deterministic TradeOrder list entering strictly at next bar open (> run_time)."""
    grouped_f1 = signals["grouped_f1"]
    n2_ns = signals["n2_ns"]
    n2_eq = signals["n2_eq"]
    n2_cr = signals["n2_cr"]
    o4_rel = signals["o4_rel"]
    o1_dir = signals["o1_dir"]
    f2_frac = signals["f2_frac"]

    # Optional date-shuffle for T2 leak hunt (permuting which day's F1 scores apply to which date)
    if shuffle_seed is not None:
        rng = np.random.default_rng(shuffle_seed)
        perm = rng.permutation(len(grouped_f1))
        shuffled_f1 = [
            (grouped_f1[i][0], grouped_f1[i][1], grouped_f1[perm[i]][2])
            for i in range(len(grouped_f1))
        ]
    else:
        shuffled_f1 = grouped_f1

    drop_rng = np.random.default_rng(drop_seed) if drop_entry_prob > 0.0 else None
    orders: list[TradeOrder] = []
    oid = 0

    for rt, day_k, rank_df in shuffled_f1:
        if use_n2 and len(n2_ns) > 0:
            pos = int(np.searchsorted(n2_ns, _ts_ns(rt), side="right")) - 1
            eq_on = bool(n2_eq[pos] >= eq_threshold) if pos >= 0 else True
            cr_on = bool(n2_cr[pos] >= cr_threshold) if pos >= 0 else True
        else:
            eq_on = True
            cr_on = True

        if not (eq_on or cr_on):
            continue

        # Select top_k longs (positive rank_score) and bottom_k shorts (negative equity rank_score)
        long_cands = rank_df.loc[rank_df["value"] > 0.0].head(top_k * 2)
        short_cands = rank_df.loc[rank_df["value"] < 0.0].tail(bottom_k * 2).iloc[::-1] if bottom_k > 0 else rank_df.iloc[0:0]

        picked: list[tuple[str, str, float]] = []
        n_l = 0
        for r in long_cands.itertuples(index=False):
            if n_l >= top_k:
                break
            aid = str(r.asset_id)
            is_cr = "/" in aid
            if is_cr and not cr_on:
                continue
            if (not is_cr) and not eq_on:
                continue
            picked.append((aid, "long", float(r.value)))
            n_l += 1

        if initial_equity >= 2000.0 and eq_on and bottom_k > 0:
            n_s = 0
            for r in short_cands.itertuples(index=False):
                if n_s >= bottom_k:
                    break
                aid = str(r.asset_id)
                if "/" in aid:
                    continue
                picked.append((aid, "short", float(r.value)))
                n_s += 1

        investable_budget = initial_equity * max(0.0, 1.0 - cash_buffer_frac)
        max_long_usd = initial_equity * max_single_long_nav_frac
        if use_inverse_vol and picked:
            inv_vols: dict[str, float] = {}
            for aid_p, _, _ in picked:
                is_cr_p = "/" in aid_p
                dv_p = vol_map.get((aid_p, day_k), 0.025 if is_cr_p else 0.02)
                inv_vols[aid_p] = 1.0 / float(np.clip(dv_p, 0.005, 0.15))
            tot_iv = sum(inv_vols.values())
            per_pick_notional = {
                aid_p: min(investable_budget * (inv_vols[aid_p] / tot_iv), max_long_usd)
                for aid_p, _, _ in picked
            } if tot_iv > 0.0 else {aid_p: min(investable_budget / len(picked), max_long_usd) for aid_p, _, _ in picked}
        else:
            slot_notional = min(investable_budget / max(len(picked), 1), max_long_usd)
            per_pick_notional = {aid_p: slot_notional for aid_p, _, _ in picked}

        for aid, side, rscore in picked:
            if drop_rng is not None and float(drop_rng.random()) < drop_entry_prob:
                continue
            bar_arrs = next_bar_lookup.get(aid)
            if bar_arrs is None:
                continue
            ts_ns, opens, _ = bar_arrs
            # Strictly AFTER run_time (next executable bar) + optional T2 delay_bars
            b_idx = int(np.searchsorted(ts_ns, _ts_ns(rt), side="right")) + int(delay_bars)
            if b_idx >= len(ts_ns):
                continue
            entry_ts = pd.Timestamp(int(ts_ns[b_idx]), unit="ns", tz="UTC")
            entry_open = float(opens[b_idx])
            if not math.isfinite(entry_open) or entry_open <= 0.0:
                continue

            is_cr = "/" in aid
            asset_class = "crypto" if is_cr else "equity"

            # Exit levels: O4 relative bracket when available & enabled, else v2.1 3.2x / 1.8x causal 20d vol
            rel = o4_rel.get((day_k, aid)) if use_o4 else None
            if rel is not None:
                tp_dist, sl_dist = rel
            else:
                dvol = vol_map.get((aid, day_k), 0.025 if is_cr else 0.015)
                tp_dist = float(np.clip(3.2 * dvol, 0.015, 0.40))
                sl_dist = float(np.clip(1.8 * dvol, 0.015, 0.25))

            if side == "long":
                tp_px = entry_open * (1.0 + tp_dist)
                sl_px = entry_open * max(0.05, 1.0 - sl_dist)
            else:
                tp_px = entry_open * max(0.05, 1.0 - tp_dist)
                sl_px = entry_open * (1.0 + sl_dist)

            notional = per_pick_notional.get(aid, max_long_usd)
            if use_f2_weights and (day_k, aid) in f2_frac:
                notional = initial_equity * f2_frac[(day_k, aid)]
            if side == "short":
                notional = min(notional, initial_equity * 0.029)

            c_dir = o1_dir.get((day_k, aid), "neutral") if use_o1_filter else None
            oid += 1
            orders.append(
                TradeOrder(
                    order_id=f"w4_{oid}",
                    asset_id=aid,
                    asset_class=asset_class,
                    direction=side,
                    entry_time=entry_ts,
                    take_profit=float(tp_px),
                    stop_loss=float(sl_px),
                    notional_usd=float(notional),
                    is_easy_to_borrow=True,
                    market_enabled=True,
                    ranker_direction=side,
                    chart_direction=c_dir,
                    slippage_bps=(1.0 + extra_sl_bps) if (not is_cr and extra_sl_bps > 0) else (
                        (5.0 + extra_sl_bps) if (is_cr and extra_sl_bps > 0) else None
                    ),
                    metadata={"rank_score": rscore, "decision_time": rt.isoformat()},
                )
            )
    return orders


def _yearly_breakdown(res: SimulationResult) -> list[dict[str, Any]]:
    eq = res.equity_curve.copy()
    if eq.empty:
        return []
    eq["timestamp"] = pd.to_datetime(eq["timestamp"], utc=True)
    eq = eq.sort_values("timestamp")
    eq["year"] = eq["timestamp"].dt.year
    tr_df = pd.DataFrame(
        [{"exit_time": t.exit_time, "net_pnl": t.net_pnl, "total_cost": t.total_cost} for t in res.trades]
    )
    if not tr_df.empty:
        tr_df["exit_time"] = pd.to_datetime(tr_df["exit_time"], utc=True)
        tr_df["year"] = tr_df["exit_time"].dt.year

    rows: list[dict[str, Any]] = []
    for yr, grp in eq.groupby("year", sort=True):
        vals = grp["equity"].to_numpy(dtype=np.float64)
        if len(vals) < 2:
            continue
        ret = (vals[-1] / vals[0]) - 1.0 if vals[0] > 0 else 0.0
        d_ret = np.diff(vals) / np.where(vals[:-1] > 0, vals[:-1], 1.0)
        std = float(np.std(d_ret, ddof=1)) if len(d_ret) > 1 else 0.0
        sharpe = float((np.mean(d_ret) / std) * math.sqrt(252.0)) if std > 1e-12 else 0.0
        peak = np.maximum.accumulate(vals)
        dd = (peak - vals) / np.where(peak > 0, peak, 1.0)
        mdd = float(np.max(dd)) if len(dd) else 0.0
        yr_tr = tr_df.loc[tr_df["year"] == yr] if not tr_df.empty else pd.DataFrame()
        n_tr = int(len(yr_tr))
        win_rate = float((yr_tr["net_pnl"] > 0).mean()) if n_tr > 0 else 0.0
        costs = float(yr_tr["total_cost"].sum()) if n_tr > 0 else 0.0
        rows.append(
            {
                "year": int(yr),
                "start_equity": round(float(vals[0]), 2),
                "end_equity": round(float(vals[-1]), 2),
                "return_pct": round(ret * 100.0, 2),
                "sharpe": round(sharpe, 3),
                "max_drawdown_pct": round(mdd * 100.0, 2),
                "trades": n_tr,
                "win_rate_pct": round(win_rate * 100.0, 1),
                "total_costs_usd": round(costs, 2),
            }
        )
    return rows


def _spy_benchmark(bars_df: pd.DataFrame, start_date: str = "2022-01-01", end_date: str = "2026-06-27") -> dict[str, Any]:
    spy = bars_df.loc[bars_df["asset_id"] == "SPY"].sort_values("timestamp").copy()
    spy = spy.loc[
        (spy["timestamp"] >= pd.Timestamp(start_date, tz="UTC"))
        & (spy["timestamp"] <= pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(hours=23, minutes=59))
    ]
    c = spy["close"].to_numpy(dtype=np.float64)
    if len(c) < 2:
        return {}
    tot_ret = (c[-1] / c[0]) - 1.0
    d_ret = np.diff(c) / c[:-1]
    sharpe = float((np.mean(d_ret) / np.std(d_ret, ddof=1)) * math.sqrt(252.0))
    peak = np.maximum.accumulate(c)
    mdd = float(np.max((peak - c) / peak))
    spy["year"] = spy["timestamp"].dt.year
    by_yr = {}
    for yr, grp in spy.groupby("year", sort=True):
        yc = grp["close"].to_numpy(dtype=np.float64)
        if len(yc) >= 2:
            by_yr[int(yr)] = round(((yc[-1] / yc[0]) - 1.0) * 100.0, 2)
    return {
        "total_return_pct": round(tot_ret * 100.0, 2),
        "sharpe": round(sharpe, 3),
        "max_drawdown_pct": round(mdd * 100.0, 2),
        "by_year_return_pct": by_yr,
    }


def _summarize_result(res: SimulationResult) -> dict[str, Any]:
    m = res.metrics
    eq = res.equity_curve
    cagr = 0.0
    if not eq.empty and len(eq) >= 2:
        t0 = pd.to_datetime(eq["timestamp"].iloc[0], utc=True)
        t1 = pd.to_datetime(eq["timestamp"].iloc[-1], utc=True)
        yrs = max((t1 - t0).total_seconds() / (365.25 * 86400.0), 1e-6)
        if m.initial_equity > 0 and m.final_equity > 0:
            cagr = (m.final_equity / m.initial_equity) ** (1.0 / yrs) - 1.0
    return {
        "initial_equity": round(m.initial_equity, 2),
        "final_equity": round(m.final_equity, 2),
        "total_return_pct": round(m.total_return * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "sharpe": round(m.sharpe_ratio, 3),
        "sortino": round(m.sortino_ratio, 3),
        "max_drawdown_pct": round(m.max_drawdown * 100.0, 2),
        "total_trades": int(m.n_trades),
        "win_rate_pct": round(m.win_rate * 100.0, 1),
        "profit_factor": round(m.profit_factor, 3) if math.isfinite(m.profit_factor) else None,
        "total_costs_usd": round(m.total_costs, 2),
        "avg_hold_days": round(m.avg_hold_calendar_days, 2),
        "rejected_orders": int(m.n_rejected),
    }


def run_wave4_t1_t4() -> dict[str, Any]:
    t0 = time.perf_counter()
    bars_df = _load_presealed_daily_bars()
    vol_map = _compute_causal_daily_vol(bars_df)
    next_bar_lookup = _build_next_bar_lookup(bars_df)

    n2_df = _load_oof_parquet("oof/N2_oof.parquet")
    f1_df = _load_oof_parquet("oof/F1_oof.parquet")
    f1_base_df = _load_oof_parquet("baselines/F1_baseline_oof.parquet")
    f2_model_df = _load_oof_parquet("oof/F2_oof.parquet")
    o4_df = _load_oof_parquet("oof/O4_oof.parquet")
    o4_base_df = _load_oof_parquet("baselines/O4_baseline_oof.parquet")
    o1_model_df = _load_oof_parquet("oof/O1_oof.parquet")

    sig_main = _prepare_daily_signals(f1_df=f1_df, n2_df=n2_df, o4_df=o4_df, o1_df=o1_model_df, f2_df=f2_model_df)
    sig_f1_base = _prepare_daily_signals(f1_df=f1_base_df, n2_df=n2_df, o4_df=o4_df, o1_df=None, f2_df=None)
    sig_o4_base = _prepare_daily_signals(f1_df=f1_df, n2_df=n2_df, o4_df=o4_base_df, o1_df=None, f2_df=None)

    rules = TradingRules.from_yaml()
    bars_2022 = bars_df.loc[bars_df["timestamp"] >= pd.Timestamp("2022-01-01T00:00:00Z")].reset_index(drop=True)
    spy_bench = _spy_benchmark(bars_2022)

    def _sim(orders: list[TradeOrder], *, equity: float = 1_000.0, cost_mult: float = 1.0) -> SimulationResult:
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
        needed_aids = {o.asset_id for o in orders} | {"SPY"}
        sub_bars = bars_2022.loc[bars_2022["asset_id"].isin(needed_aids)].reset_index(drop=True)
        return PortfolioSimulator(cfg).run(orders, sub_bars)

    # T1: Yearly Walk-Forward Backtest ($1,000 paper mode + $100,000 L/S institutional mode)
    ord_1k = _generate_orders(sig_main, next_bar_lookup, vol_map, initial_equity=1_000.0, top_k=5, bottom_k=0)
    res_1k = _sim(ord_1k, equity=1_000.0)

    ord_100k = _generate_orders(sig_main, next_bar_lookup, vol_map, initial_equity=100_000.0, top_k=5, bottom_k=5)
    res_100k = _sim(ord_100k, equity=100_000.0)

    # T2: Leak Hunt (5-seed shuffled dates + 1d delay + 5d delay at $1,000)
    shuf_summaries = []
    for sd in (42, 101, 202, 303, 404):
        o_sh = _generate_orders(sig_main, next_bar_lookup, vol_map, initial_equity=1_000.0, top_k=5, bottom_k=0, shuffle_seed=sd)
        shuf_summaries.append(_summarize_result(_sim(o_sh, equity=1_000.0)))
    ord_d1 = _generate_orders(sig_main, next_bar_lookup, vol_map, initial_equity=1_000.0, top_k=5, bottom_k=0, delay_bars=1)
    res_d1 = _summarize_result(_sim(ord_d1, equity=1_000.0))
    ord_d5 = _generate_orders(sig_main, next_bar_lookup, vol_map, initial_equity=1_000.0, top_k=5, bottom_k=0, delay_bars=5)
    res_d5 = _summarize_result(_sim(ord_d5, equity=1_000.0))

    # T3: Component / Leave-One-Out Ablation ($1,000)
    ablations = {
        "full_exp034_13keep_8base": _summarize_result(res_1k),
        "ablate_no_n2_always_both": _summarize_result(
            _sim(_generate_orders(sig_main, next_bar_lookup, vol_map, initial_equity=1_000.0, top_k=5, bottom_k=0, use_n2=False), equity=1_000.0)
        ),
        "ablate_f1_momentum_baseline": _summarize_result(
            _sim(_generate_orders(sig_f1_base, next_bar_lookup, vol_map, initial_equity=1_000.0, top_k=5, bottom_k=0), equity=1_000.0)
        ),
        "ablate_o4_fixed_vol_baseline": _summarize_result(
            _sim(_generate_orders(sig_o4_base, next_bar_lookup, vol_map, initial_equity=1_000.0, top_k=5, bottom_k=0, use_o4=False), equity=1_000.0)
        ),
        "swap_f2_sac_model_weights": _summarize_result(
            _sim(_generate_orders(sig_main, next_bar_lookup, vol_map, initial_equity=1_000.0, top_k=5, bottom_k=0, use_f2_weights=True), equity=1_000.0)
        ),
        "swap_o1_kronos_chart_filter": _summarize_result(
            _sim(_generate_orders(sig_main, next_bar_lookup, vol_map, initial_equity=1_000.0, top_k=5, bottom_k=0, use_o1_filter=True), equity=1_000.0)
        ),
    }

    # T4: Stress Tests ($1,000)
    res_2x = _summarize_result(_sim(ord_1k, equity=1_000.0, cost_mult=2.0))
    res_3x = _summarize_result(_sim(ord_1k, equity=1_000.0, cost_mult=3.0))
    miss_runs = [
        _summarize_result(
            _sim(_generate_orders(sig_main, next_bar_lookup, vol_map, initial_equity=1_000.0, top_k=5, bottom_k=0, drop_entry_prob=0.25, drop_seed=sd), equity=1_000.0)
        )
        for sd in (11, 22, 33, 44, 55)
    ]
    res_gap = _summarize_result(
        _sim(_generate_orders(sig_main, next_bar_lookup, vol_map, initial_equity=1_000.0, top_k=5, bottom_k=0, extra_sl_bps=25.0), equity=1_000.0)
    )
    yr_1k = _yearly_breakdown(res_1k)
    yr_100k = _yearly_breakdown(res_100k)
    bear_2022 = next((r for r in yr_1k if r["year"] == 2022), {})

    payload = {
        "report_id": "W4_T1_T4_presealed",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "sealed_start_utc": SEALED_START_UTC,
        "sealed_data_opened": False,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "spy_benchmark_2022_2026h1": spy_bench,
        "T1_walk_forward": {
            "paper_1k": {"summary": _summarize_result(res_1k), "by_year": yr_1k},
            "institutional_100k_ls": {"summary": _summarize_result(res_100k), "by_year": yr_100k},
        },
        "T2_leak_hunt": {
            "baseline_1k": _summarize_result(res_1k),
            "shuffled_5seed_mean_return_pct": round(float(np.mean([r["total_return_pct"] for r in shuf_summaries])), 2),
            "shuffled_5seed_mean_sharpe": round(float(np.mean([r["sharpe"] for r in shuf_summaries])), 3),
            "shuffled_runs": shuf_summaries,
            "delay_1d": res_d1,
            "delay_5d": res_d5,
        },
        "T3_ablations": ablations,
        "T4_stress_tests": {
            "bear_2022_standalone": bear_2022,
            "costs_2x": res_2x,
            "costs_3x": res_3x,
            "missed_25pct_entries_mean_return_pct": round(float(np.mean([r["total_return_pct"] for r in miss_runs])), 2),
            "missed_25pct_entries_mean_sharpe": round(float(np.mean([r["sharpe"] for r in miss_runs])), 3),
            "missed_25pct_entries_worst_mdd_pct": round(float(np.max([r["max_drawdown_pct"] for r in miss_runs])), 2),
            "extra_25bps_slippage": res_gap,
        },
    }

    (REPORTS_DIR / "W4_T1_T4_presealed.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Render concise Markdown report
    lines = [
        "# Wave 4 Pre-Sealed Evaluation (`T1`–`T4`, `< 2026-06-28T00:00:00Z`)",
        "",
        f"- **Sealed Holdout Cutoff:** `{SEALED_START_UTC}` (`0` sealed rows accessed)",
        f"- **SPY Buy-and-Hold (`2022–2026-H1`):** Return `{spy_bench.get('total_return_pct')}%`, Sharpe `{spy_bench.get('sharpe')}`, Max DD `{spy_bench.get('max_drawdown_pct')}%`",
        "",
        "## T1 — Yearly Walk-Forward Backtest After Costs (`$1,000` Paper Mode)",
        "",
        "| Year | Start ($) | End ($) | Return (%) | Sharpe | Max DD (%) | Trades | Win Rate (%) | Costs ($) | SPY (%) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in yr_1k:
        sy = spy_bench.get("by_year_return_pct", {}).get(r["year"], "—")
        lines.append(
            f"| {r['year']} | {r['start_equity']:.2f} | {r['end_equity']:.2f} | {r['return_pct']:+.2f}% | "
            f"{r['sharpe']:.3f} | {r['max_drawdown_pct']:.2f}% | {r['trades']} | {r['win_rate_pct']:.1f}% | "
            f"{r['total_costs_usd']:.2f} | {sy}% |"
        )
    s1k = payload["T1_walk_forward"]["paper_1k"]["summary"]
    s100k = payload["T1_walk_forward"]["institutional_100k_ls"]["summary"]
    lines.extend(
        [
            "",
            f"- **Total (`$1,000` Paper):** `${s1k['initial_equity']:.2f} -> ${s1k['final_equity']:.2f}` (`{s1k['total_return_pct']:+.2f}%`, CAGR `{s1k['cagr_pct']:+.2f}%`, Sharpe `{s1k['sharpe']:.3f}`, Sortino `{s1k['sortino']:.3f}`, Max DD `{s1k['max_drawdown_pct']:.2f}%`, `{s1k['total_trades']}` trades, Win `{s1k['win_rate_pct']:.1f}%`)",
            f"- **Total (`$100,000` L/S Institutional):** `${s100k['initial_equity']:.2f} -> ${s100k['final_equity']:.2f}` (`{s100k['total_return_pct']:+.2f}%`, CAGR `{s100k['cagr_pct']:+.2f}%`, Sharpe `{s100k['sharpe']:.3f}`, Max DD `{s100k['max_drawdown_pct']:.2f}%`, `{s100k['total_trades']}` trades)",
            "",
            "## T2 — Leak Hunt",
            "",
            f"- **Unperturbed (`$1,000`):** Return `{s1k['total_return_pct']:+.2f}%`, Sharpe `{s1k['sharpe']:.3f}`",
            f"- **5-Seed Shuffled Dates:** Mean Return `{payload['T2_leak_hunt']['shuffled_5seed_mean_return_pct']:+.2f}%`, Mean Sharpe `{payload['T2_leak_hunt']['shuffled_5seed_mean_sharpe']:.3f}`",
            f"- **+1 Trading-Day Delay:** Return `{res_d1['total_return_pct']:+.2f}%`, Sharpe `{res_d1['sharpe']:.3f}`",
            f"- **+5 Trading-Day Delay:** Return `{res_d5['total_return_pct']:+.2f}%`, Sharpe `{res_d5['sharpe']:.3f}`",
            "",
            "## T3 — Component Ablations (`$1,000`)",
            "",
            "| Variant | Return (%) | Sharpe | Max DD (%) | Trades | Win Rate (%) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, ab in ablations.items():
        lines.append(
            f"| `{name}` | {ab['total_return_pct']:+.2f}% | {ab['sharpe']:.3f} | "
            f"{ab['max_drawdown_pct']:.2f}% | {ab['total_trades']} | {ab['win_rate_pct']:.1f}% |"
        )
    lines.extend(
        [
            "",
            "## T4 — Stress Tests (`$1,000`)",
            "",
            f"- **2022 Bear Market:** Return `{bear_2022.get('return_pct', 0.0):+.2f}%`, Max DD `{bear_2022.get('max_drawdown_pct', 0.0):.2f}%` (vs SPY `{spy_bench.get('by_year_return_pct', {}).get(2022, '—')}%`)",
            f"- **2x Spreads & Slippage:** Return `{res_2x['total_return_pct']:+.2f}%`, Sharpe `{res_2x['sharpe']:.3f}`, Max DD `{res_2x['max_drawdown_pct']:.2f}%`",
            f"- **3x Spreads & Slippage:** Return `{res_3x['total_return_pct']:+.2f}%`, Sharpe `{res_3x['sharpe']:.3f}`, Max DD `{res_3x['max_drawdown_pct']:.2f}%`",
            f"- **25% Missed Entries (5-seed):** Mean Return `{payload['T4_stress_tests']['missed_25pct_entries_mean_return_pct']:+.2f}%`, Mean Sharpe `{payload['T4_stress_tests']['missed_25pct_entries_mean_sharpe']:.3f}`, Worst MDD `{payload['T4_stress_tests']['missed_25pct_entries_worst_mdd_pct']:.2f}%`",
            f"- **+25 bps Extra Slippage:** Return `{res_gap['total_return_pct']:+.2f}%`, Sharpe `{res_gap['sharpe']:.3f}`, Max DD `{res_gap['max_drawdown_pct']:.2f}%`",
            "",
        ]
    )
    (REPORTS_DIR / "W4_T1_T4_presealed.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"status": "PASS", "elapsed_sec": payload["elapsed_sec"], "paper_1k": s1k, "inst_100k": s100k, "spy": spy_bench}, indent=2))
    return payload


if __name__ == "__main__":
    run_wave4_t1_t4()
