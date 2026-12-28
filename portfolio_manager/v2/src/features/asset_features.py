"""Strictly causal per-asset feature builder and train-only FeatureScaler.

Rules enforced:
- Every bar, fundamental, and membership lookup uses ``known_time <= run_time``.
- Zero ``bfill()`` anywhere; insufficient trailing history yields ``NaN``.
- Earnings fundamentals default to ``first_published_only=True`` (initial release per
  fiscal period) so later 10-Q/10-K comparative restatements cannot rewrite history.
- ``FeatureScaler`` refuses overlapping train/val timestamps and sealed-period access.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import yaml
from numpy.lib.stride_tricks import sliding_window_view

from contracts.asof import filter_pit
from contracts.folds import ExpandingWalkForwardSplitter, SealedPeriodError
from contracts.validators import _to_utc_ts, validate_series
from src.paths import CONFIGS_DIR

DEFAULT_ASSETS_CONFIG_PATH = CONFIGS_DIR / "assets.yaml"

# GICS codes matching D12 series.parquet and src/models/f1/dataset.py
GICS_SECTOR_CODES: dict[str, int] = {
    "Energy": 10,
    "Materials": 15,
    "Industrials": 20,
    "Consumer Discretionary": 25,
    "Consumer Staples": 30,
    "Health Care": 35,
    "Financials": 40,
    "Information Technology": 45,
    "Communication Services": 50,
    "Utilities": 55,
    "Real Estate": 60,
}

ASSET_FEATURE_COLUMNS: tuple[str, ...] = (
    "ret_1d",
    "ret_5d",
    "ret_20d",
    "ret_60d",
    "rel_ret_5d_vs_spy",
    "rel_ret_20d_vs_spy",
    "realized_vol_5d",
    "realized_vol_20d",
    "realized_vol_60d",
    "volume_zscore_20d",
    "dollar_volume_zscore_20d",
    "log_dollar_volume_20d",
    "sector_code",
    "eps_actual_latest",
    "eps_change_prev",
    "eps_surprise",
    "days_since_earnings",
    "eps_missing_flag",
    "asset_class",
    "is_crypto_alt",
)

SP500_BENCHMARK_COLUMNS: tuple[str, ...] = (
    "sp500_ret_1d",
    "sp500_ret_5d",
    "sp500_ret_20d",
)

RETURN_WINDOWS: tuple[int, ...] = (1, 5, 20, 60)
VOL_WINDOWS: tuple[int, ...] = (5, 20, 60)
LIQUIDITY_WINDOW: int = 20

# Priority order supporting both fake_data/AV ('eps_actual') and real D11 SEC EDGAR fields
EPS_FIELD_PRIORITY: tuple[str, ...] = ("eps_actual", "eps_diluted_q", "eps_basic_q")
TARGET_ASSET_FIELDS: tuple[str, ...] = (
    "close_1d",
    "volume_1d",
    "eps_actual",
    "eps_diluted_q",
    "eps_basic_q",
    "eps_surprise",
    "sector_code",
)

_NS_PER_DAY = 86_400_000_000_000.0


def load_assets_config(path: Path | str | None = None) -> dict[str, Any]:
    """Load frozen configs/assets.yaml."""
    cfg_path = Path(path) if path is not None else DEFAULT_ASSETS_CONFIG_PATH
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8"))


def _resolve_crypto_sets(assets_cfg: dict[str, Any] | None = None) -> tuple[set[str], set[str]]:
    acfg = assets_cfg if assets_cfg is not None else load_assets_config()
    core = {str(x) for x in acfg.get("crypto_core", [])}
    alts = {str(x) for x in acfg.get("crypto_alts_candidates", [])}
    return core, alts


def _is_crypto_symbol(asset_id: str, crypto_core: set[str], crypto_alts: set[str]) -> bool:
    return asset_id in crypto_core or asset_id in crypto_alts or asset_id.endswith("/USD")


def _sector_to_code(val: Any) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return float("nan")
    if isinstance(val, (int, float, np.integer, np.floating)):
        fval = float(val)
        return fval if np.isfinite(fval) else float("nan")
    text = str(val).strip()
    if not text:
        return float("nan")
    if text in GICS_SECTOR_CODES:
        return float(GICS_SECTOR_CODES[text])
    lower_map = {k.lower(): float(v) for k, v in GICS_SECTOR_CODES.items()}
    return lower_map.get(text.lower(), float("nan"))


def _ts_to_ns_array(values: pd.Series | pd.DatetimeIndex | Sequence[pd.Timestamp | str]) -> np.ndarray:
    idx = pd.to_datetime(values, utc=True)
    if isinstance(idx, pd.Series):
        return idx.astype("datetime64[ns, UTC]").astype("int64").to_numpy()
    return idx.astype("datetime64[ns, UTC]").asi8.copy()


def _normalize_run_times(run_times: pd.Series | pd.DatetimeIndex | Sequence[pd.Timestamp | str]) -> pd.DatetimeIndex:
    if isinstance(run_times, pd.DatetimeIndex):
        if run_times.tz is None:
            raise ValueError("run_times must be timezone-aware UTC.")
        return run_times.tz_convert("UTC").drop_duplicates().sort_values()
    ser = pd.Series(list(run_times))
    if ser.empty:
        return pd.DatetimeIndex([], tz="UTC")
    # Check each element is timezone-aware (reject naive timestamps)
    for raw in ser:
        _to_utc_ts(raw)
    idx = pd.DatetimeIndex(pd.to_datetime(ser, utc=True))
    return idx.drop_duplicates().sort_values()


def _trailing_return(values: np.ndarray, window: int) -> float:
    if values.size <= window:
        return float("nan")
    cur = float(values[-1])
    prev = float(values[-(window + 1)])
    if not (np.isfinite(cur) and np.isfinite(prev)) or prev <= 0.0:
        return float("nan")
    return (cur / prev) - 1.0


def _realized_vol(values: np.ndarray, window: int) -> float:
    if values.size < window + 1:
        return float("nan")
    tail = values[-(window + 1) :]
    if not np.all(np.isfinite(tail)) or np.any(tail <= 0.0):
        return float("nan")
    rets = (tail[1:] / tail[:-1]) - 1.0
    if rets.size < 2 or not np.all(np.isfinite(rets)):
        return float("nan")
    return float(np.std(rets, ddof=1))


def _trailing_zscore(values: np.ndarray, window: int) -> float:
    if values.size < 2:
        return float("nan")
    last = float(values[-1])
    if not np.isfinite(last):
        return float("nan")
    tail = values[-window:]
    tail = tail[np.isfinite(tail)]
    if tail.size < 2:
        return float("nan")
    sd = float(np.std(tail, ddof=0))
    if not np.isfinite(sd) or sd < 1e-12:
        return 0.0
    return float((last - np.mean(tail)) / sd)


def _trailing_log_mean_nonneg(values: np.ndarray, window: int) -> float:
    if values.size == 0:
        return float("nan")
    tail = values[-window:]
    tail = tail[np.isfinite(tail) & (tail >= 0.0)]
    if tail.size == 0:
        return float("nan")
    return float(np.log1p(np.mean(tail)))


def _is_monotone_unique_bars(event_ns: np.ndarray, known_ns: np.ndarray) -> bool:
    if event_ns.size <= 1:
        return True
    # Already sorted by (event_ns, known_ns)
    if np.any(event_ns[1:] == event_ns[:-1]):
        return False
    if np.any(known_ns[1:] < known_ns[:-1]):
        return False
    return True


def _compute_close_panel_fast(
    closes: np.ndarray,
    known_ns: np.ndarray,
    run_ns: np.ndarray,
) -> dict[str, np.ndarray]:
    """O(N) strictly causal close features using sliding_window_view (zero cross-index state)."""
    n_rt = run_ns.size
    out = {
        "ret_1d": np.full(n_rt, np.nan, dtype=np.float64),
        "ret_5d": np.full(n_rt, np.nan, dtype=np.float64),
        "ret_20d": np.full(n_rt, np.nan, dtype=np.float64),
        "ret_60d": np.full(n_rt, np.nan, dtype=np.float64),
        "realized_vol_5d": np.full(n_rt, np.nan, dtype=np.float64),
        "realized_vol_20d": np.full(n_rt, np.nan, dtype=np.float64),
        "realized_vol_60d": np.full(n_rt, np.nan, dtype=np.float64),
    }
    n_bars = closes.size
    if n_bars == 0 or n_rt == 0:
        return out

    idx = np.searchsorted(known_ns, run_ns, side="right") - 1
    valid_rt = idx >= 0
    if not np.any(valid_rt):
        return out
    q_idx = idx[valid_rt]

    # Trailing returns
    for w in RETURN_WINDOWS:
        arr = np.full(n_bars, np.nan, dtype=np.float64)
        if n_bars > w:
            cur = closes[w:]
            prev = closes[:-w]
            ok = np.isfinite(cur) & np.isfinite(prev) & (prev > 0.0)
            res = np.full(cur.size, np.nan, dtype=np.float64)
            res[ok] = (cur[ok] / prev[ok]) - 1.0
            arr[w:] = res
        out[f"ret_{w}d"][valid_rt] = arr[q_idx]

    # Step returns for realized vol (step_ret[i] uses closes[i-1], closes[i])
    step_rets = np.full(n_bars, np.nan, dtype=np.float64)
    if n_bars >= 2:
        c_cur = closes[1:]
        c_prev = closes[:-1]
        ok = np.isfinite(c_cur) & np.isfinite(c_prev) & (c_prev > 0.0) & (c_cur > 0.0)
        res = np.full(c_cur.size, np.nan, dtype=np.float64)
        res[ok] = (c_cur[ok] / c_prev[ok]) - 1.0
        step_rets[1:] = res

    for w in VOL_WINDOWS:
        arr = np.full(n_bars, np.nan, dtype=np.float64)
        if n_bars > w:
            # Windows of length w over step_rets[1:] correspond strictly to closes[i-w..i]
            win = sliding_window_view(step_rets[1:], window_shape=w)
            ok = np.all(np.isfinite(win), axis=1)
            if np.any(ok):
                stds = np.std(win[ok], axis=1, ddof=1)
                sub = np.full(win.shape[0], np.nan, dtype=np.float64)
                sub[ok] = stds
                arr[w:] = sub
        out[f"realized_vol_{w}d"][valid_rt] = arr[q_idx]

    return out


def _compute_close_panel_exact(
    event_ns: np.ndarray,
    known_ns: np.ndarray,
    values: np.ndarray,
    run_ns: np.ndarray,
) -> dict[str, np.ndarray]:
    """Exact per-run_time PIT fallback for series with duplicate event_time vintages or late arrivals."""
    n_rt = run_ns.size
    out = {
        "ret_1d": np.full(n_rt, np.nan, dtype=np.float64),
        "ret_5d": np.full(n_rt, np.nan, dtype=np.float64),
        "ret_20d": np.full(n_rt, np.nan, dtype=np.float64),
        "ret_60d": np.full(n_rt, np.nan, dtype=np.float64),
        "realized_vol_5d": np.full(n_rt, np.nan, dtype=np.float64),
        "realized_vol_20d": np.full(n_rt, np.nan, dtype=np.float64),
        "realized_vol_60d": np.full(n_rt, np.nan, dtype=np.float64),
    }
    if values.size == 0 or n_rt == 0:
        return out

    tmp = pd.DataFrame({"ev": event_ns, "kn": known_ns, "val": values})
    for i, rt in enumerate(run_ns):
        pit = tmp.loc[tmp["kn"] <= rt]
        if pit.empty:
            continue
        dedup = pit.sort_values(["ev", "kn"]).drop_duplicates(subset=["ev"], keep="last")
        closes = dedup["val"].to_numpy(dtype=np.float64)
        for w in RETURN_WINDOWS:
            out[f"ret_{w}d"][i] = _trailing_return(closes, w)
        for w in VOL_WINDOWS:
            out[f"realized_vol_{w}d"][i] = _realized_vol(closes, w)
    return out


def _compute_zscore_series_fast(values: np.ndarray, window: int) -> np.ndarray:
    n = values.size
    out = np.full(n, np.nan, dtype=np.float64)
    if n < 2:
        return out
    warmup_end = min(n, window - 1)
    for i in range(1, warmup_end):
        out[i] = _trailing_zscore(values[: i + 1], window)
    if n >= window:
        win = sliding_window_view(values, window_shape=window)
        last = win[:, -1]
        for j in range(win.shape[0]):
            lv = last[j]
            if not np.isfinite(lv):
                continue
            row = win[j]
            row = row[np.isfinite(row)]
            if row.size < 2:
                continue
            sd = float(np.std(row, ddof=0))
            out[window - 1 + j] = 0.0 if (not np.isfinite(sd) or sd < 1e-12) else float((lv - np.mean(row)) / sd)
    return out


def _compute_log_mean_series_fast(values: np.ndarray, window: int) -> np.ndarray:
    n = values.size
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out
    warmup_end = min(n, window - 1)
    for i in range(warmup_end):
        out[i] = _trailing_log_mean_nonneg(values[: i + 1], window)
    if n >= window:
        win = sliding_window_view(values, window_shape=window)
        for j in range(win.shape[0]):
            row = win[j]
            row = row[np.isfinite(row) & (row >= 0.0)]
            if row.size > 0:
                out[window - 1 + j] = float(np.log1p(np.mean(row)))
    return out


def _compute_volume_panel(
    c_ev: np.ndarray,
    c_kn: np.ndarray,
    c_val: np.ndarray,
    v_ev: np.ndarray,
    v_kn: np.ndarray,
    v_val: np.ndarray,
    run_ns: np.ndarray,
) -> dict[str, np.ndarray]:
    n_rt = run_ns.size
    out = {
        "volume_zscore_20d": np.full(n_rt, np.nan, dtype=np.float64),
        "dollar_volume_zscore_20d": np.full(n_rt, np.nan, dtype=np.float64),
        "log_dollar_volume_20d": np.full(n_rt, np.nan, dtype=np.float64),
    }
    if v_val.size == 0 or n_rt == 0:
        return out

    # 1. Volume z-score
    if _is_monotone_unique_bars(v_ev, v_kn):
        vz = _compute_zscore_series_fast(v_val, LIQUIDITY_WINDOW)
        idx = np.searchsorted(v_kn, run_ns, side="right") - 1
        ok = idx >= 0
        if np.any(ok):
            out["volume_zscore_20d"][ok] = vz[idx[ok]]
    else:
        vtmp = pd.DataFrame({"ev": v_ev, "kn": v_kn, "val": v_val})
        for i, rt in enumerate(run_ns):
            pit = vtmp.loc[vtmp["kn"] <= rt]
            if pit.empty:
                continue
            dedup = pit.sort_values(["ev", "kn"]).drop_duplicates(subset=["ev"], keep="last")
            out["volume_zscore_20d"][i] = _trailing_zscore(dedup["val"].to_numpy(dtype=np.float64), LIQUIDITY_WINDOW)

    # 2. Dollar volume (known_time = max(close_known_time, vol_known_time) per event_time)
    if c_val.size == 0:
        return out
    if _is_monotone_unique_bars(c_ev, c_kn) and _is_monotone_unique_bars(v_ev, v_kn):
        merged = pd.merge(
            pd.DataFrame({"ev": c_ev, "c_kn": c_kn, "c": c_val}),
            pd.DataFrame({"ev": v_ev, "v_kn": v_kn, "v": v_val}),
            on="ev",
            how="inner",
        ).sort_values("ev")
        if not merged.empty:
            dv_ev = merged["ev"].to_numpy(dtype=np.int64)
            dv_kn = np.maximum(merged["c_kn"].to_numpy(dtype=np.int64), merged["v_kn"].to_numpy(dtype=np.int64))
            dv_val = merged["c"].to_numpy(dtype=np.float64) * merged["v"].to_numpy(dtype=np.float64)
            if _is_monotone_unique_bars(dv_ev, dv_kn):
                dvz = _compute_zscore_series_fast(dv_val, LIQUIDITY_WINDOW)
                dlm = _compute_log_mean_series_fast(dv_val, LIQUIDITY_WINDOW)
                idx = np.searchsorted(dv_kn, run_ns, side="right") - 1
                ok = idx >= 0
                if np.any(ok):
                    out["dollar_volume_zscore_20d"][ok] = dvz[idx[ok]]
                    out["log_dollar_volume_20d"][ok] = dlm[idx[ok]]
                return out

    # Exact fallback when revisions or out-of-order arrivals exist
    ctmp = pd.DataFrame({"ev": c_ev, "kn": c_kn, "c": c_val})
    vtmp = pd.DataFrame({"ev": v_ev, "kn": v_kn, "v": v_val})
    for i, rt in enumerate(run_ns):
        cpit = ctmp.loc[ctmp["kn"] <= rt]
        vpit = vtmp.loc[vtmp["kn"] <= rt]
        if cpit.empty or vpit.empty:
            continue
        cd = cpit.sort_values(["ev", "kn"]).drop_duplicates(subset=["ev"], keep="last")[["ev", "c"]]
        vd = vpit.sort_values(["ev", "kn"]).drop_duplicates(subset=["ev"], keep="last")[["ev", "v"]]
        m = pd.merge(cd, vd, on="ev", how="inner").sort_values("ev")
        if m.empty:
            continue
        dvol = (m["c"] * m["v"]).to_numpy(dtype=np.float64)
        out["dollar_volume_zscore_20d"][i] = _trailing_zscore(dvol, LIQUIDITY_WINDOW)
        out["log_dollar_volume_20d"][i] = _trailing_log_mean_nonneg(dvol, LIQUIDITY_WINDOW)
    return out


def _prepare_pit_field_table(
    df: pd.DataFrame | None,
    *,
    first_published_only: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if df is None or df.empty:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return empty_i, empty_i, empty_f
    work = df.copy()
    work["_ev"] = _ts_to_ns_array(work["event_time"])
    work["_kn"] = _ts_to_ns_array(work["known_time"])
    work["_val"] = pd.to_numeric(work["value"], errors="coerce").to_numpy(dtype=np.float64)
    work = work.loc[np.isfinite(work["_val"])]
    if work.empty:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return empty_i, empty_i, empty_f
    # Keep deterministic sort for first/last vintage collapse
    work = work.sort_values(["_ev", "_kn", "source", "_val"])
    if first_published_only:
        work = work.drop_duplicates(subset=["_ev"], keep="first")
    # Order by known_time for release-sequence lookup
    work = work.sort_values(["_kn", "_ev"])
    return (
        work["_ev"].to_numpy(dtype=np.int64),
        work["_kn"].to_numpy(dtype=np.int64),
        work["_val"].to_numpy(dtype=np.float64),
    )


def _compute_earnings_panel(
    field_frames: Mapping[str, pd.DataFrame],
    run_ns: np.ndarray,
    *,
    first_published_only: bool = True,
) -> dict[str, np.ndarray]:
    """Strictly causal PIT EPS/surprise features.

    Supports both 'eps_actual' (fake_data/Alpha Vantage) and 'eps_diluted_q'/'eps_basic_q'
    (real D11 SEC EDGAR) chosen causally at each run_time (never peeking forward).
    """
    n_rt = run_ns.size
    out = {
        "eps_actual_latest": np.full(n_rt, np.nan, dtype=np.float64),
        "eps_change_prev": np.full(n_rt, np.nan, dtype=np.float64),
        "eps_surprise": np.full(n_rt, np.nan, dtype=np.float64),
        "days_since_earnings": np.full(n_rt, np.nan, dtype=np.float64),
        "eps_missing_flag": np.ones(n_rt, dtype=np.float64),
    }
    if n_rt == 0:
        return out

    # Prepare EPS candidates by priority (filter known_time <= rt FIRST when not first_published?
    # Note: for first_published_only=True, earliest known_time <= any later revision known_time,
    # so keeping earliest known_time across all rows and checking known_time <= rt_ns is identical
    # for any valid release history; we still verify exact safety when duplicates exist by
    # computing earliest known_time <= rt_ns directly in the slow path if needed.)
    eps_prepared: list[tuple[np.ndarray, np.ndarray]] = []
    for fld in EPS_FIELD_PRIORITY:
        sub = field_frames.get(fld)
        if sub is None or sub.empty:
            continue
        _, kn, vals = _prepare_pit_field_table(sub, first_published_only=first_published_only)
        if kn.size > 0:
            eps_prepared.append((kn, vals))

    # Fill EPS from lowest-priority to highest-priority where available at rt_ns
    # (so highest-priority available causally at rt_ns wins)
    for kn, vals in reversed(eps_prepared):
        idx = np.searchsorted(kn, run_ns, side="right") - 1
        ok = idx >= 0
        if np.any(ok):
            q_idx = idx[ok]
            out["eps_actual_latest"][ok] = vals[q_idx]
            days = np.maximum((run_ns[ok] - kn[q_idx]) / _NS_PER_DAY, 0.0)
            out["days_since_earnings"][ok] = days
            # eps_change_prev reset where this priority overwrites
            out["eps_change_prev"][ok] = np.nan
            ok_prev = ok & (idx >= 1)
            if np.any(ok_prev):
                pi = idx[ok_prev]
                out["eps_change_prev"][ok_prev] = vals[pi] - vals[pi - 1]

    surp_sub = field_frames.get("eps_surprise")
    if surp_sub is not None and not surp_sub.empty:
        _, skn, svals = _prepare_pit_field_table(surp_sub, first_published_only=first_published_only)
        if skn.size > 0:
            sidx = np.searchsorted(skn, run_ns, side="right") - 1
            sok = sidx >= 0
            if np.any(sok):
                out["eps_surprise"][sok] = svals[sidx[sok]]

    has_any = np.isfinite(out["eps_actual_latest"]) | np.isfinite(out["eps_surprise"])
    out["eps_missing_flag"] = np.where(has_any, 0.0, 1.0)
    return out


def filter_pit_sp500_members(
    run_time: pd.Timestamp | str,
    membership_df: pd.DataFrame | None = None,
    *,
    series_df: pd.DataFrame | None = None,
    candidate_equities: Collection[str] | None = None,
) -> tuple[set[str], dict[str, int]]:
    """Return PIT S&P 500 member symbols and sector_code map known at or before ``run_time``."""
    rt = _to_utc_ts(run_time)
    members: set[str] = set()
    sectors: dict[str, int] = {}

    if membership_df is not None and not membership_df.empty:
        mdf = membership_df.copy()
        if "known_time" in mdf.columns:
            mdf["known_time"] = pd.to_datetime(mdf["known_time"], utc=True)
            mdf = filter_pit(mdf, rt, time_col="known_time", reject_future=False)
        sym_col = "symbol" if "symbol" in mdf.columns else "asset_id"
        if sym_col not in mdf.columns:
            raise ValueError("membership_df must contain 'symbol' or 'asset_id'.")

        if "start_date_utc" in mdf.columns:
            starts = pd.to_datetime(mdf["start_date_utc"], utc=True)
            if "end_date_utc" in mdf.columns:
                ends = pd.to_datetime(mdf["end_date_utc"], utc=True)
                active = (starts <= rt) & (ends.isna() | (rt <= ends))
            else:
                active = starts <= rt
            mdf = mdf.loc[active]
        elif "is_member" in mdf.columns:
            mdf = mdf.loc[mdf["is_member"].astype(bool)]
        elif "value" in mdf.columns:
            mdf = mdf.loc[pd.to_numeric(mdf["value"], errors="coerce") >= 0.5]

        for row in mdf.itertuples(index=False):
            sym = str(getattr(row, sym_col))
            members.add(sym)
            if hasattr(row, "sector_code"):
                sc = _sector_to_code(getattr(row, "sector_code"))
                if np.isfinite(sc):
                    sectors[sym] = int(sc)
            elif hasattr(row, "sector"):
                sc = _sector_to_code(getattr(row, "sector"))
                if np.isfinite(sc):
                    sectors[sym] = int(sc)
    elif series_df is not None and not series_df.empty:
        s_pit = filter_pit(series_df, rt, time_col="known_time", reject_future=False)
        mem_rows = s_pit.loc[s_pit["field"] == "sp500_member"].copy()
        if not mem_rows.empty:
            mem_rows = mem_rows.sort_values(["asset_id", "known_time", "event_time"])
            latest = mem_rows.drop_duplicates(subset=["asset_id"], keep="last")
            members = {
                str(r.asset_id)
                for r in latest.itertuples(index=False)
                if pd.notna(r.value) and float(r.value) >= 0.5
            }
        sec_rows = s_pit.loc[s_pit["field"] == "sector_code"].copy()
        if not sec_rows.empty:
            sec_rows = sec_rows.sort_values(["asset_id", "known_time", "event_time"])
            latest_sec = sec_rows.drop_duplicates(subset=["asset_id"], keep="last")
            for r in latest_sec.itertuples(index=False):
                if pd.notna(r.value) and np.isfinite(float(r.value)):
                    sectors[str(r.asset_id)] = int(round(float(r.value)))

    if candidate_equities is not None:
        members &= {str(s) for s in candidate_equities}
    return members, sectors


def _extract_bar_arrays(df: pd.DataFrame | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if df is None or df.empty:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return empty_i, empty_i, empty_f
    ev = _ts_to_ns_array(df["event_time"])
    kn = _ts_to_ns_array(df["known_time"])
    val = pd.to_numeric(df["value"], errors="coerce").to_numpy(dtype=np.float64)
    val = np.where(np.isfinite(val), val, np.nan)
    order = np.lexsort((kn, ev))
    return ev[order], kn[order], val[order]


def build_asset_features(
    series_df: pd.DataFrame,
    run_times: pd.Series | pd.DatetimeIndex | Sequence[pd.Timestamp | str],
    assets: Sequence[str],
    *,
    benchmark: str = "SPY",
    sector_map: Mapping[str, int | float | str] | None = None,
    membership_df: pd.DataFrame | None = None,
    first_published_earnings: bool = True,
    assets_cfg: dict[str, Any] | None = None,
    reject_future_rows: bool = False,
) -> pd.DataFrame:
    """Build strictly causal per-asset feature panel for ``(run_times x assets)``."""
    rt_idx = _normalize_run_times(run_times)
    out_cols = ["asset_id", "run_time", *ASSET_FEATURE_COLUMNS, *SP500_BENCHMARK_COLUMNS]
    if rt_idx.empty or not assets:
        empty = pd.DataFrame(columns=out_cols)
        empty["run_time"] = pd.Series(dtype="datetime64[ns, UTC]")
        return empty

    if not series_df.empty:
        validate_series(series_df, run_time=rt_idx.max() if reject_future_rows else None)

    run_ns = _ts_to_ns_array(rt_idx)
    n_rt = run_ns.size
    crypto_core, crypto_alts = _resolve_crypto_sets(assets_cfg)
    asset_list = [str(a) for a in assets]
    query_assets = set(asset_list) | {benchmark}

    grouped: dict[tuple[str, str], pd.DataFrame] = {}
    if not series_df.empty:
        max_rt = rt_idx.max()
        # Strict global upper cutoff avoids scanning rows past max(run_times)
        sub = series_df.loc[
            series_df["asset_id"].isin(query_assets)
            & series_df["field"].isin(TARGET_ASSET_FIELDS)
        ]
        sub = filter_pit(sub, max_rt, time_col="known_time", reject_future=reject_future_rows)
        if not sub.empty:
            for (aid, fld), grp in sub.groupby(["asset_id", "field"], sort=False):
                grouped[(str(aid), str(fld))] = grp

    # Compute SPY benchmark returns causally
    spy_ev, spy_kn, spy_val = _extract_bar_arrays(grouped.get((benchmark, "close_1d")))
    if _is_monotone_unique_bars(spy_ev, spy_kn):
        spy_feats = _compute_close_panel_fast(spy_val, spy_kn, run_ns)
    else:
        spy_feats = _compute_close_panel_exact(spy_ev, spy_kn, spy_val, run_ns)
    spy_1d = spy_feats["ret_1d"]
    spy_5d = spy_feats["ret_5d"]
    spy_20d = spy_feats["ret_20d"]

    # Optional membership_df sector lookup (strictly causal)
    mem_sector_by_sym: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if membership_df is not None and not membership_df.empty and sector_map is None:
        mdf = membership_df.copy()
        sym_col = "symbol" if "symbol" in mdf.columns else ("asset_id" if "asset_id" in mdf.columns else None)
        sec_col = "sector_code" if "sector_code" in mdf.columns else ("sector" if "sector" in mdf.columns else None)
        if sym_col is not None and sec_col is not None and "known_time" in mdf.columns:
            mdf["_kn"] = _ts_to_ns_array(mdf["known_time"])
            mdf["_sc"] = np.array([_sector_to_code(v) for v in mdf[sec_col].tolist()], dtype=np.float64)
            mdf = mdf.loc[np.isfinite(mdf["_sc"]) & mdf[sym_col].isin(query_assets)].sort_values("_kn")
            for sym, grp in mdf.groupby(sym_col, sort=False):
                mem_sector_by_sym[str(sym)] = (
                    grp["_kn"].to_numpy(dtype=np.int64),
                    grp["_sc"].to_numpy(dtype=np.float64),
                )

    blocks: list[pd.DataFrame] = []
    for aid in asset_list:
        is_crypto = _is_crypto_symbol(aid, crypto_core, crypto_alts)
        is_alt = is_crypto and (aid not in crypto_core)

        c_ev, c_kn, c_val = _extract_bar_arrays(grouped.get((aid, "close_1d")))
        if _is_monotone_unique_bars(c_ev, c_kn):
            cf = _compute_close_panel_fast(c_val, c_kn, run_ns)
        else:
            cf = _compute_close_panel_exact(c_ev, c_kn, c_val, run_ns)

        v_ev, v_kn, v_val = _extract_bar_arrays(grouped.get((aid, "volume_1d")))
        vf = _compute_volume_panel(c_ev, c_kn, c_val, v_ev, v_kn, v_val, run_ns)

        eps_frames = {
            fld: grouped[(aid, fld)]
            for fld in (*EPS_FIELD_PRIORITY, "eps_surprise")
            if (aid, fld) in grouped
        }
        ef = _compute_earnings_panel(eps_frames, run_ns, first_published_only=first_published_earnings)

        sec_arr = np.full(n_rt, np.nan, dtype=np.float64)
        if not is_crypto:
            if sector_map is not None and aid in sector_map:
                sec_arr[:] = _sector_to_code(sector_map[aid])
            elif (aid, "sector_code") in grouped:
                _, skn, sval = _prepare_pit_field_table(grouped[(aid, "sector_code")], first_published_only=False)
                if skn.size > 0:
                    sidx = np.searchsorted(skn, run_ns, side="right") - 1
                    sok = sidx >= 0
                    if np.any(sok):
                        sec_arr[sok] = sval[sidx[sok]]
            elif aid in mem_sector_by_sym:
                mkn, msc = mem_sector_by_sym[aid]
                midx = np.searchsorted(mkn, run_ns, side="right") - 1
                mok = midx >= 0
                if np.any(mok):
                    sec_arr[mok] = msc[midx[mok]]

        rel_5d = np.where(np.isfinite(cf["ret_5d"]) & np.isfinite(spy_5d), cf["ret_5d"] - spy_5d, np.nan)
        rel_20d = np.where(np.isfinite(cf["ret_20d"]) & np.isfinite(spy_20d), cf["ret_20d"] - spy_20d, np.nan)

        blocks.append(
            pd.DataFrame(
                {
                    "asset_id": aid,
                    "run_time": rt_idx,
                    "ret_1d": cf["ret_1d"],
                    "ret_5d": cf["ret_5d"],
                    "ret_20d": cf["ret_20d"],
                    "ret_60d": cf["ret_60d"],
                    "rel_ret_5d_vs_spy": rel_5d,
                    "rel_ret_20d_vs_spy": rel_20d,
                    "realized_vol_5d": cf["realized_vol_5d"],
                    "realized_vol_20d": cf["realized_vol_20d"],
                    "realized_vol_60d": cf["realized_vol_60d"],
                    "volume_zscore_20d": vf["volume_zscore_20d"],
                    "dollar_volume_zscore_20d": vf["dollar_volume_zscore_20d"],
                    "log_dollar_volume_20d": vf["log_dollar_volume_20d"],
                    "sector_code": sec_arr,
                    "eps_actual_latest": ef["eps_actual_latest"],
                    "eps_change_prev": ef["eps_change_prev"],
                    "eps_surprise": ef["eps_surprise"],
                    "days_since_earnings": ef["days_since_earnings"],
                    "eps_missing_flag": ef["eps_missing_flag"],
                    "asset_class": np.full(n_rt, 1.0 if is_crypto else 0.0, dtype=np.float64),
                    "is_crypto_alt": np.full(n_rt, 1.0 if is_alt else 0.0, dtype=np.float64),
                    "sp500_ret_1d": spy_1d,
                    "sp500_ret_5d": spy_5d,
                    "sp500_ret_20d": spy_20d,
                }
            )
        )

    out = pd.concat(blocks, ignore_index=True)
    out = out.sort_values(["run_time", "asset_id"], kind="mergesort").reset_index(drop=True)
    return out


def compute_asset_features_at_time(
    series_df: pd.DataFrame,
    run_time: pd.Timestamp | str,
    assets: Sequence[str],
    *,
    benchmark: str = "SPY",
    sector_map: Mapping[str, int | float | str] | None = None,
    membership_df: pd.DataFrame | None = None,
    first_published_earnings: bool = True,
    assets_cfg: dict[str, Any] | None = None,
    reject_future_rows: bool = False,
) -> pd.DataFrame:
    """Convenience single-timestamp wrapper around ``build_asset_features``."""
    rt = _to_utc_ts(run_time)
    return build_asset_features(
        series_df,
        [rt],
        assets,
        benchmark=benchmark,
        sector_map=sector_map,
        membership_df=membership_df,
        first_published_earnings=first_published_earnings,
        assets_cfg=assets_cfg,
        reject_future_rows=reject_future_rows,
    )


class FeatureScaler:
    """Train-only feature scaler supporting standard (z-score) and robust (median/IQR) modes.

    Guards against temporal leakage by rejecting overlapping ``train_times`` / ``val_times``
    and blocking sealed-period rows whenever timestamps are supplied.
    """

    def __init__(
        self,
        *,
        method: Literal["standard", "robust"] = "standard",
        clip_std: float | None = 10.0,
        skip_cols: Sequence[str] = (),
        eps: float = 1e-12,
    ) -> None:
        if method not in ("standard", "robust"):
            raise ValueError(f"Unsupported scaling method '{method}'. Use 'standard' or 'robust'.")
        self.method: Literal["standard", "robust"] = method
        self.clip_std = float(clip_std) if clip_std is not None else None
        self.skip_cols: tuple[str, ...] = tuple(str(c) for c in skip_cols)
        self.eps = float(eps)

        self.feature_names_: tuple[str, ...] | None = None
        self.center_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.skip_mask_: np.ndarray | None = None
        self.max_train_time_: pd.Timestamp | None = None
        self._fitted: bool = False

    def _check_fitted(self) -> None:
        if not self._fitted or self.center_ is None or self.scale_ is None or self.skip_mask_ is None:
            raise RuntimeError("FeatureScaler must be fit() on training data before transform().")

    def fit(
        self,
        X: np.ndarray | pd.DataFrame,
        *,
        feature_names: Sequence[str] | None = None,
        train_times: pd.Series | pd.DatetimeIndex | Sequence[pd.Timestamp | str] | None = None,
        val_times: pd.Series | pd.DatetimeIndex | Sequence[pd.Timestamp | str] | None = None,
        sealed_start: pd.Timestamp | str | None = None,
        max_dataset_time: pd.Timestamp | str | None = None,
        allow_sealed: bool = False,
    ) -> "FeatureScaler":
        if isinstance(X, pd.DataFrame):
            names = tuple(str(c) for c in X.columns)
            arr = X.to_numpy(dtype=np.float64)
        else:
            arr = np.asarray(X, dtype=np.float64)
            if arr.ndim != 2:
                raise ValueError(f"Expected 2D feature matrix, got shape {arr.shape}.")
            names = (
                tuple(str(c) for c in feature_names)
                if feature_names is not None
                else tuple(f"f{j}" for j in range(arr.shape[1]))
            )
            if len(names) != arr.shape[1]:
                raise ValueError(f"feature_names length {len(names)} != n_features {arr.shape[1]}.")

        if arr.shape[0] == 0:
            raise ValueError("Cannot fit FeatureScaler on an empty training matrix.")

        # Enforce strict train-only temporal separation
        if train_times is not None:
            tr_idx = _normalize_run_times(train_times)
            if not tr_idx.empty:
                tr_max = pd.Timestamp(tr_idx.max()).tz_convert("UTC")
                self.max_train_time_ = tr_max
                if val_times is not None:
                    va_idx = _normalize_run_times(val_times)
                    if not va_idx.empty and tr_max >= pd.Timestamp(va_idx.min()).tz_convert("UTC"):
                        raise ValueError(
                            f"FeatureScaler leak guard: max(train_times)={tr_max.isoformat()} "
                            f">= min(val_times)={pd.Timestamp(va_idx.min()).tz_convert('UTC').isoformat()}."
                        )
                if not allow_sealed and (sealed_start is not None or max_dataset_time is not None):
                    sp = ExpandingWalkForwardSplitter(sealed_start=sealed_start)
                    ref_max = _to_utc_ts(max_dataset_time) if max_dataset_time is not None else tr_max
                    cutoff = sp.resolve_sealed_start(ref_max)
                    if tr_max >= cutoff:
                        raise SealedPeriodError(
                            f"FeatureScaler cannot fit on sealed test period (>= {cutoff.isoformat()})."
                        )

        arr = np.where(np.isfinite(arr), arr, np.nan)
        n_cols = arr.shape[1]
        center = np.zeros(n_cols, dtype=np.float64)
        scale = np.ones(n_cols, dtype=np.float64)
        skip_set = set(self.skip_cols)
        skip_mask = np.array([n in skip_set for n in names], dtype=bool)

        for j in range(n_cols):
            if skip_mask[j]:
                continue
            col = arr[:, j]
            finite = col[np.isfinite(col)]
            if finite.size == 0:
                continue
            if self.method == "standard":
                c = float(np.mean(finite))
                s = float(np.std(finite, ddof=0)) if finite.size >= 2 else 1.0
            else:
                c = float(np.median(finite))
                q75, q25 = np.percentile(finite, [75.0, 25.0])
                iqr = float(q75 - q25)
                s = iqr / 1.3489795003921634 if iqr >= self.eps else (float(np.std(finite, ddof=0)) if finite.size >= 2 else 1.0)
            center[j] = c
            scale[j] = s if (np.isfinite(s) and s >= self.eps) else 1.0

        self.feature_names_ = names
        self.center_ = center
        self.scale_ = scale
        self.skip_mask_ = skip_mask
        self._fitted = True
        return self

    def transform(
        self,
        X: np.ndarray | pd.DataFrame,
        *,
        fill_na: float | None = 0.0,
    ) -> np.ndarray | pd.DataFrame:
        self._check_fitted()
        assert self.center_ is not None and self.scale_ is not None and self.skip_mask_ is not None
        is_df = isinstance(X, pd.DataFrame)
        if is_df:
            arr = X.to_numpy(dtype=np.float64, copy=True)
        else:
            arr = np.array(X, dtype=np.float64, copy=True)

        if arr.ndim != 2 or arr.shape[1] != self.center_.size:
            raise ValueError(f"Expected 2D array with {self.center_.size} columns, got shape {arr.shape}.")

        arr = np.where(np.isfinite(arr), arr, np.nan)
        out = arr.copy()
        scaled_cols = ~self.skip_mask_
        if np.any(scaled_cols):
            z = (out[:, scaled_cols] - self.center_[scaled_cols]) / self.scale_[scaled_cols]
            if self.clip_std is not None:
                z = np.clip(z, -self.clip_std, self.clip_std)
            out[:, scaled_cols] = z
        if fill_na is not None:
            out = np.where(np.isfinite(out), out, float(fill_na))

        if is_df:
            return pd.DataFrame(out, index=X.index, columns=X.columns)
        return out

    def fit_transform(
        self,
        X: np.ndarray | pd.DataFrame,
        *,
        fill_na: float | None = 0.0,
        **fit_kwargs: Any,
    ) -> np.ndarray | pd.DataFrame:
        self.fit(X, **fit_kwargs)
        return self.transform(X, fill_na=fill_na)

    def to_dict(self) -> dict[str, Any]:
        self._check_fitted()
        assert self.feature_names_ is not None and self.center_ is not None
        assert self.scale_ is not None and self.skip_mask_ is not None
        return {
            "method": self.method,
            "clip_std": self.clip_std,
            "skip_cols": list(self.skip_cols),
            "eps": self.eps,
            "feature_names": list(self.feature_names_),
            "center": [float(v) for v in self.center_.tolist()],
            "scale": [float(v) for v in self.scale_.tolist()],
            "skip_mask": [bool(v) for v in self.skip_mask_.tolist()],
            "max_train_time": self.max_train_time_.isoformat() if self.max_train_time_ is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FeatureScaler":
        scaler = cls(
            method=data["method"],
            clip_std=data.get("clip_std"),
            skip_cols=data.get("skip_cols", ()),
            eps=float(data.get("eps", 1e-12)),
        )
        scaler.feature_names_ = tuple(str(c) for c in data["feature_names"])
        scaler.center_ = np.asarray(data["center"], dtype=np.float64)
        scaler.scale_ = np.asarray(data["scale"], dtype=np.float64)
        scaler.skip_mask_ = np.asarray(data["skip_mask"], dtype=bool)
        mt = data.get("max_train_time")
        scaler.max_train_time_ = _to_utc_ts(mt) if mt is not None else None
        scaler._fitted = True
        return scaler
