"""Deterministic CPU-only CatBoost tabular baselines for all 5 Price 1 trackers (P1..P5).

Stage 0 of docs/PLAN.md "Training order":
  - P1: S&P tracker (SPY -> sp500_score)
  - P2: International tracker (9 country ETFs -> intl_etf_score)
  - P3: Crypto tracker (BTC/ETH/SOL -> crypto_market_score)
  - P4: Commodity tracker (6 commodities -> commodity_score + commodity_market_score mean)
  - P5: Fat cap tracker (10 stocks -> fat_cap_score, excess vs SPY)

Hard rules:
  - Every raw DataFrame input is filtered strictly on known_time <= run_time (never event_time).
  - First-published deduplication collapses later macro/series revisions to earliest known_time.
  - Every tracker validates raw_inputs and score_inputs against contracts.wiring.WIRING_TABLE.
  - Real-data training entry points call src.lock.require_data_gate() as their very first line.
  - CatBoost runs strictly on CPU with thread_count=1 and allow_writing_files=False.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import catboost
import numpy as np
import pandas as pd
import yaml
from catboost import CatBoostRegressor

from contracts.asof import filter_pit
from contracts.model_base import BaseV2Model
from contracts.validators import (
    _to_utc_ts,
    validate_labels,
    validate_scores,
)
from contracts.wiring import WIRING_TABLE, validate_wiring_inputs
from src.lock import enforce_cpu_when_locked, require_data_gate
from src.paths import CONFIGS_DIR

TRACKER_IDS: tuple[str, ...] = ("P1", "P2", "P3", "P4", "P5")

CANDLE_30M_FIELDS: tuple[str, ...] = ("close_30m", "volume_30m")
CANDLE_1D_FIELDS: tuple[str, ...] = ("open_1d", "high_1d", "low_1d", "close_1d", "volume_1d")
ALL_CANDLE_FIELDS: tuple[str, ...] = CANDLE_1D_FIELDS + CANDLE_30M_FIELDS


def load_tracker_baseline_config(
    model_id: str,
    config_path: Path | str | None = None,
) -> dict[str, Any]:
    """Load merged config dict for one CatBoost tracker baseline (P1..P5)."""
    if model_id not in TRACKER_IDS:
        raise ValueError(f"Unknown tracker model_id '{model_id}'. Expected one of {TRACKER_IDS}.")
    path = Path(config_path) if config_path is not None else CONFIGS_DIR / "models" / "baselines.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cb_cfg = raw.get("catboost", {})
    tracker_cfg = dict(cb_cfg["trackers"][model_id])
    return {
        "model_id": model_id,
        "tracker": tracker_cfg,
        "reference_assets": dict(cb_cfg["reference_assets"]),
        "feature_windows": dict(cb_cfg["feature_windows"]),
        "catboost_params": dict(cb_cfg["default"]),
        "smoke_catboost_params": dict(cb_cfg["smoke"]),
    }


def _dedupe_first_published(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    return (
        df.sort_values(["asset_id", "field", "event_time", "known_time", "source", "value"])
        .drop_duplicates(subset=["asset_id", "field", "event_time"], keep="first")
        .sort_values(["known_time", "event_time"])
        .reset_index(drop=True)
    )


def _safe_key(name: str) -> str:
    return name.replace("/", "_").replace("-", "_").replace(" ", "_")


def _safe_log_ret(num: float, den: float) -> float:
    if not (np.isfinite(num) and np.isfinite(den) and num > 0.0 and den > 0.0):
        return float("nan")
    val = float(np.log(num / den))
    return val if np.isfinite(val) else float("nan")


def _extract_asset_series_values(
    pit_df: pd.DataFrame,
    asset_id: str,
    field: str,
    max_len: int,
) -> np.ndarray:
    """Return trailing max_len first-published float64 values sorted by event_time."""
    if pit_df.empty:
        return np.array([], dtype=np.float64)
    sub = pit_df.loc[(pit_df["asset_id"] == asset_id) & (pit_df["field"] == field)]
    if sub.empty:
        return np.array([], dtype=np.float64)
    dedup = _dedupe_first_published(sub).sort_values("event_time")
    vals = pd.to_numeric(dedup["value"], errors="coerce").to_numpy(dtype=np.float64)
    if max_len > 0 and vals.size > max_len:
        vals = vals[-max_len:]
    return vals


def _extract_candle_features(
    pit_df: pd.DataFrame,
    asset_id: str,
    prefix: str,
    windows: Mapping[str, Any],
    *,
    is_crypto: bool,
) -> dict[str, float]:
    """Compute strictly causal tabular summary features from daily + 30m PIT candles."""
    feats: dict[str, float] = {}
    max_1d = int(windows.get("max_lookback_daily", 60))
    max_30m = int(
        windows.get("max_lookback_30m_crypto", 96)
        if is_crypto
        else windows.get("max_lookback_30m_equity", 26)
    )
    ret_h = [int(h) for h in windows.get("daily_ret_horizons", [1, 2, 5, 10, 20, 60])]
    vol_w = [int(w) for w in windows.get("vol_windows", [5, 20, 60])]
    intra_h = [
        int(h)
        for h in windows.get(
            "intraday_ret_horizons_crypto" if is_crypto else "intraday_ret_horizons_equity",
            [1, 4, 16, 48, 96] if is_crypto else [1, 4, 13, 26],
        )
    ]

    close_1d = _extract_asset_series_values(pit_df, asset_id, "close_1d", max_1d + 1)
    open_1d = _extract_asset_series_values(pit_df, asset_id, "open_1d", max_1d + 1)
    high_1d = _extract_asset_series_values(pit_df, asset_id, "high_1d", max_1d + 1)
    low_1d = _extract_asset_series_values(pit_df, asset_id, "low_1d", max_1d + 1)
    vol_1d = _extract_asset_series_values(pit_df, asset_id, "volume_1d", max_1d + 1)
    close_30m = _extract_asset_series_values(pit_df, asset_id, "close_30m", max_30m + 1)
    vol_30m = _extract_asset_series_values(pit_df, asset_id, "volume_30m", max_30m + 1)

    has_1d = close_1d.size >= 2 and np.isfinite(close_1d[-1])
    has_30m = close_30m.size >= 2 and np.isfinite(close_30m[-1])
    feats[f"{prefix}_all_missing"] = 0.0 if (has_1d or has_30m) else 1.0
    feats[f"{prefix}_d_missing"] = 0.0 if has_1d else 1.0
    feats[f"{prefix}_30m_missing"] = 0.0 if has_30m else 1.0

    # Daily log returns at multiple horizons
    for h in ret_h:
        if close_1d.size > h:
            feats[f"{prefix}_d_ret_{h}"] = _safe_log_ret(close_1d[-1], close_1d[-1 - h])
        else:
            feats[f"{prefix}_d_ret_{h}"] = float("nan")

    # Daily log-return distribution & volatility windows
    if close_1d.size >= 2:
        valid_pos = (close_1d[1:] > 0.0) & (close_1d[:-1] > 0.0) & np.isfinite(close_1d[1:]) & np.isfinite(close_1d[:-1])
        d_rets = np.full(close_1d.size - 1, np.nan, dtype=np.float64)
        d_rets[valid_pos] = np.log(close_1d[1:][valid_pos] / close_1d[:-1][valid_pos])
    else:
        d_rets = np.array([], dtype=np.float64)

    for w in vol_w:
        tail = d_rets[-w:] if d_rets.size >= 2 else np.array([], dtype=np.float64)
        fin = tail[np.isfinite(tail)]
        if fin.size >= 2:
            feats[f"{prefix}_d_vol_{w}"] = float(np.std(fin, ddof=1))
            feats[f"{prefix}_d_mean_{w}"] = float(np.mean(fin))
        else:
            feats[f"{prefix}_d_vol_{w}"] = float("nan")
            feats[f"{prefix}_d_mean_{w}"] = float("nan")

    # Range, candle body, and gap on latest daily bar
    if high_1d.size >= 1 and low_1d.size >= 1 and close_1d.size >= 1:
        feats[f"{prefix}_d_hl_range"] = _safe_log_ret(high_1d[-1], low_1d[-1])
    else:
        feats[f"{prefix}_d_hl_range"] = float("nan")

    if open_1d.size >= 1 and close_1d.size >= 1:
        feats[f"{prefix}_d_co_body"] = _safe_log_ret(close_1d[-1], open_1d[-1])
    else:
        feats[f"{prefix}_d_co_body"] = float("nan")

    if open_1d.size >= 1 and close_1d.size >= 2:
        feats[f"{prefix}_d_gap_open"] = _safe_log_ret(open_1d[-1], close_1d[-2])
    else:
        feats[f"{prefix}_d_gap_open"] = float("nan")

    # Drawdown / position in trailing daily close range
    fin_c = close_1d[np.isfinite(close_1d)]
    if fin_c.size >= 5:
        c_min = float(np.min(fin_c))
        c_max = float(np.max(fin_c))
        feats[f"{prefix}_d_range_pos"] = float((fin_c[-1] - c_min) / (c_max - c_min)) if c_max > c_min else 0.5
        feats[f"{prefix}_d_dist_high"] = _safe_log_ret(fin_c[-1], c_max)
    else:
        feats[f"{prefix}_d_range_pos"] = float("nan")
        feats[f"{prefix}_d_dist_high"] = float("nan")

    # Daily volume ratio vs trailing 20d mean
    fin_v = vol_1d[np.isfinite(vol_1d) & (vol_1d >= 0.0)]
    if fin_v.size >= 2:
        v_ma = float(np.mean(fin_v[-20:]))
        feats[f"{prefix}_d_vol_ratio"] = float(fin_v[-1] / v_ma) if v_ma > 0.0 else float("nan")
        feats[f"{prefix}_d_vol_chg1"] = float(np.log((fin_v[-1] + 1.0) / (fin_v[-2] + 1.0)))
    else:
        feats[f"{prefix}_d_vol_ratio"] = float("nan")
        feats[f"{prefix}_d_vol_chg1"] = float("nan")

    # Intraday 30m features
    for h in intra_h:
        if close_30m.size > h:
            feats[f"{prefix}_30m_ret_{h}"] = _safe_log_ret(close_30m[-1], close_30m[-1 - h])
        else:
            feats[f"{prefix}_30m_ret_{h}"] = float("nan")

    if close_30m.size >= 3:
        vp = (close_30m[1:] > 0.0) & (close_30m[:-1] > 0.0) & np.isfinite(close_30m[1:]) & np.isfinite(close_30m[:-1])
        i_rets = np.log(close_30m[1:][vp] / close_30m[:-1][vp]) if vp.any() else np.array([], dtype=np.float64)
        feats[f"{prefix}_30m_vol"] = float(np.std(i_rets, ddof=1)) if i_rets.size >= 2 else float("nan")
    else:
        feats[f"{prefix}_30m_vol"] = float("nan")

    fin_iv = vol_30m[np.isfinite(vol_30m) & (vol_30m >= 0.0)]
    if fin_iv.size >= 2:
        iv_ma = float(np.mean(fin_iv))
        feats[f"{prefix}_30m_vol_ratio"] = float(fin_iv[-1] / iv_ma) if iv_ma > 0.0 else float("nan")
    else:
        feats[f"{prefix}_30m_vol_ratio"] = float("nan")
    return feats


def _extract_cross_market_changes(
    pit_df: pd.DataFrame,
    assets: Sequence[str],
    prefix: str,
    horizons: Sequence[int] = (1, 5, 20),
) -> dict[str, float]:
    feats: dict[str, float] = {}
    max_h = max(horizons) if horizons else 20
    for aid in assets:
        ak = _safe_key(aid)
        closes = _extract_asset_series_values(pit_df, aid, "close_1d", max_h + 1)
        for h in horizons:
            val = _safe_log_ret(closes[-1], closes[-1 - h]) if closes.size > h else float("nan")
            feats[f"{prefix}_{ak}_ret_{h}"] = val
    return feats


def _extract_volume_features(
    pit_df: pd.DataFrame,
    assets: Sequence[str],
    volume_field: str,
    windows: Sequence[int] = (5, 20),
) -> dict[str, float]:
    feats: dict[str, float] = {}
    max_w = max(windows) if windows else 20
    for aid in assets:
        ak = _safe_key(aid)
        vols = _extract_asset_series_values(pit_df, aid, volume_field, max_w + 1)
        fin = vols[np.isfinite(vols) & (vols >= 0.0)]
        for w in windows:
            if fin.size >= 2:
                avg = float(np.mean(fin[-w:]))
                feats[f"vol_{ak}_ratio_{w}"] = float(fin[-1] / avg) if avg > 0.0 else float("nan")
            else:
                feats[f"vol_{ak}_ratio_{w}"] = float("nan")
    return feats


def _extract_earnings_features(
    pit_df: pd.DataFrame,
    assets: Sequence[str],
    earnings_field: str,
) -> dict[str, float]:
    feats: dict[str, float] = {}
    vals_all: list[float] = []
    for aid in assets:
        ak = _safe_key(aid)
        arr = _extract_asset_series_values(pit_df, aid, earnings_field, 4)
        fin = arr[np.isfinite(arr)]
        if fin.size >= 1:
            feats[f"earn_{ak}_last"] = float(fin[-1])
            feats[f"earn_{ak}_diff"] = float(fin[-1] - fin[-2]) if fin.size >= 2 else float("nan")
            vals_all.append(float(fin[-1]))
        else:
            feats[f"earn_{ak}_last"] = float("nan")
            feats[f"earn_{ak}_diff"] = float("nan")
    feats["earn_mean_last"] = float(np.mean(vals_all)) if vals_all else float("nan")
    return feats


def _extract_rate_features(
    pit_df: pd.DataFrame,
    rate_fields: Sequence[str],
    foreign_econs: Sequence[str],
    foreign_rate_field: str,
    horizons: Sequence[int],
    *,
    include_foreign: bool,
) -> dict[str, float]:
    feats: dict[str, float] = {}
    max_h = max(horizons) if horizons else 20
    latest_us: dict[str, float] = {}
    for fld in rate_fields:
        arr = _extract_asset_series_values(pit_df, "MACRO", fld, max_h + 1)
        fin = arr[np.isfinite(arr)]
        latest = float(fin[-1]) if fin.size >= 1 else float("nan")
        feats[f"rate_{fld}_last"] = latest
        latest_us[fld] = latest
        for h in horizons:
            if arr.size > h and np.isfinite(arr[-1]) and np.isfinite(arr[-1 - h]):
                feats[f"rate_{fld}_chg_{h}"] = float(arr[-1] - arr[-1 - h])
            else:
                feats[f"rate_{fld}_chg_{h}"] = float("nan")
    if "us_10y_yield" in latest_us and "us_2y_yield" in latest_us:
        if np.isfinite(latest_us["us_10y_yield"]) and np.isfinite(latest_us["us_2y_yield"]):
            feats["rate_10y_2y_spread"] = float(latest_us["us_10y_yield"] - latest_us["us_2y_yield"])
        else:
            feats["rate_10y_2y_spread"] = float("nan")

    if include_foreign:
        for econ in foreign_econs:
            arr = _extract_asset_series_values(pit_df, econ, foreign_rate_field, 4)
            fin = arr[np.isfinite(arr)]
            feats[f"frate_{econ}_last"] = float(fin[-1]) if fin.size >= 1 else float("nan")
            feats[f"frate_{econ}_chg1"] = float(fin[-1] - fin[-2]) if fin.size >= 2 else float("nan")
    return feats


def _extract_liquidity_features(
    pit_df: pd.DataFrame,
    liq_field: str,
    horizons: Sequence[int],
) -> dict[str, float]:
    feats: dict[str, float] = {}
    max_h = max(horizons) if horizons else 20
    arr = _extract_asset_series_values(pit_df, "MACRO", liq_field, max_h + 1)
    fin = arr[np.isfinite(arr)]
    feats["liq_last"] = float(fin[-1]) if fin.size >= 1 else float("nan")
    for h in horizons:
        if arr.size > h and np.isfinite(arr[-1]) and np.isfinite(arr[-1 - h]):
            feats[f"liq_chg_{h}"] = float(arr[-1] - arr[-1 - h])
        else:
            feats[f"liq_chg_{h}"] = float("nan")
    return feats


def _extract_upstream_score_features(
    model_id: str,
    score_inputs: Mapping[str, Any] | None,
    run_time: pd.Timestamp,
    config: Mapping[str, Any],
) -> dict[str, float]:
    """Extract permitted upstream score values + missing flags strictly <= run_time."""
    spec = WIRING_TABLE[model_id]
    ref = config["reference_assets"]
    feats: dict[str, float] = {}
    expected_assets_by_model: dict[str, list[tuple[str, str]]] = {
        "P1": [("sp500_score", str(ref["sp500"]))],
        "P2": [("intl_etf_score", a) for a in ref["intl_etfs"]],
        "P3": [("crypto_market_score", str(ref["crypto_core"][0]))],
        "P4": [("commodity_score", a) for a in ref["commodities"]]
        + [("commodity_market_score", "COMMODITIES")],
    }
    for up_id in spec.upstream_scores:
        entries = expected_assets_by_model.get(up_id, [])
        src = (score_inputs or {}).get(up_id)
        parsed: dict[tuple[str, str], tuple[float, float]] = {}
        if isinstance(src, pd.DataFrame) and not src.empty:
            sub = src.loc[src["model_id"] == up_id].copy()
            if not sub.empty:
                sub["run_time"] = pd.to_datetime(sub["run_time"], utc=True)
                sub = sub.loc[sub["run_time"] <= run_time].sort_values("run_time")
                sub = sub.drop_duplicates(subset=["output_name", "asset_id"], keep="last")
                for row in sub.itertuples(index=False):
                    miss = 1.0 if int(row.missing_flag) != 0 or not np.isfinite(float(row.value)) else 0.0
                    val = float("nan") if miss >= 0.5 else float(row.value)
                    parsed[(str(row.output_name), str(row.asset_id))] = (val, miss)
        elif isinstance(src, (int, float, np.number)):
            fv = float(src)
            miss = 0.0 if np.isfinite(fv) else 1.0
            if entries:
                parsed[(entries[0][0], entries[0][1])] = (fv if miss == 0.0 else float("nan"), miss)
        elif isinstance(src, Mapping):
            for k, v in src.items():
                if isinstance(k, tuple) and len(k) == 2:
                    fv = float(v) if v is not None else float("nan")
                    miss = 0.0 if np.isfinite(fv) else 1.0
                    parsed[(str(k[0]), str(k[1]))] = (fv if miss == 0.0 else float("nan"), miss)
                else:
                    out_nm = entries[0][0] if entries else str(k)
                    fv = float(v) if v is not None else float("nan")
                    miss = 0.0 if np.isfinite(fv) else 1.0
                    parsed[(out_nm, str(k))] = (fv if miss == 0.0 else float("nan"), miss)

        for out_nm, aid in entries:
            key = f"up_{up_id}_{out_nm}_{_safe_key(aid)}"
            if (out_nm, aid) in parsed:
                val, miss = parsed[(out_nm, aid)]
            else:
                # Fallback if P3 emits under CRYPTO_CORE instead of BTC/USD
                alt_matches = [v for (o, _), v in parsed.items() if o == out_nm]
                if len(entries) == 1 and alt_matches:
                    val, miss = alt_matches[-1]
                else:
                    val, miss = float("nan"), 1.0
            feats[key] = val
            feats[f"{key}_missing"] = miss
    return feats


def extract_tracker_raw_inputs_from_series(
    model_id: str,
    series_df: pd.DataFrame,
    run_time: pd.Timestamp | str,
    config: Mapping[str, Any] | None = None,
) -> dict[str, pd.DataFrame]:
    """Slice a master SERIES_SCHEMA DataFrame into the EXACT raw input keys for P1..P5."""
    if model_id not in TRACKER_IDS:
        raise ValueError(f"Unknown tracker model_id '{model_id}'.")
    cfg = dict(config) if config is not None else load_tracker_baseline_config(model_id)
    rt = _to_utc_ts(run_time)
    pit = filter_pit(series_df, rt, time_col="known_time", reject_future=False)
    ref = cfg["reference_assets"]
    sp500 = str(ref["sp500"])
    intl = list(ref["intl_etfs"])
    crypto = list(ref["crypto_core"])
    comms = list(ref["commodities"])
    fat_caps = list(ref["fat_caps"])
    rate_fields = set(ref["rate_fields"])
    frate_field = str(ref["foreign_rate_field"])
    econs = set(ref["gdp_economies_intl"])
    vol_field = str(ref["volume_field"])
    earn_field = str(ref["earnings_field"])
    liq_field = str(ref["global_liquidity_field"])
    candle_fields = set(ALL_CANDLE_FIELDS)

    empty = pit.iloc[0:0].copy()

    def _sel_candles(assets: Sequence[str]) -> pd.DataFrame:
        if pit.empty:
            return empty.copy()
        return pit.loc[(pit["asset_id"].isin(list(assets))) & (pit["field"].isin(candle_fields))].copy()

    def _sel_close(assets: Sequence[str]) -> pd.DataFrame:
        if pit.empty:
            return empty.copy()
        return pit.loc[(pit["asset_id"].isin(list(assets))) & (pit["field"] == "close_1d")].copy()

    def _sel_rates(include_foreign: bool) -> pd.DataFrame:
        if pit.empty:
            return empty.copy()
        mask = (pit["asset_id"] == "MACRO") & (pit["field"].isin(rate_fields))
        if include_foreign:
            mask = mask | ((pit["asset_id"].isin(econs)) & (pit["field"] == frate_field))
        return pit.loc[mask].copy()

    def _sel_field(assets: Sequence[str] | None, fld: str) -> pd.DataFrame:
        if pit.empty:
            return empty.copy()
        mask = pit["field"] == fld
        if assets is not None:
            mask = mask & pit["asset_id"].isin(list(assets))
        return pit.loc[mask].copy()

    if model_id == "P1":
        raw = {
            "spy_candles": _sel_candles([sp500]),
            "commodity_changes": _sel_close(comms),
            "crypto_changes": _sel_close(crypto),
            "volume": _sel_field([sp500], vol_field),
            "earnings": _sel_field([sp500], earn_field),
            "interest_rate_movement": _sel_rates(include_foreign=False),
            "global_liquidity": _sel_field(["MACRO"], liq_field),
        }
    elif model_id == "P2":
        raw = {
            "intl_etf_candles": _sel_candles(intl),
            "sp500_change": _sel_close([sp500]),
            "commodity_changes": _sel_close(comms),
            "crypto_changes": _sel_close(crypto),
            "volume": _sel_field([sp500, *intl], vol_field),
            "earnings": _sel_field([sp500, *intl], earn_field),
            "interest_rate_movement": _sel_rates(include_foreign=True),
            "global_liquidity": _sel_field(["MACRO"], liq_field),
        }
    elif model_id == "P3":
        raw = {
            "crypto_core_candles": _sel_candles(crypto),
            "sp500_change": _sel_close([sp500]),
            "intl_changes": _sel_close(intl),
            "commodity_changes": _sel_close(comms),
            "volume": _sel_field([sp500, *crypto], vol_field),
            "earnings": _sel_field([sp500, *crypto], earn_field),
            "interest_rate_movement": _sel_rates(include_foreign=True),
            "global_liquidity": _sel_field(["MACRO"], liq_field),
        }
    elif model_id == "P4":
        raw = {
            "commodity_candles": _sel_candles(comms),
            "sp500_change": _sel_close([sp500]),
            "crypto_changes": _sel_close(crypto),
            "intl_changes": _sel_close(intl),
            "volume": _sel_field([sp500, *comms], vol_field),
            "earnings": _sel_field([sp500, "XLE", "XLB", "XLP"], earn_field),
            "interest_rate_movement": _sel_rates(include_foreign=False),
            "global_liquidity": _sel_field(["MACRO"], liq_field),
        }
    else:  # P5
        raw = {
            "fat_cap_candles": _sel_candles(fat_caps),
            "sp500_change": _sel_close([sp500]),
            "intl_changes": _sel_close(intl),
            "commodity_changes": _sel_close(comms),
            "volume": _sel_field([sp500, *fat_caps], vol_field),
            "earnings": _sel_field([sp500, "XLK", "XLC", "XLY", *fat_caps], earn_field),
            "interest_rate_movement": _sel_rates(include_foreign=False),
            "global_liquidity": _sel_field(["MACRO"], liq_field),
        }

    validate_wiring_inputs(model_id, score_models=(), raw_input_keys=raw.keys())
    return raw


def _pit_or_empty(val: Any, rt: pd.Timestamp) -> pd.DataFrame:
    if isinstance(val, pd.DataFrame) and not val.empty:
        return filter_pit(val, rt, time_col="known_time", reject_future=False)
    return pd.DataFrame(columns=["asset_id", "event_time", "known_time", "field", "value", "source"])


def featurize_tracker_inputs(
    model_id: str,
    *,
    run_time: pd.Timestamp | str,
    raw_inputs: Mapping[str, Any] | None,
    score_inputs: Mapping[str, Any] | None = None,
    config: Mapping[str, Any] | None = None,
) -> tuple[pd.DataFrame, list[str], dict[str, int]]:
    """Convert one run_time's wiring-validated raw_inputs + score_inputs into tabular rows.

    Returns:
      (X_df, row_asset_ids, asset_all_missing_flags)
    """
    if model_id not in TRACKER_IDS:
        raise ValueError(f"Unknown tracker model_id '{model_id}'.")
    validate_wiring_inputs(
        model_id,
        score_models=(score_inputs or {}).keys(),
        raw_input_keys=(raw_inputs or {}).keys(),
    )
    cfg = dict(config) if config is not None else load_tracker_baseline_config(model_id)
    rt = _to_utc_ts(run_time)
    t_cfg = cfg["tracker"]
    ref = cfg["reference_assets"]
    win = cfg["feature_windows"]
    r_in = dict(raw_inputs or {})

    sp500 = str(ref["sp500"])
    intl = list(ref["intl_etfs"])
    crypto = list(ref["crypto_core"])
    comms = list(ref["commodities"])
    fat_caps = list(ref["fat_caps"])
    rate_fields = list(ref["rate_fields"])
    frate_field = str(ref["foreign_rate_field"])
    econs = list(ref["gdp_economies_intl"])
    vol_field = str(ref["volume_field"])
    earn_field = str(ref["earnings_field"])
    liq_field = str(ref["global_liquidity_field"])
    rate_h = [int(h) for h in win.get("rate_horizons", [1, 5, 20])]
    liq_h = [int(h) for h in win.get("liquidity_horizons", [5, 20])]
    vol_ws = [int(w) for w in win.get("volume_windows", [5, 20])]

    shared_feats: dict[str, float] = {}
    # Cross-market raw changes permitted by Wiring Table
    if "sp500_change" in WIRING_TABLE[model_id].raw_inputs:
        sp_df = _pit_or_empty(r_in.get("sp500_change"), rt)
        shared_feats.update(_extract_cross_market_changes(sp_df, [sp500], "xm_spy", (1, 5, 20)))
    if "commodity_changes" in WIRING_TABLE[model_id].raw_inputs:
        cm_df = _pit_or_empty(r_in.get("commodity_changes"), rt)
        shared_feats.update(_extract_cross_market_changes(cm_df, comms, "xm_comm", (1, 5)))
    if "crypto_changes" in WIRING_TABLE[model_id].raw_inputs:
        cr_df = _pit_or_empty(r_in.get("crypto_changes"), rt)
        shared_feats.update(_extract_cross_market_changes(cr_df, crypto, "xm_cry", (1, 5)))
    if "intl_changes" in WIRING_TABLE[model_id].raw_inputs:
        in_df = _pit_or_empty(r_in.get("intl_changes"), rt)
        shared_feats.update(_extract_cross_market_changes(in_df, intl, "xm_intl", (1, 5)))

    # Tracker set features
    vol_assets_map = {
        "P1": [sp500],
        "P2": [sp500, *intl],
        "P3": [sp500, *crypto],
        "P4": [sp500, *comms],
        "P5": [sp500, *fat_caps],
    }
    earn_assets_map = {
        "P1": [sp500],
        "P2": [sp500, *intl],
        "P3": [sp500, *crypto],
        "P4": [sp500, "XLE", "XLB", "XLP"],
        "P5": [sp500, "XLK", "XLC", "XLY", *fat_caps],
    }
    shared_feats.update(_extract_volume_features(_pit_or_empty(r_in.get("volume"), rt), vol_assets_map[model_id], vol_field, vol_ws))
    shared_feats.update(_extract_earnings_features(_pit_or_empty(r_in.get("earnings"), rt), earn_assets_map[model_id], earn_field))
    shared_feats.update(
        _extract_rate_features(
            _pit_or_empty(r_in.get("interest_rate_movement"), rt),
            rate_fields,
            econs,
            frate_field,
            rate_h,
            include_foreign=model_id in ("P2", "P3"),
        )
    )
    shared_feats.update(_extract_liquidity_features(_pit_or_empty(r_in.get("global_liquidity"), rt), liq_field, liq_h))
    shared_feats.update(_extract_upstream_score_features(model_id, score_inputs, rt, cfg))

    rows: list[dict[str, float]] = []
    row_assets: list[str] = []
    missing_flags: dict[str, int] = {}

    if model_id == "P1":
        spy_df = _pit_or_empty(r_in.get("spy_candles"), rt)
        own = _extract_candle_features(spy_df, sp500, "own", win, is_crypto=False)
        out_aid = str(t_cfg.get("asset_id", sp500))
        rows.append({**own, **shared_feats})
        row_assets.append(out_aid)
        missing_flags[out_aid] = int(own["own_all_missing"] >= 0.5)
    elif model_id == "P3":
        cry_df = _pit_or_empty(r_in.get("crypto_core_candles"), rt)
        row = dict(shared_feats)
        all_miss = True
        for coin in crypto:
            ck = _safe_key(coin)
            cf = _extract_candle_features(cry_df, coin, f"coin_{ck}", win, is_crypto=True)
            row.update(cf)
            if cf[f"coin_{ck}_all_missing"] < 0.5:
                all_miss = False
        out_aid = str(t_cfg.get("asset_id", crypto[0]))
        rows.append(row)
        row_assets.append(out_aid)
        missing_flags[out_aid] = 1 if all_miss else 0
    else:
        candle_key_map = {
            "P2": "intl_etf_candles",
            "P4": "commodity_candles",
            "P5": "fat_cap_candles",
        }
        target_assets = list(t_cfg["target_assets"])
        c_df = _pit_or_empty(r_in.get(candle_key_map[model_id]), rt)
        for aid in target_assets:
            one_hot = {f"is_asset_{_safe_key(a)}": (1.0 if a == aid else 0.0) for a in target_assets}
            own = _extract_candle_features(c_df, aid, "own", win, is_crypto=False)
            rows.append({**one_hot, **own, **shared_feats})
            row_assets.append(aid)
            missing_flags[aid] = int(own["own_all_missing"] >= 0.5)

    X_df = pd.DataFrame(rows, dtype=np.float64)
    # Deterministic column order
    X_df = X_df.reindex(sorted(X_df.columns), axis=1)
    # Replace Inf with NaN (CatBoost handles NaN natively via nan_mode="Min")
    X_df = X_df.replace([np.inf, -np.inf], np.nan)
    return X_df, row_assets, missing_flags


def _build_target_labels_map(
    model_id: str,
    labels_df: pd.DataFrame,
    config: Mapping[str, Any],
    *,
    max_label_end_time: pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """Resolve (run_time, asset_id, y, label_end_time) strictly from future LABELS_SCHEMA rows."""
    validate_labels(labels_df)
    if labels_df.empty:
        return pd.DataFrame(columns=["run_time", "asset_id", "y", "label_end_time"])

    t_cfg = config["tracker"]
    label_name = str(t_cfg["label_name"])
    target_assets = list(t_cfg["target_assets"])
    lbl = labels_df.copy()
    if max_label_end_time is not None:
        end_ts = _to_utc_ts(max_label_end_time)
        lbl = lbl.loc[lbl["label_end_time"] <= end_ts].copy()

    if model_id == "P1":
        sub = lbl.loc[(lbl["asset_id"] == t_cfg["asset_id"]) & (lbl["label_name"] == label_name)].dropna(
            subset=["value"]
        )
        return sub.rename(columns={"value": "y"})[["run_time", "asset_id", "y", "label_end_time"]].reset_index(
            drop=True
        )

    if model_id == "P3":
        sub = lbl.loc[(lbl["asset_id"].isin(target_assets)) & (lbl["label_name"] == label_name)].dropna(
            subset=["value"]
        )
        if sub.empty:
            return pd.DataFrame(columns=["run_time", "asset_id", "y", "label_end_time"])
        agg = (
            sub.groupby("run_time", as_index=False)
            .agg(y=("value", "mean"), label_end_time=("label_end_time", "max"))
        )
        agg["asset_id"] = str(t_cfg["asset_id"])
        return agg[["run_time", "asset_id", "y", "label_end_time"]].sort_values("run_time").reset_index(drop=True)

    if model_id == "P5":
        direct = lbl.loc[(lbl["asset_id"].isin(target_assets)) & (lbl["label_name"] == label_name)].dropna(
            subset=["value"]
        )
        if not direct.empty:
            return direct.rename(columns={"value": "y"})[
                ["run_time", "asset_id", "y", "label_end_time"]
            ].reset_index(drop=True)
        # Fallback: compute excess = stock scaled_5d_return - SPY scaled_5d_return on same run_time
        base_lbl = str(t_cfg.get("base_label_name", "scaled_5d_return"))
        bench_id = str(t_cfg.get("benchmark_asset_id", "SPY"))
        stocks = lbl.loc[(lbl["asset_id"].isin(target_assets)) & (lbl["label_name"] == base_lbl)].dropna(
            subset=["value"]
        )
        bench = lbl.loc[(lbl["asset_id"] == bench_id) & (lbl["label_name"] == base_lbl)].dropna(
            subset=["value"]
        )
        if stocks.empty or bench.empty:
            return pd.DataFrame(columns=["run_time", "asset_id", "y", "label_end_time"])
        merged = stocks.merge(
            bench[["run_time", "value", "label_end_time"]].rename(
                columns={"value": "bench_y", "label_end_time": "bench_end"}
            ),
            on="run_time",
            how="inner",
        )
        merged["y"] = merged["value"] - merged["bench_y"]
        merged["label_end_time"] = merged[["label_end_time", "bench_end"]].max(axis=1)
        return merged[["run_time", "asset_id", "y", "label_end_time"]].reset_index(drop=True)

    # P2, P4
    sub = lbl.loc[(lbl["asset_id"].isin(target_assets)) & (lbl["label_name"] == label_name)].dropna(
        subset=["value"]
    )
    return sub.rename(columns={"value": "y"})[["run_time", "asset_id", "y", "label_end_time"]].reset_index(
        drop=True
    )


def build_tracker_dataset_from_tables(
    model_id: str,
    series_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    *,
    scores_df: pd.DataFrame | None = None,
    config: Mapping[str, Any] | None = None,
    max_samples: int | None = None,
    max_label_end_time: pd.Timestamp | str | None = None,
    enforce_oof_gap: bool = True,
) -> dict[str, Any]:
    """Build strictly PIT tabular training dataset (X, y, meta, trained_through) for P1..P5."""
    cfg = dict(config) if config is not None else load_tracker_baseline_config(model_id)
    spec = WIRING_TABLE[model_id]

    target_tbl = _build_target_labels_map(
        model_id,
        labels_df,
        cfg,
        max_label_end_time=max_label_end_time,
    )
    if target_tbl.empty:
        raise ValueError(f"No valid training labels found for tracker {model_id}.")

    if scores_df is not None and spec.upstream_scores:
        up_scores = scores_df.loc[scores_df["model_id"].isin(spec.upstream_scores)].copy()
        if not up_scores.empty:
            validate_scores(up_scores, enforce_oof_gap=enforce_oof_gap, allow_live=not enforce_oof_gap)
    else:
        up_scores = None

    unique_rts = sorted(pd.DatetimeIndex(target_tbl["run_time"]).unique())
    if max_samples is not None and len(unique_rts) > max_samples:
        unique_rts = unique_rts[:max_samples]
        target_tbl = target_tbl.loc[target_tbl["run_time"].isin(unique_rts)].copy()

    # Pre-dedupe first-published values for speed (mathematically identical to PIT-filter then dedupe)
    series_dedup = _dedupe_first_published(series_df) if not series_df.empty else series_df

    x_parts: list[pd.DataFrame] = []
    y_parts: list[float] = []
    meta_rows: list[dict[str, Any]] = []

    target_lookup: dict[tuple[pd.Timestamp, str], tuple[float, pd.Timestamp]] = {
        (pd.Timestamp(r.run_time).tz_convert("UTC"), str(r.asset_id)): (
            float(r.y),
            pd.Timestamp(r.label_end_time).tz_convert("UTC"),
        )
        for r in target_tbl.itertuples(index=False)
    }

    for rt_raw in unique_rts:
        rt = pd.Timestamp(rt_raw).tz_convert("UTC")
        raw_inp = extract_tracker_raw_inputs_from_series(model_id, series_dedup, rt, cfg)
        score_inp: dict[str, pd.DataFrame] | None = None
        if spec.upstream_scores:
            score_inp = {}
            for up_id in spec.upstream_scores:
                if up_scores is not None and not up_scores.empty:
                    sub_u = up_scores.loc[up_scores["model_id"] == up_id]
                    score_inp[up_id] = sub_u.loc[sub_u["run_time"] <= rt].copy()
                else:
                    score_inp[up_id] = pd.DataFrame()
        X_rt, row_assets, _ = featurize_tracker_inputs(
            model_id,
            run_time=rt,
            raw_inputs=raw_inp,
            score_inputs=score_inp,
            config=cfg,
        )
        for idx, aid in enumerate(row_assets):
            pair = target_lookup.get((rt, aid))
            if pair is None:
                continue
            yv, end_ts = pair
            if not np.isfinite(yv):
                continue
            x_parts.append(X_rt.iloc[[idx]])
            y_parts.append(yv)
            meta_rows.append({"run_time": rt, "asset_id": aid, "label_end_time": end_ts})
            if max_samples is not None and len(y_parts) >= max_samples:
                break
        if max_samples is not None and len(y_parts) >= max_samples:
            break

    if not x_parts:
        raise ValueError(f"Zero aligned (feature, label) rows constructed for tracker {model_id}.")

    X_all = pd.concat(x_parts, ignore_index=True)
    X_all = X_all.reindex(sorted(X_all.columns), axis=1).replace([np.inf, -np.inf], np.nan)
    y_all = np.asarray(y_parts, dtype=np.float64)
    meta_df = pd.DataFrame(meta_rows)
    trained_through = pd.Timestamp(meta_df["label_end_time"].max()).tz_convert("UTC")

    return {
        "X": X_all,
        "y": y_all,
        "meta": meta_df,
        "run_times": pd.DatetimeIndex(meta_df["run_time"].unique(), tz="UTC"),
        "trained_through": trained_through,
    }


class CatBoostTrackerBaseline(BaseV2Model):
    """Deterministic CPU-only CatBoostRegressor baseline implementing BaseV2Model for P1..P5."""

    def __init__(
        self,
        model_id: str,
        config: Mapping[str, Any] | None = None,
    ) -> None:
        if model_id not in TRACKER_IDS:
            raise ValueError(f"CatBoostTrackerBaseline supports {TRACKER_IDS}, got '{model_id}'.")
        self.model_id = model_id
        merged_cfg = load_tracker_baseline_config(model_id)
        if config is not None:
            for k, v in config.items():
                if isinstance(v, Mapping) and isinstance(merged_cfg.get(k), Mapping):
                    merged_cfg[k] = {**merged_cfg[k], **dict(v)}
                else:
                    merged_cfg[k] = v
        super().__init__(config=merged_cfg)
        self.model: CatBoostRegressor | None = None
        self.feature_columns_: list[str] = []
        self._constant_pred: float | None = None
        self._is_fitted: bool = False
        self.trained_through_: pd.Timestamp | None = None

    def _resolve_cb_params(self, *, smoke: bool) -> dict[str, Any]:
        src = self.config["smoke_catboost_params"] if smoke else self.config["catboost_params"]
        params = dict(src)
        # Enforce deterministic CPU-only execution regardless of caller config overrides
        params["task_type"] = "CPU"
        params["allow_writing_files"] = False
        params["thread_count"] = max(1, int(params.get("thread_count", 1)))
        params.setdefault("verbose", False)
        params.setdefault("random_seed", 42)
        params.setdefault("nan_mode", "Min")
        return params

    def _fit_impl(self, dataset: dict[str, Any], *, device: str, smoke: bool) -> dict[str, float]:
        # CatBoost baselines are strictly CPU-only per PLAN.md Stage 0
        if str(device).lower() != "cpu":
            enforce_cpu_when_locked(device)
            raise ValueError(f"CatBoostTrackerBaseline is CPU-only, got device='{device}'.")

        if "X" not in dataset or "y" not in dataset:
            raise ValueError("dataset must contain keys 'X' (DataFrame) and 'y' (1D array).")
        X_in = dataset["X"]
        if not isinstance(X_in, pd.DataFrame):
            X_df = pd.DataFrame(np.asarray(X_in, dtype=np.float64))
            X_df.columns = [f"f_{i}" for i in range(X_df.shape[1])]
        else:
            X_df = X_in.copy()
        y_arr = np.asarray(dataset["y"], dtype=np.float64).ravel()
        if len(X_df) != y_arr.size:
            raise ValueError(f"Row mismatch: len(X)={len(X_df)}, len(y)={y_arr.size}.")

        valid_y = np.isfinite(y_arr)
        X_df = X_df.loc[valid_y].reset_index(drop=True)
        y_arr = y_arr[valid_y]
        if y_arr.size == 0:
            raise ValueError(f"No finite training targets for {self.model_id}.")

        X_df = X_df.reindex(sorted(X_df.columns), axis=1).replace([np.inf, -np.inf], np.nan).astype(np.float64)
        self.feature_columns_ = list(X_df.columns)

        all_nan_matrix = X_df.isna().all().all()
        if np.std(y_arr) <= 1e-12 or all_nan_matrix or len(X_df) < 2:
            self.model = None
            self._constant_pred = float(np.mean(y_arr))
            preds = np.full_like(y_arr, self._constant_pred)
        else:
            self._constant_pred = None
            cb_params = self._resolve_cb_params(smoke=smoke)
            reg = CatBoostRegressor(**cb_params)
            reg.fit(X_df, y_arr)
            self.model = reg
            preds = np.asarray(reg.predict(X_df), dtype=np.float64)

        self._is_fitted = True
        tt = dataset.get("trained_through")
        self.trained_through_ = _to_utc_ts(tt) if tt is not None else None

        mse = float(np.mean((preds - y_arr) ** 2))
        rmse = float(np.sqrt(mse))
        ss_tot = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
        r2 = float(1.0 - np.sum((preds - y_arr) ** 2) / ss_tot) if ss_tot > 0.0 else 0.0
        return {
            "n_samples": float(len(y_arr)),
            "n_features": float(len(self.feature_columns_)),
            "train_mse": mse,
            "train_rmse": rmse,
            "train_r2": r2,
        }

    def predict_matrix(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Predict numeric vector for an aligned feature matrix."""
        if not self._is_fitted:
            raise RuntimeError(f"Tracker baseline {self.model_id} has not been fitted or loaded.")
        if not isinstance(X, pd.DataFrame):
            X_df = pd.DataFrame(np.asarray(X, dtype=np.float64), columns=self.feature_columns_)
        else:
            X_df = X.reindex(columns=self.feature_columns_, fill_value=np.nan).copy()
        X_df = X_df.replace([np.inf, -np.inf], np.nan).astype(np.float64)
        if self._constant_pred is not None or self.model is None:
            fill = 0.0 if self._constant_pred is None else float(self._constant_pred)
            return np.full(len(X_df), fill, dtype=np.float64)
        preds = np.asarray(self.model.predict(X_df), dtype=np.float64)
        preds = np.nan_to_num(preds, nan=0.0, posinf=0.0, neginf=0.0)
        return preds

    def predict(
        self,
        *,
        run_time: pd.Timestamp | str,
        score_inputs: dict[str, Any] | None,
        raw_inputs: dict[str, Any] | None,
        fold_id: str = "live",
        trained_through: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """Emit SCORES_SCHEMA-compliant predictions strictly matching WIRING_TABLE."""
        if not self._is_fitted:
            raise RuntimeError(f"Tracker baseline {self.model_id} has not been fitted or loaded.")
        self.validate_inputs(score_inputs, raw_inputs, strict_required=False)
        rt = _to_utc_ts(run_time)
        tt = _to_utc_ts(trained_through) if trained_through is not None else (self.trained_through_ or rt)

        X_rt, row_assets, asset_missing = featurize_tracker_inputs(
            self.model_id,
            run_time=rt,
            raw_inputs=raw_inputs,
            score_inputs=score_inputs,
            config=self.config,
        )
        preds = self.predict_matrix(X_rt)
        t_cfg = self.config["tracker"]
        out_name = str(t_cfg["output_name"])

        rows: list[dict[str, Any]] = []
        for aid, val in zip(row_assets, preds):
            fv = float(val) if np.isfinite(val) else 0.0
            rows.append(
                {
                    "run_time": rt,
                    "model_id": self.model_id,
                    "output_name": out_name,
                    "asset_id": aid,
                    "value": fv,
                    "missing_flag": int(asset_missing.get(aid, 0)),
                    "fold_id": fold_id,
                    "trained_through": tt,
                }
            )

        if self.model_id == "P4":
            market_out = str(t_cfg.get("market_output_name", "commodity_market_score"))
            market_aid = str(t_cfg.get("market_asset_id", "COMMODITIES"))
            avail = [r["value"] for r in rows if r["missing_flag"] == 0]
            if avail:
                mkt_val = float(np.mean(avail))
                mkt_miss = 0
            else:
                mkt_val = float(np.mean([r["value"] for r in rows])) if rows else 0.0
                mkt_miss = 1
            rows.append(
                {
                    "run_time": rt,
                    "model_id": self.model_id,
                    "output_name": market_out,
                    "asset_id": market_aid,
                    "value": mkt_val,
                    "missing_flag": mkt_miss,
                    "fold_id": fold_id,
                    "trained_through": tt,
                }
            )

        df = pd.DataFrame(rows)
        df["run_time"] = pd.to_datetime(df["run_time"], utc=True).astype("datetime64[ns, UTC]")
        df["trained_through"] = pd.to_datetime(df["trained_through"], utc=True).astype("datetime64[ns, UTC]")
        df["value"] = df["value"].astype("float64")
        df["missing_flag"] = df["missing_flag"].astype("int8")
        enforce_gap = str(fold_id).lower() != "live"
        validate_scores(df, enforce_oof_gap=enforce_gap, allow_live=not enforce_gap)
        return df

    def model_complexity_summary(self) -> dict[str, Any]:
        tree_count = int(self.model.tree_count_) if self.model is not None else 0
        depth = int(self.config["catboost_params"].get("depth", 5))
        approx_leaves = int(tree_count * (2**depth))
        return {
            "model_id": self.model_id,
            "backend": "catboost",
            "catboost_version": str(catboost.__version__),
            "n_features": len(self.feature_columns_),
            "tree_count": tree_count,
            "approx_max_leaves": approx_leaves,
            "constant_fallback": self._constant_pred is not None,
        }

    def save(self, path: Path | str) -> Path:
        if not self._is_fitted:
            raise RuntimeError(f"Cannot save unfitted tracker baseline {self.model_id}.")
        out_dir = Path(path)
        out_dir.mkdir(parents=True, exist_ok=True)
        has_cbm = self.model is not None
        if has_cbm and self.model is not None:
            self.model.save_model(str(out_dir / "model.cbm"), format="cbm")
        meta = {
            "model_id": self.model_id,
            "config": self.config,
            "feature_columns": self.feature_columns_,
            "constant_pred": self._constant_pred,
            "has_cbm": has_cbm,
            "is_fitted": self._is_fitted,
            "trained_through": self.trained_through_.isoformat() if self.trained_through_ is not None else None,
            "catboost_version": str(catboost.__version__),
        }
        (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return out_dir

    @classmethod
    def load(cls, path: Path | str) -> "CatBoostTrackerBaseline":
        src_dir = Path(path)
        meta_path = src_dir / "metadata.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing metadata.json in {src_dir}.")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        inst = cls(model_id=str(meta["model_id"]), config=meta["config"])
        inst.feature_columns_ = list(meta["feature_columns"])
        inst._constant_pred = meta["constant_pred"]
        inst._is_fitted = bool(meta["is_fitted"])
        tt = meta.get("trained_through")
        inst.trained_through_ = _to_utc_ts(tt) if tt is not None else None
        if meta.get("has_cbm", False):
            cbm_path = src_dir / "model.cbm"
            reg = CatBoostRegressor()
            reg.load_model(str(cbm_path), format="cbm")
            inst.model = reg
        else:
            inst.model = None
        return inst


class P1CatBoostBaseline(CatBoostTrackerBaseline):
    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        super().__init__("P1", config=config)


class P2CatBoostBaseline(CatBoostTrackerBaseline):
    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        super().__init__("P2", config=config)


class P3CatBoostBaseline(CatBoostTrackerBaseline):
    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        super().__init__("P3", config=config)


class P4CatBoostBaseline(CatBoostTrackerBaseline):
    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        super().__init__("P4", config=config)


class P5CatBoostBaseline(CatBoostTrackerBaseline):
    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        super().__init__("P5", config=config)


def build_tracker_baseline(
    model_id: str,
    config: Mapping[str, Any] | None = None,
) -> CatBoostTrackerBaseline:
    cls_map = {
        "P1": P1CatBoostBaseline,
        "P2": P2CatBoostBaseline,
        "P3": P3CatBoostBaseline,
        "P4": P4CatBoostBaseline,
        "P5": P5CatBoostBaseline,
    }
    if model_id not in cls_map:
        raise ValueError(f"Unknown tracker model_id '{model_id}'. Expected one of {TRACKER_IDS}.")
    return cls_map[model_id](config=config)


def train_catboost_tracker_real(
    model_id: str,
    series_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    *,
    scores_df: pd.DataFrame | None = None,
    config: Mapping[str, Any] | None = None,
    max_label_end_time: pd.Timestamp | str | None = None,
    save_dir: Path | str | None = None,
    gate_path: Path | None = None,
) -> tuple[CatBoostTrackerBaseline, dict[str, float]]:
    """Real-data Stage 0 CatBoost tracker training. Hard-locked behind require_data_gate()."""
    require_data_gate(gate_path=gate_path)
    model = build_tracker_baseline(model_id, config=config)
    ds = build_tracker_dataset_from_tables(
        model_id,
        series_df,
        labels_df,
        scores_df=scores_df,
        config=model.config,
        max_label_end_time=max_label_end_time,
        enforce_oof_gap=True,
    )
    metrics = model.fit(ds, gate_path=gate_path, device="cpu")
    if save_dir is not None:
        model.save(save_dir)
    return model, metrics


def train_catboost_tracker_smoke(
    model_id: str,
    series_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    *,
    scores_df: pd.DataFrame | None = None,
    config: Mapping[str, Any] | None = None,
    max_samples: int = 32,
    save_dir: Path | str | None = None,
) -> tuple[CatBoostTrackerBaseline, dict[str, float]]:
    """CPU-only smoke training on fake data (never touches GPU or real data)."""
    enforce_cpu_when_locked("cpu")
    model = build_tracker_baseline(model_id, config=config)
    ds = build_tracker_dataset_from_tables(
        model_id,
        series_df,
        labels_df,
        scores_df=scores_df,
        config=model.config,
        max_samples=max_samples,
        enforce_oof_gap=False,
    )
    metrics = model.fit_smoke(ds)
    if save_dir is not None:
        model.save(save_dir)
    return model, metrics


def train_all_catboost_trackers_real(
    series_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    *,
    scores_df: pd.DataFrame | None = None,
    out_dir: Path | str | None = None,
    gate_path: Path | None = None,
) -> dict[str, tuple[CatBoostTrackerBaseline, dict[str, float]]]:
    """Train all 5 Stage 0 CatBoost trackers on real data. Hard-locked behind require_data_gate()."""
    require_data_gate(gate_path=gate_path)
    results: dict[str, tuple[CatBoostTrackerBaseline, dict[str, float]]] = {}
    for mid in TRACKER_IDS:
        save_p = (Path(out_dir) / mid.lower()) if out_dir is not None else None
        results[mid] = train_catboost_tracker_real(
            mid,
            series_df,
            labels_df,
            scores_df=scores_df,
            save_dir=save_p,
            gate_path=gate_path,
        )
    return results


def train_all_catboost_trackers_smoke(
    series_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    *,
    scores_df: pd.DataFrame | None = None,
    max_samples: int = 32,
    out_dir: Path | str | None = None,
) -> dict[str, tuple[CatBoostTrackerBaseline, dict[str, float]]]:
    """Train all 5 CatBoost trackers in CPU smoke mode on fake data."""
    enforce_cpu_when_locked("cpu")
    results: dict[str, tuple[CatBoostTrackerBaseline, dict[str, float]]] = {}
    for mid in TRACKER_IDS:
        save_p = (Path(out_dir) / mid.lower()) if out_dir is not None else None
        results[mid] = train_catboost_tracker_smoke(
            mid,
            series_df,
            labels_df,
            scores_df=scores_df,
            max_samples=max_samples,
            save_dir=save_p,
        )
    return results
