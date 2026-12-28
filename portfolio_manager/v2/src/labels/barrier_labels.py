"""Strictly causal triple-barrier label builders conforming to LABELS_SCHEMA (Model O1).

Barrier rules:
- Entry price is the daily close at ``entry_event_time`` (known at ``run_time``).
- Daily volatility ``sigma_d`` is trailing realized daily return std (``vol_window=20``,
  ``ddof=1``, floored at ``min_daily_vol=0.005``) computed strictly from rows with
  ``known_time <= run_time`` (NO ``bfill()``, NO future volatility).
- Starting levels from ``configs/rules.yaml``:
    * ``take_profit_daily_vol_mult = 2.8``
    * ``stop_loss_daily_vol_mult = 1.4``
    * Horizon: 10 XNYS trading days (stocks/commodities) or 14 calendar days (crypto).
- Conservative intrabar ordering on every future bar strictly after entry:
    1. Gap-through check at bar ``open`` first (if open gaps past SL -> SL; else if
       open gaps past TP -> TP).
    2. Intrabar ``high``/``low`` check with conservative **SL-first** tie-breaking when
       both barriers are breached inside the same bar.
    3. If neither barrier is hit through the horizon end bar -> timeout (``0.0``).
- Returns ``+1.0`` (TP hit first), ``-1.0`` (SL hit first), or ``0.0`` (timeout), with
  exact ``label_end_time`` strictly after ``run_time`` and at most the horizon end bar.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd

from contracts.calendar import get_xnys
from contracts.schemas import coerce_utc_timestamps
from contracts.validators import _to_utc_ts
from src.labels.price_labels import (
    _empty_labels_df,
    _finalize_labels,
    _utc_ny_dates,
    compute_causal_vol_vector,
    is_crypto_asset,
    load_assets_config,
    load_rules_config,
)

Side = Literal["long", "short"]


def evaluate_triple_barrier_path(
    *,
    entry_price: float,
    daily_vol: float,
    future_open: np.ndarray,
    future_high: np.ndarray,
    future_low: np.ndarray,
    future_event_ns: np.ndarray,
    side: Side = "long",
    tp_mult: float = 2.8,
    sl_mult: float = 1.4,
) -> tuple[float, pd.Timestamp]:
    """Evaluate a single triple-barrier trajectory with gap-through and SL-first tie-breaking.

    All arrays must contain ONLY future bars strictly after entry, ordered ascending by time,
    ending at the horizon end bar.
    """
    if entry_price <= 0.0 or not np.isfinite(entry_price):
        raise ValueError(f"entry_price must be finite and > 0, got {entry_price}.")
    if daily_vol <= 0.0 or not np.isfinite(daily_vol):
        raise ValueError(f"daily_vol must be finite and > 0, got {daily_vol}.")
    if len(future_event_ns) == 0:
        raise ValueError("future_event_ns must be non-empty.")

    if side == "long":
        tp_level = entry_price * (1.0 + tp_mult * daily_vol)
        sl_level = entry_price * (1.0 - sl_mult * daily_vol)
        for j in range(len(future_event_ns)):
            op = float(future_open[j])
            hi = float(future_high[j])
            lo = float(future_low[j])
            end_ts = pd.Timestamp(int(future_event_ns[j]), unit="ns", tz="UTC")
            # 1. Overnight gap-through check at open takes precedence over intrabar recovery.
            if np.isfinite(op):
                if op <= sl_level:
                    return -1.0, end_ts
                if op >= tp_level:
                    return 1.0, end_ts
            # 2. Intrabar high/low check with conservative SL-first tie-breaking.
            hit_sl = np.isfinite(lo) and lo <= sl_level
            hit_tp = np.isfinite(hi) and hi >= tp_level
            if hit_sl:
                return -1.0, end_ts
            if hit_tp:
                return 1.0, end_ts
    elif side == "short":
        tp_level = entry_price * (1.0 - tp_mult * daily_vol)
        sl_level = entry_price * (1.0 + sl_mult * daily_vol)
        for j in range(len(future_event_ns)):
            op = float(future_open[j])
            hi = float(future_high[j])
            lo = float(future_low[j])
            end_ts = pd.Timestamp(int(future_event_ns[j]), unit="ns", tz="UTC")
            # 1. Overnight gap-through check at open.
            if np.isfinite(op):
                if op >= sl_level:
                    return -1.0, end_ts
                if op <= tp_level:
                    return 1.0, end_ts
            # 2. Intrabar high/low check with conservative SL-first tie-breaking.
            hit_sl = np.isfinite(hi) and hi >= sl_level
            hit_tp = np.isfinite(lo) and lo <= tp_level
            if hit_sl:
                return -1.0, end_ts
            if hit_tp:
                return 1.0, end_ts
    else:
        raise ValueError(f"Unsupported side '{side}'; expected 'long' or 'short'.")

    timeout_ts = pd.Timestamp(int(future_event_ns[-1]), unit="ns", tz="UTC")
    return 0.0, timeout_ts


def _build_asset_ohlc_arrays(
    asset_df: pd.DataFrame,
    *,
    open_field: str = "open_1d",
    high_field: str = "high_1d",
    low_field: str = "low_1d",
    close_field: str = "close_1d",
) -> tuple[pd.DataFrame, pd.DataFrame, bool]:
    """Return ``(ohlc_df, raw_close_df, is_monotone_pit)`` sorted by UTC ``event_time``."""
    raw_close = asset_df.loc[asset_df["field"] == close_field].copy()
    if raw_close.empty:
        return pd.DataFrame(), raw_close, True

    has_dups = bool(raw_close["event_time"].duplicated().any())
    ordered_close = raw_close.sort_values(["event_time", "known_time", "source", "value"])
    latest_close = ordered_close.drop_duplicates(subset=["event_time"], keep="last").reset_index(drop=True)
    known_ns = latest_close["known_time"].astype("int64").to_numpy()
    is_mono = (not has_dups) and bool(np.all(known_ns[1:] >= known_ns[:-1]))

    wanted = {open_field, high_field, low_field, close_field}
    sub = asset_df.loc[asset_df["field"].isin(wanted)]
    latest_all = (
        sub.sort_values(["event_time", "known_time", "source", "value"])
        .drop_duplicates(subset=["event_time", "field"], keep="last")
    )
    piv = latest_all.pivot(index="event_time", columns="field", values="value").sort_index()
    idx = pd.DatetimeIndex(latest_close["event_time"])
    piv = piv.reindex(idx)

    close_arr = latest_close["value"].to_numpy(dtype=np.float64)
    open_arr = piv[open_field].to_numpy(dtype=np.float64) if open_field in piv.columns else close_arr.copy()
    high_arr = piv[high_field].to_numpy(dtype=np.float64) if high_field in piv.columns else close_arr.copy()
    low_arr = piv[low_field].to_numpy(dtype=np.float64) if low_field in piv.columns else close_arr.copy()

    open_arr = np.where(np.isfinite(open_arr) & (open_arr > 0.0), open_arr, close_arr)
    high_arr = np.where(np.isfinite(high_arr) & (high_arr > 0.0), high_arr, np.maximum(open_arr, close_arr))
    low_arr = np.where(np.isfinite(low_arr) & (low_arr > 0.0), low_arr, np.minimum(open_arr, close_arr))

    ohlc = pd.DataFrame(
        {
            "event_time": idx,
            "known_time": pd.DatetimeIndex(latest_close["known_time"]),
            "open": open_arr,
            "high": high_arr,
            "low": low_arr,
            "close": close_arr,
        }
    )
    return ohlc, raw_close, is_mono


def build_barrier_labels(
    series_df: pd.DataFrame,
    *,
    assets_cfg: dict[str, Any] | None = None,
    rules_cfg: dict[str, Any] | None = None,
    side: Side = "long",
    tp_mult: float | None = None,
    sl_mult: float | None = None,
    equity_horizon_td: int | None = None,
    crypto_horizon_cd: int | None = None,
    vol_window: int = 20,
    min_daily_vol: float = 0.005,
    close_field: str = "close_1d",
    open_field: str = "open_1d",
    high_field: str = "high_1d",
    low_field: str = "low_1d",
    run_times: pd.DatetimeIndex | list[pd.Timestamp] | None = None,
    require_full_horizon: bool = True,
    max_match_lag_days: int = 5,
    label_name_override: str | None = None,
) -> pd.DataFrame:
    """Build strictly causal triple-barrier labels conforming to ``LABELS_SCHEMA``.

    Default label names:
      - ``side="long"``: ``triple_barrier_10d`` (stocks/commodities), ``triple_barrier_14d`` (crypto)
      - ``side="short"``: ``triple_barrier_10d_short`` (stocks/commodities), ``triple_barrier_14d_short`` (crypto)
    """
    if series_df is None or series_df.empty:
        return _empty_labels_df()

    a_cfg = assets_cfg if assets_cfg is not None else load_assets_config()
    r_cfg = rules_cfg if rules_cfg is not None else load_rules_config()
    crypto_set = set(str(x) for x in a_cfg["crypto_core"]) | set(str(x) for x in a_cfg["crypto_alts_candidates"])

    eff_tp = float(tp_mult) if tp_mult is not None else float(r_cfg["starting_exit_levels"]["take_profit_daily_vol_mult"])
    eff_sl = float(sl_mult) if sl_mult is not None else float(r_cfg["starting_exit_levels"]["stop_loss_daily_vol_mult"])
    eq_h = int(equity_horizon_td) if equity_horizon_td is not None else int(r_cfg["holding"]["equity_long_horizon_trading_days"])
    cr_h = int(crypto_horizon_cd) if crypto_horizon_cd is not None else int(r_cfg["holding"]["crypto_long_horizon_calendar_days"])

    wanted_fields = {open_field, high_field, low_field, close_field}
    sub_all = series_df.loc[series_df["field"].isin(wanted_fields)].copy()
    if sub_all.empty:
        return _empty_labels_df()
    sub_all = coerce_utc_timestamps(sub_all, ("event_time", "known_time"))
    sub_all["value"] = pd.to_numeric(sub_all["value"], errors="coerce")
    sub_all = sub_all.loc[np.isfinite(sub_all["value"]) & (sub_all["value"] > 0.0)]
    if sub_all.empty:
        return _empty_labels_df()

    explicit_rts: pd.DatetimeIndex | None = None
    if run_times is not None:
        explicit_rts = pd.DatetimeIndex([_to_utc_ts(rt) for rt in run_times], tz="UTC").sort_values().unique()

    all_assets = sorted(sub_all["asset_id"].astype(str).unique())
    rows: list[dict[str, Any]] = []
    cal = get_xnys()
    all_sessions = cal.sessions

    for asset_id in all_assets:
        asset_df = sub_all.loc[sub_all["asset_id"] == asset_id]
        ohlc, raw_close, is_mono = _build_asset_ohlc_arrays(
            asset_df,
            open_field=open_field,
            high_field=high_field,
            low_field=low_field,
            close_field=close_field,
        )
        if len(ohlc) < 2:
            continue
        crypto = is_crypto_asset(asset_id, crypto_set)
        horizon = cr_h if crypto else eq_h
        if label_name_override is not None:
            label_name = label_name_override
        elif side == "long":
            label_name = f"triple_barrier_{cr_h}d" if crypto else f"triple_barrier_{eq_h}d"
        else:
            label_name = f"triple_barrier_{cr_h}d_short" if crypto else f"triple_barrier_{eq_h}d_short"

        event_ts = pd.DatetimeIndex(ohlc["event_time"])
        known_ts = pd.DatetimeIndex(ohlc["known_time"])
        ny_dates = _utc_ny_dates(event_ts)
        event_ns = event_ts.astype("int64").to_numpy()
        known_ns = known_ts.astype("int64").to_numpy()
        open_arr = ohlc["open"].to_numpy(dtype=np.float64)
        high_arr = ohlc["high"].to_numpy(dtype=np.float64)
        low_arr = ohlc["low"].to_numpy(dtype=np.float64)
        close_arr = ohlc["close"].to_numpy(dtype=np.float64)

        if explicit_rts is None:
            entry_indices = np.arange(len(ohlc), dtype=np.int64)
            run_ns_arr = np.maximum(event_ns, known_ns)
        else:
            rt_ns_raw = explicit_rts.astype("int64").to_numpy()
            if is_mono:
                pos_arr = np.searchsorted(known_ns, rt_ns_raw, side="right") - 1
            else:
                pos_list = []
                for rns in rt_ns_raw:
                    rt_ts = pd.Timestamp(int(rns), unit="ns", tz="UTC")
                    avail = raw_close.loc[raw_close["known_time"] <= rt_ts]
                    if avail.empty:
                        pos_list.append(-1)
                    else:
                        latest_ev = avail["event_time"].max()
                        idx_hit = int(event_ts.searchsorted(latest_ev, side="left"))
                        pos_list.append(idx_hit if idx_hit < len(event_ts) and event_ts[idx_hit] == latest_ev else -1)
                pos_arr = np.asarray(pos_list, dtype=np.int64)
            keep = pos_arr >= 0
            entry_indices = pos_arr[keep]
            run_ns_arr = rt_ns_raw[keep]
            if len(entry_indices) == 0:
                continue

        causal_vol = compute_causal_vol_vector(
            close_arr,
            known_ns,
            run_ns_arr,
            raw_close,
            is_monotone_pit=is_mono,
            vol_window=vol_window,
            min_daily_vol=min_daily_vol,
            close_field=close_field,
        )

        if not crypto:
            ny_pos_all = all_sessions.searchsorted(ny_dates, side="right")

        for k in range(len(entry_indices)):
            i = int(entry_indices[k])
            vol_now = float(causal_vol[k])
            if not np.isfinite(vol_now) or vol_now <= 0.0:
                continue
            rns = int(run_ns_arr[k])
            rt = pd.Timestamp(rns, unit="ns", tz="UTC")
            entry_ev = event_ts[i]
            entry_price = float(close_arr[i])
            if not is_mono:
                avail_e = raw_close.loc[(raw_close["event_time"] == entry_ev) & (raw_close["known_time"] <= rt)]
                if avail_e.empty:
                    continue
                entry_price = float(avail_e.sort_values(["known_time", "source", "value"])["value"].iloc[-1])
            if entry_price <= 0.0 or not np.isfinite(entry_price):
                continue

            # Determine horizon end bar index
            if crypto:
                target_ts = entry_ev + pd.Timedelta(days=horizon)
                end_pos = int(event_ts.searchsorted(target_ts, side="left"))
                if end_pos >= len(event_ts):
                    if require_full_horizon:
                        continue
                    end_pos = len(event_ts) - 1
                elif (event_ts[end_pos] - target_ts) > pd.Timedelta(days=min(max_match_lag_days, 2)):
                    if require_full_horizon:
                        continue
                    # Cap strictly at bars on or before target_ts
                    end_pos = int(event_ts.searchsorted(target_ts, side="right")) - 1
            else:
                t_idx = int(ny_pos_all[i]) + horizon - 1
                if t_idx >= len(all_sessions):
                    continue
                target_ny = all_sessions[t_idx]
                end_pos = int(ny_dates.searchsorted(target_ny, side="left"))
                if end_pos >= len(event_ts):
                    if require_full_horizon:
                        continue
                    end_pos = len(event_ts) - 1
                elif (ny_dates[end_pos] - target_ny).days > max_match_lag_days:
                    if require_full_horizon:
                        continue
                    end_pos = int(ny_dates.searchsorted(target_ny, side="right")) - 1

            # Slice strictly future bars: after entry bar i AND event_time > run_time
            start_pos = max(i + 1, int(np.searchsorted(event_ns, rns, side="right")))
            if start_pos > end_pos:
                continue

            val, end_ts = evaluate_triple_barrier_path(
                entry_price=entry_price,
                daily_vol=vol_now,
                future_open=open_arr[start_pos : end_pos + 1],
                future_high=high_arr[start_pos : end_pos + 1],
                future_low=low_arr[start_pos : end_pos + 1],
                future_event_ns=event_ns[start_pos : end_pos + 1],
                side=side,
                tp_mult=eff_tp,
                sl_mult=eff_sl,
            )
            if end_ts <= rt:
                continue

            rows.append(
                {
                    "asset_id": asset_id,
                    "run_time": rt,
                    "label_name": label_name,
                    "value": val,
                    "label_end_time": end_ts,
                }
            )

    return _finalize_labels(rows)


__all__ = ["build_barrier_labels", "evaluate_triple_barrier_path"]
