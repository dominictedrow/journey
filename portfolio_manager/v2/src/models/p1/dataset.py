"""Point-in-time dataset builder and input adapter for Model P1 (TimeXer).

Every Series extraction filters strictly on ``known_time <= run_time`` using
``contracts.asof.filter_pit`` (never ``event_time`` alone). Macro, rate, liquidity,
and earnings inputs collapse revisions to first-published values (earliest ``known_time``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
import torch

from contracts.asof import filter_pit
from contracts.validators import ContractViolationError, _to_utc_ts
from contracts.wiring import WIRING_TABLE

P1_RAW_INPUT_KEYS: tuple[str, ...] = WIRING_TABLE["P1"].raw_inputs
SPY_CANDLE_30M_FIELDS: tuple[str, ...] = ("close_30m", "volume_30m")
SPY_CANDLE_1D_FIELDS: tuple[str, ...] = ("open_1d", "high_1d", "low_1d", "close_1d", "volume_1d")
EXOG_RAW_KEYS: tuple[str, ...] = (
    "commodity_changes",
    "crypto_changes",
    "volume",
    "earnings",
    "interest_rate_movement",
    "global_liquidity",
)


def _get_input_cfg(config: Mapping[str, Any]) -> dict[str, Any]:
    inp = config.get("inputs", config)
    return dict(inp)


def _expected_exog_widths(inp: Mapping[str, Any]) -> dict[str, int]:
    return {
        "commodity_changes": len(inp["commodities"]),
        "crypto_changes": len(inp["cryptos"]),
        "volume": 1,
        "earnings": 1,
        "interest_rate_movement": len(inp["rate_fields"]),
        "global_liquidity": 1,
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


def _safe_log_ratio(num: np.ndarray, den: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute log(num / den) returning (values, missing_mask) with no NaN/Inf."""
    valid = np.isfinite(num) & np.isfinite(den) & (num > 0.0) & (den > 0.0)
    out = np.zeros_like(num, dtype=np.float32)
    out[valid] = np.log(num[valid] / den[valid]).astype(np.float32)
    miss = (~valid).astype(np.float32)
    return out, miss


def _left_pad_2d(
    vals: np.ndarray,
    miss: np.ndarray,
    target_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Align a (T, C) window to (target_len, C) by truncating older rows or left-padding missing."""
    t_len, n_feat = vals.shape
    if t_len >= target_len:
        v = vals[-target_len:].astype(np.float32, copy=True)
        m = miss[-target_len:].astype(np.float32, copy=True)
    else:
        pad = target_len - t_len
        v = np.zeros((target_len, n_feat), dtype=np.float32)
        m = np.ones((target_len, n_feat), dtype=np.float32)
        if t_len > 0:
            v[pad:] = vals
            m[pad:] = miss
    bad = ~np.isfinite(v)
    v[bad] = 0.0
    m[bad] = 1.0
    m = np.clip(m, 0.0, 1.0)
    return v, m


def _extract_spy_30m_features(
    spy_pit: pd.DataFrame,
    len_30m: int,
) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """Extract causal (len_30m, 2) [close_ret_30m, log_vol_chg_30m] features strictly from PIT SPY bars."""
    sub = spy_pit.loc[spy_pit["field"].isin(SPY_CANDLE_30M_FIELDS)]
    if sub.empty:
        return (
            np.zeros((len_30m, 2), dtype=np.float32),
            np.ones((len_30m, 2), dtype=np.float32),
            pd.DatetimeIndex([], tz="UTC"),
        )
    dedup = _dedupe_first_published(sub)
    piv = dedup.pivot_table(index="event_time", columns="field", values="value", aggfunc="last").sort_index()
    known_idx = dedup.groupby("event_time")["known_time"].max().reindex(piv.index)
    # Keep only len_30m + 1 latest bars so first diff is strictly causal without leaking older missingness
    piv = piv.iloc[-(len_30m + 1) :]
    known_idx = known_idx.iloc[-(len_30m + 1) :]
    if len(piv) < 2:
        return (
            np.zeros((len_30m, 2), dtype=np.float32),
            np.ones((len_30m, 2), dtype=np.float32),
            pd.DatetimeIndex(known_idx.dt.tz_convert("UTC")),
        )

    close = piv["close_30m"].to_numpy(dtype=np.float64) if "close_30m" in piv else np.full(len(piv), np.nan)
    vol = piv["volume_30m"].to_numpy(dtype=np.float64) if "volume_30m" in piv else np.full(len(piv), np.nan)

    c_ret, c_miss = _safe_log_ratio(close[1:], close[:-1])
    v_ret, v_miss = _safe_log_ratio(np.maximum(vol[1:], 0.0) + 1.0, np.maximum(vol[:-1], 0.0) + 1.0)
    # Preserve NaN mask for negative/missing original volume
    v_raw_bad = (~np.isfinite(vol[1:])) | (~np.isfinite(vol[:-1])) | (vol[1:] < 0.0) | (vol[:-1] < 0.0)
    v_ret[v_raw_bad] = 0.0
    v_miss[v_raw_bad] = 1.0

    vals = np.stack([c_ret, v_ret], axis=-1)
    miss = np.stack([c_miss, v_miss], axis=-1)
    v_pad, m_pad = _left_pad_2d(vals, miss, len_30m)
    return v_pad, m_pad, pd.DatetimeIndex(known_idx.iloc[1:].dt.tz_convert("UTC"))


def _extract_spy_1d_features(
    spy_pit: pd.DataFrame,
    len_1d: int,
) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """Extract causal (len_1d, 5) [open_rel, high_rel, low_rel, close_ret, log_vol_chg] features."""
    sub = spy_pit.loc[spy_pit["field"].isin(SPY_CANDLE_1D_FIELDS)]
    if sub.empty:
        return (
            np.zeros((len_1d, 5), dtype=np.float32),
            np.ones((len_1d, 5), dtype=np.float32),
            pd.DatetimeIndex([], tz="UTC"),
        )
    dedup = _dedupe_first_published(sub)
    piv = dedup.pivot_table(index="event_time", columns="field", values="value", aggfunc="last").sort_index()
    known_idx = dedup.groupby("event_time")["known_time"].max().reindex(piv.index)
    piv = piv.iloc[-(len_1d + 1) :]
    known_idx = known_idx.iloc[-(len_1d + 1) :]
    if len(piv) < 2:
        return (
            np.zeros((len_1d, 5), dtype=np.float32),
            np.ones((len_1d, 5), dtype=np.float32),
            pd.DatetimeIndex(known_idx.dt.tz_convert("UTC")),
        )

    def _col(name: str) -> np.ndarray:
        return piv[name].to_numpy(dtype=np.float64) if name in piv else np.full(len(piv), np.nan)

    op = _col("open_1d")
    hi = _col("high_1d")
    lo = _col("low_1d")
    cl = _col("close_1d")
    vo = _col("volume_1d")

    o_rel, o_m = _safe_log_ratio(op[1:], cl[:-1])
    h_rel, h_m = _safe_log_ratio(hi[1:], cl[1:])
    l_rel, l_m = _safe_log_ratio(lo[1:], cl[1:])
    c_ret, c_m = _safe_log_ratio(cl[1:], cl[:-1])
    v_ret, v_m = _safe_log_ratio(np.maximum(vo[1:], 0.0) + 1.0, np.maximum(vo[:-1], 0.0) + 1.0)
    v_raw_bad = (~np.isfinite(vo[1:])) | (~np.isfinite(vo[:-1])) | (vo[1:] < 0.0) | (vo[:-1] < 0.0)
    v_ret[v_raw_bad] = 0.0
    v_m[v_raw_bad] = 1.0

    vals = np.stack([o_rel, h_rel, l_rel, c_ret, v_ret], axis=-1)
    miss = np.stack([o_m, h_m, l_m, c_m, v_m], axis=-1)
    v_pad, m_pad = _left_pad_2d(vals, miss, len_1d)
    return v_pad, m_pad, pd.DatetimeIndex(known_idx.iloc[1:].dt.tz_convert("UTC"))


def _asof_feature_on_grid(
    obs_df: pd.DataFrame,
    grid_times: pd.DatetimeIndex,
    *,
    transform: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Map a single (asset_id, field) PIT series onto grid_times strictly via known_time <= grid_time."""
    target_len = len(grid_times)
    if target_len == 0 or obs_df.empty:
        return np.zeros(target_len, dtype=np.float32), np.ones(target_len, dtype=np.float32)

    dedup = _dedupe_first_published(obs_df).sort_values(["event_time", "known_time"]).reset_index(drop=True)
    raw_vals = pd.to_numeric(dedup["value"], errors="coerce").to_numpy(dtype=np.float64)
    if transform == "log_ret":
        if len(raw_vals) < 2:
            return np.zeros(target_len, dtype=np.float32), np.ones(target_len, dtype=np.float32)
        feat, _ = _safe_log_ratio(raw_vals[1:], raw_vals[:-1])
        feat_arr = feat.astype(np.float64)
        valid_mask = np.isfinite(raw_vals[1:]) & np.isfinite(raw_vals[:-1]) & (raw_vals[1:] > 0) & (raw_vals[:-1] > 0)
        feat_arr[~valid_mask] = np.nan
        kt = dedup["known_time"].iloc[1:].reset_index(drop=True)
    elif transform == "log_vol_chg":
        if len(raw_vals) < 2:
            return np.zeros(target_len, dtype=np.float32), np.ones(target_len, dtype=np.float32)
        num = np.maximum(raw_vals[1:], 0.0) + 1.0
        den = np.maximum(raw_vals[:-1], 0.0) + 1.0
        feat, _ = _safe_log_ratio(num, den)
        feat_arr = feat.astype(np.float64)
        bad = (~np.isfinite(raw_vals[1:])) | (~np.isfinite(raw_vals[:-1])) | (raw_vals[1:] < 0) | (raw_vals[:-1] < 0)
        feat_arr[bad] = np.nan
        kt = dedup["known_time"].iloc[1:].reset_index(drop=True)
    elif transform == "diff":
        if len(raw_vals) < 2:
            return np.zeros(target_len, dtype=np.float32), np.ones(target_len, dtype=np.float32)
        feat_arr = raw_vals[1:] - raw_vals[:-1]
        kt = dedup["known_time"].iloc[1:].reset_index(drop=True)
    elif transform == "level":
        feat_arr = raw_vals
        kt = dedup["known_time"].reset_index(drop=True)
    else:
        raise ValueError(f"Unknown transform '{transform}'.")

    # Ensure strictly monotonic known_time for merge_asof (latest event_time wins ties)
    src_df = (
        pd.DataFrame({"known_time": kt, "feat": feat_arr})
        .dropna(subset=["known_time"])
        .sort_values("known_time", kind="mergesort")
        .drop_duplicates(subset=["known_time"], keep="last")
        .reset_index(drop=True)
    )
    if src_df.empty:
        return np.zeros(target_len, dtype=np.float32), np.ones(target_len, dtype=np.float32)

    grid_df = pd.DataFrame({"grid_time": grid_times}).sort_values("grid_time").reset_index(drop=True)
    merged = pd.merge_asof(
        grid_df,
        src_df,
        left_on="grid_time",
        right_on="known_time",
        direction="backward",
    )
    arr = merged["feat"].to_numpy(dtype=np.float64)
    valid = np.isfinite(arr)
    out_v = np.zeros(target_len, dtype=np.float32)
    out_m = np.ones(target_len, dtype=np.float32)
    out_v[valid] = arr[valid].astype(np.float32)
    out_m[valid] = 0.0
    return out_v, out_m


def extract_p1_raw_inputs_from_series(
    series_df: pd.DataFrame,
    run_time: pd.Timestamp | str,
    config: Mapping[str, Any],
) -> dict[str, pd.DataFrame]:
    """Slice a master SERIES_SCHEMA DataFrame into P1's exact 7 wiring-table raw inputs at run_time."""
    rt = _to_utc_ts(run_time)
    pit = filter_pit(series_df, rt, time_col="known_time", reject_future=False)
    inp = _get_input_cfg(config)
    asset_id = str(config.get("asset_id", "SPY"))

    spy_fields = set(SPY_CANDLE_30M_FIELDS) | set(SPY_CANDLE_1D_FIELDS)
    commodities = set(inp["commodities"])
    cryptos = set(inp["cryptos"])
    rate_fields = set(inp["rate_fields"])
    vol_field = str(inp["volume_field"])
    earn_field = str(inp["earnings_field"])
    liq_field = str(inp["global_liquidity_field"])

    if pit.empty:
        empty = pit.copy()
        return {k: empty.copy() for k in P1_RAW_INPUT_KEYS}

    return {
        "spy_candles": pit.loc[(pit["asset_id"] == asset_id) & (pit["field"].isin(spy_fields))].copy(),
        "commodity_changes": pit.loc[(pit["asset_id"].isin(commodities)) & (pit["field"] == "close_1d")].copy(),
        "crypto_changes": pit.loc[(pit["asset_id"].isin(cryptos)) & (pit["field"] == "close_1d")].copy(),
        "volume": pit.loc[(pit["asset_id"] == asset_id) & (pit["field"] == vol_field)].copy(),
        "earnings": pit.loc[(pit["asset_id"] == asset_id) & (pit["field"] == earn_field)].copy(),
        "interest_rate_movement": pit.loc[(pit["asset_id"] == "MACRO") & (pit["field"].isin(rate_fields))].copy(),
        "global_liquidity": pit.loc[(pit["asset_id"] == "MACRO") & (pit["field"] == liq_field)].copy(),
    }


def _coerce_array_2d_or_3d(
    value: Any,
    target_len: int,
    expected_width: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert None / ndarray / Tensor into (B, target_len, expected_width) float32 (vals, mask)."""
    if value is None:
        return (
            np.zeros((1, target_len, expected_width), dtype=np.float32),
            np.ones((1, target_len, expected_width), dtype=np.float32),
        )
    if isinstance(value, torch.Tensor):
        arr = value.detach().cpu().to(torch.float32).numpy()
    else:
        arr = np.asarray(value, dtype=np.float32)

    if arr.size == 0:
        return (
            np.zeros((1, target_len, expected_width), dtype=np.float32),
            np.ones((1, target_len, expected_width), dtype=np.float32),
        )
    if arr.ndim == 1:
        if arr.shape[0] == expected_width:
            arr = np.repeat(arr[None, None, :], target_len, axis=1)
        elif expected_width == 1:
            arr = arr[None, :, None]
        else:
            raise ValueError(f"Expected width {expected_width}, got 1D shape {arr.shape}.")
    elif arr.ndim == 2:
        if arr.shape[1] == expected_width:
            arr = arr[None, :, :]
        elif expected_width == 1 and arr.shape[1] == target_len:
            arr = arr[:, :, None]
        elif arr.shape[1] != expected_width:
            raise ValueError(f"Expected last dim {expected_width}, got 2D shape {arr.shape}.")
    elif arr.ndim == 3:
        if arr.shape[2] != expected_width:
            raise ValueError(f"Expected last dim {expected_width}, got 3D shape {arr.shape}.")
    else:
        raise ValueError(f"Unsupported input ndim={arr.ndim} for shape {arr.shape}.")

    batch_size = arr.shape[0]
    out_v = np.zeros((batch_size, target_len, expected_width), dtype=np.float32)
    out_m = np.ones((batch_size, target_len, expected_width), dtype=np.float32)
    for b in range(batch_size):
        miss_b = (~np.isfinite(arr[b])).astype(np.float32)
        vb, mb = _left_pad_2d(np.nan_to_num(arr[b], nan=0.0, posinf=0.0, neginf=0.0), miss_b, target_len)
        out_v[b] = vb
        out_m[b] = mb
    return out_v, out_m


def _build_grid_times(
    spy_grid: pd.DatetimeIndex,
    raw_inputs: Mapping[str, Any],
    run_time: pd.Timestamp | None,
    exog_len: int,
) -> pd.DatetimeIndex:
    if len(spy_grid) > 0:
        if len(spy_grid) >= exog_len:
            return spy_grid[-exog_len:]
        return spy_grid
    # Fallback when SPY daily bars are missing: pull known_times from any available exogenous DataFrame
    fallback_times: list[pd.Series] = []
    for k in EXOG_RAW_KEYS:
        val = raw_inputs.get(k)
        if isinstance(val, pd.DataFrame) and not val.empty and "known_time" in val.columns:
            fallback_times.append(val["known_time"])
    if fallback_times:
        uniq = pd.DatetimeIndex(pd.to_datetime(pd.concat(fallback_times).unique(), utc=True)).sort_values()
        if run_time is not None:
            uniq = uniq[uniq <= run_time]
        if len(uniq) > 0:
            return uniq[-exog_len:]
    if run_time is not None:
        return pd.DatetimeIndex([run_time], tz="UTC")
    return pd.DatetimeIndex([], tz="UTC")


def raw_inputs_to_tensors(
    raw_inputs: Mapping[str, Any],
    *,
    config: Mapping[str, Any],
    run_time: pd.Timestamp | str | None = None,
) -> dict[str, torch.Tensor]:
    """Convert P1's 7 wiring-table raw inputs (DataFrames, arrays/tensors, or None) to model tensors."""
    inp = _get_input_cfg(config)
    len_30m = int(inp["len_30m"])
    len_1d = int(inp["len_1d"])
    exog_len = int(inp["exog_len"])
    c_30m = int(inp["in_features_30m"])
    c_1d = int(inp["in_features_1d"])
    widths = _expected_exog_widths(inp)
    total_exog = sum(widths.values())
    if total_exog != int(inp["n_exog"]):
        raise ValueError(f"Configured n_exog={inp['n_exog']} does not match sum of exogenous widths={total_exog}.")

    rt = _to_utc_ts(run_time) if run_time is not None else None
    has_df = any(isinstance(raw_inputs.get(k), pd.DataFrame) for k in P1_RAW_INPUT_KEYS)
    if has_df and rt is None:
        raise ContractViolationError("run_time (UTC) is required when passing DataFrame raw_inputs to P1.")

    def _pit_df(val: pd.DataFrame) -> pd.DataFrame:
        assert rt is not None
        return filter_pit(val, rt, time_col="known_time", reject_future=False)

    # 1. Endogenous SPY candles
    spy_raw = raw_inputs.get("spy_candles")
    spy_grid = pd.DatetimeIndex([], tz="UTC")
    if isinstance(spy_raw, pd.DataFrame):
        spy_pit = _pit_df(spy_raw)
        v30, m30, _ = _extract_spy_30m_features(spy_pit, len_30m)
        v1d, m1d, spy_grid = _extract_spy_1d_features(spy_pit, len_1d)
        x_30m_np, m_30m_np = v30[None, :, :], m30[None, :, :]
        x_1d_np, m_1d_np = v1d[None, :, :], m1d[None, :, :]
    elif isinstance(spy_raw, Mapping):
        x_30m_np, m_30m_np = _coerce_array_2d_or_3d(spy_raw.get("candles_30m"), len_30m, c_30m)
        x_1d_np, m_1d_np = _coerce_array_2d_or_3d(spy_raw.get("candles_1d"), len_1d, c_1d)
        if x_30m_np.shape[0] != x_1d_np.shape[0]:
            if spy_raw.get("candles_30m") is None:
                bsz = x_1d_np.shape[0]
                x_30m_np = np.zeros((bsz, len_30m, c_30m), dtype=np.float32)
                m_30m_np = np.ones((bsz, len_30m, c_30m), dtype=np.float32)
            elif spy_raw.get("candles_1d") is None:
                bsz = x_30m_np.shape[0]
                x_1d_np = np.zeros((bsz, len_1d, c_1d), dtype=np.float32)
                m_1d_np = np.ones((bsz, len_1d, c_1d), dtype=np.float32)
            else:
                raise ValueError(
                    f"Batch mismatch between candles_30m ({x_30m_np.shape[0]}) "
                    f"and candles_1d ({x_1d_np.shape[0]})."
                )
    elif spy_raw is None:
        x_30m_np = np.zeros((1, len_30m, c_30m), dtype=np.float32)
        m_30m_np = np.ones((1, len_30m, c_30m), dtype=np.float32)
        x_1d_np = np.zeros((1, len_1d, c_1d), dtype=np.float32)
        m_1d_np = np.ones((1, len_1d, c_1d), dtype=np.float32)
    else:
        raise TypeError(f"Unsupported spy_candles type: {type(spy_raw)!r}")

    batch_size = x_1d_np.shape[0]

    # 2. Exogenous covariates mapped onto grid_times (for DataFrames) or aligned directly (for arrays)
    grid_times = _build_grid_times(spy_grid, raw_inputs, rt, exog_len) if has_df else pd.DatetimeIndex([], tz="UTC")
    exog_val_parts: list[np.ndarray] = []
    exog_mask_parts: list[np.ndarray] = []

    def _df_to_group(
        df: pd.DataFrame,
        specs: list[tuple[str | None, str, str]],
    ) -> tuple[np.ndarray, np.ndarray]:
        pit = _pit_df(df)
        cols_v: list[np.ndarray] = []
        cols_m: list[np.ndarray] = []
        for aid, fld, xform in specs:
            if pit.empty:
                sub = pit
            else:
                mask = pit["field"] == fld
                if aid is not None:
                    mask = mask & (pit["asset_id"] == aid)
                sub = pit.loc[mask]
            gv, gm = _asof_feature_on_grid(sub, grid_times, transform=xform)
            pv, pm = _left_pad_2d(gv[:, None], gm[:, None], exog_len)
            cols_v.append(pv[:, 0])
            cols_m.append(pm[:, 0])
        grp_v = np.stack(cols_v, axis=-1)[None, :, :]
        grp_m = np.stack(cols_m, axis=-1)[None, :, :]
        if batch_size > 1:
            grp_v = np.repeat(grp_v, batch_size, axis=0)
            grp_m = np.repeat(grp_m, batch_size, axis=0)
        return grp_v, grp_m

    group_specs: dict[str, list[tuple[str | None, str, str]]] = {
        "commodity_changes": [(c, "close_1d", "log_ret") for c in inp["commodities"]],
        "crypto_changes": [(c, "close_1d", "log_ret") for c in inp["cryptos"]],
        "volume": [(str(config.get("asset_id", "SPY")), str(inp["volume_field"]), "log_vol_chg")],
        "earnings": [(str(config.get("asset_id", "SPY")), str(inp["earnings_field"]), "level")],
        "interest_rate_movement": [("MACRO", r, "diff") for r in inp["rate_fields"]],
        "global_liquidity": [("MACRO", str(inp["global_liquidity_field"]), "diff")],
    }

    for key in EXOG_RAW_KEYS:
        val = raw_inputs.get(key)
        w = widths[key]
        if isinstance(val, pd.DataFrame):
            gv, gm = _df_to_group(val, group_specs[key])
        elif val is None:
            gv = np.zeros((batch_size, exog_len, w), dtype=np.float32)
            gm = np.ones((batch_size, exog_len, w), dtype=np.float32)
        else:
            gv, gm = _coerce_array_2d_or_3d(val, exog_len, w)
            if gv.shape[0] == 1 and batch_size > 1:
                gv = np.repeat(gv, batch_size, axis=0)
                gm = np.repeat(gm, batch_size, axis=0)
            elif gv.shape[0] != batch_size:
                raise ValueError(f"Batch mismatch for '{key}': got {gv.shape[0]}, expected {batch_size}.")
        exog_val_parts.append(gv)
        exog_mask_parts.append(gm)

    x_exog_np = np.concatenate(exog_val_parts, axis=-1)
    m_exog_np = np.concatenate(exog_mask_parts, axis=-1)

    spy_30m_all_miss = (m_30m_np >= 0.5).all(axis=(1, 2))
    spy_1d_all_miss = (m_1d_np >= 0.5).all(axis=(1, 2))
    spy_missing_np = spy_30m_all_miss & spy_1d_all_miss

    return {
        "x_30m": torch.from_numpy(x_30m_np),
        "m_30m": torch.from_numpy(m_30m_np),
        "x_1d": torch.from_numpy(x_1d_np),
        "m_1d": torch.from_numpy(m_1d_np),
        "x_exog": torch.from_numpy(x_exog_np),
        "m_exog": torch.from_numpy(m_exog_np),
        "spy_missing": torch.from_numpy(spy_missing_np),
    }


def build_p1_dataset_from_tables(
    series_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    config: Mapping[str, Any],
    *,
    max_samples: int | None = None,
    max_label_end_time: pd.Timestamp | str | None = None,
) -> dict[str, Any]:
    """Build strictly causal stacked tensors and targets from SERIES + LABELS tables."""
    asset_id = str(config.get("asset_id", "SPY"))
    label_name = str(config.get("label_name", "scaled_5d_return"))
    lbl = labels_df.loc[
        (labels_df["asset_id"] == asset_id) & (labels_df["label_name"] == label_name)
    ].copy()
    if max_label_end_time is not None:
        end_ts = _to_utc_ts(max_label_end_time)
        lbl = lbl.loc[lbl["label_end_time"] <= end_ts].copy()
    lbl = lbl.dropna(subset=["value"]).sort_values("run_time").reset_index(drop=True)
    if max_samples is not None:
        lbl = lbl.iloc[:max_samples].reset_index(drop=True)
    if lbl.empty:
        raise ValueError(f"No valid labels found for asset_id={asset_id}, label_name={label_name}.")

    batches: list[dict[str, torch.Tensor]] = []
    run_times: list[pd.Timestamp] = []
    for row in lbl.itertuples(index=False):
        rt = pd.Timestamp(row.run_time).tz_convert("UTC")
        raw_inp = extract_p1_raw_inputs_from_series(series_df, rt, config)
        batches.append(raw_inputs_to_tensors(raw_inp, config=config, run_time=rt))
        run_times.append(rt)

    targets = torch.tensor(lbl["value"].to_numpy(dtype=np.float32), dtype=torch.float32)
    out: dict[str, Any] = {
        key: torch.cat([b[key] for b in batches], dim=0)
        for key in ("x_30m", "m_30m", "x_1d", "m_1d", "x_exog", "m_exog", "spy_missing")
    }
    out["y"] = targets
    out["run_times"] = pd.DatetimeIndex(run_times, tz="UTC")
    out["trained_through"] = pd.Timestamp(lbl["label_end_time"].max()).tz_convert("UTC")
    return out
