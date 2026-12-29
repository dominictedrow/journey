"""Strictly causal PIT dataset builder, OB dual-mode encoder, and scalers for Model O3."""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from contracts.asof import filter_pit, slice_order_book_pit
from contracts.validators import _to_utc_ts, validate_scores, validate_series
from contracts.wiring import WIRING_TABLE, validate_wiring_inputs
from src.paths import CONFIGS_DIR

DEFAULT_O3_CONFIG_PATH = CONFIGS_DIR / "models" / "o3.yaml"
ASSETS_CONFIG_PATH = CONFIGS_DIR / "assets.yaml"

O3_UPSTREAM_MODELS: tuple[str, ...] = WIRING_TABLE["O3"].upstream_scores
O3_RAW_INPUT_KEYS: tuple[str, ...] = WIRING_TABLE["O3"].raw_inputs

# Ordered (model_id, output_name, per_asset) mapping -> 13 upstream score channels
UPSTREAM_CHANNEL_SPECS: tuple[tuple[str, str, bool], ...] = (
    ("F1", "rank_score", True),
    ("O1", "prob_bullish", True),
    ("O1", "prob_bearish", True),
    ("O1", "prob_neutral", True),
    ("N3", "equity_risk_on", False),
    ("N4", "crypto_risk_on", False),
    ("P1", "sp500_score", False),
    ("P2", "intl_etf_score", False),
    ("P3", "crypto_market_score", False),
    ("P4", "commodity_score", False),
    ("P4", "commodity_market_score", False),
    ("P5", "fat_cap_score", False),
    ("X1", "crypto_macro_risk", False),
)

UPSTREAM_VALUE_DIM = len(UPSTREAM_CHANNEL_SPECS)  # 13
OB_FEAT_DIM = 13


def load_o3_config(path: Path | str | None = None, *, tiny: bool = False) -> dict[str, Any]:
    """Load configs/models/o3.yaml; when tiny=True, overlay tiny diffusion + denoiser config."""
    cfg_path = Path(path) if path is not None else DEFAULT_O3_CONFIG_PATH
    cfg = copy.deepcopy(yaml.safe_load(cfg_path.read_text(encoding="utf-8")))
    if tiny and "tiny" in cfg:
        tiny_sec = cfg["tiny"]
        if "diffusion" in tiny_sec:
            cfg["diffusion"] = {**cfg["diffusion"], **tiny_sec["diffusion"]}
        if "architecture" in tiny_sec:
            cfg["architecture"] = dict(tiny_sec["architecture"])
    return cfg


def _load_crypto_symbols() -> set[str]:
    if not ASSETS_CONFIG_PATH.is_file():
        return {"BTC/USD", "ETH/USD", "SOL/USD"}
    assets = yaml.safe_load(ASSETS_CONFIG_PATH.read_text(encoding="utf-8"))
    return set(assets.get("crypto_core", [])) | set(assets.get("crypto_alts_candidates", []))


def infer_asset_type(asset_id: str | None, explicit: str | None = None) -> str:
    """Return 'crypto' or 'equity'."""
    if explicit is not None:
        norm = str(explicit).strip().lower()
        if norm in ("crypto", "coin"):
            return "crypto"
        if norm in ("equity", "stock", "etf"):
            return "equity"
        raise ValueError(f"Unsupported asset_type '{explicit}'. Expected 'equity' or 'crypto'.")
    if asset_id is None:
        return "equity"
    aid = str(asset_id).strip().upper()
    if "/" in aid or aid in _load_crypto_symbols():
        return "crypto"
    return "equity"


def horizon_steps_for_type(asset_type: str, cfg: dict[str, Any]) -> int:
    h_cfg = cfg.get("horizons", {})
    if asset_type == "crypto":
        return int(h_cfg.get("crypto_steps", 168))
    return int(h_cfg.get("equity_steps", 130))


def build_overnight_mask(
    horizon_steps: int,
    asset_type: str,
    *,
    bars_per_session: int = 13,
) -> np.ndarray:
    """Binary float32 mask [horizon_steps] marking equity session-boundary overnight jump steps."""
    mask = np.zeros((horizon_steps,), dtype=np.float32)
    if asset_type != "crypto":
        # Steps 0, 13, 26, ..., 117 mark session open boundaries across the 10-trading-day equity hold
        mask[::bars_per_session] = 1.0
    return mask


def build_structural_features(
    horizon_steps: int,
    asset_type: str,
    *,
    bars_per_session: int = 13,
    bars_per_day: int = 12,
) -> np.ndarray:
    """Return [4, horizon_steps] = [is_overnight, is_crypto, phase_sin, phase_cos]."""
    ov_mask = build_overnight_mask(horizon_steps, asset_type, bars_per_session=bars_per_session)
    is_crypto = 1.0 if asset_type == "crypto" else 0.0
    period = float(bars_per_day if asset_type == "crypto" else bars_per_session)
    idx = np.arange(horizon_steps, dtype=np.float32)
    phase = (2.0 * math.pi * (idx % period)) / max(period, 1.0)
    feats = np.stack(
        [
            ov_mask,
            np.full((horizon_steps,), is_crypto, dtype=np.float32),
            np.sin(phase).astype(np.float32),
            np.cos(phase).astype(np.float32),
        ],
        axis=0,
    )
    return feats


def causal_step_vol_scale(causal_daily_vol: float, asset_type: str, cfg: dict[str, Any]) -> float:
    """Convert causal daily volatility into per-step volatility scale (strictly positive & finite)."""
    inp = cfg.get("inputs", {})
    floor = float(inp.get("min_step_vol_floor", 1e-4))
    h_cfg = cfg.get("horizons", {})
    if asset_type == "crypto":
        bars_per_day = max(int(h_cfg.get("crypto_bars_per_day", 12)), 1)
    else:
        bars_per_day = max(int(h_cfg.get("equity_bars_per_session", 13)), 1)
    if not math.isfinite(causal_daily_vol) or causal_daily_vol <= 0.0:
        return max(floor, 0.015 / math.sqrt(bars_per_day))
    step_vol = causal_daily_vol / math.sqrt(float(bars_per_day))
    return float(max(step_vol, floor))


def _collapse_latest_vintage(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    return (
        df.sort_values(["asset_id", "field", "event_time", "known_time", "source", "value"])
        .drop_duplicates(subset=["asset_id", "field", "event_time"], keep="last")
        .reset_index(drop=True)
    )


def _index_series(series_pit: pd.DataFrame, field: str, asset_id: str) -> pd.Series:
    sub = series_pit.loc[(series_pit["asset_id"] == asset_id) & (series_pit["field"] == field)]
    if sub.empty:
        return pd.Series(dtype=np.float64)
    ordered = sub.sort_values("event_time")
    vals = pd.to_numeric(ordered["value"], errors="coerce").to_numpy(dtype=np.float64)
    return pd.Series(vals, index=pd.DatetimeIndex(ordered["event_time"]))


def _safe_log_ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    out = np.full_like(num, np.nan, dtype=np.float64)
    ok = np.isfinite(num) & np.isfinite(den) & (num > 0.0) & (den > 0.0)
    out[ok] = np.log(num[ok] / den[ok])
    return out


def _aggregate_30m_to_2h(close_30m: pd.Series, vol_30m: pd.Series) -> tuple[pd.Series, pd.Series]:
    if close_30m.empty:
        return pd.Series(dtype=np.float64), pd.Series(dtype=np.float64)
    c2 = close_30m.resample("2h", label="right", closed="right").last().dropna()
    if vol_30m.empty:
        v2 = pd.Series(np.nan, index=c2.index, dtype=np.float64)
    else:
        v2 = vol_30m.resample("2h", label="right", closed="right").sum(min_count=1).reindex(c2.index)
    return c2, v2


def _extract_daily_features(
    series_pit: pd.DataFrame,
    asset_id: str,
    daily_len: int,
    daily_feat_dim: int = 6,
) -> tuple[np.ndarray, float | None, float, np.ndarray, bool]:
    """Return (daily_tensor [L, 6], last_close, causal_daily_vol, overnight_gaps, all_missing)."""
    out = np.zeros((daily_len, daily_feat_dim), dtype=np.float32)
    out[:, -1] = 1.0

    close_s = _index_series(series_pit, "close_1d", asset_id)
    if close_s.empty:
        return out, None, float("nan"), np.empty((0,), dtype=np.float64), True

    idx = close_s.index[-(daily_len + 1) :]
    c = close_s.reindex(idx).to_numpy(dtype=np.float64)
    o = _index_series(series_pit, "open_1d", asset_id).reindex(idx).to_numpy(dtype=np.float64)
    h = _index_series(series_pit, "high_1d", asset_id).reindex(idx).to_numpy(dtype=np.float64)
    lo = _index_series(series_pit, "low_1d", asset_id).reindex(idx).to_numpy(dtype=np.float64)
    v = _index_series(series_pit, "volume_1d", asset_id).reindex(idx).to_numpy(dtype=np.float64)

    finite_c = c[np.isfinite(c) & (c > 0.0)]
    last_close = float(finite_c[-1]) if finite_c.size > 0 else None

    if len(c) >= 2:
        prev_c = c[:-1]
        cur_c, cur_o, cur_h, cur_l, cur_v = c[1:], o[1:], h[1:], lo[1:], v[1:]
        ret = _safe_log_ratio(cur_c, prev_c)
        hl_range = np.where(
            np.isfinite(cur_h) & np.isfinite(cur_l) & np.isfinite(cur_c) & (cur_c > 0.0),
            (cur_h - cur_l) / cur_c,
            np.nan,
        )
        co_body = np.where(
            np.isfinite(cur_c) & np.isfinite(cur_o) & (cur_c > 0.0),
            (cur_c - cur_o) / cur_c,
            np.nan,
        )
        gap_open = _safe_log_ratio(cur_o, prev_c)
        log_vol = np.where(np.isfinite(cur_v) & (cur_v >= 0.0), np.log1p(np.maximum(cur_v, 0.0)), np.nan)
        feats = np.stack([ret, hl_range, co_body, gap_open, log_vol], axis=-1)
        finite_rets = ret[np.isfinite(ret)]
        causal_vol = float(np.std(finite_rets[-20:], ddof=0)) if finite_rets.size >= 2 else float("nan")
        gaps = gap_open[np.isfinite(gap_open)].astype(np.float64)
    else:
        hl_range = np.where(
            np.isfinite(h) & np.isfinite(lo) & np.isfinite(c) & (c > 0.0),
            (h - lo) / c,
            np.nan,
        )
        co_body = np.where(
            np.isfinite(c) & np.isfinite(o) & (c > 0.0),
            (c - o) / c,
            np.nan,
        )
        log_vol = np.where(np.isfinite(v) & (v >= 0.0), np.log1p(np.maximum(v, 0.0)), np.nan)
        feats = np.stack([np.full(len(c), np.nan), hl_range, co_body, np.full(len(c), np.nan), log_vol], axis=-1)
        causal_vol = float("nan")
        gaps = np.empty((0,), dtype=np.float64)

    feats = feats[-daily_len:]
    steps = feats.shape[0]
    offset = daily_len - steps
    row_valid = np.any(np.isfinite(feats), axis=-1)
    out[offset:, :5] = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    out[offset:, 5] = np.where(row_valid, 0.0, 1.0).astype(np.float32)
    return out, last_close, causal_vol, gaps, not bool(np.any(row_valid))


def _extract_intraday_features(
    series_pit: pd.DataFrame,
    asset_id: str,
    asset_type: str,
    intra_len: int,
    intra_feat_dim: int = 3,
) -> tuple[np.ndarray, float | None, np.ndarray, np.ndarray, bool]:
    """Return (intra_tensor [L, 3], last_close, step_returns, session_gaps, all_missing)."""
    out = np.zeros((intra_len, intra_feat_dim), dtype=np.float32)
    out[:, -1] = 1.0

    if asset_type == "crypto":
        close_s = _index_series(series_pit, "close_2h", asset_id)
        vol_s = _index_series(series_pit, "volume_2h", asset_id)
        if close_s.empty:
            c30 = _index_series(series_pit, "close_30m", asset_id)
            v30 = _index_series(series_pit, "volume_30m", asset_id)
            close_s, vol_s = _aggregate_30m_to_2h(c30, v30)
    else:
        close_s = _index_series(series_pit, "close_30m", asset_id)
        vol_s = _index_series(series_pit, "volume_30m", asset_id)

    if close_s.empty:
        return out, None, np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.float64), True

    # Keep full causal return history for GARCH baseline while slicing last intra_len for NN
    all_c = close_s.to_numpy(dtype=np.float64)
    all_v = vol_s.reindex(close_s.index).to_numpy(dtype=np.float64) if not vol_s.empty else np.full(len(all_c), np.nan)
    all_t = close_s.index

    finite_c = all_c[np.isfinite(all_c) & (all_c > 0.0)]
    last_close = float(finite_c[-1]) if finite_c.size > 0 else None

    if len(all_c) >= 2:
        all_ret = _safe_log_ratio(all_c[1:], all_c[:-1])
        # Identify cross-session overnight jumps for equities (gap > 2 hours between consecutive 30m bars)
        if asset_type != "crypto":
            dt_hours = (all_t[1:] - all_t[:-1]).total_seconds().to_numpy() / 3600.0
            is_gap = dt_hours > 2.0
            session_gaps = all_ret[is_gap & np.isfinite(all_ret)].astype(np.float64)
            step_returns = all_ret[(~is_gap) & np.isfinite(all_ret)].astype(np.float64)
        else:
            session_gaps = np.empty((0,), dtype=np.float64)
            step_returns = all_ret[np.isfinite(all_ret)].astype(np.float64)

        log_v = np.where(np.isfinite(all_v[1:]) & (all_v[1:] >= 0.0), np.log1p(np.maximum(all_v[1:], 0.0)), np.nan)
        feats_full = np.stack([all_ret, log_v], axis=-1)
    else:
        step_returns = np.empty((0,), dtype=np.float64)
        session_gaps = np.empty((0,), dtype=np.float64)
        log_v = np.where(np.isfinite(all_v) & (all_v >= 0.0), np.log1p(np.maximum(all_v, 0.0)), np.nan)
        feats_full = np.stack([np.full(len(all_c), np.nan), log_v], axis=-1)

    feats = feats_full[-intra_len:]
    steps = feats.shape[0]
    offset = intra_len - steps
    row_valid = np.any(np.isfinite(feats), axis=-1)
    out[offset:, :2] = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    out[offset:, 2] = np.where(row_valid, 0.0, 1.0).astype(np.float32)
    return out, last_close, step_returns, session_gaps, not bool(np.any(row_valid))


def extract_order_book_features(
    order_book_df: pd.DataFrame | None,
    *,
    asset_id: str | None = None,
    run_time: pd.Timestamp | None = None,
) -> tuple[np.ndarray, float | None]:
    """Encode either L1 top-of-book (stocks) or full depth L2+ (crypto) into [13] float32 + mid price.

    Feature layout:
      [0]  rel_spread = (ask0 - bid0) / mid
      [1]  microprice_dev = (microprice - mid) / mid
      [2]  l0_imbalance = (bid0_sz - ask0_sz) / (bid0_sz + ask0_sz)
      [3]  log_bid0_size = log1p(bid0_sz)
      [4]  log_ask0_size = log1p(ask0_sz)
      [5]  weighted_depth_imbalance (full depth only; 0 in L1)
      [6]  log_total_bid_depth (full depth only; 0 in L1)
      [7]  log_total_ask_depth (full depth only; 0 in L1)
      [8]  depth_slope = (sum(deep) - top) / (total + eps) (full depth only; 0 in L1)
      [9]  norm_max_level = min(max_level / 10.0, 1.0)
      [10] depth_missing_flag (1.0 for L1 or missing OB, 0.0 for full depth)
      [11] ob_missing_flag (1.0 when completely missing/invalid)
      [12] is_full_depth (1.0 when >= 2 levels present)
    """
    out = np.zeros((OB_FEAT_DIM,), dtype=np.float32)
    out[10] = 1.0  # depth_missing_flag
    out[11] = 1.0  # ob_missing_flag
    out[12] = 0.0  # is_full_depth

    if order_book_df is None or order_book_df.empty:
        return out, None

    ob = order_book_df
    if run_time is not None:
        ob = slice_order_book_pit(ob, run_time, asset_id=asset_id, reject_future_rows=False)
    elif asset_id is not None and "asset_id" in ob.columns:
        ob = ob.loc[ob["asset_id"] == asset_id].copy()

    if ob.empty:
        return out, None

    # Use strictly the latest snapshot timestamp
    latest_ts = ob["time"].max()
    snap = ob.loc[ob["time"] == latest_ts].copy()
    snap["side_norm"] = snap["side"].astype(str).str.lower()
    bids = snap.loc[snap["side_norm"] == "bid"].sort_values("level")
    asks = snap.loc[snap["side_norm"] == "ask"].sort_values("level")
    if bids.empty or asks.empty:
        return out, None

    bid0_p = float(bids["price"].iloc[0])
    bid0_s = float(bids["size"].iloc[0])
    ask0_p = float(asks["price"].iloc[0])
    ask0_s = float(asks["size"].iloc[0])

    if not (
        math.isfinite(bid0_p)
        and math.isfinite(ask0_p)
        and math.isfinite(bid0_s)
        and math.isfinite(ask0_s)
        and bid0_p > 0.0
        and ask0_p > 0.0
        and bid0_s >= 0.0
        and ask0_s >= 0.0
    ):
        return out, None

    mid = 0.5 * (bid0_p + ask0_p)
    if mid <= 0.0:
        return out, None
    rel_spread = max(0.0, (ask0_p - bid0_p) / mid)
    l0_tot = bid0_s + ask0_s
    if l0_tot > 0.0:
        microprice = (ask0_p * bid0_s + bid0_p * ask0_s) / l0_tot
        micro_dev = (microprice - mid) / mid
        l0_imb = (bid0_s - ask0_s) / l0_tot
    else:
        micro_dev = 0.0
        l0_imb = 0.0

    max_lvl = int(max(bids["level"].max(), asks["level"].max()))
    is_full = max_lvl >= 1

    out[0] = float(np.clip(rel_spread, 0.0, 1.0))
    out[1] = float(np.clip(micro_dev, -0.5, 0.5))
    out[2] = float(np.clip(l0_imb, -1.0, 1.0))
    out[3] = float(math.log1p(bid0_s))
    out[4] = float(math.log1p(ask0_s))
    out[9] = float(min(max_lvl / 10.0, 1.0))
    out[11] = 0.0  # ob present

    if is_full:
        bid_p = bids["price"].to_numpy(dtype=np.float64)
        bid_s = np.clip(np.nan_to_num(bids["size"].to_numpy(dtype=np.float64), nan=0.0), 0.0, None)
        bid_l = bids["level"].to_numpy(dtype=np.float64)
        ask_p = asks["price"].to_numpy(dtype=np.float64)
        ask_s = np.clip(np.nan_to_num(asks["size"].to_numpy(dtype=np.float64), nan=0.0), 0.0, None)
        ask_l = asks["level"].to_numpy(dtype=np.float64)
        # Keep finite positive price levels
        b_ok = np.isfinite(bid_p) & (bid_p > 0.0)
        a_ok = np.isfinite(ask_p) & (ask_p > 0.0)
        bid_s, bid_l = bid_s[b_ok], bid_l[b_ok]
        ask_s, ask_l = ask_s[a_ok], ask_l[a_ok]

        w_bid = float(np.sum(bid_s * np.exp(-0.5 * bid_l)))
        w_ask = float(np.sum(ask_s * np.exp(-0.5 * ask_l)))
        w_tot = w_bid + w_ask
        tot_bid = float(np.sum(bid_s))
        tot_ask = float(np.sum(ask_s))
        deep_sum = float(np.sum(bid_s[bid_l >= 1]) + np.sum(ask_s[ask_l >= 1]))
        all_sum = tot_bid + tot_ask

        out[5] = float(np.clip((w_bid - w_ask) / w_tot, -1.0, 1.0)) if w_tot > 0.0 else 0.0
        out[6] = float(math.log1p(tot_bid))
        out[7] = float(math.log1p(tot_ask))
        out[8] = float(np.clip((deep_sum - l0_tot) / (all_sum + 1e-9), -1.0, 1.0))
        out[10] = 0.0  # full depth available
        out[12] = 1.0
    else:
        out[5:9] = 0.0
        out[10] = 1.0  # depth-only features missing in L1 mode
        out[12] = 0.0

    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return out, float(mid)


def _extract_single_upstream_value(
    inp: Any,
    model_id: str,
    output_name: str,
    *,
    asset_id: str | None,
    per_asset: bool,
    run_time: pd.Timestamp | None,
    enforce_oof_gap: bool,
    allow_live: bool,
) -> tuple[float, float]:
    """Return (value, missing_flag) strictly handling DataFrames, dicts, scalars, and None."""
    if inp is None:
        return 0.0, 1.0
    if isinstance(inp, pd.DataFrame):
        if inp.empty:
            return 0.0, 1.0
        sub = inp.loc[(inp["model_id"] == model_id) & (inp["output_name"] == output_name)].copy()
        if sub.empty:
            return 0.0, 1.0
        validate_scores(sub, enforce_oof_gap=enforce_oof_gap, allow_live=allow_live)
        if run_time is not None:
            sub = sub.loc[sub["run_time"] <= run_time]
        if sub.empty:
            return 0.0, 1.0
        if per_asset and asset_id is not None:
            asset_sub = sub.loc[sub["asset_id"] == asset_id]
            if not asset_sub.empty:
                sub = asset_sub
        latest_rt = sub["run_time"].max()
        at_rt = sub.loc[sub["run_time"] == latest_rt]
        vals = pd.to_numeric(at_rt["value"], errors="coerce").to_numpy(dtype=np.float64)
        flags = at_rt["missing_flag"].to_numpy(dtype=np.int64)
        ok = (flags == 0) & np.isfinite(vals)
        if not bool(np.any(ok)):
            return 0.0, 1.0
        return float(np.mean(vals[ok])), 0.0
    if isinstance(inp, dict):
        if output_name in inp and isinstance(inp[output_name], dict):
            entry = inp[output_name]
            v = float(np.asarray(entry.get("value", 0.0)).reshape(-1)[0])
            f = float(np.asarray(entry.get("missing_flag", 1.0)).reshape(-1)[0])
        elif "values" in inp and isinstance(inp["values"], dict):
            v = float(inp["values"].get(output_name, 0.0))
            f_map = inp.get("missing_flags", {})
            f = float(f_map.get(output_name, 1.0 if not math.isfinite(v) else 0.0))
        else:
            raw_v = np.asarray(inp.get("value", 0.0), dtype=np.float64).reshape(-1)
            raw_f = np.asarray(inp.get("missing_flag", 1.0), dtype=np.float64).reshape(-1)
            spec_outs = WIRING_TABLE[model_id].output_names
            idx = spec_outs.index(output_name) if output_name in spec_outs else 0
            if idx >= raw_v.size:
                return 0.0, 1.0
            v = float(raw_v[idx])
            f = float(raw_f[idx]) if idx < raw_f.size else (0.0 if math.isfinite(v) else 1.0)
        if not math.isfinite(v) or not math.isfinite(f) or f >= 0.5:
            return 0.0, 1.0
        return v, 0.0
    raise TypeError(f"Unsupported upstream score container for {model_id}: {type(inp)!r}")


def pack_upstream_scores(
    score_inputs: dict[str, Any] | None,
    *,
    batch_size: int,
    asset_ids: list[str] | None = None,
    run_times: list[pd.Timestamp] | None = None,
    enforce_oof_gap: bool = False,
    allow_live: bool = True,
    skip_validate: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack exact O3 upstream scores into (values [B, 13], missing_flags [B, 13])."""
    vals = np.zeros((batch_size, UPSTREAM_VALUE_DIM), dtype=np.float32)
    flags = np.ones((batch_size, UPSTREAM_VALUE_DIM), dtype=np.float32)
    if not score_inputs:
        return vals, flags

    q_ns = (
        pd.to_datetime(pd.Index(run_times), utc=True).astype("int64").to_numpy()
        if run_times is not None
        else None
    )

    def _build_rt_lookup(df_slice: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        v_num = pd.to_numeric(df_slice["value"], errors="coerce").to_numpy(dtype=np.float64)
        m_num = df_slice["missing_flag"].to_numpy(dtype=np.int64)
        ok = (m_num == 0) & np.isfinite(v_num)
        tmp = pd.DataFrame(
            {
                "rt_ns": pd.to_datetime(df_slice["run_time"], utc=True).astype("int64").to_numpy(),
                "v": np.where(ok, v_num, 0.0),
                "cnt": ok.astype(np.int64),
            }
        )
        agg = tmp.groupby("rt_ns", sort=True).sum()
        rt_u = agg.index.to_numpy(dtype=np.int64)
        cnt_u = agg["cnt"].to_numpy(dtype=np.int64)
        mean_u = np.where(cnt_u > 0, agg["v"].to_numpy(dtype=np.float64) / np.maximum(cnt_u, 1), 0.0)
        return rt_u, mean_u.astype(np.float32), (cnt_u > 0)

    validated_mids: set[str] = set()
    for ch_idx, (mid, out_name, per_asset) in enumerate(UPSTREAM_CHANNEL_SPECS):
        inp = score_inputs.get(mid)
        if inp is None:
            continue
        if isinstance(inp, dict) and "value" in inp:
            raw_v = np.asarray(inp["value"], dtype=np.float64)
            raw_f = np.asarray(inp["missing_flag"], dtype=np.float64)
            spec_outs = WIRING_TABLE[mid].output_names
            out_i = spec_outs.index(out_name)
            if raw_v.ndim == 2 and raw_v.shape[0] == batch_size and raw_v.shape[1] >= len(spec_outs):
                cv = raw_v[:, out_i]
                cf = raw_f[:, out_i] if (raw_f.ndim == 2 and raw_f.shape[1] >= len(spec_outs)) else raw_f.reshape(-1)
                bad = (~np.isfinite(cv)) | (~np.isfinite(cf)) | (cf >= 0.5)
                vals[:, ch_idx] = np.where(bad, 0.0, cv).astype(np.float32)
                flags[:, ch_idx] = np.where(bad, 1.0, 0.0).astype(np.float32)
                continue
            if raw_v.ndim == 1 and raw_v.size == batch_size and len(spec_outs) == 1:
                cf = raw_f.reshape(-1)
                bad = (~np.isfinite(raw_v)) | (~np.isfinite(cf)) | (cf >= 0.5)
                vals[:, ch_idx] = np.where(bad, 0.0, raw_v).astype(np.float32)
                flags[:, ch_idx] = np.where(bad, 1.0, 0.0).astype(np.float32)
                continue
        if isinstance(inp, pd.DataFrame) and batch_size > 1:
            if inp.empty:
                continue
            sub = inp.loc[(inp["model_id"] == mid) & (inp["output_name"] == out_name)]
            if sub.empty:
                continue
            if not skip_validate and mid not in validated_mids:
                validate_scores(inp.loc[inp["model_id"] == mid], enforce_oof_gap=enforce_oof_gap, allow_live=allow_live)
                validated_mids.add(mid)
            g_rt, g_val, g_ok = _build_rt_lookup(sub)
            by_asset: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
            if per_asset and asset_ids is not None:
                want_aids = set(asset_ids)
                c_rel = sub.loc[sub["asset_id"].isin(want_aids)]
                for aid_k, grp_a in c_rel.groupby("asset_id", sort=False):
                    by_asset[str(aid_k)] = _build_rt_lookup(grp_a)
            for b in range(batch_size):
                rt_u, mean_u, ok_u = g_rt, g_val, g_ok
                if by_asset and asset_ids is not None and asset_ids[b] in by_asset:
                    a_rt, a_val, a_ok = by_asset[asset_ids[b]]
                    if q_ns is None or (a_rt.size > 0 and a_rt[0] <= q_ns[b]):
                        rt_u, mean_u, ok_u = a_rt, a_val, a_ok
                if rt_u.size == 0:
                    continue
                pos = (rt_u.size - 1) if q_ns is None else (int(np.searchsorted(rt_u, q_ns[b], side="right")) - 1)
                if pos >= 0 and bool(ok_u[pos]):
                    vals[b, ch_idx] = mean_u[pos]
                    flags[b, ch_idx] = 0.0
            continue
        for b in range(batch_size):
            aid = asset_ids[b] if asset_ids is not None else None
            rt = run_times[b] if run_times is not None else None
            v, f = _extract_single_upstream_value(
                inp if not skip_validate else (inp.loc[(inp["model_id"] == mid) & (inp["output_name"] == out_name)] if isinstance(inp, pd.DataFrame) else inp),
                mid,
                out_name,
                asset_id=aid,
                per_asset=per_asset,
                run_time=rt,
                enforce_oof_gap=enforce_oof_gap if not skip_validate else False,
                allow_live=allow_live if not skip_validate else True,
            )
            vals[b, ch_idx] = float(v)
            flags[b, ch_idx] = float(f)
    return vals, flags


def extract_o3_inputs_at_time(
    *,
    run_time: pd.Timestamp | str,
    asset_id: str,
    series: pd.DataFrame,
    order_book: pd.DataFrame | None = None,
    scores: pd.DataFrame | None = None,
    config: dict[str, Any] | None = None,
    asset_type: str | None = None,
    enforce_oof_gap: bool = True,
    allow_live: bool = False,
    skip_validate: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build strictly causal (score_inputs, raw_inputs) for O3 at a single UTC run_time."""
    cfg = config if config is not None else load_o3_config()
    rt = _to_utc_ts(run_time)
    resolved_type = infer_asset_type(asset_id, asset_type)
    inp_cfg = cfg["inputs"]
    daily_len = int(inp_cfg["daily_candle_len"])
    daily_dim = int(inp_cfg["daily_feat_dim"])
    intra_len = int(inp_cfg["intraday_candle_len"])
    intra_dim = int(inp_cfg["intraday_feat_dim"])

    if not skip_validate:
        validate_series(series)
    pit_series = _collapse_latest_vintage(filter_pit(series, rt, time_col="known_time", reject_future=False))

    daily_arr, last_daily_c, causal_daily_vol, daily_gaps, daily_miss = _extract_daily_features(
        pit_series, asset_id, daily_len, daily_dim
    )
    intra_arr, last_intra_c, intra_rets, session_gaps, intra_miss = _extract_intraday_features(
        pit_series, asset_id, resolved_type, intra_len, intra_dim
    )
    ob_vec, ob_mid = extract_order_book_features(order_book, asset_id=asset_id, run_time=rt)

    anchor_price = (
        last_intra_c
        if (last_intra_c is not None and math.isfinite(last_intra_c) and last_intra_c > 0.0)
        else (
            last_daily_c
            if (last_daily_c is not None and math.isfinite(last_daily_c) and last_daily_c > 0.0)
            else (ob_mid if (ob_mid is not None and math.isfinite(ob_mid) and ob_mid > 0.0) else 1.0)
        )
    )
    candles_missing = daily_miss and intra_miss

    # Combine causal volatility fallback from intraday if daily history is too short
    if not math.isfinite(causal_daily_vol) or causal_daily_vol <= 0.0:
        if intra_rets.size >= 5:
            bpd = int(cfg["horizons"]["crypto_bars_per_day" if resolved_type == "crypto" else "equity_bars_per_session"])
            causal_daily_vol = float(np.std(intra_rets, ddof=0) * math.sqrt(max(bpd, 1)))
        else:
            causal_daily_vol = 0.035 if resolved_type == "crypto" else 0.015

    # Prefer cross-session intraday jumps; augment with daily open/prev_close overnight gaps for equities
    if resolved_type != "crypto":
        gaps_combined = np.concatenate([session_gaps, daily_gaps]) if (session_gaps.size or daily_gaps.size) else np.empty((0,), dtype=np.float64)
    else:
        gaps_combined = np.empty((0,), dtype=np.float64)

    # Strictly filter upstream scores to O3's exact wiring list and run_time <= rt
    score_inputs: dict[str, Any] = {}
    for mid in O3_UPSTREAM_MODELS:
        if scores is None or scores.empty:
            score_inputs[mid] = None
        else:
            sub = scores.loc[(scores["model_id"] == mid) & (scores["run_time"] <= rt)]
            if not sub.empty and not skip_validate:
                validate_scores(sub, enforce_oof_gap=enforce_oof_gap, allow_live=allow_live)
            score_inputs[mid] = sub.copy() if not sub.empty else None

    raw_inputs: dict[str, Any] = {
        "asset_candles": {
            "asset_id": asset_id,
            "asset_type": resolved_type,
            "daily": daily_arr[None, ...],
            "intraday": intra_arr[None, ...],
            "anchor_price": np.asarray([float(anchor_price)], dtype=np.float32),
            "causal_daily_vol": np.asarray([float(causal_daily_vol)], dtype=np.float32),
            "candles_missing_flag": np.asarray([1.0 if candles_missing else 0.0], dtype=np.float32),
            "causal_step_returns": intra_rets,
            "causal_overnight_gaps": gaps_combined,
        },
        "recent_order_book": ob_vec[None, ...],
    }

    validate_wiring_inputs(
        "O3",
        score_models=score_inputs.keys(),
        raw_input_keys=raw_inputs.keys(),
        strict_required=True,
    )
    return score_inputs, raw_inputs


@dataclass
class O3ScalerState:
    """Train-only standardization stats for O3 conditioning features & normalized step returns."""

    intra_ret_mean: float = 0.0
    intra_ret_std: float = 1.0
    jump_ret_mean: float = 0.0
    jump_ret_std: float = 1.0
    crypto_ret_mean: float = 0.0
    crypto_ret_std: float = 1.0
    daily_mean: list[float] | None = None
    daily_std: list[float] | None = None
    intra_mean: list[float] | None = None
    intra_std: list[float] | None = None
    ob_mean: list[float] | None = None
    ob_std: list[float] | None = None
    clip: float = 10.0

    @staticmethod
    def _masked_stats(arr: np.ndarray, flag_col: int) -> tuple[list[float], list[float]]:
        n_c = arr.shape[-1]
        means = [0.0] * n_c
        stds = [1.0] * n_c
        valid = np.isfinite(arr[..., flag_col]) & (arr[..., flag_col] < 0.5)
        for c in range(flag_col):
            vals = arr[..., c][valid & np.isfinite(arr[..., c])]
            if vals.size >= 2:
                mu = float(np.mean(vals))
                sd = float(np.std(vals, ddof=0))
                means[c] = mu if math.isfinite(mu) else 0.0
                stds[c] = sd if (math.isfinite(sd) and sd > 1e-6) else 1.0
        return means, stds

    @classmethod
    def fit(
        cls,
        *,
        trajectories: np.ndarray,       # [N, 2, H_max] raw log returns (ch0=intraday, ch1=overnight)
        loss_mask: np.ndarray,          # [N, 2, H_max] binary valid mask
        is_crypto: np.ndarray,          # [N] binary 0/1
        step_vol_scales: np.ndarray,    # [N] causal per-step vol
        daily: np.ndarray,              # [N, L_d, 6]
        intraday: np.ndarray,           # [N, L_i, 3]
        ob_features: np.ndarray,        # [N, 13]
        clip: float = 10.0,
    ) -> "O3ScalerState":
        scales = np.maximum(step_vol_scales.astype(np.float64), 1e-4)[:, None]
        eq_mask = is_crypto < 0.5
        cr_mask = ~eq_mask

        def _stats(vals: np.ndarray) -> tuple[float, float]:
            fin = vals[np.isfinite(vals)]
            if fin.size < 2:
                return 0.0, 1.0
            mu = float(np.mean(fin))
            sd = float(np.std(fin, ddof=0))
            return (mu if math.isfinite(mu) else 0.0), (sd if (math.isfinite(sd) and sd > 1e-6) else 1.0)

        eq_ch0 = (trajectories[eq_mask, 0, :] / scales[eq_mask])[loss_mask[eq_mask, 0, :] > 0.5] if np.any(eq_mask) else np.empty(0)
        eq_ch1 = (trajectories[eq_mask, 1, :] / scales[eq_mask])[loss_mask[eq_mask, 1, :] > 0.5] if np.any(eq_mask) else np.empty(0)
        cr_ch0 = (trajectories[cr_mask, 0, :] / scales[cr_mask])[loss_mask[cr_mask, 0, :] > 0.5] if np.any(cr_mask) else np.empty(0)

        mu_i, sd_i = _stats(eq_ch0)
        mu_j, sd_j = _stats(eq_ch1)
        mu_c, sd_c = _stats(cr_ch0)

        d_mu, d_sd = cls._masked_stats(daily, daily.shape[-1] - 1)
        i_mu, i_sd = cls._masked_stats(intraday, intraday.shape[-1] - 1)

        ob_mu = [0.0] * OB_FEAT_DIM
        ob_sd = [1.0] * OB_FEAT_DIM
        ob_valid = ob_features[:, 11] < 0.5
        for c in range(10):
            depth_col = c in (5, 6, 7, 8)
            col_mask = ob_valid & (ob_features[:, 10] < 0.5) if depth_col else ob_valid
            vals = ob_features[:, c][col_mask & np.isfinite(ob_features[:, c])]
            if vals.size >= 2:
                m = float(np.mean(vals))
                s = float(np.std(vals, ddof=0))
                ob_mu[c] = m if math.isfinite(m) else 0.0
                ob_sd[c] = s if (math.isfinite(s) and s > 1e-6) else 1.0

        return cls(
            intra_ret_mean=mu_i,
            intra_ret_std=sd_i,
            jump_ret_mean=mu_j,
            jump_ret_std=sd_j,
            crypto_ret_mean=mu_c,
            crypto_ret_std=sd_c,
            daily_mean=d_mu,
            daily_std=d_sd,
            intra_mean=i_mu,
            intra_std=i_sd,
            ob_mean=ob_mu,
            ob_std=ob_sd,
            clip=float(clip),
        )

    def normalize_trajectories(
        self,
        trajectories: np.ndarray,
        loss_mask: np.ndarray,
        is_crypto: np.ndarray,
        step_vol_scales: np.ndarray,
    ) -> np.ndarray:
        """Convert raw log returns [N, 2, H] into normalized diffusion target tensor [N, 2, H]."""
        out = np.zeros_like(trajectories, dtype=np.float32)
        scales = np.maximum(step_vol_scales.astype(np.float64), 1e-4)
        for i in range(trajectories.shape[0]):
            s = scales[i]
            if is_crypto[i] >= 0.5:
                z0 = (trajectories[i, 0] / s - self.crypto_ret_mean) / max(self.crypto_ret_std, 1e-6)
                out[i, 0] = np.clip(np.nan_to_num(z0, nan=0.0, posinf=0.0, neginf=0.0), -self.clip, self.clip)
                out[i, 1] = 0.0
            else:
                z0 = (trajectories[i, 0] / s - self.intra_ret_mean) / max(self.intra_ret_std, 1e-6)
                z1 = (trajectories[i, 1] / s - self.jump_ret_mean) / max(self.jump_ret_std, 1e-6)
                out[i, 0] = np.clip(np.nan_to_num(z0, nan=0.0, posinf=0.0, neginf=0.0), -self.clip, self.clip)
                out[i, 1] = np.clip(np.nan_to_num(z1, nan=0.0, posinf=0.0, neginf=0.0), -self.clip, self.clip)
        out = out * (loss_mask > 0.5).astype(np.float32)
        return out.astype(np.float32)

    def denormalize_trajectory(
        self,
        z_traj: np.ndarray,       # [n_paths, 2, H]
        overnight_mask: np.ndarray,
        is_crypto: bool,
        step_vol_scale: float,
        max_abs_log_ret: float = 0.35,
    ) -> np.ndarray:
        """Invert diffusion outputs back to step log-returns [n_paths, H] (ch0 + jump ch1)."""
        z_clean = np.nan_to_num(z_traj.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        s = max(float(step_vol_scale), 1e-4)
        if is_crypto:
            r0 = (z_clean[:, 0, :] * self.crypto_ret_std + self.crypto_ret_mean) * s
            r1 = np.zeros_like(r0)
        else:
            ov = (overnight_mask[None, :] > 0.5).astype(np.float64)
            r0 = (z_clean[:, 0, :] * self.intra_ret_std + self.intra_ret_mean) * s * (1.0 - ov)
            r1 = (z_clean[:, 1, :] * self.jump_ret_std + self.jump_ret_mean) * s * ov
        step_rets = np.clip(r0 + r1, -max_abs_log_ret, max_abs_log_ret)
        return step_rets

    def transform_daily(self, arr: np.ndarray) -> np.ndarray:
        out = np.asarray(arr, dtype=np.float32).copy()
        bad = (~np.isfinite(out)) | (out[..., -1:] >= 0.5)
        mu = np.asarray(self.daily_mean or [0.0] * out.shape[-1], dtype=np.float32)
        sd = np.asarray(self.daily_std or [1.0] * out.shape[-1], dtype=np.float32)
        clean = np.nan_to_num(out[..., :-1], nan=0.0, posinf=0.0, neginf=0.0)
        norm = np.clip((clean - mu[:-1]) / np.maximum(sd[:-1], 1e-6), -self.clip, self.clip)
        flag = np.where((~np.isfinite(out[..., -1:])) | (out[..., -1:] >= 0.5), 1.0, 0.0).astype(np.float32)
        norm = np.where(bad[..., :-1] | (flag >= 0.5), 0.0, norm).astype(np.float32)
        return np.concatenate([norm, flag], axis=-1)

    def transform_intraday(self, arr: np.ndarray) -> np.ndarray:
        out = np.asarray(arr, dtype=np.float32).copy()
        bad = (~np.isfinite(out)) | (out[..., -1:] >= 0.5)
        mu = np.asarray(self.intra_mean or [0.0] * out.shape[-1], dtype=np.float32)
        sd = np.asarray(self.intra_std or [1.0] * out.shape[-1], dtype=np.float32)
        clean = np.nan_to_num(out[..., :-1], nan=0.0, posinf=0.0, neginf=0.0)
        norm = np.clip((clean - mu[:-1]) / np.maximum(sd[:-1], 1e-6), -self.clip, self.clip)
        flag = np.where((~np.isfinite(out[..., -1:])) | (out[..., -1:] >= 0.5), 1.0, 0.0).astype(np.float32)
        norm = np.where(bad[..., :-1] | (flag >= 0.5), 0.0, norm).astype(np.float32)
        return np.concatenate([norm, flag], axis=-1)

    def transform_ob(self, arr: np.ndarray) -> np.ndarray:
        out = np.asarray(arr, dtype=np.float32).copy()
        mu = np.asarray(self.ob_mean or [0.0] * OB_FEAT_DIM, dtype=np.float32)
        sd = np.asarray(self.ob_std or [1.0] * OB_FEAT_DIM, dtype=np.float32)
        ob_miss = (~np.isfinite(out[:, 11])) | (out[:, 11] >= 0.5)
        depth_miss = ob_miss | (~np.isfinite(out[:, 10])) | (out[:, 10] >= 0.5)
        cont = np.nan_to_num(out[:, :10], nan=0.0, posinf=0.0, neginf=0.0)
        cont = np.clip((cont - mu[:10]) / np.maximum(sd[:10], 1e-6), -self.clip, self.clip)
        cont[ob_miss, :] = 0.0
        cont[depth_miss, 5:9] = 0.0
        out[:, :10] = cont
        out[:, 10] = np.where(depth_miss, 1.0, 0.0).astype(np.float32)
        out[:, 11] = np.where(ob_miss, 1.0, 0.0).astype(np.float32)
        out[:, 12] = np.where(ob_miss | depth_miss, 0.0, np.where(out[:, 12] >= 0.5, 1.0, 0.0)).astype(np.float32)
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "O3ScalerState":
        return cls(**data)


def _pad_or_trim_2d(arr: np.ndarray, target_len: int, feat_dim: int) -> np.ndarray:
    cur_len = arr.shape[1]
    if cur_len > target_len:
        return arr[:, -target_len:, :feat_dim].astype(np.float32)
    if cur_len < target_len:
        pad = np.zeros((arr.shape[0], target_len - cur_len, feat_dim), dtype=np.float32)
        pad[:, :, -1] = 1.0
        return np.concatenate([pad, arr[:, :, :feat_dim].astype(np.float32)], axis=1)
    return arr[:, :, :feat_dim].astype(np.float32)


def inputs_to_arrays(
    *,
    score_inputs: dict[str, Any] | None,
    raw_inputs: dict[str, Any],
    config: dict[str, Any],
    run_time: pd.Timestamp | None = None,
    asset_type_override: str | None = None,
    enforce_oof_gap: bool = False,
    allow_live: bool = True,
) -> dict[str, Any]:
    """Convert validated O3 wiring dicts into clean numpy batch arrays."""
    inp_cfg = config["inputs"]
    daily_len = int(inp_cfg["daily_candle_len"])
    daily_dim = int(inp_cfg["daily_feat_dim"])
    intra_len = int(inp_cfg["intraday_candle_len"])
    intra_dim = int(inp_cfg["intraday_feat_dim"])

    ac = raw_inputs["asset_candles"]
    if ac is None:
        batch_size = 1
        daily = np.zeros((1, daily_len, daily_dim), dtype=np.float32)
        daily[:, :, -1] = 1.0
        intraday = np.zeros((1, intra_len, intra_dim), dtype=np.float32)
        intraday[:, :, -1] = 1.0
        anchor_price = np.asarray([1.0], dtype=np.float32)
        causal_daily_vol = np.asarray([0.015], dtype=np.float32)
        candles_missing = np.asarray([1.0], dtype=np.float32)
        asset_ids = ["UNKNOWN"]
        asset_types = [infer_asset_type(None, asset_type_override)]
    else:
        daily_raw = np.asarray(ac["daily"], dtype=np.float32)
        intra_raw = np.asarray(ac["intraday"], dtype=np.float32)
        if daily_raw.ndim == 2:
            daily_raw = daily_raw[None, ...]
        if intra_raw.ndim == 2:
            intra_raw = intra_raw[None, ...]
        batch_size = int(daily_raw.shape[0])
        daily = _pad_or_trim_2d(daily_raw, daily_len, daily_dim)
        intraday = _pad_or_trim_2d(intra_raw, intra_len, intra_dim)

        anchor_raw = ac.get("anchor_price", np.ones((batch_size,), dtype=np.float32))
        anchor_price = np.asarray(anchor_raw, dtype=np.float32).reshape(-1)
        if anchor_price.size == 1 and batch_size > 1:
            anchor_price = np.repeat(anchor_price, batch_size)
        anchor_price = np.where(np.isfinite(anchor_price) & (anchor_price > 0.0), anchor_price, 1.0).astype(np.float32)

        vol_raw = ac.get("causal_daily_vol", np.full((batch_size,), 0.015, dtype=np.float32))
        causal_daily_vol = np.asarray(vol_raw, dtype=np.float32).reshape(-1)
        if causal_daily_vol.size == 1 and batch_size > 1:
            causal_daily_vol = np.repeat(causal_daily_vol, batch_size)
        causal_daily_vol = np.where(
            np.isfinite(causal_daily_vol) & (causal_daily_vol > 0.0), causal_daily_vol, 0.015
        ).astype(np.float32)

        cm_raw = ac.get("candles_missing_flag", np.zeros((batch_size,), dtype=np.float32))
        candles_missing = np.asarray(cm_raw, dtype=np.float32).reshape(-1)
        if candles_missing.size == 1 and batch_size > 1:
            candles_missing = np.repeat(candles_missing, batch_size)
        # Also mark missing if every daily & intraday bar is masked or non-finite
        all_d_bad = ((~np.isfinite(daily[:, :, -1])) | (daily[:, :, -1] >= 0.5)).all(axis=1)
        all_i_bad = ((~np.isfinite(intraday[:, :, -1])) | (intraday[:, :, -1] >= 0.5)).all(axis=1)
        candles_missing = np.where(
            (candles_missing >= 0.5) | (all_d_bad & all_i_bad), 1.0, 0.0
        ).astype(np.float32)

        raw_aid = ac.get("asset_id", "UNKNOWN")
        if isinstance(raw_aid, (list, tuple)):
            asset_ids = [str(x) for x in raw_aid]
        else:
            asset_ids = [str(raw_aid)] * batch_size

        raw_at = ac.get("asset_type")
        if asset_type_override is not None:
            asset_types = [infer_asset_type(aid, asset_type_override) for aid in asset_ids]
        elif isinstance(raw_at, (list, tuple)):
            asset_types = [infer_asset_type(aid, t) for aid, t in zip(asset_ids, raw_at)]
        else:
            asset_types = [infer_asset_type(aid, str(raw_at) if raw_at is not None else None) for aid in asset_ids]

    ob_in = raw_inputs["recent_order_book"]
    if ob_in is None:
        ob_arr = np.zeros((batch_size, OB_FEAT_DIM), dtype=np.float32)
        ob_arr[:, 10] = 1.0
        ob_arr[:, 11] = 1.0
    elif isinstance(ob_in, pd.DataFrame):
        ob_rows = []
        for b in range(batch_size):
            vec, _ = extract_order_book_features(ob_in, asset_id=asset_ids[b], run_time=run_time)
            ob_rows.append(vec)
        ob_arr = np.stack(ob_rows, axis=0)
    else:
        ob_arr = np.asarray(ob_in, dtype=np.float32)
        if ob_arr.ndim == 1:
            ob_arr = ob_arr[None, :]
        if ob_arr.shape[0] == 1 and batch_size > 1:
            ob_arr = np.repeat(ob_arr, batch_size, axis=0)
        if ob_arr.shape != (batch_size, OB_FEAT_DIM):
            raise ValueError(f"Expected recent_order_book shape ({batch_size}, {OB_FEAT_DIM}), got {ob_arr.shape}.")

    rts = [run_time] * batch_size if run_time is not None else None
    up_vals, up_flags = pack_upstream_scores(
        score_inputs,
        batch_size=batch_size,
        asset_ids=asset_ids,
        run_times=rts,
        enforce_oof_gap=enforce_oof_gap,
        allow_live=allow_live,
    )

    is_crypto = np.asarray([1.0 if t == "crypto" else 0.0 for t in asset_types], dtype=np.float32)
    step_vol_scales = np.asarray(
        [causal_step_vol_scale(float(v), t, config) for v, t in zip(causal_daily_vol, asset_types)],
        dtype=np.float32,
    )

    return {
        "batch_size": batch_size,
        "asset_ids": asset_ids,
        "asset_types": asset_types,
        "is_crypto": is_crypto,
        "daily": daily,
        "intraday": intraday,
        "ob_features": ob_arr,
        "upstream_values": up_vals,
        "upstream_flags": up_flags,
        "anchor_price": anchor_price,
        "causal_daily_vol": causal_daily_vol,
        "step_vol_scales": step_vol_scales,
        "candles_missing": candles_missing,
    }


def make_synthetic_o3_dataset(
    n_samples: int = 32,
    *,
    config: dict[str, Any] | None = None,
    seed: int = 42,
    equity_frac: float = 0.5,
    missing_prob: float = 0.0,
) -> dict[str, Any]:
    """Build synthetic O3 dataset matching exact WIRING_TABLE['O3'] shapes (for unit tests only)."""
    cfg = config if config is not None else load_o3_config(tiny=True)
    rng = np.random.default_rng(seed)
    h_eq = int(cfg["horizons"]["equity_steps"])
    h_cr = int(cfg["horizons"]["crypto_steps"])
    h_max = max(h_eq, h_cr)
    bars_per_session = int(cfg["horizons"]["equity_bars_per_session"])
    bars_per_day = int(cfg["horizons"]["crypto_bars_per_day"])
    d_len = int(cfg["inputs"]["daily_candle_len"])
    d_dim = int(cfg["inputs"]["daily_feat_dim"])
    i_len = int(cfg["inputs"]["intraday_candle_len"])
    i_dim = int(cfg["inputs"]["intraday_feat_dim"])

    n_eq = int(round(n_samples * equity_frac))
    is_crypto = np.array([0.0] * n_eq + [1.0] * (n_samples - n_eq), dtype=np.float32)
    asset_ids = [f"EQ{i}" if is_crypto[i] < 0.5 else f"COIN{i}/USD" for i in range(n_samples)]
    asset_types = ["crypto" if c >= 0.5 else "equity" for c in is_crypto]

    daily = rng.normal(0.0, 0.02, size=(n_samples, d_len, d_dim)).astype(np.float32)
    daily[:, :, -1] = 0.0
    intraday = rng.normal(0.0, 0.01, size=(n_samples, i_len, i_dim)).astype(np.float32)
    intraday[:, :, -1] = 0.0

    ob = rng.normal(0.0, 0.5, size=(n_samples, OB_FEAT_DIM)).astype(np.float32)
    ob[:, 0] = np.abs(ob[:, 0]) * 0.002 + 0.0002
    ob[:, 9] = np.where(is_crypto >= 0.5, 0.4, 0.0)
    ob[:, 10] = np.where(is_crypto >= 0.5, 0.0, 1.0)
    ob[:, 11] = 0.0
    ob[:, 12] = np.where(is_crypto >= 0.5, 1.0, 0.0)

    up_vals = rng.normal(0.0, 0.6, size=(n_samples, UPSTREAM_VALUE_DIM)).astype(np.float32)
    up_flags = (rng.random((n_samples, UPSTREAM_VALUE_DIM)) < missing_prob).astype(np.float32)
    up_vals[up_flags >= 0.5] = 0.0

    anchor_price = np.where(is_crypto >= 0.5, rng.uniform(50.0, 65000.0, n_samples), rng.uniform(40.0, 500.0, n_samples)).astype(np.float32)
    daily_vol = np.where(is_crypto >= 0.5, rng.uniform(0.025, 0.055, n_samples), rng.uniform(0.010, 0.028, n_samples)).astype(np.float32)
    step_scales = np.asarray([causal_step_vol_scale(float(v), t, cfg) for v, t in zip(daily_vol, asset_types)], dtype=np.float32)

    trajectories = np.zeros((n_samples, 2, h_max), dtype=np.float32)
    loss_mask = np.zeros((n_samples, 2, h_max), dtype=np.float32)
    struct_feats = np.zeros((n_samples, 4, h_max), dtype=np.float32)
    valid_steps = np.zeros((n_samples, h_max), dtype=np.float32)

    for i in range(n_samples):
        if is_crypto[i] >= 0.5:
            h = h_cr
            s = float(step_scales[i])
            r_cr = rng.normal(0.0005 * up_vals[i, 0], s, size=h).astype(np.float32)
            trajectories[i, 0, :h] = r_cr
            loss_mask[i, 0, :h] = 1.0
            valid_steps[i, :h] = 1.0
            struct_feats[i, :, :h] = build_structural_features(h, "crypto", bars_per_session=bars_per_session, bars_per_day=bars_per_day)
        else:
            h = h_eq
            s = float(step_scales[i])
            ov = build_overnight_mask(h, "equity", bars_per_session=bars_per_session)
            r_intra = rng.normal(0.0004 * up_vals[i, 0], s, size=h).astype(np.float32) * (1.0 - ov)
            # Explicit overnight jumps (~2.5x intraday std) at session boundaries
            r_jump = rng.normal(0.0, s * 2.5, size=h).astype(np.float32) * ov
            trajectories[i, 0, :h] = r_intra
            trajectories[i, 1, :h] = r_jump
            loss_mask[i, 0, :h] = 1.0 - ov
            loss_mask[i, 1, :h] = ov
            valid_steps[i, :h] = 1.0
            struct_feats[i, :, :h] = build_structural_features(h, "equity", bars_per_session=bars_per_session, bars_per_day=bars_per_day)

    score_inputs: dict[str, Any] = {}
    for mid in O3_UPSTREAM_MODELS:
        outs = WIRING_TABLE[mid].output_names
        idxs = [k for k, (m, _, _) in enumerate(UPSTREAM_CHANNEL_SPECS) if m == mid]
        score_inputs[mid] = {
            "value": up_vals[:, idxs],
            "missing_flag": up_flags[:, idxs],
            "output_names": outs,
        }

    raw_inputs: dict[str, Any] = {
        "asset_candles": {
            "asset_id": asset_ids,
            "asset_type": asset_types,
            "daily": daily,
            "intraday": intraday,
            "anchor_price": anchor_price,
            "causal_daily_vol": daily_vol,
            "candles_missing_flag": np.zeros((n_samples,), dtype=np.float32),
        },
        "recent_order_book": ob,
    }
    return {
        "score_inputs": score_inputs,
        "raw_inputs": raw_inputs,
        "trajectories": trajectories,
        "loss_mask": loss_mask,
        "struct_feats": struct_feats,
        "valid_steps": valid_steps,
        "is_crypto": is_crypto,
        "step_vol_scales": step_scales,
        "trained_through": pd.Timestamp("2025-05-01T20:00:00Z"),
    }


def build_o3_smoke_dataset_from_fake_data(
    *,
    series: pd.DataFrame,
    order_book: pd.DataFrame,
    scores: pd.DataFrame,
    config: dict[str, Any] | None = None,
    n_samples: int = 32,
    seed: int = 42,
) -> dict[str, Any]:
    """Assemble CPU smoke-test dataset using real tests/fake_data/ conditioning tables.

    NOTE: tests/fake_data/ ships 5 trading days of stock 30m bars (65 < 130) and 4 calendar
    days of crypto 30m bars (48 2h bars < 168), so target trajectories are synthesized with
    the empirical causal volatility & overnight gap scales observed in fake_data.
    Real-data training (build_o3_dataset_from_real_tables) uses true realized trajectories ONLY.
    """
    cfg = config if config is not None else load_o3_config(tiny=True)
    rng = np.random.default_rng(seed)
    h_eq = int(cfg["horizons"]["equity_steps"])
    h_cr = int(cfg["horizons"]["crypto_steps"])
    h_max = max(h_eq, h_cr)
    bars_per_session = int(cfg["horizons"]["equity_bars_per_session"])
    bars_per_day = int(cfg["horizons"]["crypto_bars_per_day"])

    eq_assets = [a for a in ("SPY", "NVDA", "AAPL", "MSFT", "TSLA", "AMZN", "META", "GOOGL") if a in set(series["asset_id"])]
    cr_assets = [a for a in ("BTC/USD", "ETH/USD", "SOL/USD") if a in set(series["asset_id"])]
    pool = [(a, "equity") for a in eq_assets] + [(a, "crypto") for a in cr_assets]
    if not pool:
        raise ValueError("No compatible assets found in fake_data series table.")

    run_times = sorted(pd.DatetimeIndex(scores["run_time"].unique()))
    if not run_times:
        raise ValueError("fake_data scores table is empty.")

    daily_list, intra_list, ob_list = [], [], []
    up_v_list, up_f_list = [], []
    anchor_list, vol_list, cm_list, ic_list, sv_list = [], [], [], [], []
    asset_ids, asset_types = [], []
    trajs = np.zeros((n_samples, 2, h_max), dtype=np.float32)
    lmask = np.zeros((n_samples, 2, h_max), dtype=np.float32)
    sfeat = np.zeros((n_samples, 4, h_max), dtype=np.float32)
    vstep = np.zeros((n_samples, h_max), dtype=np.float32)

    for i in range(n_samples):
        aid, atype = pool[i % len(pool)]
        rt = run_times[i % len(run_times)]
        sc_in, raw_in = extract_o3_inputs_at_time(
            run_time=rt,
            asset_id=aid,
            series=series,
            order_book=order_book,
            scores=scores,
            config=cfg,
            asset_type=atype,
            enforce_oof_gap=True,
            allow_live=False,
        )
        arrs = inputs_to_arrays(
            score_inputs=sc_in,
            raw_inputs=raw_in,
            config=cfg,
            run_time=rt,
            asset_type_override=atype,
            enforce_oof_gap=True,
            allow_live=False,
        )
        daily_list.append(arrs["daily"][0])
        intra_list.append(arrs["intraday"][0])
        ob_list.append(arrs["ob_features"][0])
        up_v_list.append(arrs["upstream_values"][0])
        up_f_list.append(arrs["upstream_flags"][0])
        anchor_list.append(float(arrs["anchor_price"][0]))
        vol_list.append(float(arrs["causal_daily_vol"][0]))
        cm_list.append(float(arrs["candles_missing"][0]))
        ic_list.append(float(arrs["is_crypto"][0]))
        sv_list.append(float(arrs["step_vol_scales"][0]))
        asset_ids.append(aid)
        asset_types.append(atype)

        s = float(arrs["step_vol_scales"][0])
        if atype == "crypto":
            h = h_cr
            trajs[i, 0, :h] = rng.normal(0.0, s, size=h).astype(np.float32)
            lmask[i, 0, :h] = 1.0
            vstep[i, :h] = 1.0
            sfeat[i, :, :h] = build_structural_features(h, "crypto", bars_per_session=bars_per_session, bars_per_day=bars_per_day)
        else:
            h = h_eq
            ov = build_overnight_mask(h, "equity", bars_per_session=bars_per_session)
            gaps = raw_in["asset_candles"]["causal_overnight_gaps"]
            if gaps.size >= 5:
                sampled_jumps = rng.choice(gaps, size=h, replace=True).astype(np.float32)
            else:
                sampled_jumps = rng.normal(0.0, s * 2.5, size=h).astype(np.float32)
            trajs[i, 0, :h] = rng.normal(0.0, s, size=h).astype(np.float32) * (1.0 - ov)
            trajs[i, 1, :h] = sampled_jumps * ov
            lmask[i, 0, :h] = 1.0 - ov
            lmask[i, 1, :h] = ov
            vstep[i, :h] = 1.0
            sfeat[i, :, :h] = build_structural_features(h, "equity", bars_per_session=bars_per_session, bars_per_day=bars_per_day)

    up_vals = np.stack(up_v_list, axis=0)
    up_flags = np.stack(up_f_list, axis=0)
    score_inputs: dict[str, Any] = {}
    for mid in O3_UPSTREAM_MODELS:
        idxs = [k for k, (m, _, _) in enumerate(UPSTREAM_CHANNEL_SPECS) if m == mid]
        score_inputs[mid] = {"value": up_vals[:, idxs], "missing_flag": up_flags[:, idxs]}

    return {
        "score_inputs": score_inputs,
        "raw_inputs": {
            "asset_candles": {
                "asset_id": asset_ids,
                "asset_type": asset_types,
                "daily": np.stack(daily_list, axis=0),
                "intraday": np.stack(intra_list, axis=0),
                "anchor_price": np.asarray(anchor_list, dtype=np.float32),
                "causal_daily_vol": np.asarray(vol_list, dtype=np.float32),
                "candles_missing_flag": np.asarray(cm_list, dtype=np.float32),
            },
            "recent_order_book": np.stack(ob_list, axis=0),
        },
        "trajectories": trajs,
        "loss_mask": lmask,
        "struct_feats": sfeat,
        "valid_steps": vstep,
        "is_crypto": np.asarray(ic_list, dtype=np.float32),
        "step_vol_scales": np.asarray(sv_list, dtype=np.float32),
        "trained_through": pd.Timestamp(max(run_times)).tz_convert("UTC"),
    }


def build_o3_dataset_from_real_tables(
    *,
    series: pd.DataFrame,
    order_book: pd.DataFrame,
    scores: pd.DataFrame,
    asset_ids: list[str],
    run_times: list[pd.Timestamp],
    config: dict[str, Any],
    max_label_end_time: pd.Timestamp | None = None,
) -> dict[str, Any]:
    """Build strictly causal real-data O3 training dataset using ONLY realized future paths.

    Each sample pairs causal features known at ``run_time`` with the exact subsequent
    130x30m equity (with session-boundary overnight jumps) or 168x2h crypto realized
    log-return trajectory ending at or before ``max_label_end_time``.
    """
    validate_series(series)
    if scores is not None and not scores.empty:
        validate_scores(scores.loc[scores["model_id"].isin(O3_UPSTREAM_MODELS)], enforce_oof_gap=True, allow_live=False)
    h_eq = int(config["horizons"]["equity_steps"])
    h_cr = int(config["horizons"]["crypto_steps"])
    h_max = max(h_eq, h_cr)
    bars_per_session = int(config["horizons"]["equity_bars_per_session"])
    bars_per_day = int(config["horizons"]["crypto_bars_per_day"])
    max_end = _to_utc_ts(max_label_end_time) if max_label_end_time is not None else None

    series_by_aid: dict[str, tuple[pd.DataFrame, np.ndarray]] = {}
    for aid_k, grp in series.loc[series["asset_id"].isin(asset_ids)].groupby("asset_id", sort=False):
        s_ord = grp.sort_values("known_time", kind="mergesort").reset_index(drop=True)
        kt_ns = pd.to_datetime(s_ord["known_time"], utc=True).astype("int64").to_numpy()
        series_by_aid[str(aid_k)] = (s_ord, kt_ns)

    daily_list, intra_list, ob_list = [], [], []
    anchor_list, vol_list, cm_list, ic_list, sv_list = [], [], [], [], []
    kept_ids, kept_types, kept_rts = [], [], []
    traj_list, lmask_list, sfeat_list, vstep_list = [], [], [], []

    for aid in asset_ids:
        if str(aid) not in series_by_aid:
            continue
        aid_ser, aid_kt_ns = series_by_aid[str(aid)]
        atype = infer_asset_type(aid)
        h_req = h_cr if atype == "crypto" else h_eq
        field_name = "close_2h" if atype == "crypto" else "close_30m"
        asset_bars = aid_ser.loc[aid_ser["field"] == field_name].sort_values("event_time")
        if asset_bars.empty:
            continue
        bar_times = pd.DatetimeIndex(asset_bars["event_time"])
        bar_vals = asset_bars["value"].to_numpy(dtype=np.float64)

        for raw_rt in run_times:
            rt = _to_utc_ts(raw_rt)
            fut_mask = bar_times > rt
            if max_end is not None:
                fut_mask &= bar_times <= max_end
            fut_idx = np.flatnonzero(fut_mask)
            if fut_idx.size < h_req:
                continue
            fut_idx = fut_idx[:h_req]
            past_idx = np.flatnonzero(bar_times <= rt)
            if past_idx.size == 0:
                continue
            p0 = float(bar_vals[past_idx[-1]])
            if not math.isfinite(p0) or p0 <= 0.0:
                continue
            seq_prices = np.concatenate([[p0], bar_vals[fut_idx]])
            if not np.all(np.isfinite(seq_prices) & (seq_prices > 0.0)):
                continue
            rets = np.log(seq_prices[1:] / seq_prices[:-1]).astype(np.float32)

            pit_hi = int(np.searchsorted(aid_kt_ns, rt.value, side="right"))
            pit_lo = int(np.searchsorted(aid_kt_ns, (rt - pd.Timedelta(days=150)).value, side="left"))
            aid_pit_slice = aid_ser.iloc[pit_lo:pit_hi]

            _, raw_in = extract_o3_inputs_at_time(
                run_time=rt,
                asset_id=aid,
                series=aid_pit_slice,
                order_book=order_book,
                scores=None,
                config=config,
                asset_type=atype,
                enforce_oof_gap=True,
                allow_live=False,
                skip_validate=True,
            )
            arrs = inputs_to_arrays(
                score_inputs={m: None for m in O3_UPSTREAM_MODELS},
                raw_inputs=raw_in,
                config=config,
                run_time=rt,
                asset_type_override=atype,
                enforce_oof_gap=False,
                allow_live=True,
            )

            tr = np.zeros((2, h_max), dtype=np.float32)
            lm = np.zeros((2, h_max), dtype=np.float32)
            sf = np.zeros((4, h_max), dtype=np.float32)
            vs = np.zeros((h_max,), dtype=np.float32)

            if atype == "crypto":
                tr[0, :h_req] = rets
                lm[0, :h_req] = 1.0
                vs[:h_req] = 1.0
                sf[:, :h_req] = build_structural_features(h_req, "crypto", bars_per_session=bars_per_session, bars_per_day=bars_per_day)
            else:
                fut_ts = bar_times[fut_idx]
                prev_ts = pd.DatetimeIndex([bar_times[past_idx[-1]]]).append(fut_ts[:-1])
                gap_hours = (fut_ts - prev_ts).total_seconds().to_numpy() / 3600.0
                ov = (gap_hours > 2.0).astype(np.float32)
                tr[0, :h_req] = rets * (1.0 - ov)
                tr[1, :h_req] = rets * ov
                lm[0, :h_req] = 1.0 - ov
                lm[1, :h_req] = ov
                vs[:h_req] = 1.0
                sf[0, :h_req] = ov
                sf[1, :h_req] = 0.0
                idx_p = np.arange(h_req, dtype=np.float32)
                phase = (2.0 * math.pi * (idx_p % float(bars_per_session))) / max(float(bars_per_session), 1.0)
                sf[2, :h_req] = np.sin(phase)
                sf[3, :h_req] = np.cos(phase)

            daily_list.append(arrs["daily"][0])
            intra_list.append(arrs["intraday"][0])
            ob_list.append(arrs["ob_features"][0])
            anchor_list.append(float(p0))
            vol_list.append(float(arrs["causal_daily_vol"][0]))
            cm_list.append(float(arrs["candles_missing"][0]))
            ic_list.append(float(arrs["is_crypto"][0]))
            sv_list.append(float(arrs["step_vol_scales"][0]))
            kept_ids.append(aid)
            kept_types.append(atype)
            kept_rts.append(rt)
            traj_list.append(tr)
            lmask_list.append(lm)
            sfeat_list.append(sf)
            vstep_list.append(vs)

    if not traj_list:
        raise ValueError("No valid realized full-horizon trajectories found for O3 real-data training.")

    raw_score_map = {
        mid: (scores.loc[scores["model_id"] == mid] if (scores is not None and not scores.empty) else None)
        for mid in O3_UPSTREAM_MODELS
    }
    up_vals, up_flags = pack_upstream_scores(
        raw_score_map,
        batch_size=len(kept_ids),
        asset_ids=kept_ids,
        run_times=kept_rts,
        enforce_oof_gap=True,
        allow_live=False,
        skip_validate=True,
    )
    score_inputs: dict[str, Any] = {}
    for mid in O3_UPSTREAM_MODELS:
        idxs = [k for k, (m, _, _) in enumerate(UPSTREAM_CHANNEL_SPECS) if m == mid]
        score_inputs[mid] = {"value": up_vals[:, idxs], "missing_flag": up_flags[:, idxs]}

    return {
        "score_inputs": score_inputs,
        "raw_inputs": {
            "asset_candles": {
                "asset_id": kept_ids,
                "asset_type": kept_types,
                "daily": np.stack(daily_list, axis=0),
                "intraday": np.stack(intra_list, axis=0),
                "anchor_price": np.asarray(anchor_list, dtype=np.float32),
                "causal_daily_vol": np.asarray(vol_list, dtype=np.float32),
                "candles_missing_flag": np.asarray(cm_list, dtype=np.float32),
            },
            "recent_order_book": np.stack(ob_list, axis=0),
        },
        "trajectories": np.stack(traj_list, axis=0),
        "loss_mask": np.stack(lmask_list, axis=0),
        "struct_feats": np.stack(sfeat_list, axis=0),
        "valid_steps": np.stack(vstep_list, axis=0),
        "is_crypto": np.asarray(ic_list, dtype=np.float32),
        "step_vol_scales": np.asarray(sv_list, dtype=np.float32),
        "trained_through": max_end,
    }


def make_torch_batch(data: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    """Move prepared numpy dict tensors to target torch device."""
    return {k: torch.from_numpy(v).to(device=device) for k, v in data.items()}
