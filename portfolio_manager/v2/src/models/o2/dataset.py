"""Dataset, dual-mode L1/L2 order-book feature extraction, scaler, and synthetic helpers for Model O2."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import Dataset

from contracts.asof import filter_pit
from contracts.validators import _to_utc_ts, validate_scores
from contracts.wiring import WIRING_TABLE
from src.paths import CONFIGS_DIR

O2_UPSTREAM_MODELS: tuple[str, ...] = WIRING_TABLE["O2"].upstream_scores

# Canonical flattened upstream score slots spanning all 10 O2 upstream models (13 slots total).
O2_SCORE_SLOTS: tuple[tuple[str, str], ...] = (
    ("F1", "rank_score"),
    ("O1", "prob_bullish"),
    ("O1", "prob_bearish"),
    ("O1", "prob_neutral"),
    ("N3", "equity_risk_on"),
    ("N4", "crypto_risk_on"),
    ("P1", "sp500_score"),
    ("P2", "intl_etf_score"),
    ("P3", "crypto_market_score"),
    ("P4", "commodity_score"),
    ("P4", "commodity_market_score"),
    ("P5", "fat_cap_score"),
    ("X1", "crypto_macro_risk"),
)

O2_MODEL_OUTPUTS: dict[str, tuple[str, ...]] = {
    mid: tuple(out for m, out in O2_SCORE_SLOTS if m == mid) for mid in O2_UPSTREAM_MODELS
}

O2_ASSET_SPECIFIC_MODELS: frozenset[str] = frozenset({"F1", "O1"})

L2_FEAT_DIM = 41
L1_FEAT_DIM = 10


def load_o2_config(config_path: Path | str | None = None, *, tiny: bool = False) -> dict[str, Any]:
    """Load O2 YAML config and attach active_architecture / active_training views."""
    path = Path(config_path) if config_path is not None else (CONFIGS_DIR / "models" / "o2.yaml")
    cfg: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    arch_key = "tiny_architecture" if tiny else "architecture"
    train_key = "smoke_training" if tiny else "training"
    cfg["active_architecture"] = dict(cfg[arch_key])
    cfg["active_training"] = dict(cfg[train_key])
    offsets = [float(x) for x in cfg["survival"]["offset_grid_bps"]]
    if len(offsets) < 2 or any(offsets[i] >= offsets[i + 1] for i in range(len(offsets) - 1)):
        raise ValueError(f"offset_grid_bps must be strictly ascending (aggressive->passive), got {offsets}.")
    return cfg


def detect_order_book_mode(ob_df: pd.DataFrame | None) -> str:
    """Detect whether order book rows represent 'full_depth' (L2), 'top_of_book' (L1), or 'missing'."""
    if ob_df is None or ob_df.empty:
        return "missing"
    sides = ob_df["side"].astype(str).str.lower()
    l0 = ob_df.loc[ob_df["level"] == 0]
    has_bid = bool((sides.loc[l0.index] == "bid").any())
    has_ask = bool((sides.loc[l0.index] == "ask").any())
    if not (has_bid and has_ask):
        return "missing"
    if bool((ob_df["level"] >= 1).any()):
        return "full_depth"
    return "top_of_book"


def _safe_slope(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 2:
        return 0.0
    xm = x[mask]
    ym = y[mask]
    dx = xm - xm.mean()
    denom = float(np.dot(dx, dx))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(dx, ym - ym.mean()) / denom)


def _snapshot_top_of_book(snap: pd.DataFrame, eps: float = 1e-8) -> tuple[float, float, float, float, float] | None:
    sides = snap["side"].astype(str).str.lower()
    bids = snap.loc[(sides == "bid") & (snap["level"] == 0)]
    asks = snap.loc[(sides == "ask") & (snap["level"] == 0)]
    if bids.empty or asks.empty:
        return None
    bid_p = float(bids["price"].iloc[-1])
    ask_p = float(asks["price"].iloc[-1])
    bid_s = max(0.0, float(bids["size"].iloc[-1]))
    ask_s = max(0.0, float(asks["size"].iloc[-1]))
    if not (np.isfinite(bid_p) and np.isfinite(ask_p) and bid_p > 0.0 and ask_p > 0.0):
        return None
    mid = 0.5 * (bid_p + ask_p)
    if mid <= eps:
        return None
    return bid_p, ask_p, bid_s, ask_s, mid


def extract_o2_order_book_features_for_asset(
    order_book: pd.DataFrame | None,
    *,
    asset_id: str,
    run_time: pd.Timestamp | str,
    mode: str = "auto",
    max_levels: int = 5,
    lookback_snapshots: int = 20,
    fallback_mid_price: float = 1.0,
    eps: float = 1e-8,
) -> dict[str, Any]:
    """Extract dual-mode L2 (41-d) and L1 (10-d) features strictly at ``time <= run_time``.

    When ``mode="top_of_book"`` is forced on an L2 book, deeper levels (``level >= 1``) are
    explicitly excluded so zero L2 information leaks into top-of-book evaluation.
    """
    if mode not in ("auto", "full_depth", "top_of_book"):
        raise ValueError(f"Invalid mode '{mode}'; expected auto | full_depth | top_of_book.")

    l2 = np.zeros((L2_FEAT_DIM,), dtype=np.float32)
    l1 = np.zeros((L1_FEAT_DIM,), dtype=np.float32)
    missing_out = {
        "l2_features": l2,
        "l1_features": l1,
        "is_full_depth": 0.0,
        "ob_missing_flag": 1.0,
        "mid_price": float(max(fallback_mid_price, 1e-6)),
        "half_spread_bps": 0.0,
        "detected_mode": "missing",
    }

    if order_book is None or order_book.empty:
        return missing_out

    rt = _to_utc_ts(run_time)
    pit = filter_pit(order_book, rt, time_col="time", reject_future=False)
    sub = pit.loc[pit["asset_id"] == asset_id].copy()
    if sub.empty:
        return missing_out

    # Restrict strictly to level 0 if top_of_book mode is explicitly requested.
    if mode == "top_of_book":
        sub = sub.loc[sub["level"] == 0].copy()
        if sub.empty:
            return missing_out

    detected = detect_order_book_mode(sub)
    if detected == "missing":
        return missing_out

    eff_mode = detected if mode == "auto" else mode
    if eff_mode == "full_depth" and detected != "full_depth":
        # Graceful fallback when full_depth is requested on L1-only asset data.
        eff_mode = "top_of_book"

    unique_times = sorted(sub["time"].unique())[-lookback_snapshots:]
    sub = sub.loc[sub["time"].isin(unique_times)].copy()

    # Collect valid per-snapshot top-of-book summaries for temporal features.
    mids: list[float] = []
    spreads: list[float] = []
    imbs: list[float] = []
    last_valid_ts = None
    last_top: tuple[float, float, float, float, float] | None = None
    for ts in unique_times:
        snap = sub.loc[sub["time"] == ts]
        tob = _snapshot_top_of_book(snap, eps=eps)
        if tob is None:
            continue
        bp, ap, bs, a_s, m = tob
        spr = max(0.0, (ap - bp) / m * 1e4)
        denom = bs + a_s
        imb = (bs - a_s) / denom if denom > eps else 0.0
        mids.append(m)
        spreads.append(spr)
        imbs.append(imb)
        last_valid_ts = ts
        last_top = tob

    if last_top is None or last_valid_ts is None:
        return missing_out

    bid_p0, ask_p0, bid_s0, ask_s0, mid = last_top
    spread_bps = max(0.0, (ask_p0 - bid_p0) / mid * 1e4)
    half_spread_bps = 0.5 * spread_bps
    denom0 = bid_s0 + ask_s0
    l0_imb = (bid_s0 - ask_s0) / denom0 if denom0 > eps else 0.0
    microprice = (ask_p0 * bid_s0 + bid_p0 * ask_s0) / denom0 if denom0 > eps else mid
    micro_off_bps = (microprice - mid) / mid * 1e4
    log_bs0 = float(np.log1p(bid_s0))
    log_as0 = float(np.log1p(ask_s0))

    if len(mids) >= 2:
        t_mid_drift = (mids[-1] - mids[0]) / max(mids[0], eps) * 1e4
        t_spr_chg = spreads[-1] - spreads[0]
        t_imb_delta = imbs[-1] - imbs[0]
        mid_rets_bps = np.diff(np.log(np.maximum(np.asarray(mids, dtype=np.float64), eps))) * 1e4
        mid_vol_bps = float(np.std(mid_rets_bps)) if len(mid_rets_bps) > 0 else 0.0
    else:
        t_mid_drift = 0.0
        t_spr_chg = 0.0
        t_imb_delta = 0.0
        mid_vol_bps = 0.0
    snap_cnt_log = float(np.log1p(len(mids)))

    l1[:] = np.nan_to_num(
        np.array(
            [
                spread_bps,
                l0_imb,
                micro_off_bps,
                log_bs0,
                log_as0,
                t_mid_drift,
                t_spr_chg,
                t_imb_delta,
                snap_cnt_log,
                mid_vol_bps,
            ],
            dtype=np.float32,
        ),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    if eff_mode == "full_depth":
        last_snap = sub.loc[sub["time"] == last_valid_ts]
        sides = last_snap["side"].astype(str).str.lower()
        bid_rows = last_snap.loc[sides == "bid"].sort_values("level").drop_duplicates("level", keep="last")
        ask_rows = last_snap.loc[sides == "ask"].sort_values("level").drop_duplicates("level", keep="last")

        bid_prices = np.zeros((max_levels,), dtype=np.float64)
        bid_sizes = np.zeros((max_levels,), dtype=np.float64)
        ask_prices = np.zeros((max_levels,), dtype=np.float64)
        ask_sizes = np.zeros((max_levels,), dtype=np.float64)

        for row in bid_rows.itertuples(index=False):
            lvl = int(row.level)
            if 0 <= lvl < max_levels and np.isfinite(row.price) and np.isfinite(row.size):
                bid_prices[lvl] = float(row.price)
                bid_sizes[lvl] = max(0.0, float(row.size))
        for row in ask_rows.itertuples(index=False):
            lvl = int(row.level)
            if 0 <= lvl < max_levels and np.isfinite(row.price) and np.isfinite(row.size):
                ask_prices[lvl] = float(row.price)
                ask_sizes[lvl] = max(0.0, float(row.size))

        tot_bid = float(np.sum(bid_sizes))
        tot_ask = float(np.sum(ask_sizes))
        tot_all = tot_bid + tot_ask

        per_level_feats: list[float] = []
        bid_dists = np.zeros((max_levels,), dtype=np.float64)
        ask_dists = np.zeros((max_levels,), dtype=np.float64)
        for lvl in range(max_levels):
            bs = bid_sizes[lvl]
            a_s = ask_sizes[lvl]
            d_lvl = bs + a_s
            lvl_imb = (bs - a_s) / d_lvl if d_lvl > eps else 0.0
            b_frac = bs / tot_bid if tot_bid > eps else 0.0
            a_frac = a_s / tot_ask if tot_ask > eps else 0.0
            b_dist = max(0.0, (mid - bid_prices[lvl]) / mid * 1e4) if bid_prices[lvl] > 0.0 else 0.0
            a_dist = max(0.0, (ask_prices[lvl] - mid) / mid * 1e4) if ask_prices[lvl] > 0.0 else 0.0
            bid_dists[lvl] = b_dist
            ask_dists[lvl] = a_dist
            per_level_feats.extend([lvl_imb, b_frac, a_frac, b_dist, a_dist])

        cum_imb = (tot_bid - tot_ask) / tot_all if tot_all > eps else 0.0
        bid_cum_norm = np.cumsum(bid_sizes) / max(tot_bid, eps)
        ask_cum_norm = np.cumsum(ask_sizes) / max(tot_ask, eps)
        bid_valid = bid_prices > 0.0
        ask_valid = ask_prices > 0.0
        bid_slope = _safe_slope(bid_dists[bid_valid], bid_cum_norm[bid_valid])
        ask_slope = _safe_slope(ask_dists[ask_valid], ask_cum_norm[ask_valid])

        # Depth-weighted mid across all valid levels.
        w_bid_px = float(np.sum(bid_prices * bid_sizes) / max(tot_bid, eps)) if tot_bid > eps else bid_p0
        w_ask_px = float(np.sum(ask_prices * ask_sizes) / max(tot_ask, eps)) if tot_ask > eps else ask_p0
        weighted_mid = (w_ask_px * tot_bid + w_bid_px * tot_ask) / max(tot_all, eps)
        w_mid_off_bps = (weighted_mid - mid) / mid * 1e4
        depth_conc_l0 = (bid_sizes[0] + ask_sizes[0]) / tot_all if tot_all > eps else 0.0

        l2_vec = (
            [spread_bps, l0_imb, micro_off_bps, log_bs0, log_as0]
            + per_level_feats
            + [
                cum_imb,
                bid_slope,
                ask_slope,
                w_mid_off_bps,
                float(np.log1p(tot_bid)),
                float(np.log1p(tot_ask)),
                depth_conc_l0,
                t_mid_drift,
                t_spr_chg,
                t_imb_delta,
                snap_cnt_log,
            ]
        )
        assert len(l2_vec) == L2_FEAT_DIM
        l2[:] = np.nan_to_num(np.array(l2_vec, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    return {
        "l2_features": l2,
        "l1_features": l1,
        "is_full_depth": 1.0 if eff_mode == "full_depth" else 0.0,
        "ob_missing_flag": 0.0,
        "mid_price": float(mid),
        "half_spread_bps": float(half_spread_bps),
        "detected_mode": eff_mode,
    }


def _broadcast_score_array(
    arr: np.ndarray, batch_size: int, k: int, model_id: str, field_name: str
) -> np.ndarray:
    if arr.ndim == 0:
        return np.full((batch_size, k), float(arr), dtype=np.float32)
    if arr.ndim == 1:
        if arr.shape[0] == batch_size and k == 1:
            return arr[:, None]
        if arr.shape[0] == batch_size and k > 1:
            return np.repeat(arr[:, None], k, axis=1)
        if batch_size == 1 and arr.shape[0] == k:
            return arr[None, :]
    if arr.ndim == 2:
        if arr.shape == (batch_size, k):
            return arr
        if arr.shape == (batch_size, 1) and k > 1:
            return np.repeat(arr, k, axis=1)
    raise ValueError(
        f"Score shape mismatch for {model_id}.{field_name}: got {arr.shape}, expected ({batch_size}, {k})."
    )


def extract_o2_score_arrays(
    score_inputs: dict[str, Any] | None,
    *,
    batch_size: int,
    asset_ids: list[str] | None = None,
    run_times: list[pd.Timestamp] | None = None,
    enforce_oof_gap: bool = False,
    allow_live: bool = True,
    skip_validate: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract aligned [B, 13] float32 values and missing flags for all 10 O2 upstream models."""
    n_slots = len(O2_SCORE_SLOTS)
    vals = np.zeros((batch_size, n_slots), dtype=np.float32)
    flags = np.ones((batch_size, n_slots), dtype=np.float32)
    if not score_inputs:
        return vals, flags

    slot_index = {slot: idx for idx, slot in enumerate(O2_SCORE_SLOTS)}
    q_ns = (
        pd.to_datetime(pd.Index(run_times), utc=True).astype("int64").to_numpy()
        if run_times is not None
        else None
    )

    def _build_rt_lookup(df_slice: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        v_num = df_slice["value"].to_numpy(dtype=np.float64)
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

    for model_id in O2_UPSTREAM_MODELS:
        if model_id not in score_inputs or score_inputs[model_id] is None:
            continue
        payload = score_inputs[model_id]
        expected_outputs = O2_MODEL_OUTPUTS[model_id]

        if isinstance(payload, pd.DataFrame):
            if payload.empty:
                continue
            sub = payload.loc[payload["model_id"] == model_id]
            if sub.empty:
                continue
            if not skip_validate:
                validate_scores(sub, enforce_oof_gap=enforce_oof_gap, allow_live=allow_live)
            for out_name in expected_outputs:
                s_idx = slot_index[(model_id, out_name)]
                c_out = sub.loc[sub["output_name"] == out_name]
                if c_out.empty:
                    continue
                g_rt, g_val, g_ok = _build_rt_lookup(c_out)
                by_asset: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
                if model_id in O2_ASSET_SPECIFIC_MODELS and asset_ids is not None:
                    want_aids = set(asset_ids)
                    c_rel = c_out.loc[c_out["asset_id"].isin(want_aids)]
                    for aid_k, grp_a in c_rel.groupby("asset_id", sort=False):
                        by_asset[str(aid_k)] = _build_rt_lookup(grp_a)

                for i in range(batch_size):
                    rt_u, mean_u, ok_u = g_rt, g_val, g_ok
                    if by_asset and asset_ids is not None and asset_ids[i] in by_asset:
                        a_rt, a_val, a_ok = by_asset[asset_ids[i]]
                        if q_ns is None or (a_rt.size > 0 and a_rt[0] <= q_ns[i]):
                            rt_u, mean_u, ok_u = a_rt, a_val, a_ok
                    if rt_u.size == 0:
                        continue
                    pos = (rt_u.size - 1) if q_ns is None else (int(np.searchsorted(rt_u, q_ns[i], side="right")) - 1)
                    if pos >= 0 and bool(ok_u[pos]):
                        vals[i, s_idx] = mean_u[pos]
                        flags[i, s_idx] = 0.0
            continue

        if isinstance(payload, dict):
            if "value" in payload and "missing_flag" in payload:
                arr_v = _broadcast_score_array(
                    np.asarray(payload["value"], dtype=np.float32),
                    batch_size,
                    len(expected_outputs),
                    model_id,
                    "value",
                )
                arr_f = _broadcast_score_array(
                    np.asarray(payload["missing_flag"], dtype=np.float32),
                    batch_size,
                    len(expected_outputs),
                    model_id,
                    "missing_flag",
                )
                for j, out_name in enumerate(expected_outputs):
                    s_idx = slot_index[(model_id, out_name)]
                    finite = np.isfinite(arr_v[:, j])
                    bad = (~np.isfinite(arr_f[:, j])) | (arr_f[:, j] > 0.5) | (~finite)
                    vals[:, s_idx] = np.where(bad, 0.0, arr_v[:, j])
                    flags[:, s_idx] = np.where(bad, 1.0, 0.0)
            else:
                for out_name in expected_outputs:
                    if out_name not in payload or payload[out_name] is None:
                        continue
                    sub_p = payload[out_name]
                    arr_v = _broadcast_score_array(
                        np.asarray(sub_p["value"], dtype=np.float32), batch_size, 1, model_id, f"{out_name}.value"
                    )
                    arr_f = _broadcast_score_array(
                        np.asarray(sub_p["missing_flag"], dtype=np.float32),
                        batch_size,
                        1,
                        model_id,
                        f"{out_name}.missing_flag",
                    )
                    s_idx = slot_index[(model_id, out_name)]
                    finite = np.isfinite(arr_v[:, 0])
                    bad = (~np.isfinite(arr_f[:, 0])) | (arr_f[:, 0] > 0.5) | (~finite)
                    vals[:, s_idx] = np.where(bad, 0.0, arr_v[:, 0])
                    flags[:, s_idx] = np.where(bad, 1.0, 0.0)
            continue

        raise TypeError(f"Unsupported score_inputs['{model_id}'] type: {type(payload)!r}")

    return vals, flags


def normalize_o2_order_book_input(
    ob_input: Any,
    *,
    config: dict[str, Any],
    asset_ids: list[str] | None = None,
    run_times: list[pd.Timestamp] | None = None,
    mode: str | None = None,
    sides: list[str] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Normalize raw_inputs['recent_order_book'] (dict or ORDER_BOOK_SCHEMA DataFrame) into tensors."""
    ob_cfg = config["order_book"]
    eff_mode = mode if mode is not None else str(ob_cfg.get("default_mode", "auto"))
    max_levels = int(ob_cfg.get("max_levels", 5))
    lookback = int(ob_cfg.get("lookback_snapshots", 20))
    fallback_mid = float(ob_cfg.get("fallback_mid_price", 1.0))
    default_side_str = str(ob_cfg.get("default_side", "buy")).lower()
    default_side_sign = 1.0 if default_side_str == "buy" else -1.0

    def _resolve_sides(n: int, supplied: Any) -> np.ndarray:
        if supplied is None:
            return np.full((n,), default_side_sign, dtype=np.float32)
        arr = np.asarray(supplied)
        if arr.dtype.kind in ("U", "S", "O"):
            return np.array([1.0 if str(s).lower() == "buy" else -1.0 for s in arr], dtype=np.float32)
        return np.where(arr.astype(np.float32) >= 0.0, 1.0, -1.0).astype(np.float32)

    if ob_input is None:
        ids = list(asset_ids) if asset_ids is not None else ["UNKNOWN"]
        b = len(ids)
        return {
            "l2_features": np.zeros((b, L2_FEAT_DIM), dtype=np.float32),
            "l1_features": np.zeros((b, L1_FEAT_DIM), dtype=np.float32),
            "is_full_depth": np.zeros((b,), dtype=np.float32),
            "ob_missing_flag": np.ones((b,), dtype=np.float32),
            "mid_prices": np.full((b,), max(fallback_mid, 1e-6), dtype=np.float32),
            "half_spread_bps": np.zeros((b,), dtype=np.float32),
            "sides": _resolve_sides(b, sides),
            "asset_ids": ids,
        }

    if isinstance(ob_input, pd.DataFrame):
        if run_times is None:
            raise ValueError("run_times must be provided when raw_inputs['recent_order_book'] is a DataFrame.")
        if asset_ids is None:
            inferred = sorted(ob_input["asset_id"].dropna().unique()) if not ob_input.empty else ["UNKNOWN"]
            asset_ids = inferred if inferred else ["UNKNOWN"]
        b = len(asset_ids)
        rt_list = run_times if len(run_times) == b else [run_times[0]] * b
        feats = [
            extract_o2_order_book_features_for_asset(
                ob_input,
                asset_id=aid,
                run_time=rt,
                mode=eff_mode,
                max_levels=max_levels,
                lookback_snapshots=lookback,
                fallback_mid_price=fallback_mid,
            )
            for aid, rt in zip(asset_ids, rt_list)
        ]
        return {
            "l2_features": np.stack([f["l2_features"] for f in feats], axis=0),
            "l1_features": np.stack([f["l1_features"] for f in feats], axis=0),
            "is_full_depth": np.array([f["is_full_depth"] for f in feats], dtype=np.float32),
            "ob_missing_flag": np.array([f["ob_missing_flag"] for f in feats], dtype=np.float32),
            "mid_prices": np.array([f["mid_price"] for f in feats], dtype=np.float32),
            "half_spread_bps": np.array([f["half_spread_bps"] for f in feats], dtype=np.float32),
            "sides": _resolve_sides(b, sides),
            "asset_ids": list(asset_ids),
        }

    if isinstance(ob_input, dict):
        l2 = np.asarray(ob_input.get("l2_features"), dtype=np.float32) if ob_input.get("l2_features") is not None else None
        l1 = np.asarray(ob_input.get("l1_features"), dtype=np.float32) if ob_input.get("l1_features") is not None else None
        if l2 is not None and l2.ndim == 1:
            l2 = l2[None, :]
        if l1 is not None and l1.ndim == 1:
            l1 = l1[None, :]
        if l2 is None and l1 is None:
            raise ValueError("recent_order_book dict must include 'l2_features' and/or 'l1_features'.")
        b = int(l2.shape[0] if l2 is not None else l1.shape[0])
        if l2 is None:
            l2 = np.zeros((b, L2_FEAT_DIM), dtype=np.float32)
        if l1 is None:
            l1 = np.zeros((b, L1_FEAT_DIM), dtype=np.float32)
        is_fd = (
            np.asarray(ob_input["is_full_depth"], dtype=np.float32).reshape(b)
            if "is_full_depth" in ob_input and ob_input["is_full_depth"] is not None
            else (
                np.ones((b,), dtype=np.float32)
                if ob_input.get("l2_features") is not None
                else np.zeros((b,), dtype=np.float32)
            )
        )
        if mode == "top_of_book":
            is_fd = np.zeros((b,), dtype=np.float32)
        ob_miss = (
            np.asarray(ob_input["ob_missing_flag"], dtype=np.float32).reshape(b)
            if "ob_missing_flag" in ob_input and ob_input["ob_missing_flag"] is not None
            else np.zeros((b,), dtype=np.float32)
        )
        mids = (
            np.asarray(ob_input["mid_prices"], dtype=np.float32).reshape(b)
            if "mid_prices" in ob_input and ob_input["mid_prices"] is not None
            else np.full((b,), max(fallback_mid, 1e-6), dtype=np.float32)
        )
        hspr = (
            np.asarray(ob_input["half_spread_bps"], dtype=np.float32).reshape(b)
            if "half_spread_bps" in ob_input and ob_input["half_spread_bps"] is not None
            else np.zeros((b,), dtype=np.float32)
        )
        resolved_sides = _resolve_sides(b, ob_input.get("sides") if sides is None else sides)
        ids = (
            list(ob_input["asset_ids"])
            if "asset_ids" in ob_input and ob_input["asset_ids"] is not None
            else (list(asset_ids) if asset_ids is not None else [f"ASSET_{i}" for i in range(b)])
        )
        return {
            "l2_features": l2,
            "l1_features": l1,
            "is_full_depth": is_fd,
            "ob_missing_flag": ob_miss,
            "mid_prices": mids,
            "half_spread_bps": hspr,
            "sides": resolved_sides,
            "asset_ids": ids,
        }

    raise TypeError(f"Unsupported raw_inputs['recent_order_book'] type: {type(ob_input)!r}")


@dataclass
class O2FeatureScaler:
    """Separate train-fit z-score scalers for full_depth (L2) and top_of_book (L1) branches."""

    l2_mean: np.ndarray
    l2_std: np.ndarray
    l1_mean: np.ndarray
    l1_std: np.ndarray
    clip_abs: float = 10.0
    eps: float = 1e-6

    @staticmethod
    def _fit_matrix(mat: np.ndarray, mask: np.ndarray, eps: float) -> tuple[np.ndarray, np.ndarray]:
        dim = mat.shape[1]
        valid = mask & np.isfinite(mat).all(axis=1)
        if bool(valid.any()):
            rows = mat[valid].astype(np.float64)
            mean = np.mean(rows, axis=0)
            std = np.std(rows, axis=0)
            std = np.where(np.isfinite(std) & (std > eps), std, 1.0)
            mean = np.where(np.isfinite(mean), mean, 0.0)
            return mean.astype(np.float32), std.astype(np.float32)
        return np.zeros((dim,), dtype=np.float32), np.ones((dim,), dtype=np.float32)

    @classmethod
    def fit(
        cls,
        *,
        l2_features: np.ndarray,
        l1_features: np.ndarray,
        is_full_depth: np.ndarray,
        ob_missing_flag: np.ndarray,
        clip_abs: float = 10.0,
        eps: float = 1e-6,
    ) -> "O2FeatureScaler":
        present = np.isfinite(ob_missing_flag) & (ob_missing_flag < 0.5)
        l2_mask = present & (is_full_depth > 0.5)
        l1_mask = present & (is_full_depth <= 0.5)
        # If no pure L1 rows exist in training, fit L1 scaler on L1 features from present L2 rows.
        if not bool(l1_mask.any()) and bool(present.any()):
            l1_mask = present
        l2_m, l2_s = cls._fit_matrix(l2_features, l2_mask, eps)
        l1_m, l1_s = cls._fit_matrix(l1_features, l1_mask, eps)
        return cls(l2_mean=l2_m, l2_std=l2_s, l1_mean=l1_m, l1_std=l1_s, clip_abs=clip_abs, eps=eps)

    def transform(
        self,
        l2_features: np.ndarray,
        l1_features: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        l2_safe = np.nan_to_num(l2_features, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        l1_safe = np.nan_to_num(l1_features, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        l2_out = np.clip((l2_safe - self.l2_mean) / np.maximum(self.l2_std, self.eps), -self.clip_abs, self.clip_abs)
        l1_out = np.clip((l1_safe - self.l1_mean) / np.maximum(self.l1_std, self.eps), -self.clip_abs, self.clip_abs)
        return l2_out.astype(np.float32), l1_out.astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "l2_mean": self.l2_mean.tolist(),
            "l2_std": self.l2_std.tolist(),
            "l1_mean": self.l1_mean.tolist(),
            "l1_std": self.l1_std.tolist(),
            "clip_abs": float(self.clip_abs),
            "eps": float(self.eps),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "O2FeatureScaler":
        return cls(
            l2_mean=np.asarray(data["l2_mean"], dtype=np.float32),
            l2_std=np.asarray(data["l2_std"], dtype=np.float32),
            l1_mean=np.asarray(data["l1_mean"], dtype=np.float32),
            l1_std=np.asarray(data["l1_std"], dtype=np.float32),
            clip_abs=float(data.get("clip_abs", 10.0)),
            eps=float(data.get("eps", 1e-6)),
        )

    def save(self, path: Path | str) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> "O2FeatureScaler":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


class O2Dataset(Dataset):
    """PyTorch Dataset over aligned O2 dual-mode order book features and survival targets."""

    def __init__(
        self,
        *,
        l2_features: np.ndarray,
        l1_features: np.ndarray,
        is_full_depth: np.ndarray,
        ob_missing_flag: np.ndarray,
        sides: np.ndarray,
        score_values: np.ndarray,
        score_flags: np.ndarray,
        event_bucket: np.ndarray,
        event_filled: np.ndarray,
        label_mask: np.ndarray,
    ) -> None:
        self.l2_features = np.asarray(l2_features, dtype=np.float32)
        self.l1_features = np.asarray(l1_features, dtype=np.float32)
        self.is_full_depth = np.asarray(is_full_depth, dtype=np.float32)
        self.ob_missing_flag = np.asarray(ob_missing_flag, dtype=np.float32)
        self.sides = np.asarray(sides, dtype=np.float32)
        self.score_values = np.asarray(score_values, dtype=np.float32)
        self.score_flags = np.asarray(score_flags, dtype=np.float32)
        self.event_bucket = np.asarray(event_bucket, dtype=np.int64)
        self.event_filled = np.asarray(event_filled, dtype=np.float32)
        self.label_mask = np.asarray(label_mask, dtype=np.float32)

    def __len__(self) -> int:
        return int(self.l2_features.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "l2_features": torch.from_numpy(self.l2_features[idx]),
            "l1_features": torch.from_numpy(self.l1_features[idx]),
            "is_full_depth": torch.tensor(float(self.is_full_depth[idx]), dtype=torch.float32),
            "ob_missing_flag": torch.tensor(float(self.ob_missing_flag[idx]), dtype=torch.float32),
            "side": torch.tensor(float(self.sides[idx]), dtype=torch.float32),
            "score_values": torch.from_numpy(self.score_values[idx]),
            "score_flags": torch.from_numpy(self.score_flags[idx]),
            "event_bucket": torch.from_numpy(self.event_bucket[idx]),
            "event_filled": torch.from_numpy(self.event_filled[idx]),
            "label_mask": torch.from_numpy(self.label_mask[idx]),
        }


def build_o2_batch_from_tables(
    *,
    pairs: list[tuple[pd.Timestamp, str]],
    order_book: pd.DataFrame,
    scores: pd.DataFrame,
    config: dict[str, Any] | None = None,
    mode: str | None = None,
    sides: list[str] | np.ndarray | None = None,
    enforce_oof_gap: bool = True,
    allow_live: bool = False,
) -> dict[str, Any]:
    """Assemble a contract-validated O2 batch from Parquet contract tables for (run_time, asset_id) pairs."""
    cfg = config if config is not None else load_o2_config(tiny=True)
    run_times = [_to_utc_ts(rt) for rt, _ in pairs]
    asset_ids = [str(aid) for _, aid in pairs]

    ob_dict = normalize_o2_order_book_input(
        order_book,
        config=cfg,
        asset_ids=asset_ids,
        run_times=run_times,
        mode=mode,
        sides=sides,
    )

    score_inputs: dict[str, Any] = {}
    if scores is not None and not scores.empty:
        validate_scores(scores, enforce_oof_gap=enforce_oof_gap, allow_live=allow_live)
        for mid in O2_UPSTREAM_MODELS:
            sub = scores.loc[scores["model_id"] == mid].copy()
            score_inputs[mid] = sub if not sub.empty else None
    else:
        for mid in O2_UPSTREAM_MODELS:
            score_inputs[mid] = None

    return {
        "score_inputs": score_inputs,
        "raw_inputs": {"recent_order_book": ob_dict},
        "run_times": run_times,
        "asset_ids": asset_ids,
    }


def make_synthetic_o2_dataset(
    *,
    n_samples: int = 32,
    seed: int = 42,
    config: dict[str, Any] | None = None,
    mix_modes: bool = True,
) -> dict[str, Any]:
    """Create a deterministic, learnable synthetic O2 survival dataset for CPU smoke tests.

    Half the examples use ``full_depth`` (L2, crypto-like) and half use ``top_of_book`` (L1, equity-like)
    when ``mix_modes=True``, with monotone fill-time outcomes across ``offset_grid_bps``.
    """
    cfg = config if config is not None else load_o2_config(tiny=True)
    offsets = np.asarray(cfg["survival"]["offset_grid_bps"], dtype=np.float32)
    n_offsets = len(offsets)
    n_buckets = len(cfg["survival"]["time_bucket_edges_sec"])
    rng = np.random.default_rng(seed)

    l2 = rng.normal(0.0, 0.5, size=(n_samples, L2_FEAT_DIM)).astype(np.float32)
    l1 = rng.normal(0.0, 0.5, size=(n_samples, L1_FEAT_DIM)).astype(np.float32)
    if mix_modes:
        is_fd = (np.arange(n_samples) % 2 == 0).astype(np.float32)
    else:
        is_fd = np.ones((n_samples,), dtype=np.float32)
    ob_miss = np.zeros((n_samples,), dtype=np.float32)
    mids = np.where(is_fd > 0.5, rng.uniform(2500.0, 65000.0, size=n_samples), rng.uniform(40.0, 450.0, size=n_samples)).astype(
        np.float32
    )
    half_spread = rng.uniform(1.5, 6.0, size=n_samples).astype(np.float32)
    sides = np.ones((n_samples,), dtype=np.float32)  # buy
    asset_ids = [
        "BTC/USD" if is_fd[i] > 0.5 else f"EQ_{i % 6}" for i in range(n_samples)
    ]
    base_rt = pd.Timestamp("2025-03-03T21:00:00Z")
    run_times = [base_rt + pd.Timedelta(days=2 * i) for i in range(n_samples)]

    score_inputs: dict[str, dict[str, np.ndarray]] = {}
    for mid in O2_UPSTREAM_MODELS:
        k = len(O2_MODEL_OUTPUTS[mid])
        vals = rng.normal(0.0, 0.4, size=(n_samples, k)).astype(np.float32)
        flags = np.zeros((n_samples, k), dtype=np.float32)
        score_inputs[mid] = {"value": vals, "missing_flag": flags}

    # Generate monotone fill times: higher liquidity/imbalance fills faster at deeper passive offsets.
    event_bucket = np.zeros((n_samples, n_offsets), dtype=np.int64)
    event_filled = np.zeros((n_samples, n_offsets), dtype=np.float32)
    label_mask = np.ones((n_samples, n_offsets), dtype=np.float32)

    for i in range(n_samples):
        if is_fd[i] > 0.5:
            signal = 1.1 * l2[i, 0] + 1.0 * l2[i, 1] + 0.6 * l2[i, 30]
        else:
            signal = 1.1 * l1[i, 0] + 1.0 * l1[i, 1] + 0.5 * l1[i, 9]
        signal += 0.4 * float(score_inputs["O1"]["value"][i, 0])
        # Threshold offset decreases with negative signal (tighter fill appetite).
        max_fill_offset = float(np.clip(8.0 + 6.0 * signal, -3.0, 26.0))
        for m, off in enumerate(offsets):
            gap = max_fill_offset - float(off)
            if gap >= 0.0:
                # Filled faster when offset is well below max_fill_offset
                bkt = int(np.clip(round((1.0 - min(gap / 20.0, 1.0)) * (n_buckets - 1)), 0, n_buckets - 1))
                event_bucket[i, m] = bkt
                event_filled[i, m] = 1.0
            else:
                # Right-censored at final bucket
                event_bucket[i, m] = n_buckets - 1
                event_filled[i, m] = 0.0

    return {
        "score_inputs": score_inputs,
        "raw_inputs": {
            "recent_order_book": {
                "l2_features": l2,
                "l1_features": l1,
                "is_full_depth": is_fd,
                "ob_missing_flag": ob_miss,
                "mid_prices": mids,
                "half_spread_bps": half_spread,
                "sides": sides,
                "asset_ids": asset_ids,
            }
        },
        "targets": {
            "event_bucket": event_bucket,
            "event_filled": event_filled,
            "label_mask": label_mask,
        },
        "run_times": run_times,
        "asset_ids": asset_ids,
    }
