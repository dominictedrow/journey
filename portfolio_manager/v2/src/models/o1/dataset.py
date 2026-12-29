"""Dataset, PIT feature extraction, scaler, and synthetic fixture helpers for Model O1."""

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

O1_UPSTREAM_MODELS: tuple[str, ...] = WIRING_TABLE["O1"].upstream_scores

# Canonical flattened upstream score slots spanning all 11 upstream models (15 slots total).
O1_SCORE_SLOTS: tuple[tuple[str, str], ...] = (
    ("F1", "rank_score"),
    ("N3", "equity_risk_on"),
    ("N4", "crypto_risk_on"),
    ("P1", "sp500_score"),
    ("P2", "intl_etf_score"),
    ("P3", "crypto_market_score"),
    ("P4", "commodity_score"),
    ("P4", "commodity_market_score"),
    ("P5", "fat_cap_score"),
    ("X1", "crypto_macro_risk"),
    ("X2", "consumer_wellbeing"),
    ("X3", "global_health_1"),
    ("X3", "global_health_2"),
    ("X3", "global_health_3"),
    ("X3", "global_health_4"),
)

# Maps model_id -> ordered output_names matching O1_SCORE_SLOTS.
O1_MODEL_OUTPUTS: dict[str, tuple[str, ...]] = {
    mid: tuple(out for m, out in O1_SCORE_SLOTS if m == mid) for mid in O1_UPSTREAM_MODELS
}

# Models whose scores are asset-specific (match asset_id first before fallback).
O1_ASSET_SPECIFIC_MODELS: frozenset[str] = frozenset({"F1"})

# Class index mapping matches contracts.wiring.WIRING_TABLE["O1"].output_names order.
O1_LABEL_TO_CLASS: dict[int, int] = {
    1: 0,   # bullish  -> prob_bullish
    -1: 1,  # bearish  -> prob_bearish
    0: 2,   # neutral  -> prob_neutral
}
O1_CLASS_NAMES: tuple[str, ...] = WIRING_TABLE["O1"].output_names


def load_o1_config(config_path: Path | str | None = None, *, tiny: bool = False) -> dict[str, Any]:
    """Load O1 YAML config and attach active_architecture / active_training views."""
    path = Path(config_path) if config_path is not None else (CONFIGS_DIR / "models" / "o1.yaml")
    cfg: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    arch_key = "tiny_architecture" if tiny else "architecture"
    train_key = "smoke_training" if tiny else "training"
    cfg["active_architecture"] = dict(cfg[arch_key])
    cfg["active_training"] = dict(cfg[train_key])
    return cfg


def label_value_to_class_idx(val: float) -> int:
    """Convert triple_barrier_10d scalar (+1 / -1 / 0) into class index (0 / 1 / 2), or -1 if invalid."""
    if not np.isfinite(val):
        return -1
    rounded = int(np.rint(val))
    if abs(val - rounded) > 1e-4 or rounded not in O1_LABEL_TO_CLASS:
        return -1
    return O1_LABEL_TO_CLASS[rounded]


def extract_o1_candle_array_for_asset(
    series: pd.DataFrame,
    *,
    asset_id: str,
    run_time: pd.Timestamp | str,
    max_seq_len: int,
    fields: dict[str, str] | None = None,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Build strictly causal left-padded [max_seq_len, 6] OHLCV features and [max_seq_len] valid mask.

    Every row is filtered strictly by ``known_time <= run_time`` via ``contracts.asof.filter_pit``.
    Forward-fill is strictly causal (``ffill`` only, never ``bfill``).
    """
    fmap = fields or {
        "open": "open_1d",
        "high": "high_1d",
        "low": "low_1d",
        "close": "close_1d",
        "volume": "volume_1d",
    }
    feat_dim = 6
    out = np.zeros((max_seq_len, feat_dim), dtype=np.float32)
    mask = np.zeros((max_seq_len,), dtype=np.float32)

    if series is None or series.empty:
        return out, mask

    rt = _to_utc_ts(run_time)
    pit = filter_pit(series, rt, time_col="known_time", reject_future=False)
    if pit.empty:
        return out, mask

    wanted = set(fmap.values())
    sub = pit.loc[(pit["asset_id"] == asset_id) & (pit["field"].isin(wanted))].copy()
    if sub.empty:
        return out, mask

    # Latest known vintage per (event_time, field) strictly within known_time <= run_time.
    sub = sub.sort_values(["event_time", "known_time"]).drop_duplicates(
        subset=["event_time", "field"], keep="last"
    )
    piv = sub.pivot(index="event_time", columns="field", values="value").sort_index()

    close_col = fmap["close"]
    if close_col not in piv.columns:
        return out, mask

    piv = piv.reindex(columns=[fmap["open"], fmap["high"], fmap["low"], close_col, fmap["volume"]])
    piv = piv.ffill()  # Strictly causal fill only; leading NaNs remain dropped below.
    piv = piv.loc[np.isfinite(piv[close_col]) & (piv[close_col] > eps)]
    if piv.empty:
        return out, mask

    piv = piv.iloc[-max_seq_len:]
    close = piv[close_col].to_numpy(dtype=np.float64)
    open_p = np.where(np.isfinite(piv[fmap["open"]].to_numpy(dtype=np.float64)), piv[fmap["open"]].to_numpy(dtype=np.float64), close)
    high_p = np.where(np.isfinite(piv[fmap["high"]].to_numpy(dtype=np.float64)), piv[fmap["high"]].to_numpy(dtype=np.float64), np.maximum(open_p, close))
    low_p = np.where(np.isfinite(piv[fmap["low"]].to_numpy(dtype=np.float64)), piv[fmap["low"]].to_numpy(dtype=np.float64), np.minimum(open_p, close))
    high_p = np.maximum(high_p, np.maximum(open_p, close))
    low_p = np.minimum(low_p, np.minimum(open_p, close))
    vol_raw = piv[fmap["volume"]].to_numpy(dtype=np.float64)
    vol = np.where(np.isfinite(vol_raw) & (vol_raw >= 0.0), vol_raw, 0.0)

    n = len(close)
    log_ret = np.zeros(n, dtype=np.float64)
    if n > 1:
        log_ret[1:] = np.log(np.maximum(close[1:], eps) / np.maximum(close[:-1], eps))

    denom = np.maximum(close, eps)
    hl_range = (high_p - low_p) / denom
    oc_body = (close - open_p) / denom
    upper_wick = (high_p - np.maximum(open_p, close)) / denom
    lower_wick = (np.minimum(open_p, close) - low_p) / denom
    log_vol = np.log1p(vol)
    # Strictly causal expanding mean baseline for relative volume
    causal_vol_mean = np.cumsum(log_vol) / np.arange(1, n + 1, dtype=np.float64)
    log_vol_rel = log_vol - causal_vol_mean

    feats = np.stack([log_ret, hl_range, oc_body, upper_wick, lower_wick, log_vol_rel], axis=-1)
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    out[-n:, :] = feats
    mask[-n:] = 1.0
    return out, mask


def extract_o1_score_arrays(
    score_inputs: dict[str, Any] | None,
    *,
    batch_size: int,
    asset_ids: list[str] | None = None,
    run_times: list[pd.Timestamp] | None = None,
    enforce_oof_gap: bool = False,
    allow_live: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract aligned [B, 15] float32 values and missing flags for all 11 O1 upstream models.

    Accepts per-model entries as:
      - ``None`` (treated as missing_flag=1)
      - ``SCORES_SCHEMA`` DataFrame (filtered causally to ``run_time <= query_rt``)
      - dict ``{"value": array, "missing_flag": array}`` (shape ``[B]``, ``[B, K]``, or scalar)
      - dict mapping ``output_name -> {"value": ..., "missing_flag": ...}``
    """
    n_slots = len(O1_SCORE_SLOTS)
    vals = np.zeros((batch_size, n_slots), dtype=np.float32)
    flags = np.ones((batch_size, n_slots), dtype=np.float32)
    if not score_inputs:
        return vals, flags

    slot_index = {slot: idx for idx, slot in enumerate(O1_SCORE_SLOTS)}

    for model_id in O1_UPSTREAM_MODELS:
        if model_id not in score_inputs or score_inputs[model_id] is None:
            continue
        payload = score_inputs[model_id]
        expected_outputs = O1_MODEL_OUTPUTS[model_id]

        if isinstance(payload, pd.DataFrame):
            if payload.empty:
                continue
            sub = payload.loc[payload["model_id"] == model_id].copy()
            if sub.empty:
                continue
            validate_scores(sub, enforce_oof_gap=enforce_oof_gap, allow_live=allow_live)
            q_ns = (
                pd.to_datetime(pd.Index(run_times), utc=True).astype("int64").to_numpy()
                if run_times is not None
                else None
            )

            for out_name in expected_outputs:
                s_idx = slot_index[(model_id, out_name)]
                c_out = sub.loc[sub["output_name"] == out_name]
                if c_out.empty:
                    continue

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

                g_rt, g_val, g_ok = _build_rt_lookup(c_out)
                by_asset: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
                if model_id in O1_ASSET_SPECIFIC_MODELS and asset_ids is not None:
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
                arr_v = np.asarray(payload["value"], dtype=np.float32)
                arr_f = np.asarray(payload["missing_flag"], dtype=np.float32)
                k = len(expected_outputs)
                arr_v = _broadcast_score_array(arr_v, batch_size, k, model_id, "value")
                arr_f = _broadcast_score_array(arr_f, batch_size, k, model_id, "missing_flag")
                for j, out_name in enumerate(expected_outputs):
                    s_idx = slot_index[(model_id, out_name)]
                    finite = np.isfinite(arr_v[:, j])
                    bad_flag = (~np.isfinite(arr_f[:, j])) | (arr_f[:, j] > 0.5) | (~finite)
                    vals[:, s_idx] = np.where(bad_flag, 0.0, arr_v[:, j])
                    flags[:, s_idx] = np.where(bad_flag, 1.0, 0.0)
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
                    bad_flag = (~np.isfinite(arr_f[:, 0])) | (arr_f[:, 0] > 0.5) | (~finite)
                    vals[:, s_idx] = np.where(bad_flag, 0.0, arr_v[:, 0])
                    flags[:, s_idx] = np.where(bad_flag, 1.0, 0.0)
            continue

        raise TypeError(f"Unsupported score_inputs['{model_id}'] type: {type(payload)!r}")

    return vals, flags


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


def normalize_o1_candles_input(
    candles_input: Any,
    *,
    max_seq_len: int,
    asset_ids: list[str] | None = None,
    run_times: list[pd.Timestamp] | None = None,
    fields: dict[str, str] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Normalize raw_inputs['asset_candles'] (dict or series DataFrame) into [B, T, 6] + [B, T] mask."""
    if candles_input is None:
        ids = list(asset_ids) if asset_ids is not None else ["UNKNOWN"]
        b = len(ids)
        return (
            np.zeros((b, max_seq_len, 6), dtype=np.float32),
            np.zeros((b, max_seq_len), dtype=np.float32),
            ids,
        )

    if isinstance(candles_input, pd.DataFrame):
        if run_times is None:
            raise ValueError("run_times must be provided when raw_inputs['asset_candles'] is a DataFrame.")
        if asset_ids is None:
            # Infer assets from series excluding MACRO
            inferred = sorted(a for a in candles_input["asset_id"].dropna().unique() if a != "MACRO")
            if not inferred:
                inferred = ["UNKNOWN"]
            asset_ids = inferred
        n_items = len(asset_ids)
        rt_list = run_times if len(run_times) == n_items else [run_times[0]] * n_items
        by_aid: dict[str, pd.DataFrame] = {}
        if not candles_input.empty:
            fmap_vals = set((fields or {"open": "open_1d", "high": "high_1d", "low": "low_1d", "close": "close_1d", "volume": "volume_1d"}).values())
            rel_c = candles_input.loc[
                candles_input["asset_id"].isin(set(asset_ids)) & candles_input["field"].isin(fmap_vals)
            ]
            for aid_k, grp_c in rel_c.groupby("asset_id", sort=False):
                by_aid[str(aid_k)] = grp_c.sort_values("known_time", kind="mergesort").reset_index(drop=True)
        empty_c = candles_input.iloc[:0]
        seq_list: list[np.ndarray] = []
        mask_list: list[np.ndarray] = []
        for aid, rt in zip(asset_ids, rt_list):
            arr, m = extract_o1_candle_array_for_asset(
                by_aid.get(str(aid), empty_c),
                asset_id=aid,
                run_time=rt,
                max_seq_len=max_seq_len,
                fields=fields,
            )
            seq_list.append(arr)
            mask_list.append(m)
        return np.stack(seq_list, axis=0), np.stack(mask_list, axis=0), list(asset_ids)

    if isinstance(candles_input, dict):
        ohlcv = np.asarray(candles_input["ohlcv"], dtype=np.float32)
        if ohlcv.ndim == 2:
            ohlcv = ohlcv[None, :, :]
        b, t, f = ohlcv.shape
        if "valid_mask" in candles_input and candles_input["valid_mask"] is not None:
            vmask = np.asarray(candles_input["valid_mask"], dtype=np.float32)
            if vmask.ndim == 1:
                vmask = vmask[None, :]
        else:
            vmask = np.isfinite(ohlcv).all(axis=-1).astype(np.float32)
        # Enforce max_seq_len (left-pad if shorter, take most recent tail if longer)
        if t > max_seq_len:
            ohlcv = ohlcv[:, -max_seq_len:, :]
            vmask = vmask[:, -max_seq_len:]
        elif t < max_seq_len:
            pad_n = max_seq_len - t
            ohlcv = np.pad(ohlcv, ((0, 0), (pad_n, 0), (0, 0)), mode="constant", constant_values=0.0)
            vmask = np.pad(vmask, ((0, 0), (pad_n, 0)), mode="constant", constant_values=0.0)
        ids = (
            list(candles_input["asset_ids"])
            if "asset_ids" in candles_input and candles_input["asset_ids"] is not None
            else (list(asset_ids) if asset_ids is not None else [f"ASSET_{i}" for i in range(b)])
        )
        return ohlcv, vmask, ids

    raise TypeError(f"Unsupported raw_inputs['asset_candles'] type: {type(candles_input)!r}")


@dataclass
class O1FeatureScaler:
    """Strictly train-fit z-score scaler for O1 candle features (valid bars only)."""

    mean: np.ndarray
    std: np.ndarray
    clip_abs: float = 10.0
    eps: float = 1e-6

    @classmethod
    def fit(
        cls,
        ohlcv: np.ndarray,
        valid_mask: np.ndarray,
        *,
        clip_abs: float = 10.0,
        eps: float = 1e-6,
    ) -> "O1FeatureScaler":
        f_dim = ohlcv.shape[-1]
        finite_valid = (valid_mask > 0.5) & np.isfinite(ohlcv).all(axis=-1)
        if bool(finite_valid.any()):
            rows = ohlcv[finite_valid].astype(np.float64)
            mean = np.mean(rows, axis=0)
            std = np.std(rows, axis=0)
            std = np.where(np.isfinite(std) & (std > eps), std, 1.0)
            mean = np.where(np.isfinite(mean), mean, 0.0)
        else:
            mean = np.zeros((f_dim,), dtype=np.float64)
            std = np.ones((f_dim,), dtype=np.float64)
        return cls(mean=mean.astype(np.float32), std=std.astype(np.float32), clip_abs=clip_abs, eps=eps)

    def transform(self, ohlcv: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
        safe = np.nan_to_num(ohlcv, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        scaled = (safe - self.mean.reshape(1, 1, -1)) / np.maximum(self.std.reshape(1, 1, -1), self.eps)
        scaled = np.clip(scaled, -self.clip_abs, self.clip_abs)
        # Zero out padded/invalid positions after scaling
        keep = (np.isfinite(valid_mask) & (valid_mask > 0.5) & np.isfinite(ohlcv).all(axis=-1)).astype(
            np.float32
        )
        return scaled * keep[:, :, None]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "clip_abs": float(self.clip_abs),
            "eps": float(self.eps),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "O1FeatureScaler":
        return cls(
            mean=np.asarray(data["mean"], dtype=np.float32),
            std=np.asarray(data["std"], dtype=np.float32),
            clip_abs=float(data.get("clip_abs", 10.0)),
            eps=float(data.get("eps", 1e-6)),
        )

    def save(self, path: Path | str) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> "O1FeatureScaler":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


class O1Dataset(Dataset):
    """PyTorch Dataset over aligned O1 candles, upstream score slots, and 3-class targets."""

    def __init__(
        self,
        *,
        ohlcv: np.ndarray,
        valid_mask: np.ndarray,
        score_values: np.ndarray,
        score_flags: np.ndarray,
        targets: np.ndarray,
    ) -> None:
        self.ohlcv = np.asarray(ohlcv, dtype=np.float32)
        self.valid_mask = np.asarray(valid_mask, dtype=np.float32)
        self.score_values = np.asarray(score_values, dtype=np.float32)
        self.score_flags = np.asarray(score_flags, dtype=np.float32)
        self.targets = np.asarray(targets, dtype=np.int64)

    def __len__(self) -> int:
        return int(self.ohlcv.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "ohlcv": torch.from_numpy(self.ohlcv[idx]),
            "valid_mask": torch.from_numpy(self.valid_mask[idx]),
            "score_values": torch.from_numpy(self.score_values[idx]),
            "score_flags": torch.from_numpy(self.score_flags[idx]),
            "target": torch.tensor(int(self.targets[idx]), dtype=torch.long),
        }


def build_o1_batch_from_tables(
    *,
    pairs: list[tuple[pd.Timestamp, str]],
    series: pd.DataFrame,
    scores: pd.DataFrame,
    labels: pd.DataFrame | None = None,
    config: dict[str, Any] | None = None,
    enforce_oof_gap: bool = True,
    allow_live: bool = False,
) -> dict[str, Any]:
    """Assemble a contract-validated O1 batch from Parquet contract tables for (run_time, asset_id) pairs."""
    cfg = config if config is not None else load_o1_config(tiny=True)
    max_seq_len = int(cfg["active_architecture"]["max_seq_len"])
    fields = dict(cfg["candles"]["fields"])
    label_name = str(cfg["label_name"])

    run_times = [_to_utc_ts(rt) for rt, _ in pairs]
    asset_ids = [str(aid) for _, aid in pairs]

    ohlcv_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []
    for rt, aid in zip(run_times, asset_ids):
        arr, m = extract_o1_candle_array_for_asset(
            series,
            asset_id=aid,
            run_time=rt,
            max_seq_len=max_seq_len,
            fields=fields,
        )
        ohlcv_list.append(arr)
        mask_list.append(m)

    score_inputs: dict[str, Any] = {}
    if scores is not None and not scores.empty:
        validate_scores(scores, enforce_oof_gap=enforce_oof_gap, allow_live=allow_live)
        for mid in O1_UPSTREAM_MODELS:
            sub = scores.loc[scores["model_id"] == mid].copy()
            score_inputs[mid] = sub if not sub.empty else None
    else:
        for mid in O1_UPSTREAM_MODELS:
            score_inputs[mid] = None

    batch: dict[str, Any] = {
        "score_inputs": score_inputs,
        "raw_inputs": {
            "asset_candles": {
                "ohlcv": np.stack(ohlcv_list, axis=0),
                "valid_mask": np.stack(mask_list, axis=0),
                "asset_ids": asset_ids,
            }
        },
        "run_times": run_times,
        "asset_ids": asset_ids,
    }

    if labels is not None:
        sub_lbl = labels.loc[labels["label_name"] == label_name]
        targets = np.full((len(pairs),), -1, dtype=np.int64)
        for i, (rt, aid) in enumerate(zip(run_times, asset_ids)):
            hit = sub_lbl.loc[(sub_lbl["asset_id"] == aid) & (sub_lbl["run_time"] == rt)]
            if not hit.empty:
                targets[i] = label_value_to_class_idx(float(hit["value"].iloc[-1]))
        batch["targets"] = targets

    return batch


def slice_o1_batch(batch: dict[str, Any], indices: np.ndarray) -> dict[str, Any]:
    """Slice a preprocessed O1 batch dict along sample axis."""
    idx = np.asarray(indices, dtype=np.int64)
    candles = batch["raw_inputs"]["asset_candles"]
    sliced_scores: dict[str, Any] = {}
    for mid, val in batch["score_inputs"].items():
        if isinstance(val, dict) and "value" in val:
            sliced_scores[mid] = {
                "value": np.asarray(val["value"])[idx],
                "missing_flag": np.asarray(val["missing_flag"])[idx],
            }
        else:
            sliced_scores[mid] = val
    out: dict[str, Any] = {
        "score_inputs": sliced_scores,
        "raw_inputs": {
            "asset_candles": {
                "ohlcv": np.asarray(candles["ohlcv"])[idx],
                "valid_mask": np.asarray(candles["valid_mask"])[idx],
                "asset_ids": [candles["asset_ids"][int(i)] for i in idx],
            }
        },
        "run_times": [batch["run_times"][int(i)] for i in idx],
        "asset_ids": [batch["asset_ids"][int(i)] for i in idx],
    }
    if "targets" in batch:
        out["targets"] = np.asarray(batch["targets"])[idx]
    return out


def make_synthetic_o1_dataset(
    *,
    n_samples: int = 32,
    seq_len: int | None = None,
    seed: int = 42,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a deterministic, learnable synthetic O1 dataset strictly for CPU smoke tests."""
    cfg = config if config is not None else load_o1_config(tiny=True)
    t_len = int(seq_len) if seq_len is not None else int(cfg["active_architecture"]["max_seq_len"])
    feat_dim = int(cfg["candles"]["feat_dim"])
    rng = np.random.default_rng(seed)

    # Three distinct candle + upstream patterns so a working learner memorizes cleanly.
    targets = np.arange(n_samples, dtype=np.int64) % 3
    ohlcv = rng.normal(0.0, 0.25, size=(n_samples, t_len, feat_dim)).astype(np.float32)
    valid_mask = np.ones((n_samples, t_len), dtype=np.float32)
    asset_ids = [f"FAKE_{i % 6}" for i in range(n_samples)]
    base_rt = pd.Timestamp("2025-03-03T21:00:00Z")
    run_times = [base_rt + pd.Timedelta(days=2 * i) for i in range(n_samples)]

    score_inputs: dict[str, dict[str, np.ndarray]] = {}
    for mid in O1_UPSTREAM_MODELS:
        k = len(O1_MODEL_OUTPUTS[mid])
        vals = rng.normal(0.0, 0.3, size=(n_samples, k)).astype(np.float32)
        flags = np.zeros((n_samples, k), dtype=np.float32)
        score_inputs[mid] = {"value": vals, "missing_flag": flags}

    for i in range(n_samples):
        cls = int(targets[i])
        pad_n = int(rng.integers(0, max(1, t_len // 4)))
        if pad_n > 0:
            ohlcv[i, :pad_n, :] = 0.0
            valid_mask[i, :pad_n] = 0.0
        if cls == 0:  # bullish drift
            ohlcv[i, pad_n:, 0] += 0.6
            ohlcv[i, pad_n:, 2] += 0.5
            score_inputs["F1"]["value"][i, 0] += 1.0
            score_inputs["P1"]["value"][i, 0] += 0.8
        elif cls == 1:  # bearish drift
            ohlcv[i, pad_n:, 0] -= 0.6
            ohlcv[i, pad_n:, 2] -= 0.5
            score_inputs["F1"]["value"][i, 0] -= 1.0
            score_inputs["P1"]["value"][i, 0] -= 0.8
        else:  # neutral range-bound
            ohlcv[i, pad_n:, 1] += 0.9
            ohlcv[i, pad_n:, 5] -= 0.5
            score_inputs["X2"]["value"][i, 0] += 0.6

    return {
        "score_inputs": score_inputs,
        "raw_inputs": {
            "asset_candles": {
                "ohlcv": ohlcv,
                "valid_mask": valid_mask,
                "asset_ids": asset_ids,
            }
        },
        "targets": targets,
        "run_times": run_times,
        "asset_ids": asset_ids,
    }
