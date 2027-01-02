"""Strictly causal PIT dataset builder, geometry helpers, and scalers for Model O4.

Exact Wiring Table O4:
  - upstream_scores: ("O1", "O2", "O3")
  - raw_inputs: ()   (ZERO raw inputs — strictly enforced)
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import yaml

from contracts.asof import asof_join_scores
from contracts.validators import _to_utc_ts
from contracts.wiring import WIRING_TABLE, validate_wiring_inputs
from src.paths import CONFIGS_DIR, V2_ROOT

DEFAULT_O4_CONFIG_PATH = CONFIGS_DIR / "models" / "o4.yaml"
DEFAULT_RULES_PATH = CONFIGS_DIR / "rules.yaml"

O4_UPSTREAM_MODELS: tuple[str, ...] = WIRING_TABLE["O4"].upstream_scores
O4_RAW_INPUT_KEYS: tuple[str, ...] = WIRING_TABLE["O4"].raw_inputs
O4_OUTPUT_NAMES: tuple[str, ...] = WIRING_TABLE["O4"].output_names

assert O4_RAW_INPUT_KEYS == (), "O4 contract requires ZERO raw inputs."

# Fixed ordered mapping of the 9 upstream score channels entering O4.
O4_CHANNEL_SPECS: tuple[tuple[str, str], ...] = (
    ("O1", "prob_bullish"),         # 0
    ("O1", "prob_bearish"),         # 1
    ("O1", "prob_neutral"),         # 2
    ("O2", "fill_prob_best"),       # 3
    ("O2", "optimal_limit_price"),  # 4 (transformed via log before scaling)
    ("O3", "path_p10"),             # 5
    ("O3", "path_p50"),             # 6
    ("O3", "path_p90"),             # 7
    ("O3", "path_vol"),             # 8
)

O4_VALUE_DIM = len(O4_CHANNEL_SPECS)  # 9
O4_PRICE_CHANNEL_IDX = 4
O4_VOL_CHANNEL_IDX = 8
O4_BRANCH_SLICES: dict[str, slice] = {
    "O1": slice(0, 3),
    "O2": slice(3, 5),
    "O3": slice(5, 9),
}
O4_DERIVED_DIM = 3  # [o1_dir_edge, o3_iqr, o3_skew_proxy]
O4_BRANCH_MISS_DIM = 3  # [o1_all_missing, o2_all_missing, o3_all_missing]
# Total MLP input width: 9 values + 9 channel flags + 3 branch flags + 3 derived + 1 is_short = 25
O4_INPUT_FEAT_DIM = O4_VALUE_DIM * 2 + O4_BRANCH_MISS_DIM + O4_DERIVED_DIM + 1


def load_rules_starting_levels(rules_path: Path | str | None = None) -> tuple[float, float]:
    """Load (take_profit_daily_vol_mult, stop_loss_daily_vol_mult) from configs/rules.yaml."""
    path = Path(rules_path) if rules_path is not None else DEFAULT_RULES_PATH
    if not path.is_absolute() and not path.is_file():
        candidate = V2_ROOT / path
        if candidate.is_file():
            path = candidate
    if not path.is_file():
        return (2.8, 1.4)
    rules = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    sec = rules.get("starting_exit_levels", {})
    tp_mult = float(sec.get("take_profit_daily_vol_mult", 2.8))
    sl_mult = float(sec.get("stop_loss_daily_vol_mult", 1.4))
    if not (math.isfinite(tp_mult) and tp_mult > 0.0 and math.isfinite(sl_mult) and sl_mult > 0.0):
        raise ValueError(f"Invalid starting_exit_levels in {path}: tp={tp_mult}, sl={sl_mult}")
    return (tp_mult, sl_mult)


def load_o4_config(path: Path | str | None = None, *, tiny: bool = False) -> dict[str, Any]:
    """Load configs/models/o4.yaml, optionally pulling starting levels from rules.yaml; overlay tiny if requested."""
    cfg_path = Path(path) if path is not None else DEFAULT_O4_CONFIG_PATH
    cfg = copy.deepcopy(yaml.safe_load(cfg_path.read_text(encoding="utf-8")))
    geom = cfg.setdefault("geometry", {})
    if bool(cfg.get("use_rules_starting_levels", True)):
        rules_path = cfg.get("rules_path", DEFAULT_RULES_PATH)
        tp_mult, sl_mult = load_rules_starting_levels(rules_path)
        geom["take_profit_daily_vol_mult"] = tp_mult
        geom["stop_loss_daily_vol_mult"] = sl_mult
    if tiny and "tiny_architecture" in cfg:
        cfg["architecture"] = dict(cfg["tiny_architecture"])
    return cfg


def normalize_direction(direction: str | float | int) -> float:
    """Map direction/side to +1.0 (long/buy) or -1.0 (short/sell)."""
    if isinstance(direction, (int, float, np.number)) and not isinstance(direction, bool):
        val = float(direction)
        if val == 1.0:
            return 1.0
        if val == -1.0:
            return -1.0
        raise ValueError(f"Numeric direction must be +1 or -1, got {direction!r}.")
    text = str(direction).strip().lower()
    if text in ("long", "buy", "bull", "bullish"):
        return 1.0
    if text in ("short", "sell", "bear", "bearish"):
        return -1.0
    raise ValueError(f"Unsupported direction {direction!r}. Expected 'long' or 'short'.")


def infer_direction_sign(
    prob_bullish: float,
    prob_bearish: float,
    miss_bullish: float,
    miss_bearish: float,
    *,
    explicit: str | float | int | None = None,
) -> float:
    """Resolve order direction sign (+1.0=long, -1.0=short) explicitly or from O1 probabilities."""
    if explicit is not None:
        return normalize_direction(explicit)
    bull_ok = (miss_bullish < 0.5) and math.isfinite(prob_bullish)
    bear_ok = (miss_bearish < 0.5) and math.isfinite(prob_bearish)
    if bull_ok and bear_ok:
        return -1.0 if prob_bearish > prob_bullish else 1.0
    if bear_ok and not bull_ok:
        return -1.0 if prob_bearish > 0.5 else 1.0
    return 1.0


def horizon_days_for_asset(asset_id: str | None, cfg: dict[str, Any] | None = None) -> float:
    geom = (cfg or {}).get("geometry", {})
    default_h = float(geom.get("default_horizon_days", 10.0))
    crypto_h = float(geom.get("crypto_horizon_days", 14.0))
    if asset_id is not None and "/" in str(asset_id):
        return crypto_h
    return default_h


def starting_exit_levels(
    ref_price: float,
    daily_vol: float,
    side: str = "long",
    *,
    tp_mult: float | None = None,
    sl_mult: float | None = None,
    min_price_frac: float = 1e-4,
    eps: float = 1e-6,
    rules_path: Path | str | None = None,
) -> dict[str, float]:
    """Deterministic Wave 3 baseline exit levels using 2.8x daily vol TP / 1.4x daily vol SL.

    Guarantees strictly positive finite prices and exact strict ordering:
      - long:  0 < stop_loss_price < entry_price < take_profit_price
      - short: 0 < take_profit_price < entry_price < stop_loss_price
    """
    ref = float(ref_price)
    vol = float(daily_vol)
    if not (math.isfinite(ref) and ref > 0.0):
        raise ValueError(f"ref_price must be finite and > 0, got {ref_price!r}.")
    if not (math.isfinite(vol) and vol >= 0.0):
        raise ValueError(f"daily_vol must be finite and >= 0, got {daily_vol!r}.")
    sign = normalize_direction(side)

    default_tp, default_sl = load_rules_starting_levels(rules_path)
    tp_k = float(default_tp if tp_mult is None else tp_mult)
    sl_k = float(default_sl if sl_mult is None else sl_mult)
    if not (math.isfinite(tp_k) and tp_k > 0.0 and math.isfinite(sl_k) and sl_k > 0.0):
        raise ValueError(f"tp_mult and sl_mult must be finite and > 0, got tp={tp_k}, sl={sl_k}.")

    floor_price = ref * float(min_price_frac)
    tp_dist = ref * max(tp_k * vol, float(eps))
    sl_dist = ref * max(sl_k * vol, float(eps))

    entry = ref
    if sign > 0.0:
        tp = entry + tp_dist
        sl = max(entry - sl_dist, floor_price)
        if not (0.0 < sl < entry < tp):
            sl = max(entry * (1.0 - max(float(eps), float(min_price_frac))), float(min_price_frac) * 0.5)
    else:
        tp = max(entry - tp_dist, floor_price)
        sl = entry + sl_dist
        if not (0.0 < tp < entry < sl):
            tp = max(entry * (1.0 - max(float(eps), float(min_price_frac))), float(min_price_frac) * 0.5)

    return {
        "entry_price": float(entry),
        "take_profit_price": float(tp),
        "stop_loss_price": float(sl),
    }


def assert_strict_o4_wiring(
    score_inputs: dict[str, Any] | None,
    raw_inputs: dict[str, Any] | None,
    *,
    strict_required: bool = False,
) -> None:
    """Enforce exact WIRING_TABLE['O4']: upstream_scores=('O1','O2','O3'), raw_inputs=()."""
    if raw_inputs is not None and len(raw_inputs) > 0:
        raise ValueError(
            f"Wiring violation for O4: raw_inputs MUST be empty (got keys={sorted(map(str, raw_inputs))})."
        )
    validate_wiring_inputs(
        "O4",
        score_models=(score_inputs or {}).keys(),
        raw_input_keys=(raw_inputs or {}).keys(),
        strict_required=strict_required,
    )
    if score_inputs:
        for key, payload in score_inputs.items():
            if isinstance(payload, pd.DataFrame) and not payload.empty and "model_id" in payload.columns:
                found = set(payload["model_id"].astype(str).unique())
                unexpected = found - {key}
                if unexpected:
                    raise ValueError(
                        f"Wiring violation for O4: score_inputs['{key}'] contains foreign "
                        f"model_id(s) {sorted(unexpected)}."
                    )


@dataclass
class O4ScalerState:
    """Train-only standardization parameters for the 9 O4 upstream score channels.

    Channel 4 (optimal_limit_price) is stored and transformed in natural-log space.
    """

    mean: list[float]
    std: list[float]
    clip_abs: float = 10.0
    eps: float = 1e-6
    min_ref_price: float = 1e-6

    @classmethod
    def identity(
        cls,
        *,
        clip_abs: float = 10.0,
        eps: float = 1e-6,
        min_ref_price: float = 1e-6,
    ) -> "O4ScalerState":
        return cls(
            mean=[0.0] * O4_VALUE_DIM,
            std=[1.0] * O4_VALUE_DIM,
            clip_abs=float(clip_abs),
            eps=float(eps),
            min_ref_price=float(min_ref_price),
        )

    @classmethod
    def fit(
        cls,
        raw_values: np.ndarray,
        missing_flags: np.ndarray,
        *,
        clip_abs: float = 10.0,
        eps: float = 1e-6,
        min_ref_price: float = 1e-6,
    ) -> "O4ScalerState":
        """Fit mean/std strictly on valid (missing_flag == 0, finite) training observations."""
        vals = np.asarray(raw_values, dtype=np.float64)
        miss = np.asarray(missing_flags, dtype=np.float64)
        if vals.ndim != 2 or vals.shape[1] != O4_VALUE_DIM:
            raise ValueError(f"Expected raw_values shape [N, {O4_VALUE_DIM}], got {vals.shape}.")
        transformed, valid_mask = _apply_channel_pretransform(vals, miss, min_ref_price=min_ref_price)
        means: list[float] = []
        stds: list[float] = []
        for j in range(O4_VALUE_DIM):
            col = transformed[valid_mask[:, j], j]
            if col.size == 0:
                means.append(0.0)
                stds.append(1.0)
            else:
                m = float(np.mean(col))
                s = float(np.std(col))
                means.append(m if math.isfinite(m) else 0.0)
                stds.append(s if (math.isfinite(s) and s > eps) else 1.0)
        return cls(
            mean=means,
            std=stds,
            clip_abs=float(clip_abs),
            eps=float(eps),
            min_ref_price=float(min_ref_price),
        )

    def transform(
        self,
        raw_values: np.ndarray,
        missing_flags: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply log(price) + train-only z-score + clip. Invalid entries become 0.0 with flag=1.0."""
        vals = np.asarray(raw_values, dtype=np.float64)
        miss = np.asarray(missing_flags, dtype=np.float64)
        transformed, valid_mask = _apply_channel_pretransform(vals, miss, min_ref_price=self.min_ref_price)
        mean_arr = np.asarray(self.mean, dtype=np.float64)[None, :]
        std_arr = np.maximum(np.asarray(self.std, dtype=np.float64)[None, :], self.eps)
        z = np.where(valid_mask, (transformed - mean_arr) / std_arr, 0.0)
        z = np.clip(np.where(np.isfinite(z), z, 0.0), -self.clip_abs, self.clip_abs)
        eff_miss = (~valid_mask).astype(np.float32)
        return z.astype(np.float32), eff_miss

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "O4ScalerState":
        return cls(
            mean=[float(x) for x in data["mean"]],
            std=[float(x) for x in data["std"]],
            clip_abs=float(data.get("clip_abs", 10.0)),
            eps=float(data.get("eps", 1e-6)),
            min_ref_price=float(data.get("min_ref_price", 1e-6)),
        )


def _apply_channel_pretransform(
    raw_values: np.ndarray,
    missing_flags: np.ndarray,
    *,
    min_ref_price: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Safely convert channel 4 (optimal_limit_price) to log-price and build valid mask."""
    vals = np.asarray(raw_values, dtype=np.float64)
    miss = np.asarray(missing_flags, dtype=np.float64)
    finite_val = np.isfinite(vals)
    finite_miss = np.isfinite(miss)
    valid = finite_val & finite_miss & (miss < 0.5)

    # Price anchor must be strictly positive.
    price_col = vals[:, O4_PRICE_CHANNEL_IDX]
    valid[:, O4_PRICE_CHANNEL_IDX] = (
        valid[:, O4_PRICE_CHANNEL_IDX] & (price_col >= min_ref_price) & (price_col > 0.0)
    )

    out = np.where(valid, vals, 0.0)
    safe_price = np.where(valid[:, O4_PRICE_CHANNEL_IDX], out[:, O4_PRICE_CHANNEL_IDX], 1.0)
    out[:, O4_PRICE_CHANNEL_IDX] = np.where(valid[:, O4_PRICE_CHANNEL_IDX], np.log(safe_price), 0.0)
    return out, valid


def compute_derived_summary(
    raw_values: np.ndarray,
    eff_missing: np.ndarray,
) -> np.ndarray:
    """Compute 3 scale-free derived summary features strictly from O1/O2/O3 outputs.

    Returns float32 array [B, 3]: [o1_dir_edge, o3_iqr, o3_skew_proxy].
    """
    vals = np.asarray(raw_values, dtype=np.float64)
    miss = np.asarray(eff_missing, dtype=np.float64)
    n = vals.shape[0]
    out = np.zeros((n, O4_DERIVED_DIM), dtype=np.float32)

    bull_ok = (miss[:, 0] < 0.5) & np.isfinite(vals[:, 0])
    bear_ok = (miss[:, 1] < 0.5) & np.isfinite(vals[:, 1])
    dir_ok = bull_ok & bear_ok
    out[dir_ok, 0] = np.clip(vals[dir_ok, 0] - vals[dir_ok, 1], -5.0, 5.0).astype(np.float32)

    p10_ok = (miss[:, 5] < 0.5) & np.isfinite(vals[:, 5])
    p50_ok = (miss[:, 6] < 0.5) & np.isfinite(vals[:, 6])
    p90_ok = (miss[:, 7] < 0.5) & np.isfinite(vals[:, 7])
    iqr_ok = p10_ok & p90_ok
    out[iqr_ok, 1] = np.clip(vals[iqr_ok, 7] - vals[iqr_ok, 5], -10.0, 10.0).astype(np.float32)

    skew_ok = p10_ok & p50_ok & p90_ok
    skew = (vals[skew_ok, 7] - vals[skew_ok, 6]) - (vals[skew_ok, 6] - vals[skew_ok, 5])
    out[skew_ok, 2] = np.clip(skew, -10.0, 10.0).astype(np.float32)
    return out


def resolve_ref_price_and_vol(
    raw_values: np.ndarray,
    eff_missing: np.ndarray,
    *,
    horizon_days: np.ndarray | float = 10.0,
    config: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Derive positive finite (ref_price [B], est_daily_vol [B], ref_missing [B]) from O2 & O3."""
    geom = (config or {}).get("geometry", {})
    fallback_ref = float(geom.get("fallback_ref_price", 100.0))
    min_ref = float(geom.get("min_ref_price", 1e-6))
    default_vol = float(geom.get("default_daily_vol", 0.02))
    min_vol = float(geom.get("min_daily_vol", 0.002))
    max_vol = float(geom.get("max_daily_vol", 0.20))

    vals = np.asarray(raw_values, dtype=np.float64)
    miss = np.asarray(eff_missing, dtype=np.float64)
    n = vals.shape[0]
    h_arr = np.broadcast_to(np.asarray(horizon_days, dtype=np.float64), (n,))
    h_arr = np.where(np.isfinite(h_arr) & (h_arr > 0.0), h_arr, 10.0)

    p_raw = vals[:, O4_PRICE_CHANNEL_IDX]
    p_valid = (miss[:, O4_PRICE_CHANNEL_IDX] < 0.5) & np.isfinite(p_raw) & (p_raw >= min_ref) & (p_raw > 0.0)
    ref_price = np.where(p_valid, p_raw, fallback_ref).astype(np.float64)
    ref_missing = (~p_valid).astype(np.int8)

    v_raw = vals[:, O4_VOL_CHANNEL_IDX]
    v_valid = (miss[:, O4_VOL_CHANNEL_IDX] < 0.5) & np.isfinite(v_raw) & (v_raw > 0.0)
    safe_v = np.where(v_valid, v_raw, default_vol * np.sqrt(h_arr))
    est_daily_vol = np.clip(safe_v / np.sqrt(h_arr), min_vol, max_vol).astype(np.float64)
    return ref_price, est_daily_vol, ref_missing


def _extract_single_channel_from_payload(
    payload: Any,
    model_id: str,
    output_name: str,
    *,
    asset_id: str | None = None,
) -> tuple[float, float]:
    """Extract (value, missing_flag) for one (model_id, output_name) from a dict or DataFrame payload."""
    if payload is None:
        return (0.0, 1.0)
    if isinstance(payload, pd.DataFrame):
        if payload.empty:
            return (0.0, 1.0)
        sub = payload
        if "model_id" in sub.columns:
            sub = sub.loc[sub["model_id"].astype(str) == model_id]
        if "output_name" in sub.columns:
            sub = sub.loc[sub["output_name"].astype(str) == output_name]
        if asset_id is not None and "asset_id" in sub.columns:
            sub = sub.loc[sub["asset_id"].astype(str) == str(asset_id)]
        if sub.empty:
            return (0.0, 1.0)
        if "run_time" in sub.columns:
            sub = sub.sort_values("run_time", ascending=True)
        row = sub.iloc[-1]
        val = float(row["value"])
        mf = float(row["missing_flag"]) if "missing_flag" in sub.columns else 0.0
        if not (math.isfinite(val) and math.isfinite(mf)) or mf >= 0.5:
            return (0.0, 1.0)
        return (val, 0.0)
    if isinstance(payload, dict):
        if output_name not in payload:
            return (0.0, 1.0)
        entry = payload[output_name]
        if entry is None:
            return (0.0, 1.0)
        if isinstance(entry, tuple) and len(entry) == 2:
            val, mf = float(entry[0]), float(entry[1])
        elif isinstance(entry, dict):
            val = float(entry.get("value", float("nan")))
            mf = float(entry.get("missing_flag", 0.0))
        else:
            val, mf = float(entry), 0.0
        if not (math.isfinite(val) and math.isfinite(mf)) or mf >= 0.5:
            return (0.0, 1.0)
        return (val, 0.0)
    raise TypeError(
        f"Unsupported score_inputs payload type for {model_id}: {type(payload).__name__}."
    )


def parse_score_inputs_to_arrays(
    score_inputs: dict[str, Any] | None,
    *,
    asset_id: str | None = None,
    direction: str | float | int | None = None,
    horizon_days: float | None = None,
    config: dict[str, Any] | None = None,
    raw_inputs: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Convert single-item or batched O1/O2/O3 score_inputs into clean numpy arrays for O4."""
    assert_strict_o4_wiring(score_inputs, raw_inputs, strict_required=False)
    sc = score_inputs or {}

    # Detect batched array-dict format: {"O1": {"value": [B,3], "missing_flag": [B,3]}, ...}
    batched_batch_size: int | None = None
    for mid in O4_UPSTREAM_MODELS:
        payload = sc.get(mid)
        if isinstance(payload, dict) and "value" in payload and "missing_flag" in payload:
            v_arr = np.asarray(payload["value"], dtype=np.float64)
            if v_arr.ndim == 2:
                batched_batch_size = int(v_arr.shape[0])
                break

    if batched_batch_size is not None:
        bsz = batched_batch_size
        raw_vals = np.zeros((bsz, O4_VALUE_DIM), dtype=np.float64)
        miss_flags = np.ones((bsz, O4_VALUE_DIM), dtype=np.float64)
        for mid, sl in O4_BRANCH_SLICES.items():
            payload = sc.get(mid)
            if payload is None:
                continue
            width = sl.stop - sl.start
            v_arr = np.asarray(payload["value"], dtype=np.float64)
            m_arr = np.asarray(payload["missing_flag"], dtype=np.float64)
            if v_arr.shape != (bsz, width) or m_arr.shape != (bsz, width):
                raise ValueError(
                    f"Batched score_inputs['{mid}'] must have shape ({bsz}, {width}), "
                    f"got value={v_arr.shape}, missing_flag={m_arr.shape}."
                )
            raw_vals[:, sl] = v_arr
            miss_flags[:, sl] = m_arr
        dir_signs = np.zeros((bsz,), dtype=np.float64)
        for i in range(bsz):
            exp_d = None
            if direction is not None:
                if isinstance(direction, (list, tuple, np.ndarray)):
                    exp_d = direction[i]
                else:
                    exp_d = direction
            dir_signs[i] = infer_direction_sign(
                float(raw_vals[i, 0]),
                float(raw_vals[i, 1]),
                float(miss_flags[i, 0]),
                float(miss_flags[i, 1]),
                explicit=exp_d,
            )
        if horizon_days is None:
            h_arr = np.full((bsz,), horizon_days_for_asset(asset_id, config), dtype=np.float64)
        else:
            h_arr = np.broadcast_to(np.asarray(horizon_days, dtype=np.float64), (bsz,)).copy()
        return {
            "raw_values": raw_vals,
            "missing_flags": miss_flags,
            "direction_sign": dir_signs,
            "horizon_days": h_arr,
        }

    # Single-observation parsing path
    raw_vals = np.zeros((1, O4_VALUE_DIM), dtype=np.float64)
    miss_flags = np.ones((1, O4_VALUE_DIM), dtype=np.float64)
    for j, (mid, out_name) in enumerate(O4_CHANNEL_SPECS):
        v, mf = _extract_single_channel_from_payload(sc.get(mid), mid, out_name, asset_id=asset_id)
        raw_vals[0, j] = v
        miss_flags[0, j] = mf

    dir_sign = infer_direction_sign(
        float(raw_vals[0, 0]),
        float(raw_vals[0, 1]),
        float(miss_flags[0, 0]),
        float(miss_flags[0, 1]),
        explicit=direction,
    )
    h_days = float(horizon_days if horizon_days is not None else horizon_days_for_asset(asset_id, config))
    return {
        "raw_values": raw_vals,
        "missing_flags": miss_flags,
        "direction_sign": np.array([dir_sign], dtype=np.float64),
        "horizon_days": np.array([h_days], dtype=np.float64),
    }


def extract_o4_inputs_at_time(
    *,
    run_time: pd.Timestamp | str,
    asset_id: str,
    scores: pd.DataFrame | None,
    enforce_oof_gap: bool = True,
    allow_live: bool = False,
    raw_inputs: dict[str, Any] | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Strictly causal PIT extraction of O1, O2, O3 scores for (run_time, asset_id).

    Never accepts raw_inputs and never reads series, articles, or order_book tables.
    """
    if raw_inputs is not None and len(raw_inputs) > 0:
        raise ValueError(
            f"Wiring violation for O4: raw_inputs MUST be empty (got keys={sorted(map(str, raw_inputs))})."
        )
    rt = _to_utc_ts(run_time)
    if scores is None or scores.empty:
        return {mid: pd.DataFrame() for mid in O4_UPSTREAM_MODELS}, {}

    q_df = pd.DataFrame({"run_time": pd.Series([rt], dtype="datetime64[ns, UTC]")})
    joined = asof_join_scores(
        q_df,
        scores,
        model_ids=O4_UPSTREAM_MODELS,
        enforce_oof_gap=enforce_oof_gap,
        allow_live=allow_live,
    )
    per_asset = joined.loc[joined["asset_id"].astype(str) == str(asset_id)].copy()
    score_inputs = {
        mid: per_asset.loc[per_asset["model_id"].astype(str) == mid].reset_index(drop=True)
        for mid in O4_UPSTREAM_MODELS
    }
    return score_inputs, {}


def build_o4_smoke_dataset_from_fake_data(
    *,
    scores: pd.DataFrame,
    config: dict[str, Any] | None = None,
    n_samples: int = 32,
    seed: int = 42,
) -> dict[str, Any]:
    """Build a CPU smoke dataset strictly from O1/O2/O3 rows in tests/fake_data/scores.parquet.

    Targets are deterministic non-constant functions of the O1/O2/O3 inputs so smoke training
    proves end-to-end gradient flow and memorization without touching real data or raw inputs.
    """
    cfg = config if config is not None else load_o4_config(tiny=True)
    geom = cfg.get("geometry", {})
    tp_mult = float(geom.get("take_profit_daily_vol_mult", 2.8))
    sl_mult = float(geom.get("stop_loss_daily_vol_mult", 1.4))
    entry_mult = float(geom.get("init_entry_offset_daily_vol_mult", 0.05))
    rng = np.random.default_rng(seed)

    sub = scores.loc[scores["model_id"].isin(O4_UPSTREAM_MODELS)].copy()
    if sub.empty:
        raise ValueError("fake_data scores table contains no O1/O2/O3 rows.")

    run_times = sorted(sub["run_time"].unique())
    base_rows: list[tuple[np.ndarray, np.ndarray, float]] = []
    for rt in run_times:
        sc_at_rt = sub.loc[sub["run_time"] == rt]
        for aid in sorted(sc_at_rt["asset_id"].astype(str).unique()):
            sc_map = {
                mid: sc_at_rt.loc[(sc_at_rt["model_id"] == mid) & (sc_at_rt["asset_id"] == aid)]
                for mid in O4_UPSTREAM_MODELS
            }
            parsed = parse_score_inputs_to_arrays(sc_map, asset_id=aid, config=cfg)
            base_rows.append(
                (parsed["raw_values"][0], parsed["missing_flags"][0], float(parsed["horizon_days"][0]))
            )

    if not base_rows:
        raise ValueError("No valid O1/O2/O3 (run_time, asset_id) anchors found in fake_data.")

    raw_values = np.zeros((n_samples, O4_VALUE_DIM), dtype=np.float64)
    missing_flags = np.zeros((n_samples, O4_VALUE_DIM), dtype=np.float64)
    direction_sign = np.ones((n_samples,), dtype=np.float64)
    horizon_days = np.full((n_samples,), float(geom.get("default_horizon_days", 10.0)), dtype=np.float64)

    for i in range(n_samples):
        base_v, base_m, base_h = base_rows[i % len(base_rows)]
        v = base_v.copy()
        m = base_m.copy()
        # Deterministic jitter on O1/O2/O3 to yield 32 distinct observations across stocks & coins.
        v[0] = float(np.clip(v[0] + rng.uniform(-0.25, 0.25), 0.05, 0.95))
        v[1] = float(np.clip(v[1] + rng.uniform(-0.25, 0.25), 0.05, 0.95))
        v[2] = float(np.clip(1.0 - 0.5 * (v[0] + v[1]), 0.05, 0.95))
        v[3] = float(np.clip(v[3] + rng.uniform(-0.20, 0.20), 0.05, 0.98))
        # Ensure positive price anchor spanning equity ($50-$300) and crypto-scale ($20k+) ranges
        price_base = max(abs(v[4]), 50.0)
        scale = float(rng.choice([0.6, 1.0, 1.8, 250.0])) if i % 4 == 3 else float(rng.uniform(0.6, 2.2))
        v[4] = price_base * scale
        v[5] = float(rng.uniform(-0.18, -0.01))
        v[6] = float(rng.uniform(-0.04, 0.05))
        v[7] = float(rng.uniform(0.02, 0.22))
        v[8] = float(rng.uniform(0.025, 0.14))
        m[:] = 0.0

        raw_values[i] = v
        missing_flags[i] = m
        horizon_days[i] = 14.0 if i % 4 == 3 else base_h
        # Mix both long and short directions
        direction_sign[i] = -1.0 if (i % 3 == 0 or v[1] > v[0]) else 1.0

    _, est_daily_vol, _ = resolve_ref_price_and_vol(
        raw_values, missing_flags, horizon_days=horizon_days, config=cfg
    )
    # Non-constant smooth target distances driven strictly by O1/O2/O3 features & direction
    dir_edge = raw_values[:, 0] - raw_values[:, 1]
    fill_p = raw_values[:, 3]
    iqr = raw_values[:, 7] - raw_values[:, 5]
    is_short = (direction_sign < 0.0).astype(np.float64)

    target_entry_vol = entry_mult + 0.35 * (1.0 - fill_p) + 0.08 * is_short
    target_tp_vol = tp_mult * (0.65 + 0.55 * np.maximum(dir_edge * direction_sign, 0.0) + 1.8 * iqr)
    target_sl_vol = sl_mult * (0.65 + 0.45 * fill_p + 0.35 * is_short + 0.9 * np.abs(raw_values[:, 5]))

    max_d = float(geom.get("max_rel_distance", 1.5))
    eps_e = float(geom.get("eps_entry_frac", 1e-5))
    eps_tp = float(geom.get("eps_tp_frac", 1e-4))
    eps_sl = float(geom.get("eps_sl_frac", 1e-4))

    target_d_entry = np.clip(target_entry_vol * est_daily_vol, eps_e * 2.0, max_d * 0.6)
    target_d_tp = np.clip(target_tp_vol * est_daily_vol, eps_tp * 2.0, max_d * 0.6)
    target_d_sl = np.clip(target_sl_vol * est_daily_vol, eps_sl * 2.0, max_d * 0.6)

    return {
        "raw_values": raw_values,
        "missing_flags": missing_flags,
        "direction_sign": direction_sign,
        "horizon_days": horizon_days,
        "target_entry_offset_frac": target_d_entry,
        "target_tp_distance_frac": target_d_tp,
        "target_sl_distance_frac": target_d_sl,
        "trained_through": _to_utc_ts(max(run_times)),
    }


def _build_fast_o4_channel_lookup(
    scores: pd.DataFrame | None,
    *,
    asset_ids: list[str],
    enforce_oof_gap: bool,
    allow_live: bool,
) -> dict[tuple[str, str, str], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Pre-index `(model_id, output_name, asset_id) -> (rt_ns, values, valid_mask)` for O(log U) PIT lookup."""
    from contracts.validators import validate_scores

    if scores is None or scores.empty:
        return {}
    sub = scores.loc[scores["model_id"].isin(O4_UPSTREAM_MODELS) & scores["asset_id"].astype(str).isin(asset_ids)]
    if sub.empty:
        return {}
    validate_scores(sub, enforce_oof_gap=enforce_oof_gap, allow_live=allow_live)
    ordered = sub.sort_values("run_time", kind="mergesort")
    lookup: dict[tuple[str, str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for (mid, out_name, aid), grp in ordered.groupby(["model_id", "output_name", "asset_id"], sort=False):
        dedup = grp.drop_duplicates(subset=["run_time"], keep="last")
        rt_ns = pd.DatetimeIndex(pd.to_datetime(dedup["run_time"], utc=True)).as_unit("ns").asi8
        v = pd.to_numeric(dedup["value"], errors="coerce").to_numpy(dtype=np.float64)
        mf = dedup["missing_flag"].to_numpy(dtype=np.float64)
        ok = np.isfinite(v) & np.isfinite(mf) & (mf < 0.5)
        lookup[(str(mid), str(out_name), str(aid))] = (rt_ns, v, ok)
    return lookup


def build_o4_dataset_from_real_tables(
    *,
    scores: pd.DataFrame,
    asset_ids: Iterable[str],
    run_times: Iterable[pd.Timestamp | str],
    labels: pd.DataFrame | None = None,
    config: dict[str, Any] | None = None,
    max_label_end_time: pd.Timestamp | str | None = None,
    direction_map: dict[tuple[pd.Timestamp, str], str] | None = None,
    enforce_oof_gap: bool = True,
) -> dict[str, Any]:
    """Assemble strictly causal O4 training tensors solely from O1/O2/O3 OOF scores (+ target labels).

    O4 never reads raw market data (series, articles, order_book).
    """
    cfg = config if config is not None else load_o4_config(tiny=False)
    cutoff = _to_utc_ts(max_label_end_time) if max_label_end_time is not None else None
    aid_list = [str(a) for a in asset_ids]
    rt_list = [_to_utc_ts(r) for r in run_times]
    lookup = _build_fast_o4_channel_lookup(
        scores,
        asset_ids=aid_list,
        enforce_oof_gap=enforce_oof_gap,
        allow_live=False,
    )

    rows_v: list[np.ndarray] = []
    rows_m: list[np.ndarray] = []
    rows_d: list[float] = []
    rows_h: list[float] = []
    t_entry: list[float] = []
    t_tp: list[float] = []
    t_sl: list[float] = []

    lbl_idx: dict[tuple[pd.Timestamp, str, str], float] = {}
    if labels is not None and not labels.empty:
        sub_lbl = labels.copy()
        if cutoff is not None:
            sub_lbl = sub_lbl.loc[sub_lbl["label_end_time"] <= cutoff]
        for row in sub_lbl.itertuples(index=False):
            val = float(row.value) if row.value is not None else float("nan")
            if math.isfinite(val):
                lbl_idx[(_to_utc_ts(row.run_time), str(row.asset_id), str(row.label_name))] = val

    for rt in rt_list:
        q_ns = int(rt.as_unit("ns").value)
        for aid_s in aid_list:
            if labels is not None:
                e_val = lbl_idx.get((rt, aid_s, "optimal_entry_offset_frac"))
                tp_val = lbl_idx.get((rt, aid_s, "optimal_tp_distance_frac"))
                sl_val = lbl_idx.get((rt, aid_s, "optimal_sl_distance_frac"))
                if e_val is None or tp_val is None or sl_val is None:
                    continue
                if not (e_val > 0.0 and tp_val > 0.0 and sl_val > 0.0):
                    continue
                t_entry.append(e_val)
                t_tp.append(tp_val)
                t_sl.append(sl_val)
            raw_v = np.zeros((O4_VALUE_DIM,), dtype=np.float64)
            miss_f = np.ones((O4_VALUE_DIM,), dtype=np.float64)
            for j, (mid, out_name) in enumerate(O4_CHANNEL_SPECS):
                ent = lookup.get((mid, out_name, aid_s))
                if ent is None:
                    continue
                rt_arr, v_arr, ok_arr = ent
                pos = int(np.searchsorted(rt_arr, q_ns, side="right")) - 1
                if pos >= 0 and bool(ok_arr[pos]):
                    raw_v[j] = float(v_arr[pos])
                    miss_f[j] = 0.0
            explicit_dir = direction_map.get((rt, aid_s)) if direction_map else None
            dir_s = infer_direction_sign(
                float(raw_v[0]),
                float(raw_v[1]),
                float(miss_f[0]),
                float(miss_f[1]),
                explicit=explicit_dir,
            )
            rows_v.append(raw_v)
            rows_m.append(miss_f)
            rows_d.append(float(dir_s))
            rows_h.append(float(horizon_days_for_asset(aid_s, cfg)))

    if not rows_v:
        raise ValueError("No usable O4 training samples constructed from scores/labels.")

    out: dict[str, Any] = {
        "raw_values": np.stack(rows_v, axis=0),
        "missing_flags": np.stack(rows_m, axis=0),
        "direction_sign": np.asarray(rows_d, dtype=np.float64),
        "horizon_days": np.asarray(rows_h, dtype=np.float64),
    }
    if t_entry:
        out["target_entry_offset_frac"] = np.asarray(t_entry, dtype=np.float64)
        out["target_tp_distance_frac"] = np.asarray(t_tp, dtype=np.float64)
        out["target_sl_distance_frac"] = np.asarray(t_sl, dtype=np.float64)
    return out
