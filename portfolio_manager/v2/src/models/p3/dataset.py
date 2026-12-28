"""Strictly causal PIT dataset builder and feature scaler for Model P3 (Crypto tracker)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import Dataset

from contracts.asof import filter_pit
from contracts.validators import _to_utc_ts, validate_labels, validate_scores, validate_series
from contracts.wiring import WIRING_TABLE, validate_wiring_inputs
from src.paths import CONFIGS_DIR

DEFAULT_P3_CONFIG_PATH = CONFIGS_DIR / "models" / "p3.yaml"

COND_RAW_KEYS: tuple[str, ...] = (
    "sp500_change",
    "intl_changes",
    "commodity_changes",
    "volume",
    "earnings",
    "interest_rate_movement",
    "global_liquidity",
)

US_RATE_FIELDS: tuple[str, ...] = (
    "us_10y_yield",
    "us_2y_yield",
    "fed_funds_rate",
    "sofr",
)


def load_p3_config(
    config_path: Path | str | None = None,
    *,
    tiny: bool = False,
) -> dict[str, Any]:
    """Load configs/models/p3.yaml and resolve active architecture/training dicts."""
    path = Path(config_path) if config_path is not None else DEFAULT_P3_CONFIG_PATH
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if tiny:
        cfg["active_architecture"] = dict(cfg["tiny_architecture"])
        cfg["active_training"] = dict(cfg["smoke_training"])
    else:
        cfg["active_architecture"] = dict(cfg["architecture"])
        cfg["active_training"] = dict(cfg["training"])
    return cfg


def get_p3_raw_keys() -> tuple[str, ...]:
    """Return the exact frozen raw input keys for P3 from WIRING_TABLE."""
    return WIRING_TABLE["P3"].raw_inputs


def _safe_log_ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    out = np.full_like(num, np.nan, dtype=np.float64)
    valid = np.isfinite(num) & np.isfinite(den) & (num > 0.0) & (den > 0.0)
    out[valid] = np.log(num[valid] / den[valid])
    return out


def _safe_rel_diff(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    out = np.full_like(num, np.nan, dtype=np.float64)
    valid = np.isfinite(num) & np.isfinite(den) & (np.abs(den) > 1e-12)
    out[valid] = num[valid] / den[valid]
    return out


def _pack_val_flag(vals: list[float]) -> np.ndarray:
    """Pack [v_1..v_k] into [v_1..v_k, miss_1..miss_k] float32 array with NaN/Inf sanitized to 0."""
    arr = np.asarray(vals, dtype=np.float64)
    miss = (~np.isfinite(arr)).astype(np.float32)
    clean = np.where(np.isfinite(arr), arr, 0.0).astype(np.float32)
    return np.concatenate([clean, miss], axis=0)


@dataclass
class P3FeatureScaler:
    """Train-only standardization stats for P3 dual-horizon crypto candles and conditioning blocks.

    Binary missing-indicator channels are never shifted or scaled.
    """

    daily_mean: np.ndarray
    daily_std: np.ndarray
    intra_mean: np.ndarray
    intra_std: np.ndarray
    cond_mean: dict[str, np.ndarray]
    cond_std: dict[str, np.ndarray]
    n_coins: int = 3
    daily_feat_per_coin: int = 6
    intra_feat_per_coin: int = 3
    clip_abs: float = 10.0
    eps: float = 1e-6

    @staticmethod
    def _fit_masked_stats(
        values: np.ndarray,
        value_indices: list[int],
        eps: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        n_feat = values.shape[-1]
        mean = np.zeros(n_feat, dtype=np.float64)
        std = np.ones(n_feat, dtype=np.float64)
        flat = values.reshape(-1, n_feat)
        for idx in value_indices:
            col = flat[:, idx]
            finite = col[np.isfinite(col)]
            if finite.size == 0:
                mean[idx] = 0.0
                std[idx] = 1.0
            else:
                m = float(np.mean(finite))
                s = float(np.std(finite))
                mean[idx] = m
                std[idx] = s if s > eps else 1.0
        return mean, std

    @staticmethod
    def _mask_coin_stream(arr: np.ndarray, n_coins: int, feat_per_coin: int) -> tuple[np.ndarray, list[int]]:
        """Mask value channels where each coin's own is_missing channel > 0.5."""
        work = np.asarray(arr, dtype=np.float64).copy()
        val_indices: list[int] = []
        for c in range(n_coins):
            base = c * feat_per_coin
            miss_idx = base + feat_per_coin - 1
            miss_mask = ~np.isfinite(work[..., miss_idx]) | (work[..., miss_idx] > 0.5)
            for j in range(feat_per_coin - 1):
                col = base + j
                val_indices.append(col)
                work[..., col][miss_mask] = np.nan
        return work, val_indices

    @classmethod
    def fit(
        cls,
        raw_inputs: dict[str, Any],
        *,
        n_coins: int = 3,
        daily_feat_per_coin: int = 6,
        intra_feat_per_coin: int = 3,
        clip_abs: float = 10.0,
        eps: float = 1e-6,
    ) -> "P3FeatureScaler":
        """Fit mean/std strictly on training samples."""
        daily = np.asarray(raw_inputs["crypto_core_candles"]["daily"], dtype=np.float64)
        intra = np.asarray(raw_inputs["crypto_core_candles"]["intraday_30m"], dtype=np.float64)

        d_work, d_val_idx = cls._mask_coin_stream(daily, n_coins, daily_feat_per_coin)
        i_work, i_val_idx = cls._mask_coin_stream(intra, n_coins, intra_feat_per_coin)

        daily_mean, daily_std = cls._fit_masked_stats(d_work, d_val_idx, eps)
        intra_mean, intra_std = cls._fit_masked_stats(i_work, i_val_idx, eps)

        cond_mean: dict[str, np.ndarray] = {}
        cond_std: dict[str, np.ndarray] = {}
        for key in COND_RAW_KEYS:
            arr = np.asarray(raw_inputs[key], dtype=np.float64).copy()
            half = arr.shape[-1] // 2
            miss_flags = ~np.isfinite(arr[..., half:]) | (arr[..., half:] > 0.5)
            arr[..., :half][miss_flags] = np.nan
            m, s = cls._fit_masked_stats(arr, list(range(half)), eps)
            cond_mean[key] = m
            cond_std[key] = s

        return cls(
            daily_mean=daily_mean,
            daily_std=daily_std,
            intra_mean=intra_mean,
            intra_std=intra_std,
            cond_mean=cond_mean,
            cond_std=cond_std,
            n_coins=int(n_coins),
            daily_feat_per_coin=int(daily_feat_per_coin),
            intra_feat_per_coin=int(intra_feat_per_coin),
            clip_abs=float(clip_abs),
            eps=float(eps),
        )

    def _transform_coin_stream(
        self,
        arr: np.ndarray,
        mean: np.ndarray,
        std: np.ndarray,
        feat_per_coin: int,
    ) -> np.ndarray:
        out = np.asarray(arr, dtype=np.float64).copy()
        for c in range(self.n_coins):
            base = c * feat_per_coin
            miss_idx = base + feat_per_coin - 1
            raw_flag = out[..., miss_idx]
            flag = np.where(np.isfinite(raw_flag) & (raw_flag > 0.5), 1.0, 0.0)
            vals = out[..., base:miss_idx]
            any_nonfinite = ~np.isfinite(vals).all(axis=-1)
            flag = np.where(any_nonfinite, 1.0, flag)
            for j in range(feat_per_coin - 1):
                col = base + j
                col_vals = out[..., col]
                invalid = ~np.isfinite(col_vals) | (flag > 0.5)
                safe = np.nan_to_num(col_vals, nan=0.0, posinf=0.0, neginf=0.0)
                scaled = np.clip((safe - mean[col]) / std[col], -self.clip_abs, self.clip_abs)
                out[..., col] = np.where(invalid, 0.0, scaled)
            out[..., miss_idx] = flag
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    def transform_raw_inputs(self, raw_inputs: dict[str, Any]) -> dict[str, Any]:
        """Return a scaled copy of raw_inputs with NaN/Inf sanitized to 0 and binary flags preserved."""
        candles = raw_inputs["crypto_core_candles"]
        daily = np.asarray(candles["daily"], dtype=np.float64)
        intra = np.asarray(candles["intraday_30m"], dtype=np.float64)
        coin_miss = np.asarray(candles["coin_missing_flag"], dtype=np.float32)

        d_scaled = self._transform_coin_stream(
            daily, self.daily_mean, self.daily_std, self.daily_feat_per_coin
        )
        i_scaled = self._transform_coin_stream(
            intra, self.intra_mean, self.intra_std, self.intra_feat_per_coin
        )
        clean_coin_miss = np.where(np.isfinite(coin_miss) & (coin_miss > 0.5), 1.0, 0.0).astype(np.float32)

        out: dict[str, Any] = {
            "crypto_core_candles": {
                "intraday_30m": i_scaled,
                "daily": d_scaled,
                "coin_missing_flag": clean_coin_miss,
            }
        }
        for key in COND_RAW_KEYS:
            arr = np.asarray(raw_inputs[key], dtype=np.float64)
            half = arr.shape[-1] // 2
            raw_flags = arr[..., half:]
            flags = np.where(np.isfinite(raw_flags) & (raw_flags > 0.5), 1.0, 0.0)
            vals = arr[..., :half]
            invalid = (~np.isfinite(vals)) | (flags > 0.5)
            flags = np.where(~np.isfinite(vals), 1.0, flags)
            safe = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
            scaled = np.clip(
                (safe - self.cond_mean[key][:half]) / self.cond_std[key][:half],
                -self.clip_abs,
                self.clip_abs,
            )
            scaled = np.where(invalid, 0.0, scaled)
            out[key] = np.concatenate([scaled, flags], axis=-1).astype(np.float32)
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "daily_mean": self.daily_mean.tolist(),
            "daily_std": self.daily_std.tolist(),
            "intra_mean": self.intra_mean.tolist(),
            "intra_std": self.intra_std.tolist(),
            "cond_mean": {k: v.tolist() for k, v in self.cond_mean.items()},
            "cond_std": {k: v.tolist() for k, v in self.cond_std.items()},
            "n_coins": self.n_coins,
            "daily_feat_per_coin": self.daily_feat_per_coin,
            "intra_feat_per_coin": self.intra_feat_per_coin,
            "clip_abs": self.clip_abs,
            "eps": self.eps,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "P3FeatureScaler":
        return cls(
            daily_mean=np.asarray(data["daily_mean"], dtype=np.float64),
            daily_std=np.asarray(data["daily_std"], dtype=np.float64),
            intra_mean=np.asarray(data["intra_mean"], dtype=np.float64),
            intra_std=np.asarray(data["intra_std"], dtype=np.float64),
            cond_mean={k: np.asarray(v, dtype=np.float64) for k, v in data["cond_mean"].items()},
            cond_std={k: np.asarray(v, dtype=np.float64) for k, v in data["cond_std"].items()},
            n_coins=int(data.get("n_coins", 3)),
            daily_feat_per_coin=int(data.get("daily_feat_per_coin", 6)),
            intra_feat_per_coin=int(data.get("intra_feat_per_coin", 3)),
            clip_abs=float(data.get("clip_abs", 10.0)),
            eps=float(data.get("eps", 1e-6)),
        )


def _collapse_latest_vintage(df: pd.DataFrame, *, first_published_only: bool = False) -> pd.DataFrame:
    """Deduplicate (asset_id, field, event_time) strictly after PIT filtering."""
    if df.empty:
        return df
    sort_cols = ["asset_id", "field", "event_time", "known_time", "source"]
    if first_published_only:
        return (
            df.sort_values(sort_cols, ascending=[True, True, True, True, True])
            .drop_duplicates(subset=["asset_id", "field", "event_time"], keep="first")
            .reset_index(drop=True)
        )
    return (
        df.sort_values(sort_cols, ascending=[True, True, True, True, True])
        .drop_duplicates(subset=["asset_id", "field", "event_time"], keep="last")
        .reset_index(drop=True)
    )


def _pivot_asset_field(df: pd.DataFrame, asset_id: str, field: str) -> pd.Series:
    sub = df.loc[(df["asset_id"] == asset_id) & (df["field"] == field)]
    if sub.empty:
        return pd.Series(dtype=np.float64)
    ser = sub.sort_values("event_time").set_index("event_time")["value"].astype(np.float64)
    return ser.loc[~ser.index.duplicated(keep="last")]


def _log_return_at_horizon(ser: pd.Series, horizon: int) -> float:
    finite = ser.dropna()
    if len(finite) <= horizon:
        return float("nan")
    cur = float(finite.iloc[-1])
    prev = float(finite.iloc[-1 - horizon])
    if cur <= 0.0 or prev <= 0.0 or not (np.isfinite(cur) and np.isfinite(prev)):
        return float("nan")
    return float(np.log(cur / prev))


def _diff_at_horizon(ser: pd.Series, horizon: int) -> float:
    finite = ser.dropna()
    if len(finite) <= horizon:
        return float("nan")
    cur = float(finite.iloc[-1])
    prev = float(finite.iloc[-1 - horizon])
    if not (np.isfinite(cur) and np.isfinite(prev)):
        return float("nan")
    return float(cur - prev)


def _rel_vol_ratio(ser: pd.Series, short_win: int, long_win: int) -> float:
    finite = ser.dropna()
    if len(finite) < max(short_win, long_win):
        return float("nan")
    s_mean = float(finite.iloc[-short_win:].mean())
    l_mean = float(finite.iloc[-long_win:].mean())
    if s_mean <= 0.0 or l_mean <= 0.0 or not (np.isfinite(s_mean) and np.isfinite(l_mean)):
        return float("nan")
    return float(np.log(s_mean / l_mean))


def _build_crypto_candle_tensors(
    pit_prices: pd.DataFrame,
    crypto_core: list[str],
    *,
    intraday_len: int,
    daily_len: int,
    intra_feat_per_coin: int,
    daily_feat_per_coin: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build right-aligned [1, 96, 9] intraday, [1, 60, 18] daily, and [1, 3] coin_missing_flag."""
    n_coins = len(crypto_core)
    intra_out = np.zeros((1, intraday_len, n_coins * intra_feat_per_coin), dtype=np.float32)
    daily_out = np.zeros((1, daily_len, n_coins * daily_feat_per_coin), dtype=np.float32)
    # Default all slots to missing=1.0
    for c in range(n_coins):
        intra_out[0, :, c * intra_feat_per_coin + intra_feat_per_coin - 1] = 1.0
        daily_out[0, :, c * daily_feat_per_coin + daily_feat_per_coin - 1] = 1.0
    coin_missing = np.ones((1, n_coins), dtype=np.float32)

    sub_crypto = pit_prices.loc[pit_prices["asset_id"].isin(crypto_core)]
    if sub_crypto.empty:
        return intra_out, daily_out, coin_missing

    # Daily union timeline across BTC/ETH/SOL so surviving coins stay intact if one is absent
    daily_sub = sub_crypto.loc[sub_crypto["field"] == "close_1d"]
    if not daily_sub.empty:
        daily_index = pd.DatetimeIndex(sorted(daily_sub["event_time"].unique()))[-daily_len:]
        offset_d = daily_len - len(daily_index)
        for c, coin in enumerate(crypto_core):
            base = c * daily_feat_per_coin
            c_ser = _pivot_asset_field(sub_crypto, coin, "close_1d").reindex(daily_index)
            o_ser = _pivot_asset_field(sub_crypto, coin, "open_1d").reindex(daily_index)
            h_ser = _pivot_asset_field(sub_crypto, coin, "high_1d").reindex(daily_index)
            l_ser = _pivot_asset_field(sub_crypto, coin, "low_1d").reindex(daily_index)
            v_ser = _pivot_asset_field(sub_crypto, coin, "volume_1d").reindex(daily_index)

            c_arr = c_ser.to_numpy(dtype=np.float64)
            o_arr = o_ser.to_numpy(dtype=np.float64)
            h_arr = h_ser.to_numpy(dtype=np.float64)
            l_arr = l_ser.to_numpy(dtype=np.float64)
            v_arr = v_ser.to_numpy(dtype=np.float64)

            if np.isfinite(c_arr).any():
                coin_missing[0, c] = 0.0

            prev_c = np.roll(c_arr, 1)
            prev_c[0] = np.nan
            log_ret = _safe_log_ratio(c_arr, prev_c)
            hl_range = _safe_rel_diff(h_arr - l_arr, c_arr)
            co_body = _safe_rel_diff(c_arr - o_arr, o_arr)
            gap_open = _safe_log_ratio(o_arr, prev_c)
            log_vol = np.where(np.isfinite(v_arr) & (v_arr >= 0.0), np.log1p(np.maximum(v_arr, 0.0)), np.nan)

            feats = np.stack([log_ret, hl_range, co_body, gap_open, log_vol], axis=-1)
            has_close = np.isfinite(c_arr)
            for t in range(len(daily_index)):
                pos = offset_d + t
                if not has_close[t]:
                    continue
                row = feats[t]
                daily_out[0, pos, base : base + 5] = np.where(np.isfinite(row), row, 0.0).astype(np.float32)
                daily_out[0, pos, base + 5] = 0.0

    # Intraday 30m union timeline across BTC/ETH/SOL
    intra_sub = sub_crypto.loc[sub_crypto["field"] == "close_30m"]
    if not intra_sub.empty:
        intra_index = pd.DatetimeIndex(sorted(intra_sub["event_time"].unique()))[-intraday_len:]
        offset_i = intraday_len - len(intra_index)
        for c, coin in enumerate(crypto_core):
            base = c * intra_feat_per_coin
            c_ser = _pivot_asset_field(sub_crypto, coin, "close_30m").reindex(intra_index)
            v_ser = _pivot_asset_field(sub_crypto, coin, "volume_30m").reindex(intra_index)
            c_arr = c_ser.to_numpy(dtype=np.float64)
            v_arr = v_ser.to_numpy(dtype=np.float64)
            if np.isfinite(c_arr).any():
                coin_missing[0, c] = 0.0

            prev_c = np.roll(c_arr, 1)
            prev_c[0] = np.nan
            log_ret = _safe_log_ratio(c_arr, prev_c)
            log_vol = np.where(np.isfinite(v_arr) & (v_arr >= 0.0), np.log1p(np.maximum(v_arr, 0.0)), np.nan)
            feats = np.stack([log_ret, log_vol], axis=-1)
            has_close = np.isfinite(c_arr)
            for t in range(len(intra_index)):
                pos = offset_i + t
                if not has_close[t]:
                    continue
                row = feats[t]
                intra_out[0, pos, base : base + 2] = np.where(np.isfinite(row), row, 0.0).astype(np.float32)
                intra_out[0, pos, base + 2] = 0.0

    return intra_out, daily_out, coin_missing


def _extract_single_p1(
    p1_scores: pd.DataFrame | None,
    run_time: pd.Timestamp,
) -> tuple[float, float]:
    """Return (value, missing_flag) for latest P1 sp500_score known at run_time <= query_rt."""
    if p1_scores is None or p1_scores.empty:
        return 0.0, 1.0
    sub = p1_scores.loc[
        (p1_scores["model_id"] == "P1")
        & (p1_scores["output_name"] == "sp500_score")
        & (p1_scores["run_time"] <= run_time)
    ]
    if sub.empty:
        return 0.0, 1.0
    row = sub.sort_values(["run_time", "trained_through"]).iloc[-1]
    val = float(row["value"])
    mflag = int(row["missing_flag"])
    if mflag != 0 or not np.isfinite(val):
        return 0.0, 1.0
    return val, 0.0


def _extract_single_p2(
    p2_scores: pd.DataFrame | None,
    run_time: pd.Timestamp,
    intl_etfs: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Return ([9], [9]) value/missing_flag arrays for P2 intl_etf_score at run_time <= query_rt.

    If at least one canonical country ETF exists in p2_scores, map strictly per ETF (missing ETFs
    retain missing_flag=1). Otherwise, if a single aggregate row exists (e.g. tests/fake_data/
    scores.parquet uses asset_id='SPY' for P2), broadcast that row cleanly across the 9 slots.
    """
    n_etfs = len(intl_etfs)
    vals = np.zeros(n_etfs, dtype=np.float32)
    flags = np.ones(n_etfs, dtype=np.float32)
    if p2_scores is None or p2_scores.empty:
        return vals, flags

    sub = p2_scores.loc[
        (p2_scores["model_id"] == "P2")
        & (p2_scores["output_name"] == "intl_etf_score")
        & (p2_scores["run_time"] <= run_time)
    ]
    if sub.empty:
        return vals, flags

    matched_canonical = False
    for i, etf in enumerate(intl_etfs):
        cand = sub.loc[sub["asset_id"] == etf]
        if cand.empty:
            continue
        matched_canonical = True
        row = cand.sort_values(["run_time", "trained_through"]).iloc[-1]
        rv = float(row["value"])
        rm = int(row["missing_flag"])
        if rm == 0 and np.isfinite(rv):
            vals[i] = np.float32(rv)
            flags[i] = 0.0

    if not matched_canonical:
        row = sub.sort_values(["run_time", "trained_through"]).iloc[-1]
        rv = float(row["value"])
        rm = int(row["missing_flag"])
        if rm == 0 and np.isfinite(rv):
            vals[:] = np.float32(rv)
            flags[:] = 0.0
    return vals, flags


def extract_p3_features_at_time(
    *,
    run_time: pd.Timestamp | str,
    series: pd.DataFrame,
    p1_scores: pd.DataFrame | None = None,
    p2_scores: pd.DataFrame | None = None,
    config: dict[str, Any] | None = None,
    enforce_oof_gap: bool = True,
    allow_live: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Extract strictly PIT (known_time <= run_time) P3 score_inputs and raw_inputs for one run_time."""
    rt = _to_utc_ts(run_time)
    cfg = config if config is not None else load_p3_config()
    assets_cfg = cfg["assets"]
    seq_cfg = cfg["sequence"]
    cond_cfg = cfg["conditioning"]

    crypto_core: list[str] = list(assets_cfg["crypto_core"])
    spy_sym: str = str(assets_cfg["sp500_benchmark"])
    intl_etfs: list[str] = list(assets_cfg["intl_etfs"])
    commodities: list[str] = list(assets_cfg["commodities"])
    gdp_economies: list[str] = list(assets_cfg["gdp_economies_intl"])

    # Strict PIT filter on known_time <= run_time (NEVER event_time!)
    pit = filter_pit(series, rt, time_col="known_time", reject_future=False)
    price_fields = {"open_1d", "high_1d", "low_1d", "close_1d", "volume_1d", "close_30m", "volume_30m"}
    macro_fields = set(US_RATE_FIELDS) | {"global_liquidity", "policy_rate", "eps_actual"}

    pit_prices = _collapse_latest_vintage(
        pit.loc[pit["field"].isin(price_fields)],
        first_published_only=False,
    )
    pit_macro = _collapse_latest_vintage(
        pit.loc[pit["field"].isin(macro_fields)],
        first_published_only=True,
    )

    intra_arr, daily_arr, coin_miss = _build_crypto_candle_tensors(
        pit_prices,
        crypto_core,
        intraday_len=int(seq_cfg["intraday_30m_len"]),
        daily_len=int(seq_cfg["daily_len"]),
        intra_feat_per_coin=int(seq_cfg["intraday_feat_dim_per_coin"]),
        daily_feat_per_coin=int(seq_cfg["daily_feat_dim_per_coin"]),
    )

    # Conditioning block 1: sp500_change
    spy_close = _pivot_asset_field(pit_prices, spy_sym, "close_1d")
    sp_vals = [_log_return_at_horizon(spy_close, int(h)) for h in cond_cfg["sp500_horizons_days"]]

    # Conditioning block 2: intl_changes
    cross_h = [int(h) for h in cond_cfg["cross_market_horizons_days"]]
    intl_vals: list[float] = []
    for etf in intl_etfs:
        ser = _pivot_asset_field(pit_prices, etf, "close_1d")
        for h in cross_h:
            intl_vals.append(_log_return_at_horizon(ser, h))

    # Conditioning block 3: commodity_changes
    comm_vals: list[float] = []
    for sym in commodities:
        ser = _pivot_asset_field(pit_prices, sym, "close_1d")
        for h in cross_h:
            comm_vals.append(_log_return_at_horizon(ser, h))

    # Conditioning block 4: volume (3 crypto core + SPY relative log volume ratio)
    vs = int(cond_cfg["volume_short_window"])
    vl = int(cond_cfg["volume_long_window"])
    vol_vals = [_rel_vol_ratio(_pivot_asset_field(pit_prices, coin, "volume_1d"), vs, vl) for coin in crypto_core]
    vol_vals.append(_rel_vol_ratio(_pivot_asset_field(pit_prices, spy_sym, "volume_1d"), vs, vl))

    # Conditioning block 5: earnings (SPY latest/diff + equity basket mean latest/diff)
    eps_sub = pit_macro.loc[pit_macro["field"] == "eps_actual"]
    spy_eps_ser = _pivot_asset_field(eps_sub, spy_sym, "eps_actual").dropna()
    spy_eps_latest = float(spy_eps_ser.iloc[-1]) if len(spy_eps_ser) >= 1 else float("nan")
    spy_eps_diff = float(spy_eps_ser.iloc[-1] - spy_eps_ser.iloc[-2]) if len(spy_eps_ser) >= 2 else float("nan")

    basket_latest: list[float] = []
    basket_diff: list[float] = []
    if not eps_sub.empty:
        for _, grp in eps_sub.groupby("asset_id"):
            s_a = grp.sort_values("event_time")["value"].dropna()
            if len(s_a) >= 1:
                basket_latest.append(float(s_a.iloc[-1]))
            if len(s_a) >= 2:
                basket_diff.append(float(s_a.iloc[-1] - s_a.iloc[-2]))
    earn_vals = [
        spy_eps_latest,
        spy_eps_diff,
        float(np.mean(basket_latest)) if basket_latest else float("nan"),
        float(np.mean(basket_diff)) if basket_diff else float("nan"),
    ]

    # Conditioning block 6: interest_rate_movement (6 US rate/spread + 9 foreign policy_rate = 15 vals)
    r_short = int(cond_cfg["rate_short_horizon"])
    r_long = int(cond_cfg["rate_long_horizon"])
    rate_vals: list[float] = []
    y10_ser = _pivot_asset_field(pit_macro, "MACRO", "us_10y_yield")
    y2_ser = _pivot_asset_field(pit_macro, "MACRO", "us_2y_yield")
    ff_ser = _pivot_asset_field(pit_macro, "MACRO", "fed_funds_rate")
    sofr_ser = _pivot_asset_field(pit_macro, "MACRO", "sofr")
    rate_vals.extend(
        [
            _diff_at_horizon(y10_ser, r_short),
            _diff_at_horizon(y10_ser, r_long),
            _diff_at_horizon(y2_ser, r_long),
            _diff_at_horizon(ff_ser, r_long),
            _diff_at_horizon(sofr_ser, r_long),
        ]
    )
    spread_df = pd.concat([y10_ser.rename("y10"), y2_ser.rename("y2")], axis=1).dropna()
    spread_ser = spread_df["y10"] - spread_df["y2"] if not spread_df.empty else pd.Series(dtype=np.float64)
    rate_vals.append(_diff_at_horizon(spread_ser, r_long))
    for econ in gdp_economies:
        pol_ser = _pivot_asset_field(pit_macro, econ, "policy_rate")
        rate_vals.append(_diff_at_horizon(pol_ser, 1))

    # Conditioning block 7: global_liquidity
    liq_ser = _pivot_asset_field(pit_macro, "MACRO", "global_liquidity")
    liq_vals = [_log_return_at_horizon(liq_ser, int(h)) for h in cond_cfg["liquidity_horizons_days"]]

    raw_inputs: dict[str, Any] = {
        "crypto_core_candles": {
            "intraday_30m": intra_arr,
            "daily": daily_arr,
            "coin_missing_flag": coin_miss,
        },
        "sp500_change": _pack_val_flag(sp_vals)[None, :],
        "intl_changes": _pack_val_flag(intl_vals)[None, :],
        "commodity_changes": _pack_val_flag(comm_vals)[None, :],
        "volume": _pack_val_flag(vol_vals)[None, :],
        "earnings": _pack_val_flag(earn_vals)[None, :],
        "interest_rate_movement": _pack_val_flag(rate_vals)[None, :],
        "global_liquidity": _pack_val_flag(liq_vals)[None, :],
    }

    # Upstream scores P1 & P2 (strict OOF check when enforce_oof_gap=True)
    p1_sub = None
    p2_sub = None
    if p1_scores is not None and not p1_scores.empty:
        p1_only = p1_scores.loc[p1_scores["model_id"] == "P1"].copy()
        if not p1_only.empty:
            validate_scores(p1_only, enforce_oof_gap=enforce_oof_gap, allow_live=allow_live)
            p1_sub = p1_only
    if p2_scores is not None and not p2_scores.empty:
        p2_only = p2_scores.loc[p2_scores["model_id"] == "P2"].copy()
        if not p2_only.empty:
            validate_scores(p2_only, enforce_oof_gap=enforce_oof_gap, allow_live=allow_live)
            p2_sub = p2_only

    p1_v, p1_f = _extract_single_p1(p1_sub, rt)
    p2_v, p2_f = _extract_single_p2(p2_sub, rt, intl_etfs)
    score_inputs: dict[str, Any] = {
        "P1": {
            "value": np.asarray([[p1_v]], dtype=np.float32),
            "missing_flag": np.asarray([[p1_f]], dtype=np.float32),
        },
        "P2": {
            "value": p2_v[None, :],
            "missing_flag": p2_f[None, :],
        },
    }
    validate_wiring_inputs("P3", score_inputs.keys(), raw_inputs.keys(), strict_required=True)
    return score_inputs, raw_inputs


def build_p3_batch_from_tables(
    *,
    run_times: list[pd.Timestamp] | pd.DatetimeIndex,
    series: pd.DataFrame,
    scores: pd.DataFrame | None,
    labels: pd.DataFrame | None,
    config: dict[str, Any] | None = None,
    enforce_oof_gap: bool = True,
    allow_live: bool = False,
) -> dict[str, Any]:
    """Build a batched P3 dataset dict strictly aligned to UTC run_times."""
    cfg = config if config is not None else load_p3_config()
    validate_series(series)
    if labels is not None and not labels.empty:
        validate_labels(labels)

    p1_all = None
    p2_all = None
    if scores is not None and not scores.empty:
        p1_all = scores.loc[scores["model_id"] == "P1"].copy()
        p2_all = scores.loc[scores["model_id"] == "P2"].copy()
        if not p1_all.empty:
            validate_scores(p1_all, enforce_oof_gap=enforce_oof_gap, allow_live=allow_live)
        if not p2_all.empty:
            validate_scores(p2_all, enforce_oof_gap=enforce_oof_gap, allow_live=allow_live)

    rts = [_to_utc_ts(t) for t in run_times]
    if not rts:
        raise ValueError("run_times must be non-empty.")

    crypto_core: list[str] = list(cfg["assets"]["crypto_core"])
    basket_asset_id = str(cfg.get("asset_id", "BTC/USD"))
    label_name = str(cfg["label_name"])

    p1_vals, p1_flags = [], []
    p2_vals, p2_flags = [], []
    intra_list, daily_list, coin_miss_list = [], [], []
    cond_lists: dict[str, list[np.ndarray]] = {k: [] for k in COND_RAW_KEYS}
    targets_list: list[float] = []

    for rt in rts:
        sc_in, raw_in = extract_p3_features_at_time(
            run_time=rt,
            series=series,
            p1_scores=p1_all,
            p2_scores=p2_all,
            config=cfg,
            enforce_oof_gap=False,  # already validated once above
            allow_live=allow_live,
        )
        p1_vals.append(sc_in["P1"]["value"])
        p1_flags.append(sc_in["P1"]["missing_flag"])
        p2_vals.append(sc_in["P2"]["value"])
        p2_flags.append(sc_in["P2"]["missing_flag"])
        intra_list.append(raw_in["crypto_core_candles"]["intraday_30m"])
        daily_list.append(raw_in["crypto_core_candles"]["daily"])
        coin_miss_list.append(raw_in["crypto_core_candles"]["coin_missing_flag"])
        for k in COND_RAW_KEYS:
            cond_lists[k].append(raw_in[k])

        if labels is not None and not labels.empty:
            lbl_sub = labels.loc[
                (labels["run_time"] == rt)
                & (labels["label_name"] == label_name)
                & (labels["asset_id"].isin(crypto_core))
            ]
            finite_vals = pd.to_numeric(lbl_sub["value"], errors="coerce").dropna().to_numpy(dtype=np.float64)
            if finite_vals.size > 0:
                targets_list.append(float(np.mean(finite_vals)))
            else:
                agg_sub = labels.loc[
                    (labels["run_time"] == rt)
                    & (labels["label_name"] == label_name)
                    & (labels["asset_id"] == basket_asset_id)
                ]
                agg_vals = pd.to_numeric(agg_sub["value"], errors="coerce").dropna().to_numpy(dtype=np.float64)
                targets_list.append(float(agg_vals[-1]) if agg_vals.size > 0 else float("nan"))

    batch: dict[str, Any] = {
        "run_times": rts,
        "score_inputs": {
            "P1": {
                "value": np.concatenate(p1_vals, axis=0),
                "missing_flag": np.concatenate(p1_flags, axis=0),
            },
            "P2": {
                "value": np.concatenate(p2_vals, axis=0),
                "missing_flag": np.concatenate(p2_flags, axis=0),
            },
        },
        "raw_inputs": {
            "crypto_core_candles": {
                "intraday_30m": np.concatenate(intra_list, axis=0),
                "daily": np.concatenate(daily_list, axis=0),
                "coin_missing_flag": np.concatenate(coin_miss_list, axis=0),
            },
            **{k: np.concatenate(cond_lists[k], axis=0) for k in COND_RAW_KEYS},
        },
    }
    if labels is not None and not labels.empty:
        batch["targets"] = np.asarray(targets_list, dtype=np.float32)
    return batch


def _slice_dataset_indices(batch: dict[str, Any], indices: np.ndarray) -> dict[str, Any]:
    """Slice a batched P3 dict along sample axis 0."""
    idx = np.asarray(indices, dtype=np.int64)
    out: dict[str, Any] = {
        "run_times": [batch["run_times"][int(i)] for i in idx],
        "score_inputs": {
            "P1": {
                "value": batch["score_inputs"]["P1"]["value"][idx],
                "missing_flag": batch["score_inputs"]["P1"]["missing_flag"][idx],
            },
            "P2": {
                "value": batch["score_inputs"]["P2"]["value"][idx],
                "missing_flag": batch["score_inputs"]["P2"]["missing_flag"][idx],
            },
        },
        "raw_inputs": {
            "crypto_core_candles": {
                "intraday_30m": batch["raw_inputs"]["crypto_core_candles"]["intraday_30m"][idx],
                "daily": batch["raw_inputs"]["crypto_core_candles"]["daily"][idx],
                "coin_missing_flag": batch["raw_inputs"]["crypto_core_candles"]["coin_missing_flag"][idx],
            },
            **{k: batch["raw_inputs"][k][idx] for k in COND_RAW_KEYS},
        },
    }
    if "targets" in batch:
        out["targets"] = batch["targets"][idx]
    return out


def make_synthetic_p3_dataset(
    *,
    n_samples: int = 32,
    seed: int = 42,
    config: dict[str, Any] | None = None,
    missing_prob: float = 0.0,
) -> dict[str, Any]:
    """Create a deterministic, learnable synthetic P3 dataset matching WIRING_TABLE['P3'] exactly."""
    rng = np.random.default_rng(seed)
    cfg = config if config is not None else load_p3_config(tiny=True)
    seq_cfg = cfg["sequence"]
    dims = cfg["conditioning"]["dims"]
    n_coins = len(cfg["assets"]["crypto_core"])
    n_intl = len(cfg["assets"]["intl_etfs"])

    i_len = int(seq_cfg["intraday_30m_len"])
    d_len = int(seq_cfg["daily_len"])
    i_fpc = int(seq_cfg["intraday_feat_dim_per_coin"])
    d_fpc = int(seq_cfg["daily_feat_dim_per_coin"])

    intra = rng.normal(0.0, 0.5, size=(n_samples, i_len, n_coins * i_fpc)).astype(np.float32)
    daily = rng.normal(0.0, 0.5, size=(n_samples, d_len, n_coins * d_fpc)).astype(np.float32)
    coin_miss = np.zeros((n_samples, n_coins), dtype=np.float32)
    for c in range(n_coins):
        intra[:, :, c * i_fpc + i_fpc - 1] = 0.0
        daily[:, :, c * d_fpc + d_fpc - 1] = 0.0

    cond_raw: dict[str, np.ndarray] = {}
    for k in COND_RAW_KEYS:
        total_dim = int(dims[k])
        half = total_dim // 2
        vals = rng.normal(0.0, 1.0, size=(n_samples, half)).astype(np.float32)
        flags = np.zeros((n_samples, half), dtype=np.float32)
        if missing_prob > 0.0:
            mask = rng.random(size=(n_samples, half)) < missing_prob
            flags[mask] = 1.0
            vals[mask] = np.nan
        cond_raw[k] = np.concatenate([vals, flags], axis=-1)

    p1_val = rng.normal(0.0, 1.0, size=(n_samples, 1)).astype(np.float32)
    p1_flag = (rng.random(size=(n_samples, 1)) < missing_prob).astype(np.float32)
    p2_val = rng.normal(0.0, 1.0, size=(n_samples, n_intl)).astype(np.float32)
    p2_flag = (rng.random(size=(n_samples, n_intl)) < missing_prob).astype(np.float32)

    # Smooth learnable synthetic target driven by recent intraday/daily momentum, P1/P2, liquidity
    intra_sig = np.nan_to_num(intra[:, -8:, 0], nan=0.0).mean(axis=1)
    daily_sig = np.nan_to_num(daily[:, -10:, 0], nan=0.0).mean(axis=1)
    p1_sig = np.where(p1_flag[:, 0] < 0.5, p1_val[:, 0], 0.0)
    p2_sig = np.where(p2_flag < 0.5, p2_val, 0.0).mean(axis=1)
    liq_sig = np.nan_to_num(cond_raw["global_liquidity"][:, 0], nan=0.0)
    targets = (
        0.65 * intra_sig + 0.55 * daily_sig + 0.45 * p1_sig + 0.35 * p2_sig + 0.25 * liq_sig
    ).astype(np.float32)

    base_ts = pd.Timestamp("2024-06-03T20:00:00Z")
    run_times = [base_ts + pd.Timedelta(days=2 * i) for i in range(n_samples)]
    return {
        "run_times": run_times,
        "score_inputs": {
            "P1": {"value": p1_val, "missing_flag": p1_flag},
            "P2": {"value": p2_val, "missing_flag": p2_flag},
        },
        "raw_inputs": {
            "crypto_core_candles": {
                "intraday_30m": intra,
                "daily": daily,
                "coin_missing_flag": coin_miss,
            },
            **cond_raw,
        },
        "targets": targets,
    }


class P3Dataset(Dataset):
    """PyTorch Dataset wrapping a scaled batched P3 dictionary."""

    def __init__(self, batch: dict[str, Any]) -> None:
        self.p1_val = torch.as_tensor(batch["score_inputs"]["P1"]["value"], dtype=torch.float32)
        self.p1_flag = torch.as_tensor(batch["score_inputs"]["P1"]["missing_flag"], dtype=torch.float32)
        self.p2_val = torch.as_tensor(batch["score_inputs"]["P2"]["value"], dtype=torch.float32)
        self.p2_flag = torch.as_tensor(batch["score_inputs"]["P2"]["missing_flag"], dtype=torch.float32)
        candles = batch["raw_inputs"]["crypto_core_candles"]
        self.intra = torch.as_tensor(candles["intraday_30m"], dtype=torch.float32)
        self.daily = torch.as_tensor(candles["daily"], dtype=torch.float32)
        self.coin_miss = torch.as_tensor(candles["coin_missing_flag"], dtype=torch.float32)
        self.cond = {
            k: torch.as_tensor(batch["raw_inputs"][k], dtype=torch.float32) for k in COND_RAW_KEYS
        }
        self.targets = (
            torch.as_tensor(batch["targets"], dtype=torch.float32)
            if "targets" in batch and batch["targets"] is not None
            else None
        )

    def __len__(self) -> int:
        return int(self.daily.shape[0])

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item: dict[str, Any] = {
            "score_inputs": {
                "P1": {"value": self.p1_val[idx], "missing_flag": self.p1_flag[idx]},
                "P2": {"value": self.p2_val[idx], "missing_flag": self.p2_flag[idx]},
            },
            "raw_inputs": {
                "crypto_core_candles": {
                    "intraday_30m": self.intra[idx],
                    "daily": self.daily[idx],
                    "coin_missing_flag": self.coin_miss[idx],
                },
                **{k: self.cond[k][idx] for k in COND_RAW_KEYS},
            },
        }
        if self.targets is not None:
            item["targets"] = self.targets[idx]
        return item
