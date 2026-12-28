"""Strictly causal PIT dataset builder and feature scaler for Model P5 (Fat cap tracker)."""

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

DEFAULT_P5_CONFIG_PATH = CONFIGS_DIR / "models" / "p5.yaml"

COND_RAW_KEYS: tuple[str, ...] = (
    "sp500_change",
    "intl_changes",
    "commodity_changes",
    "volume",
    "earnings",
    "interest_rate_movement",
    "global_liquidity",
)


def load_p5_config(
    config_path: Path | str | None = None,
    *,
    tiny: bool = False,
) -> dict[str, Any]:
    """Load configs/models/p5.yaml and resolve active architecture/training dicts."""
    path = Path(config_path) if config_path is not None else DEFAULT_P5_CONFIG_PATH
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if tiny:
        cfg["active_architecture"] = dict(cfg["tiny_architecture"])
        cfg["active_training"] = dict(cfg["smoke_training"])
    else:
        cfg["active_architecture"] = dict(cfg["architecture"])
        cfg["active_training"] = dict(cfg["training"])
    return cfg


def get_p5_raw_keys() -> tuple[str, ...]:
    return WIRING_TABLE["P5"].raw_inputs


def get_p5_upstream_keys() -> tuple[str, ...]:
    return WIRING_TABLE["P5"].upstream_scores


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


@dataclass
class P5FeatureScaler:
    """Train-only standardization stats for P5 stock candle and conditioning features.

    Binary missing-indicator channels are never shifted or scaled.
    """

    daily_mean: np.ndarray
    daily_std: np.ndarray
    intra_mean: np.ndarray
    intra_std: np.ndarray
    cond_mean: dict[str, np.ndarray]
    cond_std: dict[str, np.ndarray]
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

    @classmethod
    def fit(
        cls,
        raw_samples: dict[str, Any],
        *,
        clip_abs: float = 10.0,
        eps: float = 1e-6,
    ) -> "P5FeatureScaler":
        """Fit mean/std strictly on training samples."""
        daily = np.asarray(raw_samples["fat_cap_candles"]["daily"], dtype=np.float64)
        intra = np.asarray(raw_samples["fat_cap_candles"]["intraday_30m"], dtype=np.float64)

        d_work = daily.copy()
        d_work[d_work[..., -1] > 0.5, :-1] = np.nan
        i_work = intra.copy()
        i_work[i_work[..., -1] > 0.5, :-1] = np.nan

        daily_mean, daily_std = cls._fit_masked_stats(d_work, list(range(daily.shape[-1] - 1)), eps)
        intra_mean, intra_std = cls._fit_masked_stats(i_work, list(range(intra.shape[-1] - 1)), eps)

        cond_mean: dict[str, np.ndarray] = {}
        cond_std: dict[str, np.ndarray] = {}
        for key in COND_RAW_KEYS:
            arr = np.asarray(raw_samples[key], dtype=np.float64).copy()
            half = arr.shape[-1] // 2
            arr[..., :half][arr[..., half:] > 0.5] = np.nan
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
            clip_abs=float(clip_abs),
            eps=float(eps),
        )

    def _apply(
        self,
        arr: np.ndarray,
        mean: np.ndarray,
        std: np.ndarray,
        n_val_channels: int,
        missing_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        out = np.asarray(arr, dtype=np.float64).copy()
        vals = out[..., :n_val_channels]
        invalid = ~np.isfinite(vals)
        if missing_mask is not None:
            invalid = invalid | missing_mask
        clean_vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
        scaled = np.clip(
            (clean_vals - mean[:n_val_channels]) / std[:n_val_channels],
            -self.clip_abs,
            self.clip_abs,
        )
        out[..., :n_val_channels] = np.where(
            invalid,
            0.0,
            np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0),
        )
        return out.astype(np.float32)

    def transform_raw_inputs(self, raw_inputs: dict[str, Any]) -> dict[str, Any]:
        """Return a scaled copy of raw_inputs with NaN/Inf sanitized to 0 and flags preserved."""
        daily = np.asarray(raw_inputs["fat_cap_candles"]["daily"], dtype=np.float64)
        intra = np.asarray(raw_inputs["fat_cap_candles"]["intraday_30m"], dtype=np.float64)
        stock_miss = np.asarray(raw_inputs["fat_cap_candles"]["stock_missing_flag"], dtype=np.float32)

        d_flag = np.where(np.isfinite(daily[..., -1]) & (daily[..., -1] > 0.5), 1.0, 0.0)
        i_flag = np.where(np.isfinite(intra[..., -1]) & (intra[..., -1] > 0.5), 1.0, 0.0)
        d_clean = np.concatenate([daily[..., :-1], d_flag[..., None]], axis=-1)
        i_clean = np.concatenate([intra[..., :-1], i_flag[..., None]], axis=-1)

        d_scaled = self._apply(
            d_clean,
            self.daily_mean,
            self.daily_std,
            daily.shape[-1] - 1,
            (d_flag > 0.5)[..., None],
        )
        i_scaled = self._apply(
            i_clean,
            self.intra_mean,
            self.intra_std,
            intra.shape[-1] - 1,
            (i_flag > 0.5)[..., None],
        )

        out: dict[str, Any] = {
            "fat_cap_candles": {
                "daily": d_scaled,
                "intraday_30m": i_scaled,
                "stock_missing_flag": np.where(
                    np.isfinite(stock_miss) & (stock_miss > 0.5), 1.0, 0.0
                ).astype(np.float32),
            }
        }
        for key in COND_RAW_KEYS:
            arr = np.asarray(raw_inputs[key], dtype=np.float64)
            half = arr.shape[-1] // 2
            flags = np.where(np.isfinite(arr[..., half:]) & (arr[..., half:] > 0.5), 1.0, 0.0)
            flags = np.where(~np.isfinite(arr[..., :half]), 1.0, flags)
            combined = np.concatenate([arr[..., :half], flags], axis=-1)
            out[key] = self._apply(
                combined,
                self.cond_mean[key],
                self.cond_std[key],
                half,
                flags > 0.5,
            )
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "daily_mean": self.daily_mean.tolist(),
            "daily_std": self.daily_std.tolist(),
            "intra_mean": self.intra_mean.tolist(),
            "intra_std": self.intra_std.tolist(),
            "cond_mean": {k: v.tolist() for k, v in self.cond_mean.items()},
            "cond_std": {k: v.tolist() for k, v in self.cond_std.items()},
            "clip_abs": self.clip_abs,
            "eps": self.eps,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "P5FeatureScaler":
        return cls(
            daily_mean=np.asarray(data["daily_mean"], dtype=np.float64),
            daily_std=np.asarray(data["daily_std"], dtype=np.float64),
            intra_mean=np.asarray(data["intra_mean"], dtype=np.float64),
            intra_std=np.asarray(data["intra_std"], dtype=np.float64),
            cond_mean={k: np.asarray(v, dtype=np.float64) for k, v in data["cond_mean"].items()},
            cond_std={k: np.asarray(v, dtype=np.float64) for k, v in data["cond_std"].items()},
            clip_abs=float(data.get("clip_abs", 10.0)),
            eps=float(data.get("eps", 1e-6)),
        )


def _collapse_latest_vintage(df: pd.DataFrame, *, first_published_only: bool = False) -> pd.DataFrame:
    """Deduplicate (asset_id, field, event_time) strictly after PIT filtering."""
    if df.empty:
        return df
    sorted_df = df.sort_values(["asset_id", "field", "event_time", "known_time", "source", "value"])
    keep = "first" if first_published_only else "last"
    return sorted_df.drop_duplicates(subset=["asset_id", "field", "event_time"], keep=keep)


def _index_series(series_pit: pd.DataFrame, field: str, asset_id: str) -> pd.Series:
    sub = series_pit.loc[(series_pit["asset_id"] == asset_id) & (series_pit["field"] == field)]
    if sub.empty:
        return pd.Series(dtype=np.float64)
    ordered = sub.sort_values("event_time")
    return pd.Series(
        ordered["value"].to_numpy(dtype=np.float64),
        index=pd.DatetimeIndex(ordered["event_time"]),
    )


def _extract_daily_candle_features(
    series_pit: pd.DataFrame,
    asset_id: str,
    daily_len: int,
    feat_dim: int = 6,
) -> tuple[np.ndarray, bool]:
    """Return [daily_len, feat_dim] left-padded daily candle tensor and all_missing flag."""
    out = np.zeros((daily_len, feat_dim), dtype=np.float32)
    out[:, -1] = 1.0

    close_s = _index_series(series_pit, "close_1d", asset_id)
    if close_s.empty:
        return out, True

    idx = close_s.index[-(daily_len + 1) :]
    c = close_s.reindex(idx).to_numpy(dtype=np.float64)
    o = _index_series(series_pit, "open_1d", asset_id).reindex(idx).to_numpy(dtype=np.float64)
    h = _index_series(series_pit, "high_1d", asset_id).reindex(idx).to_numpy(dtype=np.float64)
    lo = _index_series(series_pit, "low_1d", asset_id).reindex(idx).to_numpy(dtype=np.float64)
    v = _index_series(series_pit, "volume_1d", asset_id).reindex(idx).to_numpy(dtype=np.float64)

    if len(c) == 0:
        return out, True

    if len(c) >= 2:
        prev_c = c[:-1]
        cur_c, cur_o, cur_h, cur_l, cur_v = c[1:], o[1:], h[1:], lo[1:], v[1:]
        ret = _safe_log_ratio(cur_c, prev_c)
        hl_range = _safe_rel_diff(cur_h - cur_l, cur_c)
        co_body = _safe_rel_diff(cur_c - cur_o, cur_c)
        gap_open = _safe_log_ratio(cur_o, prev_c)
        log_vol = np.where(np.isfinite(cur_v) & (cur_v >= 0.0), np.log1p(np.maximum(cur_v, 0.0)), np.nan)
        feats = np.stack([ret, hl_range, co_body, gap_open, log_vol], axis=-1)
    else:
        hl_range = _safe_rel_diff(h - lo, c)
        co_body = _safe_rel_diff(c - o, c)
        log_vol = np.where(np.isfinite(v) & (v >= 0.0), np.log1p(np.maximum(v, 0.0)), np.nan)
        feats = np.stack([np.full(1, np.nan), hl_range, co_body, np.full(1, np.nan), log_vol], axis=-1)

    feats = feats[-daily_len:]
    steps = feats.shape[0]
    offset = daily_len - steps
    row_valid = np.any(np.isfinite(feats), axis=-1)
    out[offset:, :5] = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    out[offset:, 5] = np.where(row_valid, 0.0, 1.0).astype(np.float32)
    return out, not bool(np.any(row_valid))


def _extract_intraday_30m_features(
    series_pit: pd.DataFrame,
    asset_id: str,
    intra_len: int,
    feat_dim: int = 3,
) -> tuple[np.ndarray, bool]:
    """Return [intra_len, feat_dim] left-padded 30m candle tensor and all_missing flag."""
    out = np.zeros((intra_len, feat_dim), dtype=np.float32)
    out[:, -1] = 1.0

    close_s = _index_series(series_pit, "close_30m", asset_id)
    if close_s.empty:
        return out, True

    idx = close_s.index[-(intra_len + 1) :]
    c = close_s.reindex(idx).to_numpy(dtype=np.float64)
    v = _index_series(series_pit, "volume_30m", asset_id).reindex(idx).to_numpy(dtype=np.float64)

    if len(c) >= 2:
        ret = _safe_log_ratio(c[1:], c[:-1])
        cur_v = v[1:]
        log_vol = np.where(np.isfinite(cur_v) & (cur_v >= 0.0), np.log1p(np.maximum(cur_v, 0.0)), np.nan)
        feats = np.stack([ret, log_vol], axis=-1)
    else:
        log_vol = np.where(np.isfinite(v) & (v >= 0.0), np.log1p(np.maximum(v, 0.0)), np.nan)
        feats = np.stack([np.full(len(c), np.nan), log_vol], axis=-1)

    feats = feats[-intra_len:]
    steps = feats.shape[0]
    offset = intra_len - steps
    row_valid = np.any(np.isfinite(feats), axis=-1)
    out[offset:, :2] = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    out[offset:, 2] = np.where(row_valid, 0.0, 1.0).astype(np.float32)
    return out, not bool(np.any(row_valid))


def _pack_with_flags(vals: list[float]) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float64)
    flags = (~np.isfinite(arr)).astype(np.float32)
    clean = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return np.concatenate([clean, flags], axis=0)


def _log_return_at_horizon(s: pd.Series, horizon: int) -> float:
    if len(s) <= horizon:
        return float("nan")
    cur = float(s.iloc[-1])
    prev = float(s.iloc[-(horizon + 1)])
    if not (np.isfinite(cur) and np.isfinite(prev) and cur > 0.0 and prev > 0.0):
        return float("nan")
    return float(np.log(cur / prev))


def _diff_at_horizon(s: pd.Series, horizon: int) -> float:
    if len(s) <= horizon:
        return float("nan")
    cur = float(s.iloc[-1])
    prev = float(s.iloc[-(horizon + 1)])
    if not (np.isfinite(cur) and np.isfinite(prev)):
        return float("nan")
    return float(cur - prev)


def _relative_volume_ratio(s: pd.Series, short_w: int, long_w: int) -> float:
    if len(s) < short_w:
        return float("nan")
    vals = s.to_numpy(dtype=np.float64)
    short_slice = vals[-short_w:]
    long_slice = vals[-long_w:] if len(vals) >= long_w else vals
    sf = short_slice[np.isfinite(short_slice) & (short_slice >= 0.0)]
    lf = long_slice[np.isfinite(long_slice) & (long_slice >= 0.0)]
    if sf.size == 0 or lf.size == 0:
        return float("nan")
    lm = float(np.mean(lf))
    if lm <= 1e-12:
        return float("nan")
    return float(np.log((float(np.mean(sf)) + 1e-12) / (lm + 1e-12)))


def _extract_p1_score_at_time(
    scores_df: pd.DataFrame | None,
    *,
    run_time: pd.Timestamp,
    enforce_oof_gap: bool,
    allow_live: bool,
) -> tuple[float, float]:
    if scores_df is None or scores_df.empty:
        return 0.0, 1.0
    sub = scores_df.loc[
        (scores_df["model_id"] == "P1") & (scores_df["output_name"] == "sp500_score")
    ].copy()
    if sub.empty:
        return 0.0, 1.0
    validate_scores(sub, enforce_oof_gap=enforce_oof_gap, allow_live=allow_live)
    sub_pit = sub.loc[sub["run_time"] <= run_time]
    if sub_pit.empty:
        return 0.0, 1.0
    latest = sub_pit.sort_values(["run_time", "trained_through"]).iloc[-1]
    rv = float(latest["value"])
    rm = int(latest["missing_flag"])
    if rm == 0 and np.isfinite(rv):
        return rv, 0.0
    return 0.0, 1.0


def _extract_p2_scores_at_time(
    scores_df: pd.DataFrame | None,
    *,
    intl_etfs: list[str],
    run_time: pd.Timestamp,
    enforce_oof_gap: bool,
    allow_live: bool,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Return (etf_vals[9], etf_flags[9], summary_val, summary_flag) for upstream P2."""
    n_etf = len(intl_etfs)
    vals = np.zeros(n_etf, dtype=np.float32)
    flags = np.ones(n_etf, dtype=np.float32)
    if scores_df is None or scores_df.empty:
        return vals, flags, 0.0, 1.0

    sub = scores_df.loc[
        (scores_df["model_id"] == "P2") & (scores_df["output_name"] == "intl_etf_score")
    ].copy()
    if sub.empty:
        return vals, flags, 0.0, 1.0
    validate_scores(sub, enforce_oof_gap=enforce_oof_gap, allow_live=allow_live)
    sub_pit = sub.loc[sub["run_time"] <= run_time]
    if sub_pit.empty:
        return vals, flags, 0.0, 1.0

    matched_any_id = False
    for idx, etf in enumerate(intl_etfs):
        cand = sub_pit.loc[sub_pit["asset_id"] == etf]
        if not cand.empty:
            matched_any_id = True
            latest = cand.sort_values(["run_time", "trained_through"]).iloc[-1]
            rv = float(latest["value"])
            rm = int(latest["missing_flag"])
            if rm == 0 and np.isfinite(rv):
                vals[idx] = rv
                flags[idx] = 0.0

    valid_vals = vals[flags < 0.5]
    if valid_vals.size > 0:
        return vals, flags, float(np.mean(valid_vals)), 0.0

    # Fallback ONLY when none of the canonical ETF IDs exist (e.g., tests/fake_data placeholder row)
    if not matched_any_id:
        non_etf = sub_pit.loc[~sub_pit["asset_id"].isin(intl_etfs)]
        if not non_etf.empty:
            latest_rt = non_etf["run_time"].max()
            at_rt = non_etf.loc[non_etf["run_time"] == latest_rt]
            ok = at_rt.loc[(at_rt["missing_flag"] == 0) & np.isfinite(at_rt["value"].to_numpy(dtype=float))]
            if not ok.empty:
                return vals, flags, float(ok["value"].mean()), 0.0

    return vals, flags, 0.0, 1.0


def _extract_p4_scores_at_time(
    scores_df: pd.DataFrame | None,
    *,
    commodities: list[str],
    run_time: pd.Timestamp,
    enforce_oof_gap: bool,
    allow_live: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (vals[7], flags[7]) = [6 commodity_score, 1 commodity_market_score]."""
    n_comm = len(commodities)
    vals = np.zeros(n_comm + 1, dtype=np.float32)
    flags = np.ones(n_comm + 1, dtype=np.float32)
    if scores_df is None or scores_df.empty:
        return vals, flags

    sub = scores_df.loc[scores_df["model_id"] == "P4"].copy()
    if sub.empty:
        return vals, flags
    validate_scores(sub, enforce_oof_gap=enforce_oof_gap, allow_live=allow_live)
    sub_pit = sub.loc[sub["run_time"] <= run_time]
    if sub_pit.empty:
        return vals, flags

    comm_sub = sub_pit.loc[sub_pit["output_name"] == "commodity_score"]
    if not comm_sub.empty:
        for idx, comm in enumerate(commodities):
            cand = comm_sub.loc[comm_sub["asset_id"] == comm]
            if not cand.empty:
                latest = cand.sort_values(["run_time", "trained_through"]).iloc[-1]
                rv = float(latest["value"])
                rm = int(latest["missing_flag"])
                if rm == 0 and np.isfinite(rv):
                    vals[idx] = rv
                    flags[idx] = 0.0

    mkt_sub = sub_pit.loc[sub_pit["output_name"] == "commodity_market_score"]
    if not mkt_sub.empty:
        pref = mkt_sub.loc[mkt_sub["asset_id"] == "COMMODITIES"]
        chosen = pref if not pref.empty else mkt_sub
        latest_m = chosen.sort_values(["run_time", "trained_through"]).iloc[-1]
        rv = float(latest_m["value"])
        rm = int(latest_m["missing_flag"])
        if rm == 0 and np.isfinite(rv):
            vals[n_comm] = rv
            flags[n_comm] = 0.0
    else:
        valid_comm = vals[:n_comm][flags[:n_comm] < 0.5]
        if valid_comm.size > 0:
            vals[n_comm] = float(np.mean(valid_comm))
            flags[n_comm] = 0.0

    return vals, flags


def extract_p5_features_at_time(
    *,
    run_time: pd.Timestamp | str,
    series: pd.DataFrame,
    upstream_scores: dict[str, pd.DataFrame | None] | None = None,
    scores_df: pd.DataFrame | None = None,
    config: dict[str, Any] | None = None,
    enforce_oof_gap: bool = True,
    allow_live: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build strictly causal (score_inputs, raw_inputs) for P5 at a single UTC run_time.

    Uses ``known_time <= run_time`` exclusively. Macro rate and liquidity series collapse
    to first-published vintage (earliest ``known_time``) so later revisions never leak.
    """
    cfg = config if config is not None else load_p5_config()
    rt = _to_utc_ts(run_time)

    assets_cfg = cfg["assets"]
    seq_cfg = cfg["sequence"]
    cond_cfg = cfg["conditioning"]

    fat_caps: list[str] = list(assets_cfg["fat_caps"])
    spy: str = str(assets_cfg["sp500_benchmark"])
    intl_etfs: list[str] = list(assets_cfg["intl_etfs"])
    commodities: list[str] = list(assets_cfg["commodities"])
    earn_syms: list[str] = list(assets_cfg["earnings_symbols"])

    daily_len = int(seq_cfg["daily_len"])
    intra_len = int(seq_cfg["intraday_30m_len"])
    daily_dim = int(seq_cfg["daily_feat_dim"])
    intra_dim = int(seq_cfg["intraday_feat_dim"])

    validate_series(series)
    pit_all = filter_pit(series, rt, time_col="known_time", reject_future=False)

    macro_mask = pit_all["asset_id"] == "MACRO"
    pit_mkt = _collapse_latest_vintage(pit_all.loc[~macro_mask], first_published_only=False)
    pit_macro = _collapse_latest_vintage(pit_all.loc[macro_mask], first_published_only=True)

    # 1. Fat cap candles [1, 10, L, F]
    daily_list: list[np.ndarray] = []
    intra_list: list[np.ndarray] = []
    stock_miss: list[float] = []
    for sym in fat_caps:
        d_arr, d_all_miss = _extract_daily_candle_features(pit_mkt, sym, daily_len, daily_dim)
        i_arr, i_all_miss = _extract_intraday_30m_features(pit_mkt, sym, intra_len, intra_dim)
        daily_list.append(d_arr)
        intra_list.append(i_arr)
        stock_miss.append(1.0 if (d_all_miss and i_all_miss) else 0.0)

    # 2. sp500_change
    spy_close = _index_series(pit_mkt, "close_1d", spy)
    sp500_vals = [_log_return_at_horizon(spy_close, int(h)) for h in cond_cfg["sp500_horizons_days"]]

    # 3. intl_changes
    intl_vals: list[float] = []
    for etf in intl_etfs:
        es = _index_series(pit_mkt, "close_1d", etf)
        for h in cond_cfg["cross_market_horizons_days"]:
            intl_vals.append(_log_return_at_horizon(es, int(h)))

    # 4. commodity_changes
    comm_vals: list[float] = []
    for comm in commodities:
        cs = _index_series(pit_mkt, "close_1d", comm)
        for h in cond_cfg["cross_market_horizons_days"]:
            comm_vals.append(_log_return_at_horizon(cs, int(h)))

    # 5. volume (Tracker set: SPY + 10 Fat Caps)
    short_w = int(cond_cfg["volume_short_window"])
    long_w = int(cond_cfg["volume_long_window"])
    vol_vals = [
        _relative_volume_ratio(_index_series(pit_mkt, "volume_1d", sym), short_w, long_w)
        for sym in [spy, *fat_caps]
    ]

    # 6. earnings (Tracker set: SPY, XLK, XLC, XLY, 10 Fat Caps + PIT cross-sectional mean/std)
    earn_vals: list[float] = []
    for sym in earn_syms:
        es = _index_series(pit_mkt, "eps_actual", sym)
        earn_vals.append(float(es.iloc[-1]) if not es.empty else float("nan"))
    eps_all = pit_mkt.loc[pit_mkt["field"] == "eps_actual"]
    if eps_all.empty:
        earn_vals.extend([float("nan"), float("nan")])
    else:
        latest_eps = (
            eps_all.sort_values(["asset_id", "event_time", "known_time"])
            .drop_duplicates(subset=["asset_id"], keep="last")["value"]
            .to_numpy(dtype=np.float64)
        )
        finite_eps = latest_eps[np.isfinite(latest_eps)]
        if finite_eps.size == 0:
            earn_vals.extend([float("nan"), float("nan")])
        else:
            earn_vals.append(float(np.mean(finite_eps)))
            earn_vals.append(float(np.std(finite_eps)))

    # 7. interest_rate_movement (Tracker set: first-published US yields, spread, fed funds, SOFR)
    y10 = _index_series(pit_macro, "us_10y_yield", "MACRO")
    y2 = _index_series(pit_macro, "us_2y_yield", "MACRO")
    ff = _index_series(pit_macro, "fed_funds_rate", "MACRO")
    sofr = _index_series(pit_macro, "sofr", "MACRO")
    r_s = int(cond_cfg["rate_short_horizon"])
    r_m = int(cond_cfg["rate_mid_horizon"])
    r_l = int(cond_cfg["rate_long_horizon"])
    term_spread = (
        float(y10.iloc[-1] - y2.iloc[-1])
        if (not y10.empty and not y2.empty and np.isfinite(y10.iloc[-1]) and np.isfinite(y2.iloc[-1]))
        else float("nan")
    )
    rate_vals = [
        _diff_at_horizon(y10, r_s),
        _diff_at_horizon(y10, r_m),
        _diff_at_horizon(y2, r_s),
        _diff_at_horizon(y2, r_m),
        term_spread,
        _diff_at_horizon(ff, r_l),
        _diff_at_horizon(sofr, r_m),
    ]

    # 8. global_liquidity (Tracker set, first-published)
    gl = _index_series(pit_macro, "global_liquidity", "MACRO")
    liq_vals = [_diff_at_horizon(gl, int(h)) for h in cond_cfg["liquidity_horizons_days"]]

    raw_inputs: dict[str, Any] = {
        "fat_cap_candles": {
            "daily": np.stack(daily_list, axis=0)[None, ...],
            "intraday_30m": np.stack(intra_list, axis=0)[None, ...],
            "stock_missing_flag": np.asarray(stock_miss, dtype=np.float32)[None, ...],
        },
        "sp500_change": _pack_with_flags(sp500_vals)[None, ...],
        "intl_changes": _pack_with_flags(intl_vals)[None, ...],
        "commodity_changes": _pack_with_flags(comm_vals)[None, ...],
        "volume": _pack_with_flags(vol_vals)[None, ...],
        "earnings": _pack_with_flags(earn_vals)[None, ...],
        "interest_rate_movement": _pack_with_flags(rate_vals)[None, ...],
        "global_liquidity": _pack_with_flags(liq_vals)[None, ...],
    }

    p1_df = upstream_scores.get("P1") if upstream_scores is not None else scores_df
    p2_df = upstream_scores.get("P2") if upstream_scores is not None else scores_df
    p4_df = upstream_scores.get("P4") if upstream_scores is not None else scores_df

    p1_val, p1_flag = _extract_p1_score_at_time(
        p1_df,
        run_time=rt,
        enforce_oof_gap=enforce_oof_gap,
        allow_live=allow_live,
    )
    p2_vals, p2_flags, p2_mean_val, p2_mean_flag = _extract_p2_scores_at_time(
        p2_df,
        intl_etfs=intl_etfs,
        run_time=rt,
        enforce_oof_gap=enforce_oof_gap,
        allow_live=allow_live,
    )
    p4_vals, p4_flags = _extract_p4_scores_at_time(
        p4_df,
        commodities=commodities,
        run_time=rt,
        enforce_oof_gap=enforce_oof_gap,
        allow_live=allow_live,
    )

    score_inputs: dict[str, Any] = {
        "P1": {
            "value": np.asarray([[p1_val]], dtype=np.float32),
            "missing_flag": np.asarray([[p1_flag]], dtype=np.float32),
        },
        "P2": {
            "value": p2_vals[None, :],
            "missing_flag": p2_flags[None, :],
            "summary_value": np.asarray([[p2_mean_val]], dtype=np.float32),
            "summary_missing_flag": np.asarray([[p2_mean_flag]], dtype=np.float32),
        },
        "P4": {
            "value": p4_vals[None, :],
            "missing_flag": p4_flags[None, :],
        },
    }

    validate_wiring_inputs(
        "P5",
        score_models=score_inputs.keys(),
        raw_input_keys=raw_inputs.keys(),
        strict_required=True,
    )
    return score_inputs, raw_inputs


def build_p5_batch_from_tables(
    *,
    run_times: list[pd.Timestamp] | pd.DatetimeIndex,
    series: pd.DataFrame,
    scores: pd.DataFrame | None = None,
    labels: pd.DataFrame | None = None,
    config: dict[str, Any] | None = None,
    enforce_oof_gap: bool = True,
    allow_live: bool = False,
) -> dict[str, Any]:
    """Assemble batched P5 score_inputs, raw_inputs, and optional targets from Parquet tables."""
    cfg = config if config is not None else load_p5_config()
    fat_caps = list(cfg["assets"]["fat_caps"])
    label_name = str(cfg["label_name"])

    if labels is not None and not labels.empty:
        validate_labels(labels)

    p1_df = scores.loc[scores["model_id"] == "P1"].copy() if (scores is not None and not scores.empty) else None
    p2_df = scores.loc[scores["model_id"] == "P2"].copy() if (scores is not None and not scores.empty) else None
    p4_df = scores.loc[scores["model_id"] == "P4"].copy() if (scores is not None and not scores.empty) else None

    rt_list = [_to_utc_ts(rt) for rt in run_times]
    if not rt_list:
        raise ValueError("run_times must be non-empty.")

    collected_scores: list[dict[str, Any]] = []
    collected_raw: list[dict[str, Any]] = []
    for rt in rt_list:
        sc, raw = extract_p5_features_at_time(
            run_time=rt,
            series=series,
            upstream_scores={"P1": p1_df, "P2": p2_df, "P4": p4_df},
            config=cfg,
            enforce_oof_gap=enforce_oof_gap,
            allow_live=allow_live,
        )
        collected_scores.append(sc)
        collected_raw.append(raw)

    batch: dict[str, Any] = {
        "run_times": rt_list,
        "score_inputs": {
            "P1": {
                "value": np.concatenate([c["P1"]["value"] for c in collected_scores], axis=0),
                "missing_flag": np.concatenate([c["P1"]["missing_flag"] for c in collected_scores], axis=0),
            },
            "P2": {
                "value": np.concatenate([c["P2"]["value"] for c in collected_scores], axis=0),
                "missing_flag": np.concatenate([c["P2"]["missing_flag"] for c in collected_scores], axis=0),
                "summary_value": np.concatenate([c["P2"]["summary_value"] for c in collected_scores], axis=0),
                "summary_missing_flag": np.concatenate(
                    [c["P2"]["summary_missing_flag"] for c in collected_scores], axis=0
                ),
            },
            "P4": {
                "value": np.concatenate([c["P4"]["value"] for c in collected_scores], axis=0),
                "missing_flag": np.concatenate([c["P4"]["missing_flag"] for c in collected_scores], axis=0),
            },
        },
        "raw_inputs": {
            "fat_cap_candles": {
                "daily": np.concatenate([r["fat_cap_candles"]["daily"] for r in collected_raw], axis=0),
                "intraday_30m": np.concatenate(
                    [r["fat_cap_candles"]["intraday_30m"] for r in collected_raw], axis=0
                ),
                "stock_missing_flag": np.concatenate(
                    [r["fat_cap_candles"]["stock_missing_flag"] for r in collected_raw], axis=0
                ),
            },
            **{k: np.concatenate([r[k] for r in collected_raw], axis=0) for k in COND_RAW_KEYS},
        },
    }

    if labels is not None and not labels.empty:
        lbl_sub = labels.loc[labels["label_name"] == label_name]
        targets = np.full((len(rt_list), len(fat_caps)), np.nan, dtype=np.float32)
        for i, rt in enumerate(rt_list):
            at_rt = lbl_sub.loc[lbl_sub["run_time"] == rt]
            for j, sym in enumerate(fat_caps):
                match = at_rt.loc[at_rt["asset_id"] == sym, "value"]
                if not match.empty:
                    val = float(match.iloc[-1])
                    if np.isfinite(val):
                        targets[i, j] = val
        batch["targets"] = targets

    return batch


def make_synthetic_p5_dataset(
    n_samples: int = 32,
    *,
    seed: int = 42,
    config: dict[str, Any] | None = None,
    upstream_missing_prob: float = 0.0,
) -> dict[str, Any]:
    """Generate deterministic fake batched tensors conforming strictly to P5 wiring."""
    cfg = config if config is not None else load_p5_config()
    rng = np.random.default_rng(seed)

    n_stocks = len(cfg["assets"]["fat_caps"])
    n_intl = len(cfg["assets"]["intl_etfs"])
    n_comm = len(cfg["assets"]["commodities"])
    d_len = int(cfg["sequence"]["daily_len"])
    d_dim = int(cfg["sequence"]["daily_feat_dim"])
    i_len = int(cfg["sequence"]["intraday_30m_len"])
    i_dim = int(cfg["sequence"]["intraday_feat_dim"])
    dims = cfg["conditioning"]["dims"]

    daily = rng.normal(0.0, 1.0, size=(n_samples, n_stocks, d_len, d_dim)).astype(np.float32)
    daily[..., -1] = 0.0
    intra = rng.normal(0.0, 1.0, size=(n_samples, n_stocks, i_len, i_dim)).astype(np.float32)
    intra[..., -1] = 0.0
    stock_miss = np.zeros((n_samples, n_stocks), dtype=np.float32)

    raw_inputs: dict[str, Any] = {
        "fat_cap_candles": {
            "daily": daily,
            "intraday_30m": intra,
            "stock_missing_flag": stock_miss,
        }
    }
    for key, dim in dims.items():
        half = int(dim) // 2
        vals = rng.normal(0.0, 1.0, size=(n_samples, half)).astype(np.float32)
        flags = np.zeros((n_samples, half), dtype=np.float32)
        raw_inputs[key] = np.concatenate([vals, flags], axis=-1)

    p1_val = rng.normal(0.0, 1.0, size=(n_samples, 1)).astype(np.float32)
    p1_flag = (rng.uniform(0.0, 1.0, size=(n_samples, 1)) < upstream_missing_prob).astype(np.float32)

    p2_val = rng.normal(0.0, 1.0, size=(n_samples, n_intl)).astype(np.float32)
    p2_flag = (rng.uniform(0.0, 1.0, size=(n_samples, n_intl)) < upstream_missing_prob).astype(np.float32)

    p4_val = rng.normal(0.0, 1.0, size=(n_samples, n_comm + 1)).astype(np.float32)
    p4_flag = (rng.uniform(0.0, 1.0, size=(n_samples, n_comm + 1)) < upstream_missing_prob).astype(np.float32)

    score_inputs = {
        "P1": {"value": p1_val, "missing_flag": p1_flag},
        "P2": {"value": p2_val, "missing_flag": p2_flag},
        "P4": {"value": p4_val, "missing_flag": p4_flag},
    }

    # Stock-specific excess-return synthetic targets combining candles, peer coupling, and upstream market gate
    stock_sig = daily[..., -5:, 0].mean(axis=-1) + 0.5 * intra[..., -5:, 0].mean(axis=-1)
    peer_mean = stock_sig.mean(axis=-1, keepdims=True)
    eff_p1 = np.where(p1_flag > 0.5, -0.2, p1_val)
    p2_eff_mat = np.where(p2_flag > 0.5, 0.0, p2_val)
    p2_cnt = np.maximum((p2_flag < 0.5).sum(axis=-1, keepdims=True), 1.0)
    eff_p2 = p2_eff_mat.sum(axis=-1, keepdims=True) / p2_cnt
    eff_p4 = np.where(p4_flag[:, -1:] > 0.5, 0.15, p4_val[:, -1:])
    betas = np.asarray([1.3, 0.9, 1.1, 1.0, 0.8, 0.6, 1.2, 0.5, 1.15, 1.25], dtype=np.float32).reshape(
        1, n_stocks
    )
    targets = (
        0.75 * (stock_sig - 0.3 * peer_mean)
        + betas * (0.35 * eff_p1 + 0.25 * eff_p2 - 0.2 * eff_p4 + 0.25 * raw_inputs["sp500_change"][:, :1])
    ).astype(np.float32)

    base_ts = pd.Timestamp("2025-01-06T21:00:00Z")
    run_times = [base_ts + pd.Timedelta(days=2 * k) for k in range(n_samples)]
    return {
        "run_times": run_times,
        "score_inputs": score_inputs,
        "raw_inputs": raw_inputs,
        "targets": targets,
    }


def slice_p5_dataset(data: dict[str, Any], indices: np.ndarray) -> dict[str, Any]:
    """Slice a batched P5 dataset dictionary along the sample axis."""
    p2_sliced = {
        "value": np.asarray(data["score_inputs"]["P2"]["value"])[indices],
        "missing_flag": np.asarray(data["score_inputs"]["P2"]["missing_flag"])[indices],
    }
    if "summary_value" in data["score_inputs"]["P2"]:
        p2_sliced["summary_value"] = np.asarray(data["score_inputs"]["P2"]["summary_value"])[indices]
        p2_sliced["summary_missing_flag"] = np.asarray(
            data["score_inputs"]["P2"]["summary_missing_flag"]
        )[indices]

    out: dict[str, Any] = {
        "run_times": [data["run_times"][int(i)] for i in indices],
        "score_inputs": {
            "P1": {
                "value": np.asarray(data["score_inputs"]["P1"]["value"])[indices],
                "missing_flag": np.asarray(data["score_inputs"]["P1"]["missing_flag"])[indices],
            },
            "P2": p2_sliced,
            "P4": {
                "value": np.asarray(data["score_inputs"]["P4"]["value"])[indices],
                "missing_flag": np.asarray(data["score_inputs"]["P4"]["missing_flag"])[indices],
            },
        },
        "raw_inputs": {
            "fat_cap_candles": {
                "daily": np.asarray(data["raw_inputs"]["fat_cap_candles"]["daily"])[indices],
                "intraday_30m": np.asarray(data["raw_inputs"]["fat_cap_candles"]["intraday_30m"])[indices],
                "stock_missing_flag": np.asarray(
                    data["raw_inputs"]["fat_cap_candles"]["stock_missing_flag"]
                )[indices],
            },
            **{k: np.asarray(data["raw_inputs"][k])[indices] for k in COND_RAW_KEYS},
        },
    }
    if "targets" in data and data["targets"] is not None:
        out["targets"] = np.asarray(data["targets"])[indices]
    return out


class P5Dataset(Dataset):
    """PyTorch Dataset wrapping a batched P5 dict for CPU/GPU DataLoader iteration."""

    def __init__(self, batch: dict[str, Any]) -> None:
        self.p1_value = torch.as_tensor(batch["score_inputs"]["P1"]["value"], dtype=torch.float32)
        self.p1_flag = torch.as_tensor(batch["score_inputs"]["P1"]["missing_flag"], dtype=torch.float32)
        self.p2_value = torch.as_tensor(batch["score_inputs"]["P2"]["value"], dtype=torch.float32)
        self.p2_flag = torch.as_tensor(batch["score_inputs"]["P2"]["missing_flag"], dtype=torch.float32)
        self.p2_sum_value = torch.as_tensor(batch["score_inputs"]["P2"]["summary_value"], dtype=torch.float32)
        self.p2_sum_flag = torch.as_tensor(
            batch["score_inputs"]["P2"]["summary_missing_flag"], dtype=torch.float32
        )
        self.p4_value = torch.as_tensor(batch["score_inputs"]["P4"]["value"], dtype=torch.float32)
        self.p4_flag = torch.as_tensor(batch["score_inputs"]["P4"]["missing_flag"], dtype=torch.float32)

        self.daily = torch.as_tensor(batch["raw_inputs"]["fat_cap_candles"]["daily"], dtype=torch.float32)
        self.intra = torch.as_tensor(
            batch["raw_inputs"]["fat_cap_candles"]["intraday_30m"], dtype=torch.float32
        )
        self.stock_miss = torch.as_tensor(
            batch["raw_inputs"]["fat_cap_candles"]["stock_missing_flag"], dtype=torch.float32
        )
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
                "P1": {"value": self.p1_value[idx], "missing_flag": self.p1_flag[idx]},
                "P2": {
                    "value": self.p2_value[idx],
                    "missing_flag": self.p2_flag[idx],
                    "summary_value": self.p2_sum_value[idx],
                    "summary_missing_flag": self.p2_sum_flag[idx],
                },
                "P4": {"value": self.p4_value[idx], "missing_flag": self.p4_flag[idx]},
            },
            "raw_inputs": {
                "fat_cap_candles": {
                    "daily": self.daily[idx],
                    "intraday_30m": self.intra[idx],
                    "stock_missing_flag": self.stock_miss[idx],
                },
                **{k: v[idx] for k, v in self.cond.items()},
            },
        }
        if self.targets is not None:
            item["targets"] = self.targets[idx]
        return item
