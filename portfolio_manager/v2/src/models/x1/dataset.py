"""Point-in-time feature extraction and dataset builder for Model X1 (Crypto risk score).

Matches contracts.wiring.WIRING_TABLE["X1"] verbatim:
  - upstream_scores: ()
  - raw_inputs: (
      "dollar_value",
      "move_index",
      "crypto_performance",
      "etf_positioning",
      "commodity_changes",
      "inflation",
      "unemployment",
      "global_liquidity",
      "foreign_cb_sentiment_and_rates",
    )
  - purge_gap_trading_days: 20

All macro series are collapsed to first-published values (earliest known_time per
(asset_id, field, event_time)) and strictly filtered to known_time <= run_time.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from contracts.asof import filter_pit
from contracts.schemas import SERIES_COLUMNS
from contracts.validators import _to_utc_ts
from contracts.wiring import WIRING_TABLE, validate_wiring_inputs

X1_RAW_KEYS: tuple[str, ...] = WIRING_TABLE["X1"].raw_inputs

DEFAULT_CRYPTOS: tuple[str, ...] = ("BTC/USD", "ETH/USD", "SOL/USD")
DEFAULT_COMMODITIES: tuple[str, ...] = ("XAUUSD", "XAGUSD", "USOIL", "COPPER", "COFFEE", "SUGAR")
DEFAULT_ECONOMIES: tuple[str, ...] = ("CN", "JP", "EU", "UK", "DE", "IN", "KR", "CA", "US", "TW")

X1_FEATURE_NAMES: tuple[str, ...] = (
    # dollar_value (3)
    "dxy_level",
    "dxy_diff_5",
    "dxy_diff_20",
    # move_index (3)
    "move_level",
    "move_diff_5",
    "move_diff_20",
    # crypto_performance (10)
    "btc_ret_5",
    "btc_ret_20",
    "btc_vol_20",
    "eth_ret_5",
    "eth_ret_20",
    "eth_vol_20",
    "sol_ret_5",
    "sol_ret_20",
    "sol_vol_20",
    "btc_eth_rel_20",
    # etf_positioning (3)
    "etf_flow_level",
    "etf_flow_mean_5",
    "etf_flow_diff_20",
    # commodity_changes (12)
    "xauusd_ret_5",
    "xauusd_ret_20",
    "xagusd_ret_5",
    "xagusd_ret_20",
    "usoil_ret_5",
    "usoil_ret_20",
    "copper_ret_5",
    "copper_ret_20",
    "coffee_ret_5",
    "coffee_ret_20",
    "sugar_ret_5",
    "sugar_ret_20",
    # inflation (2)
    "cpi_level",
    "cpi_diff_1",
    # unemployment (2)
    "unemp_level",
    "unemp_diff_1",
    # global_liquidity (3)
    "liq_level",
    "liq_diff_5",
    "liq_diff_20",
    # foreign_cb_sentiment_and_rates (6)
    "fcb_rate_level",
    "fcb_rate_diff_1",
    "fcb_sent_level",
    "fcb_sent_diff_1",
    "policy_rate_mean",
    "policy_rate_std",
)


def _empty_series_df() -> pd.DataFrame:
    df = pd.DataFrame(columns=list(SERIES_COLUMNS))
    df["event_time"] = pd.Series(dtype="datetime64[ns, UTC]")
    df["known_time"] = pd.Series(dtype="datetime64[ns, UTC]")
    df["value"] = pd.Series(dtype="float64")
    return df


def _first_published_pit(df: pd.DataFrame | None, run_time: pd.Timestamp) -> pd.DataFrame:
    """Filter strictly to known_time <= run_time and keep earliest vintage per (asset_id, field, event_time)."""
    if df is None or df.empty:
        return _empty_series_df()
    pit = filter_pit(df, run_time, time_col="known_time", reject_future=False)
    if pit.empty:
        return _empty_series_df()
    return (
        pit.sort_values(["asset_id", "field", "event_time", "known_time", "source", "value"])
        .drop_duplicates(subset=["asset_id", "field", "event_time"], keep="first")
        .reset_index(drop=True)
    )


def _latest_known_pit(df: pd.DataFrame | None, run_time: pd.Timestamp) -> pd.DataFrame:
    """Filter strictly to known_time <= run_time and keep latest known bar per (asset_id, field, event_time)."""
    if df is None or df.empty:
        return _empty_series_df()
    pit = filter_pit(df, run_time, time_col="known_time", reject_future=False)
    if pit.empty:
        return _empty_series_df()
    return (
        pit.sort_values(["asset_id", "field", "event_time", "known_time", "source", "value"])
        .drop_duplicates(subset=["asset_id", "field", "event_time"], keep="last")
        .reset_index(drop=True)
    )


def _clean_float(val: Any) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return float("nan")
    return f if np.isfinite(f) else float("nan")


def _series_values(df: pd.DataFrame, field: str, *, asset_id: str | None = None) -> np.ndarray:
    if df.empty:
        return np.empty(0, dtype=np.float64)
    mask = df["field"] == field
    if asset_id is not None:
        mask = mask & (df["asset_id"] == asset_id)
    sub = df.loc[mask].sort_values("event_time")
    if sub.empty:
        return np.empty(0, dtype=np.float64)
    vals = pd.to_numeric(sub["value"], errors="coerce").to_numpy(dtype=np.float64)
    vals = np.where(np.isfinite(vals), vals, np.nan)
    return vals[~np.isnan(vals)]


def _level_and_diffs(vals: np.ndarray, lags: tuple[int, ...]) -> list[float]:
    if vals.size == 0:
        return [float("nan")] * (1 + len(lags))
    out = [_clean_float(vals[-1])]
    for lag in lags:
        if vals.size > lag:
            out.append(_clean_float(vals[-1] - vals[-(lag + 1)]))
        else:
            out.append(float("nan"))
    return out


def _level_mean_diff(vals: np.ndarray, mean_win: int, diff_lag: int) -> list[float]:
    if vals.size == 0:
        return [float("nan"), float("nan"), float("nan")]
    lvl = _clean_float(vals[-1])
    w = vals[-min(mean_win, vals.size) :]
    m = _clean_float(np.mean(w)) if w.size > 0 else float("nan")
    d = _clean_float(vals[-1] - vals[-(diff_lag + 1)]) if vals.size > diff_lag else float("nan")
    return [lvl, m, d]


def _log_ret(prices: np.ndarray, lag: int) -> float:
    if prices.size <= lag:
        return float("nan")
    p_now = prices[-1]
    p_prev = prices[-(lag + 1)]
    if p_now <= 0.0 or p_prev <= 0.0 or not (np.isfinite(p_now) and np.isfinite(p_prev)):
        return float("nan")
    return _clean_float(np.log(p_now / p_prev))


def _realized_vol(prices: np.ndarray, win: int = 20) -> float:
    if prices.size <= win:
        return float("nan")
    tail = prices[-(win + 1) :]
    if np.any(tail <= 0.0) or not np.all(np.isfinite(tail)):
        return float("nan")
    rets = np.diff(np.log(tail))
    if rets.size < 2:
        return float("nan")
    return _clean_float(np.std(rets, ddof=1))


def extract_x1_raw_inputs_from_series(
    series_df: pd.DataFrame,
    run_time: pd.Timestamp | str,
    config: dict[str, Any] | None = None,
) -> dict[str, pd.DataFrame]:
    """Slice strictly causal series rows into the exact 9 wiring keys for Model X1."""
    rt = _to_utc_ts(run_time)
    inp = (config or {}).get("inputs", {})
    cryptos = tuple(inp.get("cryptos", DEFAULT_CRYPTOS))
    commodities = tuple(inp.get("commodities", DEFAULT_COMMODITIES))
    economies = tuple(inp.get("economies", DEFAULT_ECONOMIES))

    dollar_field = str(inp.get("dollar_field", "dxy"))
    move_field = str(inp.get("move_field", "move_index"))
    etf_field = str(inp.get("etf_flow_field", "crypto_etf_net_flow"))
    infl_field = str(inp.get("inflation_field", "us_cpi_yoy"))
    unemp_field = str(inp.get("unemployment_field", "us_unemployment"))
    liq_field = str(inp.get("global_liquidity_field", "global_liquidity"))
    fcb_rate_field = str(inp.get("foreign_cb_rate_field", "foreign_cb_rate"))
    fcb_sent_field = str(inp.get("foreign_cb_sentiment_field", "foreign_cb_sentiment"))
    policy_rate_field = str(inp.get("policy_rate_field", "policy_rate"))

    pit = filter_pit(series_df, rt, time_col="known_time", reject_future=False) if not series_df.empty else _empty_series_df()
    macro_pit = pit.loc[pit["asset_id"] == "MACRO"]

    return {
        "dollar_value": macro_pit.loc[macro_pit["field"] == dollar_field].copy(),
        "move_index": macro_pit.loc[macro_pit["field"] == move_field].copy(),
        "crypto_performance": pit.loc[pit["asset_id"].isin(cryptos) & (pit["field"] == "close_1d")].copy(),
        "etf_positioning": macro_pit.loc[macro_pit["field"] == etf_field].copy(),
        "commodity_changes": pit.loc[pit["asset_id"].isin(commodities) & (pit["field"] == "close_1d")].copy(),
        "inflation": macro_pit.loc[macro_pit["field"] == infl_field].copy(),
        "unemployment": macro_pit.loc[macro_pit["field"] == unemp_field].copy(),
        "global_liquidity": macro_pit.loc[macro_pit["field"] == liq_field].copy(),
        "foreign_cb_sentiment_and_rates": pit.loc[
            ((pit["asset_id"] == "MACRO") & pit["field"].isin([fcb_rate_field, fcb_sent_field]))
            | (pit["asset_id"].isin(economies) & (pit["field"] == policy_rate_field))
        ].copy(),
    }


def raw_inputs_to_x1_features(
    raw_inputs: dict[str, Any] | None,
    run_time: pd.Timestamp | str,
    config: dict[str, Any] | None = None,
    *,
    strict_required: bool = True,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Convert X1's 9 raw inputs into (values[44], missing_mask[44], all_missing).

    values keeps NaN at missing positions so TabPFN can consume native NaNs;
    missing_mask holds 1.0 where missing and 0.0 where valid.
    """
    rt = _to_utc_ts(run_time)
    provided = raw_inputs or {}
    validate_wiring_inputs(
        "X1",
        score_models=(),
        raw_input_keys=provided.keys(),
        strict_required=strict_required,
    )

    inp = (config or {}).get("inputs", {})
    cryptos = tuple(inp.get("cryptos", DEFAULT_CRYPTOS))
    commodities = tuple(inp.get("commodities", DEFAULT_COMMODITIES))
    economies = tuple(inp.get("economies", DEFAULT_ECONOMIES))

    dollar_field = str(inp.get("dollar_field", "dxy"))
    move_field = str(inp.get("move_field", "move_index"))
    etf_field = str(inp.get("etf_flow_field", "crypto_etf_net_flow"))
    infl_field = str(inp.get("inflation_field", "us_cpi_yoy"))
    unemp_field = str(inp.get("unemployment_field", "us_unemployment"))
    liq_field = str(inp.get("global_liquidity_field", "global_liquidity"))
    fcb_rate_field = str(inp.get("foreign_cb_rate_field", "foreign_cb_rate"))
    fcb_sent_field = str(inp.get("foreign_cb_sentiment_field", "foreign_cb_sentiment"))
    policy_rate_field = str(inp.get("policy_rate_field", "policy_rate"))

    feats: list[float] = []

    # 1. dollar_value (3)
    dxy_df = _first_published_pit(provided.get("dollar_value"), rt)
    feats.extend(_level_and_diffs(_series_values(dxy_df, dollar_field), (5, 20)))

    # 2. move_index (3)
    move_df = _first_published_pit(provided.get("move_index"), rt)
    feats.extend(_level_and_diffs(_series_values(move_df, move_field), (5, 20)))

    # 3. crypto_performance (10)
    crypto_df = _latest_known_pit(provided.get("crypto_performance"), rt)
    coin_ret20: dict[str, float] = {}
    for coin in cryptos:
        px = _series_values(crypto_df, "close_1d", asset_id=coin)
        r5 = _log_ret(px, 5)
        r20 = _log_ret(px, 20)
        v20 = _realized_vol(px, 20)
        coin_ret20[coin] = r20
        feats.extend([r5, r20, v20])
    btc_r20 = coin_ret20.get("BTC/USD", float("nan"))
    eth_r20 = coin_ret20.get("ETH/USD", float("nan"))
    rel = _clean_float(btc_r20 - eth_r20) if (np.isfinite(btc_r20) and np.isfinite(eth_r20)) else float("nan")
    feats.append(rel)

    # 4. etf_positioning (3)
    etf_df = _first_published_pit(provided.get("etf_positioning"), rt)
    feats.extend(_level_mean_diff(_series_values(etf_df, etf_field), mean_win=5, diff_lag=20))

    # 5. commodity_changes (12)
    comm_df = _latest_known_pit(provided.get("commodity_changes"), rt)
    for comm in commodities:
        px = _series_values(comm_df, "close_1d", asset_id=comm)
        feats.extend([_log_ret(px, 5), _log_ret(px, 20)])

    # 6. inflation (2)
    infl_df = _first_published_pit(provided.get("inflation"), rt)
    feats.extend(_level_and_diffs(_series_values(infl_df, infl_field), (1,)))

    # 7. unemployment (2)
    unemp_df = _first_published_pit(provided.get("unemployment"), rt)
    feats.extend(_level_and_diffs(_series_values(unemp_df, unemp_field), (1,)))

    # 8. global_liquidity (3)
    liq_df = _first_published_pit(provided.get("global_liquidity"), rt)
    feats.extend(_level_and_diffs(_series_values(liq_df, liq_field), (5, 20)))

    # 9. foreign_cb_sentiment_and_rates (6)
    fcb_df = _first_published_pit(provided.get("foreign_cb_sentiment_and_rates"), rt)
    feats.extend(_level_and_diffs(_series_values(fcb_df, fcb_rate_field, asset_id="MACRO"), (1,)))
    feats.extend(_level_and_diffs(_series_values(fcb_df, fcb_sent_field, asset_id="MACRO"), (1,)))
    pol_latest: list[float] = []
    for econ in economies:
        pvals = _series_values(fcb_df, policy_rate_field, asset_id=econ)
        if pvals.size > 0:
            pol_latest.append(float(pvals[-1]))
    if len(pol_latest) >= 1:
        feats.append(_clean_float(np.mean(pol_latest)))
        feats.append(_clean_float(np.std(pol_latest, ddof=0)))
    else:
        feats.extend([float("nan"), float("nan")])

    x = np.asarray(feats, dtype=np.float32)
    if x.shape[0] != len(X1_FEATURE_NAMES):
        raise ValueError(f"Expected {len(X1_FEATURE_NAMES)} X1 features, got {x.shape[0]}.")
    missing_mask = (~np.isfinite(x)).astype(np.float32)
    x = np.where(np.isfinite(x), x, np.nan)
    all_missing = bool(np.all(missing_mask > 0.5))
    return x, missing_mask, all_missing


def build_btc_20d_scaled_labels(
    series_df: pd.DataFrame,
    *,
    asset_id: str = "BTC/USD",
    label_name: str = "scaled_20d_return",
    horizon_sessions: int = 20,
    vol_window: int = 20,
    min_vol: float = 0.005,
) -> pd.DataFrame:
    """Build strictly future scaled 20-trading-day BTC labels for smoke tests when absent from labels.parquet."""
    btc = series_df.loc[(series_df["asset_id"] == asset_id) & (series_df["field"] == "close_1d")].copy()
    if btc.empty:
        return pd.DataFrame(columns=["asset_id", "run_time", "label_name", "value", "label_end_time"])
    btc = (
        btc.sort_values(["event_time", "known_time"])
        .drop_duplicates(subset=["event_time"], keep="last")
        .reset_index(drop=True)
    )
    times = pd.DatetimeIndex(btc["event_time"]).tz_convert("UTC")
    closes = pd.to_numeric(btc["value"], errors="coerce").to_numpy(dtype=np.float64)
    pct = pd.Series(closes).pct_change().rolling(vol_window, min_periods=vol_window).std().clip(lower=min_vol)

    rows: list[dict[str, Any]] = []
    for idx in range(vol_window, len(times) - horizon_sessions):
        vol_now = float(pct.iloc[idx])
        c_now = closes[idx]
        c_fut = closes[idx + horizon_sessions]
        if not (np.isfinite(vol_now) and np.isfinite(c_now) and np.isfinite(c_fut)) or c_now <= 0.0:
            continue
        ret = (c_fut / c_now) - 1.0
        scaled = float(ret / (vol_now * np.sqrt(float(horizon_sessions))))
        rows.append(
            {
                "asset_id": asset_id,
                "run_time": times[idx],
                "label_name": label_name,
                "value": scaled,
                "label_end_time": times[idx + horizon_sessions],
            }
        )
    return pd.DataFrame(rows)


def build_x1_dataset_from_tables(
    series_df: pd.DataFrame,
    labels_df: pd.DataFrame | None,
    config: dict[str, Any],
    *,
    max_samples: int | None = None,
    max_label_end_time: pd.Timestamp | None = None,
    run_times: Iterable[pd.Timestamp] | None = None,
    allow_synthetic_btc_labels: bool = False,
) -> dict[str, Any]:
    """Construct a strictly causal X1 feature matrix (X, M, y, run_times, label_end_times)."""
    asset_id = str(config.get("asset_id", "BTC/USD"))
    label_name = str(config.get("label_name", "scaled_20d_return"))
    horizon = int(config.get("purge_gap_trading_days", 20))

    sub_labels = pd.DataFrame()
    if labels_df is not None and not labels_df.empty:
        sub_labels = labels_df.loc[
            (labels_df["asset_id"] == asset_id) & (labels_df["label_name"] == label_name)
        ].copy()

    if sub_labels.empty:
        if not allow_synthetic_btc_labels:
            raise ValueError(
                f"No labels found for asset_id='{asset_id}', label_name='{label_name}'."
            )
        sub_labels = build_btc_20d_scaled_labels(
            series_df,
            asset_id=asset_id,
            label_name=label_name,
            horizon_sessions=horizon,
        )

    if sub_labels.empty:
        raise ValueError(f"Unable to build any X1 labels for '{asset_id}' / '{label_name}'.")

    sub_labels["run_time"] = pd.to_datetime(sub_labels["run_time"], utc=True)
    sub_labels["label_end_time"] = pd.to_datetime(sub_labels["label_end_time"], utc=True)
    sub_labels = sub_labels.dropna(subset=["value"]).sort_values("run_time").reset_index(drop=True)

    if max_label_end_time is not None:
        cutoff = _to_utc_ts(max_label_end_time)
        sub_labels = sub_labels.loc[sub_labels["label_end_time"] <= cutoff].copy()

    if run_times is not None:
        rt_set = {_to_utc_ts(t) for t in run_times}
        sub_labels = sub_labels.loc[sub_labels["run_time"].isin(rt_set)].copy()

    if sub_labels.empty:
        raise ValueError("No X1 label rows remain after filtering.")

    if max_samples is not None and len(sub_labels) > max_samples:
        # Use the most recent rows so rolling macro/price lookbacks are populated.
        sub_labels = sub_labels.iloc[-int(max_samples) :].reset_index(drop=True)

    x_list: list[np.ndarray] = []
    m_list: list[np.ndarray] = []
    y_list: list[float] = []
    rt_list: list[pd.Timestamp] = []
    end_list: list[pd.Timestamp] = []

    for row in sub_labels.itertuples(index=False):
        rt = _to_utc_ts(row.run_time)
        end_t = _to_utc_ts(row.label_end_time)
        raw_inp = extract_x1_raw_inputs_from_series(series_df, rt, config)
        x_row, m_row, _ = raw_inputs_to_x1_features(raw_inp, rt, config, strict_required=True)
        y_val = float(row.value)
        if not np.isfinite(y_val):
            continue
        x_list.append(x_row)
        m_list.append(m_row)
        y_list.append(y_val)
        rt_list.append(rt)
        end_list.append(end_t)

    if not x_list:
        raise ValueError("No finite X1 training samples produced.")

    return {
        "X": np.stack(x_list, axis=0),
        "M": np.stack(m_list, axis=0),
        "y": np.asarray(y_list, dtype=np.float32),
        "run_times": rt_list,
        "label_end_times": end_list,
        "trained_through": max(end_list),
        "feature_names": list(X1_FEATURE_NAMES),
    }
