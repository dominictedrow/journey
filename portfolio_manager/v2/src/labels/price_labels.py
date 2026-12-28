"""Strictly causal future price-move label builders conforming to LABELS_SCHEMA.

Label rules enforced (docs/PLAN.md):
- Every label is a future price move (``label_end_time > run_time``).
- "Scaled" = future return divided by the asset's normal move over the same horizon,
  estimated strictly from earlier data (``known_time <= run_time``, NO ``bfill()``,
  NO future volatility).
- Horizon equivalence:
    * 5 XNYS trading days (equities/commodities) == 7 calendar days (crypto)
    * 10 XNYS trading days (equities/commodities) == 14 calendar days (crypto)
    * 20 XNYS trading days (equities/commodities) == 28 calendar days (crypto, X1)
- Exception explicitly specified in docs/PLAN.md:
    * ``equity_risk_10d_sharpe`` (N3): SPY next 10-trading-day return divided by
      realized volatility over those 10 future trading days.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from contracts.calendar import add_xnys_sessions, get_xnys
from contracts.schemas import LABELS_COLUMNS, coerce_utc_timestamps
from contracts.validators import _to_utc_ts, validate_labels
from src.paths import CONFIGS_DIR


def load_assets_config(path: Path | str | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path is not None else (CONFIGS_DIR / "assets.yaml")
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8"))


def load_rules_config(path: Path | str | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path is not None else (CONFIGS_DIR / "rules.yaml")
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8"))


def load_n3_n6_min_vol(path: Path | str | None = None) -> float:
    cfg_path = Path(path) if path is not None else (CONFIGS_DIR / "models" / "n3_n6.yaml")
    if not cfg_path.is_file():
        return 0.0005
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    return float(cfg.get("labels", {}).get("min_vol_floor", 0.0005))


def is_crypto_asset(asset_id: str, crypto_set: set[str] | None = None) -> bool:
    if crypto_set is not None and asset_id in crypto_set:
        return True
    return "/" in asset_id


def _utc_ny_dates(ts_index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return ts_index.tz_convert("America/New_York").normalize().tz_localize(None)


def _exact_xnys_target_close(entry_event_utc: pd.Timestamp, n_sessions: int) -> pd.Timestamp | None:
    """Return the UTC close of the session exactly ``n_sessions`` XNYS sessions ahead, or None."""
    cal = get_xnys()
    ny_day = entry_event_utc.tz_convert("America/New_York").normalize().tz_localize(None)
    all_sessions = cal.sessions
    pos = int(all_sessions.searchsorted(ny_day, side="right"))
    target_idx = pos + n_sessions - 1
    if n_sessions <= 0 or target_idx >= len(all_sessions):
        return None
    return pd.Timestamp(cal.session_close(all_sessions[target_idx]).tz_convert("UTC"))


def prepare_daily_bars(
    series_df: pd.DataFrame,
    *,
    asset_id: str,
    close_field: str = "close_1d",
    open_field: str = "open_1d",
    high_field: str = "high_1d",
    low_field: str = "low_1d",
) -> pd.DataFrame:
    """Extract sorted daily OHLC rows for one asset preserving all vintage rows for PIT vol checks."""
    if series_df.empty:
        return pd.DataFrame()
    wanted = {close_field, open_field, high_field, low_field}
    sub = series_df.loc[(series_df["asset_id"] == asset_id) & (series_df["field"].isin(wanted))].copy()
    if sub.empty:
        return pd.DataFrame()
    sub = coerce_utc_timestamps(sub, ("event_time", "known_time"))
    sub["value"] = pd.to_numeric(sub["value"], errors="coerce")
    sub = sub.loc[np.isfinite(sub["value"]) & (sub["value"] > 0.0)]
    if sub.empty:
        return pd.DataFrame()
    return sub


def build_clean_close_table(raw_asset_df: pd.DataFrame, *, close_field: str = "close_1d") -> tuple[pd.DataFrame, bool]:
    """Collapse raw close rows per ``event_time`` and report whether timestamps are strictly revision-free.

    Returns ``(closes_df, is_monotone_pit)`` where ``closes_df`` has columns
    ``event_time, known_time, close`` sorted by ``event_time`` ascending.
    ``is_monotone_pit`` is True iff there are no duplicate ``event_time`` rows AND
    ``known_time`` is non-decreasing with ``event_time``.
    """
    sub = raw_asset_df.loc[raw_asset_df["field"] == close_field]
    if sub.empty:
        return pd.DataFrame(columns=["event_time", "known_time", "close"]), True
    has_dups = bool(sub["event_time"].duplicated().any())
    ordered = sub.sort_values(["event_time", "known_time", "source", "value"])
    latest = ordered.drop_duplicates(subset=["event_time"], keep="last").reset_index(drop=True)
    known_ns = latest["known_time"].astype("int64").to_numpy()
    is_monotone = (not has_dups) and bool(np.all(known_ns[1:] >= known_ns[:-1]))
    out = pd.DataFrame(
        {
            "event_time": latest["event_time"],
            "known_time": latest["known_time"],
            "close": latest["value"].astype(np.float64),
        }
    )
    return out, is_monotone


def compute_causal_daily_vol_at_run_time(
    raw_close_df: pd.DataFrame,
    run_time: pd.Timestamp,
    *,
    vol_window: int = 20,
    min_daily_vol: float = 0.005,
    close_field: str = "close_1d",
) -> float:
    """Compute trailing realized daily volatility strictly using rows with ``known_time <= run_time``.

    Never uses ``bfill()`` and never reads any row whose ``known_time`` exceeds ``run_time``.
    Returns ``np.nan`` if fewer than ``vol_window`` simple daily returns exist.
    """
    rt = _to_utc_ts(run_time)
    sub = raw_close_df.loc[(raw_close_df["field"] == close_field) & (raw_close_df["known_time"] <= rt)]
    if sub.empty:
        return float("nan")
    pit = (
        sub.sort_values(["event_time", "known_time", "source", "value"])
        .drop_duplicates(subset=["event_time"], keep="last")
        .sort_values("event_time")
    )
    closes = pit["value"].to_numpy(dtype=np.float64)
    if len(closes) < vol_window + 1:
        return float("nan")
    window_closes = closes[-(vol_window + 1) :]
    rets = (window_closes[1:] / window_closes[:-1]) - 1.0
    if not np.all(np.isfinite(rets)):
        return float("nan")
    vol = float(np.std(rets, ddof=1))
    if not np.isfinite(vol):
        return float("nan")
    return max(vol, min_daily_vol)


def compute_causal_vol_vector(
    closes: np.ndarray,
    known_ns: np.ndarray,
    run_ns_arr: np.ndarray,
    raw_close_df: pd.DataFrame,
    *,
    is_monotone_pit: bool,
    vol_window: int = 20,
    min_daily_vol: float = 0.005,
    close_field: str = "close_1d",
) -> np.ndarray:
    """Compute strictly causal trailing daily vol for each timestamp in ``run_ns_arr``.

    Uses an O(N) rolling-std fast path only when ``is_monotone_pit`` is True (no revisions and
    non-decreasing ``known_time``); otherwise filters ``known_time <= run_time`` row by row.
    """
    out = np.full(len(run_ns_arr), np.nan, dtype=np.float64)
    if len(closes) < vol_window + 1 or len(run_ns_arr) == 0:
        return out

    if is_monotone_pit:
        px = pd.Series(closes, dtype=np.float64)
        vol_series = px.pct_change().rolling(vol_window, min_periods=vol_window).std(ddof=1).to_numpy()
        vol_series = np.where(np.isfinite(vol_series), np.maximum(vol_series, min_daily_vol), np.nan)
        pos = np.searchsorted(known_ns, run_ns_arr, side="right") - 1
        valid = pos >= vol_window
        out[valid] = vol_series[pos[valid]]
        return out

    for i, rns in enumerate(run_ns_arr):
        rt = pd.Timestamp(int(rns), unit="ns", tz="UTC")
        out[i] = compute_causal_daily_vol_at_run_time(
            raw_close_df,
            rt,
            vol_window=vol_window,
            min_daily_vol=min_daily_vol,
            close_field=close_field,
        )
    return out


def _match_future_bar_index(
    *,
    entry_event_utc: pd.Timestamp,
    run_time_utc: pd.Timestamp,
    event_ts: pd.DatetimeIndex,
    ny_dates: pd.DatetimeIndex,
    horizon: int,
    crypto: bool,
    max_match_lag_days: int = 5,
) -> int | None:
    """Find future bar index for ``horizon`` XNYS sessions (stocks/commodities) or calendar days (crypto)."""
    if crypto:
        target_ts = entry_event_utc + pd.Timedelta(days=horizon)
        pos = int(event_ts.searchsorted(target_ts, side="left"))
        if pos >= len(event_ts):
            return None
        end_ts = event_ts[pos]
        if end_ts <= run_time_utc:
            return None
        if (end_ts - target_ts) > pd.Timedelta(days=min(max_match_lag_days, 2)):
            return None
        return pos

    target_close = _exact_xnys_target_close(entry_event_utc, horizon)
    if target_close is None:
        return None
    target_ny = target_close.tz_convert("America/New_York").normalize().tz_localize(None)
    pos = int(ny_dates.searchsorted(target_ny, side="left"))
    if pos >= len(event_ts):
        return None
    if (ny_dates[pos] - target_ny).days > max_match_lag_days:
        return None
    if event_ts[pos] <= run_time_utc:
        return None
    return pos


def _empty_labels_df() -> pd.DataFrame:
    df = pd.DataFrame(columns=list(LABELS_COLUMNS))
    df = coerce_utc_timestamps(df, ("run_time", "label_end_time"))
    df["value"] = df["value"].astype(np.float64)
    return df


def _finalize_labels(rows: list[dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        return _empty_labels_df()
    df = pd.DataFrame(rows, columns=list(LABELS_COLUMNS))
    df = coerce_utc_timestamps(df, ("run_time", "label_end_time"))
    df["value"] = df["value"].astype(np.float64)
    df = df.sort_values(["label_name", "asset_id", "run_time"]).reset_index(drop=True)
    validate_labels(df)
    return df


def build_price_labels(
    series_df: pd.DataFrame,
    *,
    assets_cfg: dict[str, Any] | None = None,
    rules_cfg: dict[str, Any] | None = None,
    vol_window: int = 20,
    min_daily_vol: float = 0.005,
    n3_min_vol_floor: float | None = None,
    close_field: str = "close_1d",
    run_times: pd.DatetimeIndex | list[pd.Timestamp] | None = None,
    max_match_lag_days: int = 5,
    include_non_core_equities: bool = True,
) -> pd.DataFrame:
    """Build all price-move labels conforming strictly to ``contracts.schemas.LABELS_SCHEMA``.

    Produces:
      - ``scaled_5d_return``: non-crypto assets (P1 SPY, P2 9 intl ETFs, P4 6 commodities, sectors, fat caps, DAT)
      - ``raw_5d_return``: non-crypto assets (N5 sectors, F1 asset ranking)
      - ``n2_equities_switch``: SPY binary ``1.0 if |scaled_5d_return| > cutoff else 0.0``
      - ``scaled_5d_excess_return``: Fat Caps minus SPY (P5)
      - ``equity_risk_10d_sharpe``: SPY next 10td return / realized vol over those 10 future sessions (N3)
      - ``scaled_7d_return``: crypto coins + ``CRYPTO_CORE`` mean of BTC/ETH/SOL (P3)
      - ``raw_7d_return``: crypto coins (N6 coins, F1 asset ranking)
      - ``n2_crypto_switch``: BTC/USD binary ``1.0 if scaled_7d_return > cutoff else 0.0``
      - ``scaled_20d_return`` & ``scaled_28d_return``: BTC/USD 28-calendar-day scaled move (X1)
      - ``crypto_alt_rel_14d``: alt basket mean 14cd return minus BTC/USD 14cd return (N4)
    """
    if series_df is None or series_df.empty:
        return _empty_labels_df()

    a_cfg = assets_cfg if assets_cfg is not None else load_assets_config()
    r_cfg = rules_cfg if rules_cfg is not None else load_rules_config()
    spy_id = str(a_cfg["benchmarks"]["sp500"])
    crypto_core = [str(x) for x in a_cfg["crypto_core"]]
    crypto_alts = [str(x) for x in a_cfg["crypto_alts_candidates"]]
    btc_id = crypto_core[0]
    fat_caps = [str(x) for x in a_cfg["fat_caps"]]
    crypto_set = set(crypto_core) | set(crypto_alts)

    eq_h = int(r_cfg["holding"]["equity_horizon_trading_days"])
    eq_long_h = int(r_cfg["holding"]["equity_long_horizon_trading_days"])
    cr_h = int(r_cfg["holding"]["crypto_horizon_calendar_days"])
    cr_long_h = int(r_cfg["holding"]["crypto_long_horizon_calendar_days"])
    x1_cr_h = 28  # PLAN.md: 20 trading days for X1 == 28 calendar days for crypto
    decider_cutoff = float(r_cfg["decider"]["move_cutoff_vol_units"])
    sharpe_floor = float(n3_min_vol_floor) if n3_min_vol_floor is not None else load_n3_n6_min_vol()

    # Keep only close_field rows with finite positive prices
    closes_all = series_df.loc[series_df["field"] == close_field].copy()
    if closes_all.empty:
        return _empty_labels_df()
    closes_all = coerce_utc_timestamps(closes_all, ("event_time", "known_time"))
    closes_all["value"] = pd.to_numeric(closes_all["value"], errors="coerce")
    closes_all = closes_all.loc[np.isfinite(closes_all["value"]) & (closes_all["value"] > 0.0)]
    if closes_all.empty:
        return _empty_labels_df()

    # Skip non-price entities (MACRO, economy codes without close_1d are already absent)
    all_assets = sorted(closes_all["asset_id"].astype(str).unique())
    if not include_non_core_equities:
        known_universe = (
            {spy_id}
            | set(a_cfg["international_etfs"].values())
            | set(a_cfg["sector_etfs"].values())
            | set(a_cfg["commodities"].values())
            | set(fat_caps)
            | set(a_cfg["dat_stocks"])
            | crypto_set
        )
        all_assets = [a for a in all_assets if a in known_universe]

    explicit_rts: pd.DatetimeIndex | None = None
    if run_times is not None:
        explicit_rts = pd.DatetimeIndex([_to_utc_ts(rt) for rt in run_times], tz="UTC").sort_values().unique()

    rows: list[dict[str, Any]] = []
    # Maps for cross-asset derived labels
    spy_scaled_by_ny: dict[pd.Timestamp, tuple[float, pd.Timestamp, pd.Timestamp]] = {}
    eq_scaled_by_asset_ny: dict[str, dict[pd.Timestamp, tuple[float, pd.Timestamp, pd.Timestamp]]] = {}
    crypto_scaled_by_coin_rt: dict[str, dict[pd.Timestamp, tuple[float, pd.Timestamp]]] = {}
    crypto_ret14_by_coin_date: dict[str, dict[pd.Timestamp, tuple[float, pd.Timestamp, pd.Timestamp]]] = {}

    for asset_id in all_assets:
        raw_asset = closes_all.loc[closes_all["asset_id"] == asset_id]
        clean_df, is_mono = build_clean_close_table(raw_asset, close_field=close_field)
        if len(clean_df) < 2:
            continue
        crypto = is_crypto_asset(asset_id, crypto_set)
        event_ts = pd.DatetimeIndex(clean_df["event_time"])
        known_ts = pd.DatetimeIndex(clean_df["known_time"])
        ny_dates = _utc_ny_dates(event_ts)
        closes = clean_df["close"].to_numpy(dtype=np.float64)
        known_ns = known_ts.astype("int64").to_numpy()

        # Resolve (entry_idx, run_time) pairs
        if explicit_rts is None:
            entry_indices = np.arange(len(clean_df), dtype=np.int64)
            run_ns_arr = np.maximum(event_ts.astype("int64").to_numpy(), known_ns)
        else:
            rt_ns_raw = explicit_rts.astype("int64").to_numpy()
            if is_mono:
                pos_arr = np.searchsorted(known_ns, rt_ns_raw, side="right") - 1
            else:
                # General case: for each query rt find latest event_time with known_time <= rt
                pos_list = []
                for rns in rt_ns_raw:
                    rt_ts = pd.Timestamp(int(rns), unit="ns", tz="UTC")
                    avail = raw_asset.loc[raw_asset["known_time"] <= rt_ts]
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

        # Strictly causal daily realized vol per run_time (known_time <= run_time, NO bfill!)
        causal_vol = compute_causal_vol_vector(
            closes,
            known_ns,
            run_ns_arr,
            raw_asset,
            is_monotone_pit=is_mono,
            vol_window=vol_window,
            min_daily_vol=min_daily_vol,
            close_field=close_field,
        )

        # Precompute horizon matches for primary 5td/7cd horizon
        short_h = cr_h if crypto else eq_h
        sqrt_short_h = float(np.sqrt(short_h))
        sqrt_x1_h = float(np.sqrt(x1_cr_h))

        # Fast path for exact horizon close matching via precomputed session targets
        cal = None if crypto else get_xnys()
        if not crypto:
            all_sessions = cal.sessions
            ny_pos_all = all_sessions.searchsorted(ny_dates, side="right")

        for k in range(len(entry_indices)):
            i = int(entry_indices[k])
            rt = pd.Timestamp(int(run_ns_arr[k]), unit="ns", tz="UTC")
            entry_ev = event_ts[i]
            p0 = float(closes[i])
            if not is_mono:
                # Re-verify entry price from latest vintage with known_time <= rt
                avail_e = raw_asset.loc[(raw_asset["event_time"] == entry_ev) & (raw_asset["known_time"] <= rt)]
                if avail_e.empty:
                    continue
                p0 = float(avail_e.sort_values(["known_time", "source", "value"])["value"].iloc[-1])
            if p0 <= 0.0 or not np.isfinite(p0):
                continue

            # Primary 5td (non-crypto) / 7cd (crypto) match
            if crypto:
                target_ts = entry_ev + pd.Timedelta(days=short_h)
                fut_pos = int(event_ts.searchsorted(target_ts, side="left"))
                if (
                    fut_pos >= len(event_ts)
                    or event_ts[fut_pos] <= rt
                    or (event_ts[fut_pos] - target_ts) > pd.Timedelta(days=min(max_match_lag_days, 2))
                ):
                    fut_pos = -1
            else:
                t_idx = int(ny_pos_all[i]) + short_h - 1
                if t_idx >= len(all_sessions):
                    fut_pos = -1
                else:
                    target_ny = all_sessions[t_idx]
                    fut_pos = int(ny_dates.searchsorted(target_ny, side="left"))
                    if (
                        fut_pos >= len(event_ts)
                        or (ny_dates[fut_pos] - target_ny).days > max_match_lag_days
                        or event_ts[fut_pos] <= rt
                    ):
                        fut_pos = -1

            if fut_pos >= 0:
                end_ts = event_ts[fut_pos]
                raw_ret = (float(closes[fut_pos]) / p0) - 1.0
                if np.isfinite(raw_ret):
                    rows.append(
                        {
                            "asset_id": asset_id,
                            "run_time": rt,
                            "label_name": "raw_7d_return" if crypto else "raw_5d_return",
                            "value": raw_ret,
                            "label_end_time": end_ts,
                        }
                    )
                    vol_now = float(causal_vol[k])
                    if np.isfinite(vol_now) and vol_now > 0.0:
                        scaled_ret = raw_ret / (vol_now * sqrt_short_h)
                        rows.append(
                            {
                                "asset_id": asset_id,
                                "run_time": rt,
                                "label_name": "scaled_7d_return" if crypto else "scaled_5d_return",
                                "value": scaled_ret,
                                "label_end_time": end_ts,
                            }
                        )
                        if asset_id == spy_id:
                            spy_scaled_by_ny[ny_dates[i]] = (scaled_ret, rt, end_ts)
                            rows.append(
                                {
                                    "asset_id": spy_id,
                                    "run_time": rt,
                                    "label_name": "n2_equities_switch",
                                    "value": 1.0 if abs(scaled_ret) > decider_cutoff else 0.0,
                                    "label_end_time": end_ts,
                                }
                            )
                        if asset_id in fat_caps:
                            eq_scaled_by_asset_ny.setdefault(asset_id, {})[ny_dates[i]] = (scaled_ret, rt, end_ts)
                        if asset_id in crypto_core:
                            crypto_scaled_by_coin_rt.setdefault(asset_id, {})[rt] = (scaled_ret, end_ts)
                        if asset_id == btc_id:
                            rows.append(
                                {
                                    "asset_id": btc_id,
                                    "run_time": rt,
                                    "label_name": "n2_crypto_switch",
                                    "value": 1.0 if scaled_ret > decider_cutoff else 0.0,
                                    "label_end_time": end_ts,
                                }
                            )

            # N3: SPY next 10-trading-day return / realized vol over those 10 future sessions
            if asset_id == spy_id:
                t10_idx = int(ny_pos_all[i]) + eq_long_h - 1
                if t10_idx < len(all_sessions):
                    target_ny10 = all_sessions[t10_idx]
                    p10_pos = int(ny_dates.searchsorted(target_ny10, side="left"))
                    if (
                        p10_pos < len(event_ts)
                        and (ny_dates[p10_pos] - target_ny10).days <= max_match_lag_days
                        and event_ts[p10_pos] > rt
                        and (p10_pos - i) >= 2
                    ):
                        win_px = closes[i : p10_pos + 1]
                        win_rets = (win_px[1:] / win_px[:-1]) - 1.0
                        if len(win_rets) >= 2 and np.all(np.isfinite(win_rets)):
                            ret_10d = (float(win_px[-1]) / float(win_px[0])) - 1.0
                            vol_10d = max(float(np.std(win_rets, ddof=1) * np.sqrt(len(win_rets))), sharpe_floor)
                            rows.append(
                                {
                                    "asset_id": spy_id,
                                    "run_time": rt,
                                    "label_name": "equity_risk_10d_sharpe",
                                    "value": ret_10d / vol_10d,
                                    "label_end_time": event_ts[p10_pos],
                                }
                            )

            # N4 input cache: 14-calendar-day raw return for BTC and alts (fallback non-BTC core)
            if crypto and (asset_id == btc_id or asset_id in crypto_alts or asset_id in crypto_core):
                target_14 = entry_ev + pd.Timedelta(days=cr_long_h)
                p14_pos = int(event_ts.searchsorted(target_14, side="left"))
                if (
                    p14_pos < len(event_ts)
                    and event_ts[p14_pos] > rt
                    and (event_ts[p14_pos] - target_14) <= pd.Timedelta(days=min(max_match_lag_days, 2))
                ):
                    ret_14 = (float(closes[p14_pos]) / p0) - 1.0
                    if np.isfinite(ret_14):
                        utc_day = entry_ev.normalize()
                        crypto_ret14_by_coin_date.setdefault(asset_id, {})[utc_day] = (ret_14, rt, event_ts[p14_pos])

            # X1: BTC 28-calendar-day scaled move (also aliased as scaled_20d_return per x1.yaml + PLAN.md)
            if asset_id == btc_id:
                vol_now = float(causal_vol[k])
                if np.isfinite(vol_now) and vol_now > 0.0:
                    target_28 = entry_ev + pd.Timedelta(days=x1_cr_h)
                    p28_pos = int(event_ts.searchsorted(target_28, side="left"))
                    if (
                        p28_pos < len(event_ts)
                        and event_ts[p28_pos] > rt
                        and (event_ts[p28_pos] - target_28) <= pd.Timedelta(days=min(max_match_lag_days, 2))
                    ):
                        ret_28 = (float(closes[p28_pos]) / p0) - 1.0
                        if np.isfinite(ret_28):
                            scaled_28 = ret_28 / (vol_now * sqrt_x1_h)
                            end_28 = event_ts[p28_pos]
                            rows.append(
                                {
                                    "asset_id": btc_id,
                                    "run_time": rt,
                                    "label_name": "scaled_28d_return",
                                    "value": scaled_28,
                                    "label_end_time": end_28,
                                }
                            )
                            rows.append(
                                {
                                    "asset_id": btc_id,
                                    "run_time": rt,
                                    "label_name": "scaled_20d_return",
                                    "value": scaled_28,
                                    "label_end_time": end_28,
                                }
                            )

    # P5: Fat Caps scaled_5d_excess_return = stock scaled_5d_return - SPY scaled_5d_return
    for fc_id, date_map in eq_scaled_by_asset_ny.items():
        for ny_day, (stock_val, stock_rt, stock_end) in date_map.items():
            spy_hit = spy_scaled_by_ny.get(ny_day)
            if spy_hit is None:
                continue
            spy_val, spy_rt, spy_end = spy_hit
            rt_eff = max(stock_rt, spy_rt)
            end_eff = max(stock_end, spy_end)
            if end_eff <= rt_eff:
                continue
            rows.append(
                {
                    "asset_id": fc_id,
                    "run_time": rt_eff,
                    "label_name": "scaled_5d_excess_return",
                    "value": stock_val - spy_val,
                    "label_end_time": end_eff,
                }
            )

    # P3: CRYPTO_CORE mean scaled_7d_return across BTC/USD, ETH/USD, SOL/USD
    if all(c in crypto_scaled_by_coin_rt for c in crypto_core):
        common_rts = sorted(set.intersection(*(set(crypto_scaled_by_coin_rt[c].keys()) for c in crypto_core)))
        for rt in common_rts:
            vals = [crypto_scaled_by_coin_rt[c][rt][0] for c in crypto_core]
            ends = [crypto_scaled_by_coin_rt[c][rt][1] for c in crypto_core]
            end_eff = max(ends)
            if end_eff <= rt:
                continue
            rows.append(
                {
                    "asset_id": "CRYPTO_CORE",
                    "run_time": rt,
                    "label_name": "scaled_7d_return",
                    "value": float(np.mean(vals)),
                    "label_end_time": end_eff,
                }
            )

    # N4: BTC/USD crypto_alt_rel_14d = mean(alt 14cd returns) - BTC 14cd return
    if btc_id in crypto_ret14_by_coin_date:
        alt_pool = [c for c in crypto_alts if c in crypto_ret14_by_coin_date and c != btc_id]
        if not alt_pool:
            alt_pool = [c for c in crypto_core if c in crypto_ret14_by_coin_date and c != btc_id]
        if alt_pool:
            for utc_day, (btc_r14, btc_rt, btc_end) in crypto_ret14_by_coin_date[btc_id].items():
                alt_hits = [crypto_ret14_by_coin_date[c][utc_day] for c in alt_pool if utc_day in crypto_ret14_by_coin_date[c]]
                if not alt_hits:
                    continue
                alt_mean = float(np.mean([h[0] for h in alt_hits]))
                rt_eff = max([btc_rt] + [h[1] for h in alt_hits])
                end_eff = max([btc_end] + [h[2] for h in alt_hits])
                if end_eff <= rt_eff:
                    continue
                rows.append(
                    {
                        "asset_id": btc_id,
                        "run_time": rt_eff,
                        "label_name": "crypto_alt_rel_14d",
                        "value": alt_mean - btc_r14,
                        "label_end_time": end_eff,
                    }
                )

    return _finalize_labels(rows)


def compute_single_equity_20d_label(
    series_df: pd.DataFrame,
    *,
    asset_id: str,
    run_time: pd.Timestamp | str,
    vol_window: int = 20,
    min_daily_vol: float = 0.005,
    horizon_td: int = 20,
) -> tuple[float, pd.Timestamp] | None:
    """Helper to compute a single strictly causal 20-trading-day scaled equity return."""
    rt = _to_utc_ts(run_time)
    raw = prepare_daily_bars(series_df, asset_id=asset_id)
    if raw.empty:
        return None
    avail_close = raw.loc[(raw["field"] == "close_1d") & (raw["known_time"] <= rt)]
    if avail_close.empty:
        return None
    latest_ev = avail_close["event_time"].max()
    entry_row = avail_close.loc[avail_close["event_time"] == latest_ev].sort_values(
        ["known_time", "source", "value"]
    ).iloc[-1]
    p0 = float(entry_row["value"])
    vol_now = compute_causal_daily_vol_at_run_time(
        raw, rt, vol_window=vol_window, min_daily_vol=min_daily_vol
    )
    if not np.isfinite(vol_now) or p0 <= 0.0:
        return None
    clean_df, _ = build_clean_close_table(raw)
    event_ts = pd.DatetimeIndex(clean_df["event_time"])
    ny_dates = _utc_ny_dates(event_ts)
    fut_pos = _match_future_bar_index(
        entry_event_utc=latest_ev,
        run_time_utc=rt,
        event_ts=event_ts,
        ny_dates=ny_dates,
        horizon=horizon_td,
        crypto=False,
    )
    if fut_pos is None:
        return None
    ret = (float(clean_df["close"].iloc[fut_pos]) / p0) - 1.0
    end_ts = event_ts[fut_pos]
    return float(ret / (vol_now * np.sqrt(horizon_td))), end_ts


__all__ = [
    "add_xnys_sessions",
    "build_price_labels",
    "compute_causal_daily_vol_at_run_time",
    "compute_single_equity_20d_label",
]
